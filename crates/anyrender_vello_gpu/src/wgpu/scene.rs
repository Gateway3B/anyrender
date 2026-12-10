use std::sync::Arc;

use crate::common::{DEFAULT_TOLERANCE, ImageCache, LayerKind, supports_glyph_caching};
use anyrender::{
    AntiAliasing, Filter, MaskMode, NormalizedCoord, Paint, PaintRef, PaintScene, RenderContext,
    ResourceId,
};
use glifo::FontEmbolden;
use kurbo::{Affine, Diagonal2, Rect, Shape, Stroke};
use peniko::{BlendMode, Color, Compose, Fill, FontData, ImageBrush, ImageData, Mix, StyleRef};
use rustc_hash::FxHashSet;
use vello_common::{
    TextureId,
    paint::{ImageSource, PaintType, TextureRegion},
};
use vello_gpu::{Resources, TextureBindings};
use wgpu::{
    Device, Extent3d, Origin3d, Queue, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor,
};
use wgpu_context::DeviceHandle;

/// Snaps glyph origins to the horizontal subpixel grid of the platform's native text renderer.
///
/// CoreGraphics (and so Safari and other native Apple text) floors each glyph origin's device x
/// to a grid that depends on the device font size: 1/4px at 9-11ppem, 1/3px at 12-16ppem, 1/2px
/// at 17-33ppem and whole pixels from 34ppem. Vello positions glyphs continuously, so without
/// this, stems land up to 1/2px away from native ones. Elsewhere, x is rounded to the nearest
/// 1/4px, as Skia does for horizontal text (and so Chrome off Apple). On Apple, CoreGraphics
/// also floors the device y of the baseline to a whole pixel (y up, so the baseline moves down
/// in Vello's y-down device space); off Apple, y is not snapped.
///
/// CoreGraphics font smoothing also dilates glyphs upwards only: stems grow by the same amount
/// on both sides in x, but the bottom edge stays on the baseline and the top grows by twice
/// that. Vello's embolden grows both sides in y, so emboldened glyphs are raised by the
/// vertical embolden amount, which keeps baselines and other bottom edges as crisp as native.
#[derive(Clone, Copy)]
pub(crate) struct GlyphOriginSnap {
    scale_x: f64,
    offset_x: f64,
    positions_per_px: f64,
    /// Skia rounds to the nearest grid position; CoreGraphics floors.
    round_x: f64,
    /// The transform's y scale and offset when device y is snapped, as on Apple.
    snap_y: Option<(f64, f64)>,
    lift_y: f64,
}

impl GlyphOriginSnap {
    pub(crate) fn new(transform: Affine, font_size: f32, embolden: kurbo::Vec2) -> Option<Self> {
        if cfg!(any(target_os = "macos", target_os = "ios")) {
            Self::core_graphics(transform, font_size, embolden)
        } else {
            Self::skia(transform)
        }
    }

    fn skia(transform: Affine) -> Option<Self> {
        let [a, b, c, _, e, _] = transform.as_coeffs();
        if b != 0.0 || c != 0.0 || a <= 0.0 {
            return None;
        }
        Some(Self {
            scale_x: a,
            offset_x: e,
            positions_per_px: 4.0,
            round_x: 0.5,
            snap_y: None,
            lift_y: 0.0,
        })
    }

    fn core_graphics(transform: Affine, font_size: f32, embolden: kurbo::Vec2) -> Option<Self> {
        let [a, b, c, d, e, f] = transform.as_coeffs();
        let ppem = font_size as f64 * d.abs();
        if b != 0.0 || c != 0.0 || a <= 0.0 || !ppem.is_finite() || ppem <= 0.0 {
            return None;
        }
        Some(Self {
            scale_x: a,
            offset_x: e,
            // CoreGraphics' grid gets coarser as glyphs grow: n = ceil(100 / (3 * ppem)), at most 5.
            positions_per_px: (100.0 / (3.0 * ppem)).ceil().min(5.0),
            round_x: 0.0,
            snap_y: Some((d, f)),
            // glifo scales the embolden amount with the transform, so it is in user units.
            lift_y: embolden.y * d.signum(),
        })
    }

    pub(crate) fn x(self, x: f32) -> f32 {
        let device_x = self.scale_x * x as f64 + self.offset_x;
        let snapped =
            (device_x * self.positions_per_px + self.round_x).floor() / self.positions_per_px;
        ((snapped - self.offset_x) / self.scale_x) as f32
    }

    pub(crate) fn y(self, y: f32) -> f32 {
        let mut y = y as f64;
        if let Some((scale_y, offset_y)) = self.snap_y {
            // CoreGraphics tolerates about 1/1000 device px before moving to the next pixel.
            let snapped = (scale_y * y + offset_y - 1.0 / 1024.0).ceil();
            y = (snapped - offset_y) / scale_y;
        }
        (y - self.lift_y) as f32
    }
}

fn anyrender_paint_to_vello_gpu_paint<'a>(
    paint: PaintRef<'a>,
    image_manager: &mut ImageManager<'_>,
) -> PaintType {
    let texture_bindings = &*image_manager.texture_bindings;
    match paint {
        Paint::Solid(alpha_color) => PaintType::Solid(alpha_color),
        Paint::Gradient(gradient) => PaintType::Gradient(gradient.clone()),

        Paint::Image(image_brush) => {
            let Some((texture_id, may_have_transparency)) =
                image_manager.upload_image(image_brush.image)
            else {
                return PaintType::Solid(Color::TRANSPARENT);
            };
            PaintType::Image(ImageBrush {
                image: ImageSource::external_texture(
                    texture_id,
                    TextureRegion::Full,
                    may_have_transparency,
                ),
                sampler: image_brush.sampler,
            })
        }

        Paint::Resource(brush) if texture_bindings.contains(brush.image) => {
            PaintType::Image(ImageBrush {
                image: ImageSource::external_texture(
                    TextureId(brush.image.into_ffi()),
                    TextureRegion::Full,
                    true,
                ),
                sampler: brush.sampler,
            })
        }
        Paint::Resource(_) => PaintType::Solid(peniko::color::palette::css::TRANSPARENT),

        // TODO: custom paint
        Paint::Custom(_) => PaintType::Solid(peniko::color::palette::css::TRANSPARENT),
        // Patterns are drawn with `fill_pattern_tiles`
        Paint::Pattern(_) => PaintType::Solid(peniko::color::palette::css::TRANSPARENT),
    }
}

/// Textures bound for rendering (uploaded images and registered custom
/// resources), kept in a persistent [`TextureBindings`] keyed by
/// `TextureId(resource_id.into_ffi())`.
#[derive(Debug, Default)]
pub struct ExternalTextures {
    bindings: TextureBindings,
    ids: FxHashSet<ResourceId>,
}

impl ExternalTextures {
    pub fn insert(&mut self, id: ResourceId, view: TextureView) {
        self.ids.insert(id);
        self.bindings.insert(TextureId(id.into_ffi()), view);
    }

    pub fn remove(&mut self, id: ResourceId) {
        if self.ids.remove(&id) {
            self.bindings.remove(TextureId(id.into_ffi()));
        }
    }

    pub fn contains(&self, id: ResourceId) -> bool {
        self.ids.contains(&id)
    }

    pub fn bindings(&self) -> &TextureBindings {
        &self.bindings
    }
}

pub struct ImageManager<'a> {
    pub(crate) resources: &'a mut Resources,
    pub(crate) device: &'a Device,
    pub(crate) queue: &'a Queue,
    pub(crate) cache: &'a mut ImageCache,
    pub(crate) texture_bindings: &'a mut ExternalTextures,
}

impl<'a> ImageManager<'a> {
    pub fn new(
        resources: &'a mut Resources,
        device: &'a Device,
        queue: &'a Queue,
        cache: &'a mut ImageCache,
        texture_bindings: &'a mut ExternalTextures,
    ) -> Self {
        Self {
            resources,
            device,
            queue,
            cache,
            texture_bindings,
        }
    }

    /// Upload `image` to its own texture and bind it for rendering, returning
    /// its [`TextureId`] and transparency hint.
    pub(crate) fn upload_image(&mut self, image: &ImageData) -> Option<(TextureId, bool)> {
        if !self.cache.fits(image.width, image.height) {
            return None;
        }
        let peniko_id = image.data.id();

        // Try to get TextureId from cache first
        if let Some(cached) = self.cache.get(peniko_id) {
            return Some(cached);
        };

        // Premultiplied RGBA is already what the texture holds: upload it as it
        // is. Anything else goes through a Pixmap, which converts it pixel by
        // pixel (a video's every frame spent 9 ms of a Galaxy Tab A's main
        // thread there).
        let pixmap;
        let (bytes, may_have_transparency) = if image.format == peniko::ImageFormat::Rgba8
            && image.alpha_type == peniko::ImageAlphaType::AlphaPremultiplied
            && image.data.data().len() == (image.width * image.height * 4) as usize
        {
            let bytes = image.data.data();
            // A fold without an early exit, so the scan vectorises (an opaque
            // picture, the usual case, is read whole either way)
            let alpha = bytes.as_chunks::<4>().0.iter();
            let transparent = alpha.fold(255u8, |all, pixel| all & pixel[3]) != 255;
            (bytes, transparent)
        } else {
            let ImageSource::Pixmap(converted) = ImageSource::from_peniko_image_data(image) else {
                unreachable!(); // ImageSource::from_peniko_image_data always returns a Pixmap
            };
            pixmap = converted;
            (pixmap.data_as_u8_slice(), pixmap.may_have_transparency())
        };
        let size = Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        };

        // Upload the pixels to their own texture.
        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some("AnyRender uploaded image"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * image.width),
                rows_per_image: Some(image.height),
            },
            size,
        );

        // Bind the texture and remember the TextureId in the cache.
        let resource_id = ResourceId::new();
        self.texture_bindings.insert(
            resource_id,
            texture.create_view(&TextureViewDescriptor::default()),
        );
        let texture_id = TextureId(resource_id.into_ffi());
        self.cache.insert(
            &image.data,
            texture_id,
            may_have_transparency,
            image.width,
            image.height,
        );

        Some((texture_id, may_have_transparency))
    }

    /// Evict unused images after encoding the frame's rendering.
    pub fn finish_frame(&mut self) {
        for id in self.cache.finish_frame() {
            // Dropping the binding drops the last handle to the texture.
            self.texture_bindings.remove(ResourceId::from_ffi(id.0));
        }
    }
}

pub struct VelloGpuScenePainter<'s> {
    pub(crate) scene: &'s mut vello_gpu::Scene,
    pub(crate) layer_stack: Vec<LayerKind>,
    pub(crate) image_manager: ImageManager<'s>,
    pub(crate) device_handle: &'s DeviceHandle,
    pub(crate) glyph_caching: bool,
    /// Scenes to render into textures before the frame (`render_to_resource`), where the
    /// painter belongs to a renderer that does that.
    pub(crate) offscreen: Option<Offscreen>,
    /// Applied before every transform: the move into a layer's own pixels while drawing a
    /// layered frame's content (see `layered.rs`).
    pub(crate) origin: Affine,
    /// Where a frame drawn in layers sends what is drawn (see `layered.rs`).
    pub(crate) routing: Option<super::layered::Routing>,
}

/// The textures a frame's painter asked for, rendered by its window renderer before the
/// frame itself, in the renderer's target format.
pub(crate) struct Offscreen {
    pub(crate) format: TextureFormat,
    pub(crate) renders: Vec<OffscreenRender>,
}

/// Render each recorded scene into its texture, recording the commands into `encoder`
/// ahead of whatever is recorded after.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_offscreen(
    renders: impl IntoIterator<Item = OffscreenRender>,
    renderer: &mut vello_gpu::Renderer,
    image_manager: ImageManager<'_>,
    device_handle: &DeviceHandle,
    encoder: &mut wgpu::CommandEncoder,
    level: vello_common::fearless_simd::Level,
    glyph_caching: bool,
) {
    let ImageManager {
        resources,
        device,
        queue,
        cache,
        texture_bindings,
    } = image_manager;
    for render in renders {
        let mut scene = vello_gpu::Scene::new_with(render.width, render.height, level);
        let mut painter = VelloGpuScenePainter {
            scene: &mut scene,
            layer_stack: Vec::new(),
            image_manager: ImageManager {
                resources: &mut *resources,
                device,
                queue,
                cache: &mut *cache,
                texture_bindings: &mut *texture_bindings,
            },
            device_handle,
            glyph_caching,
            offscreen: None,
            origin: Affine::IDENTITY,
            routing: None,
        };
        render.scene.replay(&mut painter, Affine::IDENTITY);
        let depth_view = renderer.create_depth_texture_view(&vello_gpu::RenderSize {
            width: render.width,
            height: render.height,
        });
        // On an error the texture stays transparent: the frame draws nothing there.
        let _ = renderer.render(
            &scene,
            resources,
            encoder,
            vello_gpu::RenderTarget {
                view: &render.view,
                depth_view: Some(&depth_view),
            },
            texture_bindings.bindings(),
            vello_gpu::RenderOptions::default(),
        );
    }
}

/// A recorded scene and the texture it is to be rendered into.
pub(crate) struct OffscreenRender {
    pub(crate) scene: anyrender::recording::Scene,
    pub(crate) view: TextureView,
    pub(crate) width: u16,
    pub(crate) height: u16,
}

impl VelloGpuScenePainter<'_> {
    fn cull_rect(&self) -> Option<Rect> {
        Some(Rect::new(
            0.0,
            0.0,
            f64::from(self.scene.width()),
            f64::from(self.scene.height()),
        ))
    }

    pub fn new<'s>(
        scene: &'s mut vello_gpu::Scene,
        image_manager: ImageManager<'s>,
        device_handle: &'s DeviceHandle,
    ) -> VelloGpuScenePainter<'s> {
        VelloGpuScenePainter {
            scene,
            layer_stack: Vec::with_capacity(16),
            image_manager,
            device_handle,
            glyph_caching: false,
            offscreen: None,
            origin: Affine::IDENTITY,
            routing: None,
        }
    }

    /// Enable or disable caching of rasterized glyphs in Vello's glyph atlas.
    ///
    /// Defaults to `false`.
    ///
    /// Note: Vello considers atlas-backed glyph caching experimental.
    pub fn with_glyph_caching(mut self, enabled: bool) -> Self {
        self.glyph_caching = enabled;
        self
    }

    /// Set the scene's transform, after the move into a layer's pixels.
    fn set_transform(&mut self, transform: Affine) {
        self.scene.set_transform(self.origin * transform);
    }

    fn convert_paint(&mut self, paint: PaintRef<'_>) -> PaintType {
        anyrender_paint_to_vello_gpu_paint(paint, &mut self.image_manager)
    }
}

impl RenderContext for VelloGpuScenePainter<'_> {
    fn try_register_custom_resource(
        &mut self,
        resource: Box<dyn std::any::Any>,
    ) -> Result<ResourceId, anyrender::RegisterResourceError> {
        // Try to downcast as Texture
        match resource.downcast::<Texture>() {
            Ok(texture) => {
                let id = ResourceId::new();
                let texture_view = texture.create_view(&TextureViewDescriptor::default());
                self.image_manager.texture_bindings.insert(id, texture_view);
                Ok(id)
            }
            Err(resource) => {
                // Else try to downcast as TextureView
                if let Ok(texture_view) = resource.downcast::<TextureView>() {
                    let id = ResourceId::new();
                    self.image_manager
                        .texture_bindings
                        .insert(id, *texture_view);
                    Ok(id)
                }
                // Else return error
                else {
                    Err(anyrender::RegisterResourceErrorKind::UnsupportedResourceKind.into())
                }
            }
        }
    }

    fn unregister_resource(&mut self, resource_id: ResourceId) {
        self.image_manager.texture_bindings.remove(resource_id);
    }

    fn renderer_specific_context(&self) -> Option<Box<dyn std::any::Any>> {
        Some(Box::new(self.device_handle.clone()) as _)
    }

    fn render_to_resource(
        &mut self,
        scene: &anyrender::recording::Scene,
        width: u32,
        height: u32,
    ) -> Option<ResourceId> {
        let offscreen = self.offscreen.as_mut()?;
        let device = self.image_manager.device;
        let max = device
            .limits()
            .max_texture_dimension_2d
            .min(u32::from(u16::MAX));
        if width == 0 || height == 0 || width > max || height > max {
            return None;
        }
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("anyrender_vello_gpu offscreen"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: offscreen.format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        let id = ResourceId::new();
        self.image_manager.texture_bindings.insert(id, view.clone());
        offscreen.renders.push(OffscreenRender {
            scene: scene.clone(),
            view,
            width: width as u16,
            height: height as u16,
        });
        Some(id)
    }
}

impl PaintScene for VelloGpuScenePainter<'_> {
    fn reset(&mut self) {
        self.scene.reset();
    }

    fn push_layer(
        &mut self,
        fill: Fill,
        blend: impl Into<BlendMode>,
        alpha: f32,
        transform: Affine,
        clip: &impl Shape,
        filter: Option<Arc<Filter>>,
        _backdrop_filter: Option<Arc<Filter>>,
    ) {
        let blend = blend.into();
        if self.routing.is_some() {
            let (layer_filter, backdrop_filter) = (filter.clone(), _backdrop_filter.clone());
            self.note_push(|| super::layered::OpenLayer::Layer {
                fill,
                blend,
                alpha,
                transform,
                clip: clip.into_path(DEFAULT_TOLERANCE),
                filter: layer_filter,
                backdrop_filter,
            });
        }
        let (filter, region) = match filter.as_deref().and_then(crate::common::convert_filter) {
            Some(converted) => (
                Some(converted),
                filter.and_then(|f| Some(f.nodes().first()?.region)),
            ),
            None => (None, None),
        };
        self.set_transform(transform);
        if let Some(region) = &region {
            self.scene.push_clip_rect(region);
        }
        self.scene.set_fill_rule(fill);
        if let Some(rect) = clip.as_rect() {
            self.scene.push_clip_rect(&rect);
        } else {
            self.scene
                .push_clip_path(&clip.into_path(DEFAULT_TOLERANCE));
        }
        self.scene
            .push_layer(None, Some(blend), Some(alpha), None, filter);
        match &region {
            Some(region) => {
                self.scene.push_clip_rect(region);
                self.layer_stack.push(LayerKind::FilterRegionLayer);
            }
            None => self.layer_stack.push(LayerKind::Layer),
        }
    }

    fn push_mask_layer(
        &mut self,
        fill: Fill,
        _mode: MaskMode,
        transform: Affine,
        clip: &impl Shape,
    ) {
        let blend = BlendMode::new(Mix::Normal, Compose::DestIn);
        // Recorded once, as a mask: not as the layers it is made of
        let routing = self.routing.take();

        // Everything outside of the clip is masked out
        let everything = Rect::new(-1e6, -1e6, 1e6, 1e6);
        self.push_layer(
            Fill::NonZero,
            blend,
            1.0,
            Affine::IDENTITY,
            &everything,
            None,
            None,
        );
        self.fill(
            fill,
            transform,
            Color::BLACK,
            None,
            clip,
            AntiAliasing::Enabled,
        );
        self.pop_layer();

        // Luminance masks aren't supported yet, so they are treated as alpha masks
        self.push_layer(fill, blend, 1.0, transform, clip, None, None);
        self.routing = routing;
        self.note_push(|| super::layered::OpenLayer::Mask {
            fill,
            mode: _mode,
            transform,
            clip: clip.into_path(DEFAULT_TOLERANCE),
        });
    }

    fn push_clip_layer(&mut self, fill: Fill, transform: Affine, clip: &impl Shape) {
        if self.routing.is_some() {
            self.note_push(|| super::layered::OpenLayer::Clip {
                fill,
                transform,
                clip: clip.into_path(DEFAULT_TOLERANCE),
            });
        }
        self.set_transform(transform);
        self.scene.set_fill_rule(fill);
        self.layer_stack.push(LayerKind::Clip);
        if let Some(rect) = clip.as_rect() {
            self.scene.push_clip_rect(&rect);
        } else {
            self.scene
                .push_clip_path(&clip.into_path(DEFAULT_TOLERANCE));
        }
        // Pattern antialiasing applies to this clip, not the tile content.
        self.scene.set_aliasing_threshold(None);
    }

    fn pop_layer(&mut self) {
        self.note_pop();
        if let Some(kind) = self.layer_stack.pop() {
            match kind {
                LayerKind::Layer => {
                    self.scene.pop_layer();
                    self.scene.pop_clip();
                }
                LayerKind::Clip => self.scene.pop_clip(),
                LayerKind::FilterRegionLayer => {
                    self.scene.pop_clip();
                    self.scene.pop_layer();
                    self.scene.pop_clip();
                    self.scene.pop_clip();
                }
            }
        }
    }

    fn stroke<'a>(
        &mut self,
        style: &Stroke,
        transform: Affine,
        paint: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        anti_aliasing: AntiAliasing,
    ) {
        let paint: anyrender::PaintRef<'a> = paint.into();
        if let anyrender::Paint::Pattern(pattern) = paint {
            let cull_rect = self.cull_rect();
            self.scene
                .set_aliasing_threshold((!anti_aliasing.is_enabled()).then_some(127));
            anyrender::stroke_pattern_tiles(
                self,
                pattern,
                style,
                transform,
                brush_transform,
                shape,
                cull_rect,
            );
            self.scene.set_aliasing_threshold(None);
            return;
        }
        self.set_transform(transform);
        self.scene.set_stroke(style.clone());
        self.scene
            .set_aliasing_threshold((!anti_aliasing.is_enabled()).then_some(127));
        let paint = self.convert_paint(paint);
        self.scene.set_paint(paint);
        self.scene
            .set_paint_transform(brush_transform.unwrap_or(Affine::IDENTITY));
        self.scene.stroke_path(&shape.into_path(DEFAULT_TOLERANCE));
        self.scene.set_aliasing_threshold(None);
    }

    fn fill<'a>(
        &mut self,
        style: Fill,
        transform: Affine,
        paint: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        anti_aliasing: AntiAliasing,
    ) {
        let paint: anyrender::PaintRef<'a> = paint.into();
        if let anyrender::Paint::Pattern(pattern) = paint {
            let cull_rect = self.cull_rect();
            self.scene
                .set_aliasing_threshold((!anti_aliasing.is_enabled()).then_some(127));
            anyrender::fill_pattern_tiles(
                self,
                pattern,
                style,
                transform,
                brush_transform,
                shape,
                cull_rect,
            );
            self.scene.set_aliasing_threshold(None);
            return;
        }
        self.set_transform(transform);
        self.scene.set_fill_rule(style);
        self.scene
            .set_aliasing_threshold((!anti_aliasing.is_enabled()).then_some(127));
        let paint = self.convert_paint(paint);
        self.scene.set_paint(paint);
        self.scene
            .set_paint_transform(brush_transform.unwrap_or(Affine::IDENTITY));
        if let Some(rect) = shape.as_rect() {
            self.scene.fill_rect(&rect);
        } else {
            self.scene.fill_path(&shape.into_path(DEFAULT_TOLERANCE));
        }
        self.scene.set_aliasing_threshold(None);
    }

    fn draw_glyphs<'a, 's: 'a>(
        &'a mut self,
        font: &'a FontData,
        font_size: f32,
        hint: bool,
        normalized_coords: &'a [NormalizedCoord],
        embolden: kurbo::Vec2,
        style: impl Into<StyleRef<'a>>,
        paint: impl Into<PaintRef<'a>>,
        brush_alpha: f32,
        transform: Affine,
        glyph_transform: Option<Affine>,
        glyphs: impl Iterator<Item = anyrender::Glyph> + Clone,
        anti_aliasing: AntiAliasing,
    ) {
        let paint: PaintRef<'a> = paint.into();
        if let anyrender::Paint::Pattern(pattern) = paint {
            let cull_rect = self.cull_rect();
            anyrender::draw_glyphs_pattern_tiles(
                self,
                pattern,
                font,
                font_size,
                hint,
                normalized_coords,
                embolden,
                style,
                brush_alpha,
                transform,
                glyph_transform,
                glyphs,
                cull_rect,
            );
            return;
        }
        let paint = self.convert_paint(paint);
        self.scene.set_paint(paint);
        self.scene.reset_paint_transform();
        self.set_transform(transform);

        self.scene
            .set_aliasing_threshold((!anti_aliasing.is_enabled()).then_some(127));
        let glyph_caching = anti_aliasing.is_enabled()
            && self.glyph_caching
            && supports_glyph_caching(transform, glyph_transform);
        let snap = GlyphOriginSnap::new(transform, font_size, embolden);
        let style: StyleRef<'a> = style.into();
        match style {
            StyleRef::Fill(fill) => {
                self.scene.set_fill_rule(fill);
                let _ = self
                    .scene
                    .glyph_run(self.image_manager.resources, font)
                    .atlas_cache(glyph_caching)
                    .font_size(font_size)
                    .hint(hint)
                    .normalized_coords(normalized_coords)
                    .font_embolden(FontEmbolden::new(Diagonal2::new(embolden.x, embolden.y)))
                    .glyph_transform(glyph_transform.unwrap_or_default())
                    .fill_glyphs(glyphs.map(|g| glifo::Glyph {
                        id: g.id,
                        x: snap.map_or(g.x, |snap| snap.x(g.x)),
                        y: snap.map_or(g.y, |snap| snap.y(g.y)),
                    }));
            }
            StyleRef::Stroke(stroke) => {
                self.scene.set_stroke(stroke.clone());
                let _ = self
                    .scene
                    .glyph_run(self.image_manager.resources, font)
                    .atlas_cache(glyph_caching)
                    .font_size(font_size)
                    .hint(hint)
                    .normalized_coords(normalized_coords)
                    .glyph_transform(glyph_transform.unwrap_or_default())
                    .stroke_glyphs(glyphs.map(|g| glifo::Glyph {
                        id: g.id,
                        x: snap.map_or(g.x, |snap| snap.x(g.x)),
                        y: snap.map_or(g.y, |snap| snap.y(g.y)),
                    }));
            }
        }
        self.scene.set_aliasing_threshold(None);
    }
    fn begin_layer_content(&mut self) {
        self.begin_routed_content();
    }

    fn end_layer_content(&mut self) {
        self.end_routed_content();
    }

    fn draw_box_shadow(
        &mut self,
        transform: Affine,
        box_shape: &anyrender::NonUniformRoundedRect,
        offset: kurbo::Vec2,
        spread: f64,
        std_dev: f64,
        color: Color,
        kind: anyrender::BoxShadowKind,
    ) {
        let geometry = anyrender::BoxShadowGeometry::new(box_shape, offset, spread, std_dev, kind);
        self.set_transform(transform);
        self.scene.set_paint(PaintType::Solid(color));
        self.scene.reset_paint_transform();
        self.scene.set_fill_rule(Fill::NonZero);
        if geometry.std_dev == 0.0 {
            // A single fill, so a non-isolated clip anti-aliases the clip edge only once.
            let clip = geometry.needs_clip();
            if clip {
                self.scene.push_clip_path(&geometry.area);
            }
            self.scene.fill_path(&geometry.unblurred_path());
            if clip {
                self.scene.pop_clip();
            }
            return;
        }
        // TODO: draw shadows with matching individual radii instead of averaging them
        self.scene.fill_blurred_rounded_rect_in(
            &geometry.area,
            &geometry.shadow.rect,
            geometry.shadow.average_radius() as f32,
            geometry.std_dev as f32,
            geometry.is_inset(),
        );
    }
}

#[cfg(test)]
mod glyph_origin_snap_tests {
    use super::GlyphOriginSnap;
    use kurbo::Affine;

    fn snapped_device_x(transform: Affine, font_size: f32, x: f32) -> f64 {
        let snap = GlyphOriginSnap::core_graphics(transform, font_size, kurbo::Vec2::ZERO).unwrap();
        transform.as_coeffs()[0] * snap.x(x) as f64 + transform.as_coeffs()[4]
    }

    #[test]
    fn grid_depends_on_device_ppem() {
        for (ppem, step) in [
            (8.0, 0.2),
            (11.0, 0.25),
            (12.0, 1.0 / 3.0),
            (16.0, 1.0 / 3.0),
            (17.0, 0.5),
            (33.0, 0.5),
            (34.0, 1.0),
            (72.0, 1.0),
        ] {
            let snap =
                GlyphOriginSnap::core_graphics(Affine::IDENTITY, ppem, kurbo::Vec2::ZERO).unwrap();
            assert_eq!(snap.positions_per_px, (1.0f64 / step).round(), "{ppem}ppem");
        }
    }

    #[test]
    fn floors_device_x() {
        assert_eq!(snapped_device_x(Affine::IDENTITY, 11.0, 10.7), 10.5);
        assert_eq!(snapped_device_x(Affine::IDENTITY, 16.0, 10.3), 10.0);
        assert_eq!(snapped_device_x(Affine::IDENTITY, 40.0, 10.9), 10.0);
        // 8px at 2x is 16 device ppem, so a 1/3 device px grid.
        let transform = Affine::translate((3.0, 0.0)) * Affine::scale(2.0);
        assert!((snapped_device_x(transform, 8.0, 5.2) - 13.333333).abs() < 1e-4);
    }

    #[test]
    fn rounds_device_x_to_quarter_px_for_skia() {
        let device_x = |transform: Affine, x: f32| {
            let snap = GlyphOriginSnap::skia(transform).unwrap();
            transform.as_coeffs()[0] * snap.x(x) as f64 + transform.as_coeffs()[4]
        };
        assert_eq!(device_x(Affine::IDENTITY, 10.1), 10.0);
        assert_eq!(device_x(Affine::IDENTITY, 10.2), 10.25);
        assert_eq!(device_x(Affine::IDENTITY, 10.9), 11.0);
        let transform = Affine::translate((3.0, 0.0)) * Affine::scale(2.0);
        assert_eq!(device_x(transform, 5.2), 13.5);
        assert!(GlyphOriginSnap::skia(Affine::rotate(0.5)).is_none());
    }

    #[test]
    fn snaps_device_y_down_to_whole_px() {
        let device_y = |transform: Affine, y: f32| {
            let snap = GlyphOriginSnap::core_graphics(transform, 16.0, kurbo::Vec2::ZERO).unwrap();
            transform.as_coeffs()[3] * snap.y(y) as f64 + transform.as_coeffs()[5]
        };
        assert_eq!(device_y(Affine::IDENTITY, 10.0), 10.0);
        assert_eq!(device_y(Affine::IDENTITY, 10.0005), 10.0);
        assert_eq!(device_y(Affine::IDENTITY, 10.1), 11.0);
        assert_eq!(device_y(Affine::IDENTITY, 10.9), 11.0);
        // At scale(1.5), a baseline at y = 7 is 10.5 device px down.
        assert!((device_y(Affine::scale(1.5), 7.0) - 11.0).abs() < 1e-6);
        let transform = Affine::translate((0.0, 0.25)) * Affine::scale(2.0);
        assert!((device_y(transform, 5.0) - 11.0).abs() < 1e-6);
        let snap = GlyphOriginSnap::skia(Affine::IDENTITY).unwrap();
        assert_eq!(snap.y(10.3), 10.3);
    }

    #[test]
    fn raises_emboldened_glyphs_by_vertical_embolden() {
        let embolden = kurbo::Vec2::new(0.1, 0.3);
        let snap = GlyphOriginSnap::core_graphics(Affine::IDENTITY, 16.0, embolden).unwrap();
        assert!((snap.y(10.0) - 9.7).abs() < 1e-6);
        // The lift is in user units, so at 2x it is 0.6 device px.
        let snap = GlyphOriginSnap::core_graphics(Affine::scale(2.0), 8.0, embolden).unwrap();
        assert!((snap.y(10.0) - 9.7).abs() < 1e-6);
        let snap = GlyphOriginSnap::core_graphics(Affine::IDENTITY, 16.0, kurbo::Vec2::ZERO);
        assert_eq!(snap.unwrap().y(10.0), 10.0);
    }

    #[test]
    fn skips_rotated_runs() {
        assert!(
            GlyphOriginSnap::core_graphics(Affine::rotate(0.3), 16.0, kurbo::Vec2::ZERO).is_none()
        );
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use anyrender::AntiAliasing;
    use wgpu_context::{BufferRenderer, BufferRendererConfig};

    const SIZE: u32 = 64;

    /// How long the GPU takes to hand back a frame at a Galaxy Tab A's size (1200x1920) that
    /// paints a button's worth, each frame waited for (as a tap's single frame is), and with
    /// `BENCH_BATCH=n` n frames queued before one wait (the GPU's throughput). Each variant
    /// clears the whole target (a full redraw) or only the painted rectangle (a kept frame);
    /// `BENCH_CLEAR_ONLY` times one plain render pass that clears the target instead of a
    /// vello frame, and `BENCH_SIZE=WxH` changes the size.
    ///
    /// On the Tab A's Mali-G71 (2026-12-08) a frame waited for alone came back in 13 to 15 ms
    /// whatever it drew, a plain clear pass too, at full size or a quarter of it, rested or
    /// not, even right after 200 ms of frames; ten queued together took 3 to 4 ms a frame (a
    /// clear 2). The GPU's own work is small: an isolated job pays about 10 ms that queued work
    /// does not, as when the driver powers the shader cores down between jobs.
    ///
    /// Ignored: run it on the device with `--ignored --nocapture bench_frame`.
    #[test]
    #[ignore]
    fn bench_frame_after_a_rest() {
        use std::time::{Duration, Instant};
        let env = |name: &str| std::env::var(name).ok();
        let (width, height) = env("BENCH_SIZE")
            .and_then(|size| {
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?))
            })
            .unwrap_or((1200_u16, 1920_u16));
        let clear_only = env("BENCH_CLEAR_ONLY").is_some();
        let batch: usize = env("BENCH_BATCH").and_then(|n| n.parse().ok()).unwrap_or(1);
        let instance = wgpu::Instance::default();
        let Ok(handle) = pollster::block_on(DeviceHandle::new_from_compatible_surface(
            instance, None, None, None,
        )) else {
            eprintln!("no adapter/device available");
            return;
        };
        println!("adapter: {:?}", handle.adapter.get_info().name);
        let format = TextureFormat::Rgba8Unorm;
        let (mut renderer, mut resources) = vello_gpu::Renderer::new(
            &handle.device,
            &handle.queue,
            &vello_gpu::RenderTargetConfig {
                format,
                width,
                height,
            },
        );
        let mut cache = ImageCache::default();
        let mut textures = ExternalTextures::default();
        let target = BufferRenderer::new(
            BufferRendererConfig {
                width: u32::from(width),
                height: u32::from(height),
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            },
            handle.clone(),
            0,
        );
        let depth = renderer.create_depth_texture_view(&vello_gpu::RenderSize { width, height });
        let button = Rect::new(100.0, 100.0, 500.0, 200.0);
        let cleared = [vello_common::geometry::RectU16::new(100, 100, 500, 200)];
        let wait = || {
            handle
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        };

        // Encodes and submits a frame, returning when it was submitted.
        let mut submit = |whole: bool| -> Instant {
            let mut encoder = handle.device.create_command_encoder(&Default::default());
            if clear_only {
                let view = target.target_texture_view();
                drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear only"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                }));
            } else {
                let mut scene = vello_gpu::Scene::new(width, height);
                let mut painter = VelloGpuScenePainter::new(
                    &mut scene,
                    ImageManager::new(
                        &mut resources,
                        &handle.device,
                        &handle.queue,
                        &mut cache,
                        &mut textures,
                    ),
                    &handle,
                );
                painter.fill(
                    Fill::NonZero,
                    Affine::IDENTITY,
                    Color::from_rgba8(30, 90, 200, 255),
                    None,
                    &button,
                    AntiAliasing::Enabled,
                );
                drop(painter);
                let mut options = vello_gpu::RenderOptions::default();
                if !whole {
                    options.target_init =
                        vello_gpu::TargetInit::Clear(vello_gpu::ClearSettings::Rects {
                            color: peniko::color::AlphaColor::TRANSPARENT,
                            rects: &cleared,
                        });
                }
                renderer
                    .render(
                        &scene,
                        &mut resources,
                        &mut encoder,
                        vello_gpu::RenderTarget {
                            view: &target.target_texture_view(),
                            depth_view: Some(&depth),
                        },
                        textures.bindings(),
                        options,
                    )
                    .unwrap();
            }
            let submitted = Instant::now();
            handle.queue.submit([encoder.finish()]);
            submitted
        };

        let median = |mut times: Vec<f64>| {
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        };
        for _ in 0..10 {
            submit(true);
            wait();
        }
        for whole in [true, false] {
            for rest in [0, 500] {
                let times = (0..20)
                    .map(|_| {
                        std::thread::sleep(Duration::from_millis(rest));
                        let first = submit(whole);
                        for _ in 1..batch {
                            submit(whole);
                        }
                        wait();
                        first.elapsed().as_secs_f64() * 1000.0 / batch as f64
                    })
                    .collect();
                println!(
                    "{}, {rest} ms rest: submit to done, median {:.2} ms a frame",
                    if whole {
                        "whole target cleared"
                    } else {
                        "only the button cleared"
                    },
                    median(times)
                );
            }
        }
    }

    /// A shape drawn through `render_to_resource` matches the same shape drawn directly,
    /// half-transparent edges and all (the texture is premultiplied, as the frame is).
    #[test]
    fn a_scene_drawn_from_its_texture_matches_drawing_it() {
        let instance = wgpu::Instance::default();
        let Ok(handle) = pollster::block_on(DeviceHandle::new_from_compatible_surface(
            instance, None, None, None,
        )) else {
            eprintln!("Skipping GPU offscreen test: no adapter/device available");
            return;
        };
        let format = TextureFormat::Rgba8Unorm;
        let (mut renderer, mut resources) = vello_gpu::Renderer::new(
            &handle.device,
            &handle.queue,
            &vello_gpu::RenderTargetConfig {
                format,
                width: SIZE as u16,
                height: SIZE as u16,
            },
        );
        let mut cache = ImageCache::default();
        let mut textures = ExternalTextures::default();

        let mut recording = anyrender::Scene::new();
        recording.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::from_rgba8(200, 40, 20, 128),
            None,
            &kurbo::Circle::new((20.3, 18.7), 14.2),
            AntiAliasing::Enabled,
        );
        let at = Affine::translate((9.0, 13.0));

        let mut frames = Vec::new();
        for through_texture in [false, true] {
            let target = BufferRenderer::new(
                BufferRendererConfig {
                    width: SIZE,
                    height: SIZE,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                },
                handle.clone(),
                0,
            );
            let mut scene = vello_gpu::Scene::new(SIZE as u16, SIZE as u16);
            let mut painter = VelloGpuScenePainter::new(
                &mut scene,
                ImageManager::new(
                    &mut resources,
                    &handle.device,
                    &handle.queue,
                    &mut cache,
                    &mut textures,
                ),
                &handle,
            );
            painter.offscreen = Some(Offscreen {
                format,
                renders: Vec::new(),
            });
            painter.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::WHITE,
                None,
                &Rect::new(0.0, 0.0, f64::from(SIZE), f64::from(SIZE)),
                AntiAliasing::Enabled,
            );
            if through_texture {
                let id = painter
                    .render_to_resource(&recording, 40, 40)
                    .expect("the painter renders offscreen");
                painter.fill(
                    Fill::NonZero,
                    at,
                    PaintRef::Resource(ImageBrush {
                        image: id,
                        sampler: Default::default(),
                    }),
                    None,
                    &Rect::new(0.0, 0.0, 40.0, 40.0),
                    AntiAliasing::Enabled,
                );
            } else {
                recording.replay(&mut painter, at);
            }
            let renders = painter.offscreen.take().unwrap().renders;
            drop(painter);
            let mut encoder = handle.device.create_command_encoder(&Default::default());
            render_offscreen(
                renders,
                &mut renderer,
                ImageManager::new(
                    &mut resources,
                    &handle.device,
                    &handle.queue,
                    &mut cache,
                    &mut textures,
                ),
                &handle,
                &mut encoder,
                vello_gpu::RenderSettings::default().level(),
                false,
            );
            let depth = renderer.create_depth_texture_view(&vello_gpu::RenderSize {
                width: SIZE as u16,
                height: SIZE as u16,
            });
            renderer
                .render(
                    &scene,
                    &mut resources,
                    &mut encoder,
                    vello_gpu::RenderTarget {
                        view: &target.target_texture_view(),
                        depth_view: Some(&depth),
                    },
                    textures.bindings(),
                    vello_gpu::RenderOptions::default(),
                )
                .unwrap();
            handle.queue.submit([encoder.finish()]);
            let mut pixels = vec![0; (SIZE * SIZE * 4) as usize];
            target.copy_texture_to_buffer(&mut pixels);
            frames.push(pixels);
        }
        let worst = frames[0]
            .iter()
            .zip(&frames[1])
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        let tinted = frames[1]
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[1] < 200)
            .count();
        assert!(
            tinted > 300,
            "the texture drew nothing ({tinted} tinted pixels)"
        );
        assert!(
            worst <= 3,
            "the texture differs from the scene by up to {worst}"
        );
    }
    /// An image given premultiplied (uploaded as it is) draws the same pixels
    /// as the same image given with straight alpha (converted on upload).
    #[test]
    fn a_premultiplied_image_draws_as_its_straight_alpha_twin() {
        let instance = wgpu::Instance::default();
        let Ok(handle) = pollster::block_on(DeviceHandle::new_from_compatible_surface(
            instance, None, None, None,
        )) else {
            eprintln!("Skipping GPU image test: no adapter/device available");
            return;
        };
        let format = TextureFormat::Rgba8Unorm;
        let (mut renderer, mut resources) = vello_gpu::Renderer::new(
            &handle.device,
            &handle.queue,
            &vello_gpu::RenderTargetConfig {
                format,
                width: SIZE as u16,
                height: SIZE as u16,
            },
        );
        let mut cache = ImageCache::default();
        let mut textures = ExternalTextures::default();
        // Opaque colours, and one half-transparent pixel in each row
        let straight: Vec<u8> = (0..8 * 8)
            .flat_map(|i: u32| {
                let alpha = if i % 8 == 3 { 128 } else { 255 };
                [(i * 30 % 256) as u8, (i * 7 % 256) as u8, 200, alpha]
            })
            .collect();
        let premultiplied: Vec<u8> = straight
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| {
                let m = |c: u8| ((u16::from(c) * u16::from(p[3])) / 255) as u8;
                [m(p[0]), m(p[1]), m(p[2]), p[3]]
            })
            .collect();

        let mut frames = Vec::new();
        for (pixels, alpha_type) in [
            (straight, peniko::ImageAlphaType::Alpha),
            (premultiplied, peniko::ImageAlphaType::AlphaPremultiplied),
        ] {
            let target = BufferRenderer::new(
                BufferRendererConfig {
                    width: SIZE,
                    height: SIZE,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                },
                handle.clone(),
                0,
            );
            let mut scene = vello_gpu::Scene::new(SIZE as u16, SIZE as u16);
            let mut painter = VelloGpuScenePainter::new(
                &mut scene,
                ImageManager::new(
                    &mut resources,
                    &handle.device,
                    &handle.queue,
                    &mut cache,
                    &mut textures,
                ),
                &handle,
            );
            painter.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::WHITE,
                None,
                &Rect::new(0.0, 0.0, f64::from(SIZE), f64::from(SIZE)),
                AntiAliasing::Enabled,
            );
            let image = ImageBrush {
                image: ImageData {
                    data: peniko::Blob::new(std::sync::Arc::new(pixels)),
                    format: peniko::ImageFormat::Rgba8,
                    alpha_type,
                    width: 8,
                    height: 8,
                },
                sampler: Default::default(),
            };
            painter.draw_image(image.as_ref(), Affine::scale(4.0));
            drop(painter);
            let mut encoder = handle.device.create_command_encoder(&Default::default());
            let depth = renderer.create_depth_texture_view(&vello_gpu::RenderSize {
                width: SIZE as u16,
                height: SIZE as u16,
            });
            renderer
                .render(
                    &scene,
                    &mut resources,
                    &mut encoder,
                    vello_gpu::RenderTarget {
                        view: &target.target_texture_view(),
                        depth_view: Some(&depth),
                    },
                    textures.bindings(),
                    vello_gpu::RenderOptions::default(),
                )
                .unwrap();
            handle.queue.submit([encoder.finish()]);
            let mut out = vec![0; (SIZE * SIZE * 4) as usize];
            target.copy_texture_to_buffer(&mut out);
            frames.push(out);
        }
        let worst = frames[0]
            .iter()
            .zip(&frames[1])
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        let drawn = frames[1]
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0] < 250 || p[1] < 250)
            .count();
        assert!(drawn > 500, "the image drew nothing ({drawn} pixels)");
        assert!(worst <= 2, "the two uploads differ by up to {worst}");
    }
}
