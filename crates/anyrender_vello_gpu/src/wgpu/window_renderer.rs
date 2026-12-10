use anyrender::{
    AntiAliasing, PaintScene, RegisterResourceErrorKind, RenderContext, ResourceId, WindowHandle,
    WindowRenderer,
};
use debug_timer::debug_timer;
use futures_channel::oneshot;
use peniko::Color;
use std::future::Future;
use std::sync::Arc;
use vello_gpu::{
    ClearSettings, RenderOptions, RenderSize, RenderTarget, RenderTargetConfig,
    Renderer as VelloGpuRenderer, Resources, Scene as VelloGpuScene, TargetInit,
};
use wgpu::{
    CommandEncoderDescriptor, CompositeAlphaMode, Features, PresentMode, Texture, TextureFormat,
    TextureView, TextureViewDescriptor,
};
use wgpu_context::{DeviceHandle, SurfaceRenderer, SurfaceRendererConfiguration, WGPUContext};

use super::scene::{ExternalTextures, ImageManager, Offscreen, VelloGpuScenePainter};
use crate::common::{ImageCache, VelloGpuRendererOptions};

/// Drive the wgpu init future. On wasm32 we spawn it onto the JS microtask
/// queue (blocking is not allowed). On native we drive it inline with
/// `pollster::block_on` — there's no ambient async runtime to spawn onto, and
/// `on_ready` then fires before `resume` returns.
#[cfg(target_arch = "wasm32")]
fn spawn_init<F: Future<Output = ()> + 'static>(f: F) {
    wasm_bindgen_futures::spawn_local(f);
}

/// Whether frames are drawn to a texture of their own (kept between frames) rather than
/// to the window's.
fn render_surface_has_target(render_surface: &SurfaceRenderer<'static>) -> bool {
    render_surface.has_intermediate_texture()
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_init<F: Future<Output = ()>>(f: F) {
    pollster::block_on(f);
}

/// The pipeline cache saved for this device's driver, or an empty one, and the file it
/// lives in. `None` where the backend has no pipeline cache (only Vulkan has one).
#[cfg(not(target_arch = "wasm32"))]
fn load_pipeline_cache(
    dir: &std::path::Path,
    device_handle: &DeviceHandle,
) -> Option<(wgpu::PipelineCache, std::path::PathBuf)> {
    if !device_handle
        .device
        .features()
        .contains(Features::PIPELINE_CACHE)
    {
        return None;
    }
    let path = dir.join(wgpu::util::pipeline_cache_key(
        &device_handle.adapter.get_info(),
    )?);
    let data = std::fs::read(&path).ok();
    // SAFETY: the data is what `get_data` wrote for a device with this key; the driver
    // checks its header and `fallback` starts empty when it does not match.
    let cache = unsafe {
        device_handle
            .device
            .create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("anyrender_vello_gpu"),
                data: data.as_deref(),
                fallback: true,
            })
    };
    Some((cache, path))
}

#[cfg(target_arch = "wasm32")]
fn load_pipeline_cache(
    _dir: &std::path::Path,
    _device_handle: &DeviceHandle,
) -> Option<(wgpu::PipelineCache, std::path::PathBuf)> {
    None
}

/// Writes the cache beside its file and renames it over, so a crash never leaves half a
/// cache. A failure only costs the next start its compile.
fn save_pipeline_cache(cache: &wgpu::PipelineCache, path: &std::path::Path) {
    let Some(data) = cache.get_data() else {
        return;
    };
    if std::fs::read(path).is_ok_and(|old| old == data) {
        return;
    }
    let temp = path.with_extension("temp");
    let _ = std::fs::create_dir_all(path.parent().unwrap_or(path))
        .and_then(|()| std::fs::write(&temp, &data))
        .and_then(|()| std::fs::rename(&temp, path));
}

struct ActiveRenderState {
    renderer: VelloGpuRenderer,
    resources: Resources,
    depth_texture_view: TextureView,
    texture_bindings: ExternalTextures,
    render_surface: SurfaceRenderer<'static>,
    /// Whether the target texture holds the last frame drawn, so that the next can draw
    /// only what changed (with `keep_frames`).
    frame_kept: bool,
    /// A move of part of the kept frame to make before the next frame (see
    /// `WindowRenderer::shift_kept`): the region, and the move in whole pixels.
    pending_shift: Option<(kurbo::Rect, i32, i32)>,
    /// The other texture a kept frame is drawn into: a scroll's move copies the region
    /// across once and the two swap (see `move_into_spare`).
    spare: Option<Spare>,
    /// Small textures a kept frame's damage is drawn into before it is copied into the
    /// target (see `draw_patches`), reused from frame to frame.
    patches: Vec<wgpu::Texture>,
    /// The textures of frames drawn in layers (see `layered.rs`)
    layers: Option<LayerTextures>,
    /// The scenes a frame drawn in layers draws besides the renderer's own, kept for the
    /// next: one the port's size and one the window's
    layer_scenes: Option<(VelloGpuScene, VelloGpuScene)>,
    #[cfg(feature = "log_frame_times")]
    gpu_timer: Option<super::gpu_timer::GpuTimer>,
}

/// What a frame drawn in layers keeps from one frame to the next: the window beneath the
/// layered scroller's content, and that content (with a spare to move it through).
struct LayerTextures {
    beneath: TextureView,
    layer: TextureView,
    layer_spare: TextureView,
    layer_depth: TextureView,
    beneath_id: ResourceId,
    layer_id: ResourceId,
}

impl LayerTextures {
    /// Textures for a window of `window` and a port of `port` pixels, reusing `old` where
    /// they still fit. The second value is whether any had to be made (and so holds nothing).
    fn fit(
        old: Option<Self>,
        device: &wgpu::Device,
        renderer: &mut VelloGpuRenderer,
        format: TextureFormat,
        window: (u32, u32),
        port: (u32, u32),
    ) -> (Self, bool) {
        let make = |label, (width, height): (u32, u32)| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                })
                .create_view(&TextureViewDescriptor::default())
        };
        let size = |view: &TextureView| (view.texture().width(), view.texture().height());
        match old {
            Some(old)
                if size(&old.beneath) == window
                    && size(&old.layer) == port
                    && old.beneath.texture().format() == format =>
            {
                (old, false)
            }
            old => {
                let (beneath_id, layer_id) = old
                    .map(|old| (old.beneath_id, old.layer_id))
                    .unwrap_or_else(|| (ResourceId::new(), ResourceId::new()));
                (
                    Self {
                        beneath: make("Layered frame: beneath", window),
                        layer: make("Layered frame: layer", port),
                        layer_spare: make("Layered frame: layer (spare)", port),
                        layer_depth: renderer.create_depth_texture_view(&RenderSize {
                            width: port.0 as u16,
                            height: port.1 as u16,
                        }),
                        beneath_id,
                        layer_id,
                    },
                    true,
                )
            }
        }
    }

    /// Move the layer's content by (`dx`, `dy`) pixels: copied once into the spare, which
    /// takes its place. What the move uncovers is left as it was; the caller draws it.
    fn shift(&mut self, encoder: &mut wgpu::CommandEncoder, dx: i32, dy: i32) {
        let texture = self.layer.texture();
        let (width, height) = (texture.width() as i32, texture.height() as i32);
        let (kept_w, kept_h) = (width - dx.abs(), height - dy.abs());
        if kept_w > 0 && kept_h > 0 {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: (-dx).max(0) as u32,
                        y: (-dy).max(0) as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: self.layer_spare.texture(),
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: dx.max(0) as u32,
                        y: dy.max(0) as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: kept_w as u32,
                    height: kept_h as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
        std::mem::swap(&mut self.layer, &mut self.layer_spare);
    }
}

/// `rects` in whole pixels inside `bounds`, empty ones left out.
fn whole_rects_in(rects: &[kurbo::Rect], bounds: kurbo::Rect) -> Vec<kurbo::Rect> {
    rects
        .iter()
        .map(|rect| rect.expand().intersect(bounds))
        .filter(|rect| rect.width() > 0.0 && rect.height() > 0.0)
        .collect()
}

/// `damage` as the rectangles a render clears (see [`clearing`]).
fn clear_rects(damage: Option<&[kurbo::Rect]>) -> Option<Vec<vello_common::geometry::RectU16>> {
    damage.map(|rects| {
        rects
            .iter()
            .map(|rect| {
                vello_common::geometry::RectU16::new(
                    rect.x0 as u16,
                    rect.y0 as u16,
                    rect.x1 as u16,
                    rect.y1 as u16,
                )
            })
            .collect()
    })
}

/// Options that clear only `rects` (everything for `None`) before drawing.
fn clearing(rects: &Option<Vec<vello_common::geometry::RectU16>>) -> RenderOptions<'_> {
    let mut options = RenderOptions::default();
    if let Some(rects) = rects {
        options.target_init = TargetInit::Clear(ClearSettings::Rects {
            color: peniko::color::AlphaColor::TRANSPARENT,
            rects,
        });
    }
    options
}

/// Result of a successful asynchronous resume; both the active state and the
/// `WGPUContext` are returned so the renderer can reclaim the context.
struct InitOutput {
    active: ActiveRenderState,
    /// Whether the renderer is the parked one, whose image cache still holds.
    reused: bool,
}

/// What a suspended renderer keeps of its last device: the programs and caches, whose
/// pipelines take a slow driver (an old Mali) over a second to build, during which the
/// window shows black. Only the surface goes with the window.
struct ParkedRenderer {
    device: wgpu::Device,
    renderer: VelloGpuRenderer,
    resources: Resources,
    texture_bindings: ExternalTextures,
}

#[allow(clippy::large_enum_variant)]
enum RenderState {
    Suspended,
    Pending {
        receiver: oneshot::Receiver<InitOutput>,
    },
    Active(ActiveRenderState),
}

pub struct VelloGpuWindowRenderer {
    // The fields MUST be in this order, so that the surface is dropped before the window
    // Window is cached even when suspended so that it can be reused when the app is resumed after being suspended
    render_state: RenderState,
    window_handle: Option<Arc<dyn WindowHandle>>,
    parked: Option<ParkedRenderer>,

    wgpu_context: WGPUContext,
    scene: VelloGpuScene,
    config: VelloGpuRendererOptions,
    cached_images: ImageCache,
}
impl VelloGpuWindowRenderer {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self::with_options(VelloGpuRendererOptions::default())
    }

    pub fn with_options(config: impl Into<VelloGpuRendererOptions>) -> Self {
        let config = config.into();
        let render_settings = config.render_settings.clone();
        let wgpu_context = build_wgpu_context(&config);
        Self {
            render_state: RenderState::Suspended,
            parked: None,
            config,
            wgpu_context,
            window_handle: None,
            scene: VelloGpuScene::new_with(0, 0, render_settings.level()),
            cached_images: ImageCache::default(),
        }
    }

    pub fn current_device_handle(&self) -> Option<&DeviceHandle> {
        match &self.render_state {
            RenderState::Active(active) => Some(&active.render_surface.device_handle),
            _ => None,
        }
    }
}

fn build_wgpu_context(config: &VelloGpuRendererOptions) -> WGPUContext {
    let features =
        config.features.unwrap_or_default() | Features::CLEAR_TEXTURE | Features::PIPELINE_CACHE;
    // Asked for, not required: the context requests only what the adapter has.
    #[cfg(feature = "log_frame_times")]
    let features = features | Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    WGPUContext::with_features_and_limits(Some(features), config.limits.clone())
}

// TODO: Make configurable?
#[cfg(target_os = "android")]
const DEFAULT_TEXTURE_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
#[cfg(not(target_os = "android"))]
const DEFAULT_TEXTURE_FORMAT: TextureFormat = TextureFormat::Bgra8Unorm;

impl RenderContext for VelloGpuWindowRenderer {
    fn renderer_specific_context(&self) -> Option<Box<dyn std::any::Any>> {
        match &self.render_state {
            RenderState::Active(state) => {
                Some(Box::new(state.render_surface.device_handle.clone()) as _)
            }
            RenderState::Suspended => None,
            RenderState::Pending { .. } => None,
        }
    }

    fn try_register_custom_resource(
        &mut self,
        resource: Box<dyn std::any::Any>,
    ) -> Result<anyrender::ResourceId, anyrender::RegisterResourceError> {
        let RenderState::Active(state) = &mut self.render_state else {
            return Err(RegisterResourceErrorKind::Other.into());
        };

        // Try to downcast as Texture
        match resource.downcast::<Texture>() {
            Ok(texture) => {
                let id = ResourceId::new();
                let texture_view = texture.create_view(&TextureViewDescriptor::default());
                state.texture_bindings.insert(id, texture_view);
                Ok(id)
            }
            Err(resource) => {
                // Else try to downcast as TextureView
                if let Ok(texture_view) = resource.downcast::<TextureView>() {
                    let id = ResourceId::new();
                    state.texture_bindings.insert(id, *texture_view);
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
        let RenderState::Active(state) = &mut self.render_state else {
            return;
        };
        state.texture_bindings.remove(resource_id);
    }
}

impl WindowRenderer for VelloGpuWindowRenderer {
    type ScenePainter<'a>
        = VelloGpuScenePainter<'a>
    where
        Self: 'a;

    fn is_active(&self) -> bool {
        matches!(self.render_state, RenderState::Active { .. })
    }

    fn is_pending(&self) -> bool {
        matches!(self.render_state, RenderState::Pending { .. })
    }

    fn resume<F: FnOnce() + 'static>(
        &mut self,
        window_handle: Arc<dyn WindowHandle>,
        width: u32,
        height: u32,
        on_ready: F,
    ) {
        // Each `resume` must be preceded by `suspend` (or be the first call after
        // construction). Calling while `Pending` or `Active` is a state-machine bug
        // in the embedder: it would orphan the in-flight init's `WGPUContext` and
        // pay for a fresh adapter+device init on the fallback path below.
        if !matches!(self.render_state, RenderState::Suspended) {
            // #[cfg(feature = "tracing")]
            // tracing::warn!("WindowRenderer::resume called from non-Suspended state");
            return;
        }

        let (sender, receiver) = oneshot::channel();
        self.render_state = RenderState::Pending { receiver };
        self.window_handle = Some(window_handle.clone());

        // Reset the scene to the new dimensions before init kicks off, so callers that
        // query scene size (e.g. `set_size`) see consistent state.
        let render_settings = self.config.render_settings.clone();
        self.scene = VelloGpuScene::new_with(width as u16, height as u16, render_settings.level());

        let surface = self
            .wgpu_context
            .create_surface(window_handle)
            .expect("Error creating surface");
        let instance = self.wgpu_context.instance.clone();
        let extra_features = self.wgpu_context.extra_features();
        let override_limits = self.wgpu_context.override_limits();
        let mut composite_alpha_mode = match self.config.composite_alpha_mode {
            anyrender::CompositeAlphaMode::Auto => CompositeAlphaMode::Auto,
            anyrender::CompositeAlphaMode::Opaque => CompositeAlphaMode::Opaque,
            anyrender::CompositeAlphaMode::Transparent => {
                #[cfg(target_vendor = "apple")]
                {
                    // wgpu is lying in apple's case it uses PreMultiplied in reality
                    // (do not modify shaders for PostMultiplied)
                    CompositeAlphaMode::PostMultiplied
                }
                #[cfg(not(target_vendor = "apple"))]
                {
                    CompositeAlphaMode::PreMultiplied
                }
            }
        };
        let desired_maximum_frame_latency = self.config.desired_maximum_frame_latency;
        // Measuring: `latency-1` or `latency-3` in the paint-skip list overrides it
        #[cfg(feature = "log_frame_times")]
        let desired_maximum_frame_latency = if paint_skip_lists("latency-1") {
            1
        } else if paint_skip_lists("latency-3") {
            3
        } else {
            desired_maximum_frame_latency
        };
        let keep_frames = self.config.keep_frames;
        let pipeline_cache_dir = self.config.pipeline_cache_dir.clone();
        let existing_device_handle = self
            .wgpu_context
            .find_compatible_device_handle(Some(&surface));
        // The parked renderer serves only the device it was built on.
        let parked = self.parked.take().filter(|parked| {
            existing_device_handle
                .as_ref()
                .is_some_and(|handle| handle.device == parked.device)
        });

        spawn_init(async move {
            let device_handle = match existing_device_handle {
                Some(device_handle) => device_handle,
                None => DeviceHandle::new_from_compatible_surface(
                    instance,
                    Some(&surface),
                    extra_features,
                    override_limits,
                )
                .await
                .expect("Error creating DeviceHandle"),
            };

            let adapter = &device_handle.adapter;
            let caps = surface.get_capabilities(adapter);
            let mut alpha_modes = caps.alpha_modes;

            if !alpha_modes.contains(&composite_alpha_mode) {
                alpha_modes.sort_unstable_by(
                    |first: &CompositeAlphaMode, second: &CompositeAlphaMode| {
                        let first_num = match *first {
                            CompositeAlphaMode::PreMultiplied => 0,
                            CompositeAlphaMode::PostMultiplied => 1,
                            CompositeAlphaMode::Opaque
                            | CompositeAlphaMode::Inherit
                            | CompositeAlphaMode::Auto => 2,
                        };
                        let second_num = match *second {
                            CompositeAlphaMode::PreMultiplied => 0,
                            CompositeAlphaMode::PostMultiplied => 1,
                            CompositeAlphaMode::Opaque
                            | CompositeAlphaMode::Inherit
                            | CompositeAlphaMode::Auto => 2,
                        };
                        first_num.cmp(&second_num)
                    },
                );
                composite_alpha_mode = alpha_modes
                    .first()
                    .copied()
                    .expect("Surface didn't report any alpha modes");
            }

            // Vello GPU emits premultiplied alpha and renders directly into
            // its target. That matches a `PreMultiplied` surface (and Opaque
            // ignores alpha), so those render straight to the surface. Only
            // `PostMultiplied` (straight alpha) needs conversion, which routes
            // through an intermediate texture (using the renderer's target
            // format) that is un-premultiplied while blitting to the surface.
            //
            // Kept frames need a target that outlives the frame: a swapchain texture's
            // contents are undefined each time it is acquired.
            #[cfg(not(target_vendor = "apple"))]
            let intermediate_texture = {
                let unpremultiply = composite_alpha_mode == CompositeAlphaMode::PostMultiplied;
                (unpremultiply || keep_frames).then(|| {
                    use wgpu::TextureUsages;
                    use wgpu_context::{AlphaConversion, TextureConfiguration};
                    TextureConfiguration {
                        // Copies move part of a kept frame for a scroll (`shift_kept`)
                        usage: TextureUsages::RENDER_ATTACHMENT
                            | TextureUsages::TEXTURE_BINDING
                            | TextureUsages::COPY_SRC
                            | TextureUsages::COPY_DST,
                        format: DEFAULT_TEXTURE_FORMAT,
                        alpha_conversion: unpremultiply.then_some(AlphaConversion::Unpremultiply),
                    }
                })
            };
            #[cfg(target_vendor = "apple")]
            let _ = keep_frames;

            // Apple is almost guaranteed to be premultiplied
            // TODO: Remove below once gfx-rs/wgpu#9896 gets fixed
            #[cfg(target_vendor = "apple")]
            let intermediate_texture = None;

            let render_surface = SurfaceRenderer::new(
                surface,
                SurfaceRendererConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    formats: vec![DEFAULT_TEXTURE_FORMAT],
                    width,
                    height,
                    present_mode: PresentMode::AutoVsync,
                    desired_maximum_frame_latency,
                    alpha_mode: composite_alpha_mode,
                    view_formats: vec![],
                },
                intermediate_texture,
                device_handle,
            )
            .expect("Error creating SurfaceRenderer");

            let reused = parked.is_some();
            let (renderer, resources, texture_bindings) = match parked {
                Some(parked) => (parked.renderer, parked.resources, parked.texture_bindings),
                None => {
                    let pipeline_cache = pipeline_cache_dir
                        .as_deref()
                        .and_then(|dir| load_pipeline_cache(dir, &render_surface.device_handle));
                    let render_settings = match &pipeline_cache {
                        Some((cache, _)) => render_settings.with_pipeline_cache(cache.clone()),
                        None => render_settings,
                    };
                    let (renderer, resources) = VelloGpuRenderer::new_with(
                        render_surface.device(),
                        render_surface.queue(),
                        &RenderTargetConfig {
                            format: DEFAULT_TEXTURE_FORMAT,
                            width: width as u16,
                            height: height as u16,
                        },
                        render_settings,
                    );
                    if let Some((cache, path)) = pipeline_cache {
                        save_pipeline_cache(&cache, &path);
                    }
                    (renderer, resources, ExternalTextures::default())
                }
            };
            let depth_texture_view = renderer.create_depth_texture_view(&RenderSize {
                width: width as u16,
                height: height as u16,
            });

            #[cfg(feature = "log_frame_times")]
            let gpu_timer =
                super::gpu_timer::GpuTimer::new(render_surface.device(), render_surface.queue());
            let _ = sender.send(InitOutput {
                reused,
                active: ActiveRenderState {
                    #[cfg(feature = "log_frame_times")]
                    gpu_timer,
                    renderer,
                    resources,
                    depth_texture_view,
                    render_surface,
                    frame_kept: false,
                    pending_shift: None,
                    spare: None,
                    patches: Vec::new(),
                    layers: None,
                    layer_scenes: None,
                    texture_bindings,
                },
            });
            on_ready();
        });
    }

    fn complete_resume(&mut self) -> bool {
        match &mut self.render_state {
            RenderState::Active { .. } => true,
            RenderState::Suspended => false,
            RenderState::Pending { receiver } => match receiver.try_recv() {
                Ok(Some(InitOutput { active, reused })) => {
                    if reused {
                        self.render_state = RenderState::Active(active);
                        return true;
                    }
                    self.cached_images.clear();
                    let max = active
                        .render_surface
                        .device()
                        .limits()
                        .max_texture_dimension_2d
                        .min(u16::MAX as u32) as u16;
                    self.cached_images.set_max_image_size((max, max));
                    let device_handle = active.render_surface.device_handle.clone();
                    if !self
                        .wgpu_context
                        .device_pool
                        .iter()
                        .any(|pooled| pooled.device == device_handle.device)
                    {
                        self.wgpu_context.device_pool.push(device_handle);
                    }
                    self.render_state = RenderState::Active(active);
                    true
                }
                _ => false,
            },
        }
    }

    fn suspend(&mut self) {
        match std::mem::replace(&mut self.render_state, RenderState::Suspended) {
            RenderState::Active(active) => {
                // Images stay registered with the parked resources, so their cache stays.
                self.parked = Some(ParkedRenderer {
                    device: active.render_surface.device().clone(),
                    renderer: active.renderer,
                    resources: active.resources,
                    texture_bindings: active.texture_bindings,
                });
            }
            _ => self.cached_images.clear(),
        }
    }

    fn set_size(&mut self, width: u32, height: u32) {
        if width as u16 != self.scene.width() || height as u16 != self.scene.height() {
            self.scene = VelloGpuScene::new_with(
                width as u16,
                height as u16,
                self.config.render_settings.level(),
            );
            if let RenderState::Active(active) = &mut self.render_state {
                active.render_surface.resize(width, height);
                active.frame_kept = false;
                active.pending_shift = None;
                active.spare = None;
                active.patches.clear();
                active.depth_texture_view =
                    active.renderer.create_depth_texture_view(&RenderSize {
                        width: width as u16,
                        height: height as u16,
                    });
            };
        }
    }

    fn render<F: FnOnce(&mut Self::ScenePainter<'_>)>(&mut self, draw_fn: F) {
        self.render_damaged(None, |painter, _| draw_fn(painter));
    }

    fn shift_kept(&mut self, rect: kurbo::Rect, dx: i32, dy: i32) -> bool {
        let RenderState::Active(state) = &mut self.render_state else {
            return false;
        };
        if !(self.config.keep_frames
            && state.frame_kept
            && state.render_surface.has_intermediate_texture())
            || state.pending_shift.is_some()
        {
            return false;
        }
        state.pending_shift = Some((rect, dx, dy));
        true
    }

    fn render_damaged<F: FnOnce(&mut Self::ScenePainter<'_>, Option<&[kurbo::Rect]>)>(
        &mut self,
        damage: Option<&[kurbo::Rect]>,
        draw_fn: F,
    ) {
        self.render_frame(damage, None, draw_fn);
    }

    fn draws_layers(&self) -> bool {
        self.config.keep_frames && self.config.layers
    }

    fn render_layered<F: FnOnce(&mut Self::ScenePainter<'_>, Option<&[kurbo::Rect]>)>(
        &mut self,
        frame: &anyrender::LayeredFrame<'_>,
        draw_fn: F,
    ) -> bool {
        if !self.draws_layers() || !matches!(self.render_state, RenderState::Active(_)) {
            return false;
        }
        self.render_frame(frame.window, Some(frame), draw_fn);
        true
    }
}

impl VelloGpuWindowRenderer {
    /// A frame drawn over the kept one where `damage` changed (everything for `None`), or
    /// drawn in layers (see `layered.rs`).
    fn render_frame<F: FnOnce(&mut VelloGpuScenePainter<'_>, Option<&[kurbo::Rect]>)>(
        &mut self,
        damage: Option<&[kurbo::Rect]>,
        layered: Option<&anyrender::LayeredFrame<'_>>,
        draw_fn: F,
    ) {
        let RenderState::Active(state) = &mut self.render_state else {
            return;
        };

        let render_surface = &mut state.render_surface;
        let (width, height) = (render_surface.config.width, render_surface.config.height);
        // Draw only the damage when the last frame is still in the target, in whole pixels.
        let kept = self.config.keep_frames && state.frame_kept;
        let window = kurbo::Rect::new(0.0, 0.0, width as f64, height as f64);
        // A frame drawn in layers: its textures, and what each of its scenes draws
        let layered = layered.and_then(|frame| {
            let port = frame.port.expand().intersect(window);
            if port.width() < 1.0 || port.height() < 1.0 {
                return None;
            }
            let (textures, made) = LayerTextures::fit(
                state.layers.take(),
                render_surface.device(),
                &mut state.renderer,
                DEFAULT_TEXTURE_FORMAT,
                (width, height),
                (port.width() as u32, port.height() as u32),
            );
            let reset = frame.reset || made || !kept;
            let layer_bounds = kurbo::Rect::new(0.0, 0.0, port.width(), port.height());
            let pick = |rects: Option<&[kurbo::Rect]>, bounds| {
                rects
                    .filter(|_| !reset)
                    .map(|rects| whole_rects_in(rects, bounds))
            };
            Some((
                textures,
                port,
                if reset { (0, 0) } else { frame.shift },
                pick(frame.beneath, window),
                pick(frame.layer, layer_bounds),
                reset,
                pick(frame.paint, window),
            ))
        });
        let damage: Option<Vec<kurbo::Rect>> = damage
            .filter(|_| kept && !layered.as_ref().is_some_and(|layered| layered.5))
            .map(|rects| whole_rects_in(rects, window));
        // What the frame paints (drawn in layers, what the document says it has to)
        let painted: Option<Vec<kurbo::Rect>> = match &layered {
            None => damage.clone(),
            Some(layered) => layered.6.clone(),
        };

        debug_timer!(timer, feature = "log_frame_times");

        let mut encoder =
            render_surface
                .device()
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("Render scene"),
                });

        let image_manager = ImageManager {
            resources: &mut state.resources,
            device: render_surface.device(),
            queue: render_surface.queue(),
            cache: &mut self.cached_images,
            texture_bindings: &mut state.texture_bindings,
        };

        let mut scene_painter = VelloGpuScenePainter {
            scene: &mut self.scene,
            layer_stack: Vec::new(),
            image_manager,
            device_handle: &render_surface.device_handle,
            glyph_caching: self.config.glyph_caching,
            offscreen: Some(Offscreen {
                format: DEFAULT_TEXTURE_FORMAT,
                renders: Vec::new(),
            }),
            origin: kurbo::Affine::IDENTITY,
            routing: None,
        };
        // A kept frame's damage is drawn into small textures (patches) and copied into
        // place: a render pass over the whole target loads and stores all of it (on a tiled
        // GPU, the whole screen's memory), however little it draws. The copies keep the
        // scene to the damage; drawn into the target instead, it is clipped to it.
        // Measuring: `no-patch` in the paint-skip list draws into the target, and
        // `patch-half` takes patches up to half the window (the rule before 2026-12-08).
        #[cfg(feature = "log_frame_times")]
        let (patches_on, most) = (
            !paint_skip_lists("no-patch"),
            if paint_skip_lists("patch-half") {
                0.5
            } else {
                MOST_OF_WINDOW
            },
        );
        #[cfg(not(feature = "log_frame_times"))]
        let (patches_on, most) = (true, MOST_OF_WINDOW);
        if let Some((textures, port, _, beneath, layer, _, _)) = &layered {
            // Registered before the scene is drawn, which draws them only if they are
            // (again once the layer has moved: the texture behind its id changes)
            scene_painter
                .image_manager
                .texture_bindings
                .insert(textures.beneath_id, textures.beneath.clone());
            scene_painter
                .image_manager
                .texture_bindings
                .insert(textures.layer_id, textures.layer.clone());
            let level = self.config.render_settings.level();
            // Last frame's scenes, emptied, where their sizes still fit
            let sized = |scene: &VelloGpuScene, (w, h): (f64, f64)| {
                scene.width() == w as u16 && scene.height() == h as u16
            };
            let (port_size, window_size) =
                ((port.width(), port.height()), (width as f64, height as f64));
            let (mut port_scene, mut window_scene) = match state.layer_scenes.take() {
                Some((port_scene, window_scene))
                    if sized(&port_scene, port_size) && sized(&window_scene, window_size) =>
                {
                    (port_scene, window_scene)
                }
                _ => (
                    VelloGpuScene::new_with(port_size.0 as u16, port_size.1 as u16, level),
                    VelloGpuScene::new_with(width as u16, height as u16, level),
                ),
            };
            port_scene.reset();
            window_scene.reset();
            scene_painter.start_routing(super::layered::Routing {
                phase: super::layered::Phase::Beneath,
                open: Vec::new(),
                waiting: vec![port_scene, window_scene],
                beneath: None,
                layer: None,
                port: *port,
                window,
                beneath_image: textures.beneath_id,
                layer_image: textures.layer_id,
                beneath_damage: beneath.clone(),
                layer_damage: layer.clone(),
                window_damage: damage.clone(),
                base_color: (self.config.base_color != Color::TRANSPARENT)
                    .then_some(self.config.base_color),
            });
        }
        let patches = damage
            .as_deref()
            .filter(|_| patches_on)
            .and_then(|rects| plan_patches(rects, width, height, most));
        let clipped = match (&damage, &patches) {
            // A frame drawn in layers clips each of its scenes itself
            _ if layered.is_some() => false,
            (Some(rects), None) => {
                clip_to_damage(&mut scene_painter, rects);
                true
            }
            _ => false,
        };
        if self.config.base_color != Color::TRANSPARENT && layered.is_none() {
            for rect in damage.as_deref().unwrap_or(std::slice::from_ref(&window)) {
                scene_painter.fill(
                    peniko::Fill::NonZero,
                    kurbo::Affine::IDENTITY,
                    self.config.base_color,
                    None,
                    rect,
                    AntiAliasing::Enabled,
                );
            }
        }
        // Regenerate the vello scene
        draw_fn(&mut scene_painter, painted.as_deref());
        if clipped {
            scene_painter.pop_layer();
        }
        let routed = scene_painter.finish_routing();
        let offscreen = scene_painter.offscreen.take().map(|o| o.renders);
        timer.record_time("cmd");

        // The textures this frame draws, rendered first (into the same encoder, so before
        // the frame on the GPU too).
        super::scene::render_offscreen(
            offscreen.into_iter().flatten(),
            &mut state.renderer,
            ImageManager {
                resources: &mut state.resources,
                device: render_surface.device(),
                queue: render_surface.queue(),
                cache: &mut self.cached_images,
                texture_bindings: &mut state.texture_bindings,
            },
            &render_surface.device_handle,
            &mut encoder,
            self.config.render_settings.level(),
            self.config.glyph_caching,
        );
        timer.record_time("offscreen");

        // A frame drawn in layers: what is beneath the content and the content, each into
        // the texture it keeps, before the window draws them
        if let Some((mut textures, port, (dx, dy), beneath, layer, _, _)) = layered {
            let (beneath_scene, layer_scene) = routed.expect("routed when drawn in layers");
            // Small damage through patches, as the window's (a pass over a whole texture
            // loads and stores all of it on a tiled GPU)
            if let Some(groups) = beneath
                .as_deref()
                .and_then(|rects| plan_patches(rects, width, height, MOST_OF_WINDOW))
            {
                draw_patches(
                    &mut state.renderer,
                    &beneath_scene,
                    &mut state.resources,
                    &mut encoder,
                    render_surface.device(),
                    textures.beneath.texture(),
                    &mut state.patches,
                    state.texture_bindings.bindings(),
                    &groups,
                );
            } else if beneath.as_ref().is_none_or(|rects| !rects.is_empty()) {
                let _ = state.renderer.render(
                    &beneath_scene,
                    &mut state.resources,
                    &mut encoder,
                    RenderTarget {
                        view: &textures.beneath,
                        depth_view: Some(&state.depth_texture_view),
                    },
                    state.texture_bindings.bindings(),
                    clearing(&clear_rects(beneath.as_deref())),
                );
            }
            if (dx, dy) != (0, 0) {
                textures.shift(&mut encoder, dx, dy);
                state
                    .texture_bindings
                    .insert(textures.layer_id, textures.layer.clone());
            }
            let (port_width, port_height) = (port.width() as u32, port.height() as u32);
            let layer_groups = layer
                .as_deref()
                .and_then(|rects| plan_patches(rects, port_width, port_height, MOST_OF_WINDOW));
            if let (Some(layer_scene), Some(groups)) = (&layer_scene, &layer_groups) {
                draw_patches(
                    &mut state.renderer,
                    layer_scene,
                    &mut state.resources,
                    &mut encoder,
                    render_surface.device(),
                    textures.layer.texture(),
                    &mut state.patches,
                    state.texture_bindings.bindings(),
                    groups,
                );
            } else if let Some(layer_scene) = &layer_scene
                && layer.as_ref().is_none_or(|rects| !rects.is_empty())
            {
                let _ = state.renderer.render(
                    layer_scene,
                    &mut state.resources,
                    &mut encoder,
                    RenderTarget {
                        view: &textures.layer,
                        depth_view: Some(&textures.layer_depth),
                    },
                    state.texture_bindings.bindings(),
                    clearing(&clear_rects(layer.as_deref())),
                );
            }
            state
                .texture_bindings
                .insert(textures.beneath_id, textures.beneath.clone());
            state
                .texture_bindings
                .insert(textures.layer_id, textures.layer.clone());
            state.layers = Some(textures);
            state.pending_shift = None;
            // Kept for the next frame (the beneath scene is window-sized like the window's)
            if let Some(layer_scene) = layer_scene {
                state.layer_scenes = Some((layer_scene, beneath_scene));
            }
        }

        let Ok(texture_view) = render_surface.target_texture_view() else {
            // Skip frame in case of error getting surface texture
            render_surface.clear_surface_texture();
            self.scene.reset();
            ImageManager::new(
                &mut state.resources,
                render_surface.device(),
                render_surface.queue(),
                &mut self.cached_images,
                &mut state.texture_bindings,
            )
            .finish_frame();
            render_surface.queue().submit([encoder.finish()]);
            return;
        };

        #[cfg(feature = "log_frame_times")]
        if let Some(gpu_timer) = &mut state.gpu_timer {
            gpu_timer.begin(&mut encoder);
        }
        // A scroll's move of the kept frame, before this frame draws over it
        let mut texture_view = texture_view;
        if let Some((rect, dx, dy)) = state.pending_shift.take()
            && kept
            && let Some(region) = move_into_spare(
                render_surface.device(),
                &mut encoder,
                texture_view.texture(),
                &mut state.spare,
                rect,
                dx,
                dy,
            )
            && let Some(spare) = &mut state.spare
            && let Some(old) = render_surface.swap_intermediate_texture(spare.view.clone())
        {
            // The old target is the spare now; it differs from the new one in the region
            spare.view = old;
            spare.stale = Some(vec![region]);
            texture_view = render_surface
                .target_texture_view()
                .expect("an intermediate texture is always there");
        }
        #[cfg(feature = "log_frame_times")]
        if let Some(gpu_timer) = &mut state.gpu_timer {
            gpu_timer.shifted(&mut encoder);
        }
        timer.record_time("move");
        if let Some(groups) = &patches {
            draw_patches(
                &mut state.renderer,
                &self.scene,
                &mut state.resources,
                &mut encoder,
                render_surface.device(),
                texture_view.texture(),
                &mut state.patches,
                state.texture_bindings.bindings(),
                groups,
            );
        } else {
            let cleared: Option<Vec<_>> = damage.as_ref().map(|rects| {
                rects
                    .iter()
                    .map(|rect| {
                        vello_common::geometry::RectU16::new(
                            rect.x0 as u16,
                            rect.y0 as u16,
                            rect.x1 as u16,
                            rect.y1 as u16,
                        )
                    })
                    .collect()
            });
            let mut options = RenderOptions::default();
            if let Some(cleared) = &cleared {
                // Everything else stays as the last frame drew it.
                options.target_init = TargetInit::Clear(ClearSettings::Rects {
                    color: peniko::color::AlphaColor::TRANSPARENT,
                    rects: cleared,
                });
            }
            state
                .renderer
                .render(
                    &self.scene,
                    &mut state.resources,
                    &mut encoder,
                    RenderTarget {
                        view: &texture_view,
                        depth_view: Some(&state.depth_texture_view),
                    },
                    state.texture_bindings.bindings(),
                    options,
                )
                .expect("failed to render to texture");
        }
        // The target is the kept texture: it now holds this frame, whether or not it
        // reaches the window.
        state.frame_kept = self.config.keep_frames && render_surface_has_target(render_surface);
        if let Some(spare) = &mut state.spare {
            spare.note_drawn(damage.as_deref().filter(|_| state.frame_kept));
        } else if state.frame_kept {
            ensure_spare(
                render_surface.device(),
                texture_view.texture(),
                &mut state.spare,
            );
        }
        ImageManager::new(
            &mut state.resources,
            render_surface.device(),
            render_surface.queue(),
            &mut self.cached_images,
            &mut state.texture_bindings,
        )
        .finish_frame();
        #[cfg(feature = "log_frame_times")]
        if let Some(gpu_timer) = &mut state.gpu_timer {
            gpu_timer.end(&mut encoder);
        }
        // Measuring: `probe` in the paint-skip list reads back three columns of each
        // frame and prints any long dark run in them (a band of black)
        #[cfg(feature = "log_frame_times")]
        let probe = paint_skip_lists("probe").then(|| {
            probe_columns(
                render_surface.device(),
                &mut encoder,
                texture_view.texture(),
                |frame, x, runs| println!("probe frame {frame}: column {x} dark rows {runs:?}"),
            )
        });
        timer.record_time("draw");
        render_surface.queue().submit([encoder.finish()]);
        #[cfg(feature = "log_frame_times")]
        if let Some(probe) = probe {
            probe();
        }
        #[cfg(feature = "log_frame_times")]
        if let Some(gpu_timer) = &mut state.gpu_timer {
            gpu_timer.submitted();
        }
        timer.record_time("render");

        drop(texture_view);

        if render_surface.maybe_blit_and_present().is_err() {
            self.scene.reset();
            return;
        }
        timer.record_time("present");

        // Let the device run its callbacks and free what finished, without waiting for the
        // GPU to be done with the frame just handed over.
        render_surface.device().poll(wgpu::PollType::Poll).unwrap();

        timer.record_time("wait");
        timer.print_times("vello_gpu: ");

        // Empty the Vello scene (memory optimisation)
        self.scene.reset();
    }
}

/// The other of two textures a kept frame is drawn into.
struct Spare {
    view: TextureView,
    /// Where it differs from the target, in whole pixels (what the target was drawn with
    /// since they last matched); `None` for everywhere.
    stale: Option<Vec<kurbo::Rect>>,
}

impl Spare {
    /// The target was drawn with `damage` (`None`: all of it), which the spare now lacks.
    fn note_drawn(&mut self, damage: Option<&[kurbo::Rect]>) {
        match (damage, &mut self.stale) {
            (Some(rects), Some(stale)) => {
                stale.extend(rects.iter().copied());
                if stale.len() > 32 {
                    let bounds = stale.iter().copied().reduce(|a, b| a.union(b));
                    *stale = bounds.into_iter().collect();
                }
            }
            _ => self.stale = None,
        }
    }
}

/// `spare`, made (or made again) to match `target` if it does not: a new one lacks
/// everything. Making a texture the size of the window took 17 ms on a Mali-G71, so the
/// renderer makes it once a frame is kept, before the first scroll needs it.
fn ensure_spare<'a>(
    device: &wgpu::Device,
    target: &wgpu::Texture,
    spare: &'a mut Option<Spare>,
) -> &'a mut Spare {
    let fits = spare.as_ref().is_some_and(|spare| {
        let texture = spare.view.texture();
        texture.size() == target.size()
            && texture.format() == target.format()
            && texture.usage() == target.usage()
    });
    if !fits {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Kept frame (spare)"),
            size: target.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target.format(),
            usage: target.usage(),
            view_formats: &[],
        });
        *spare = Some(Spare {
            view: texture.create_view(&TextureViewDescriptor::default()),
            stale: None,
        });
    }
    spare.as_mut().expect("made above")
}

/// Make `spare` (made, or made again, to match `target`) what `target` shows with what it
/// shows inside `rect` moved by (`dx`, `dy`) pixels, within `rect`, for it to take the
/// target's place. Moving inside one texture would copy the region twice, through a
/// scratch texture (a texture cannot be copied onto an overlapping part of itself); this
/// copies it once, and from outside it only what the spare lacks. Returns the region moved,
/// in whole pixels, or `None` if nothing stays inside it (nothing is copied).
fn move_into_spare(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::Texture,
    spare: &mut Option<Spare>,
    rect: kurbo::Rect,
    dx: i32,
    dy: i32,
) -> Option<kurbo::Rect> {
    let (width, height) = (target.width() as i64, target.height() as i64);
    let x0 = (rect.x0.floor() as i64).clamp(0, width);
    let y0 = (rect.y0.floor() as i64).clamp(0, height);
    let x1 = (rect.x1.ceil() as i64).clamp(0, width);
    let y1 = (rect.y1.ceil() as i64).clamp(0, height);
    let (dx, dy) = (dx as i64, dy as i64);
    // The part of the region that stays inside it once moved
    let (sx0, sx1) = (x0.max(x0 - dx), x1.min(x1 - dx));
    let (sy0, sy1) = (y0.max(y0 - dy), y1.min(y1 - dy));
    if sx1 <= sx0 || sy1 <= sy0 {
        return None;
    }
    let spare = ensure_spare(device, target, spare);
    let copy = |encoder: &mut wgpu::CommandEncoder, from: (i64, i64), to: (i64, i64), size| {
        let at = |texture, (x, y): (i64, i64)| wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: x as u32,
                y: y as u32,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        };
        let (w, h): (i64, i64) = size;
        encoder.copy_texture_to_texture(
            at(target, from),
            at(spare.view.texture(), to),
            wgpu::Extent3d {
                width: w as u32,
                height: h as u32,
                depth_or_array_layers: 1,
            },
        );
    };
    // What the spare lacks outside the region (inside it, the move covers all but what it
    // uncovers, which the frame draws)
    let window = kurbo::Rect::new(0.0, 0.0, width as f64, height as f64);
    let region = kurbo::Rect::new(x0 as f64, y0 as f64, x1 as f64, y1 as f64);
    for stale in spare.stale.take().unwrap_or_else(|| vec![window]) {
        let stale = stale.expand().intersect(window);
        for part in subtract_rect(stale, region) {
            copy(
                encoder,
                (part.x0 as i64, part.y0 as i64),
                (part.x0 as i64, part.y0 as i64),
                (part.width() as i64, part.height() as i64),
            );
        }
    }
    copy(
        encoder,
        (sx0, sy0),
        (sx0 + dx, sy0 + dy),
        (sx1 - sx0, sy1 - sy0),
    );
    Some(region)
}

/// The parts of `a` outside `b`: up to four rectangles, none empty.
fn subtract_rect(a: kurbo::Rect, b: kurbo::Rect) -> Vec<kurbo::Rect> {
    let overlap = a.intersect(b);
    if overlap.width() <= 0.0 || overlap.height() <= 0.0 {
        return if a.width() > 0.0 && a.height() > 0.0 {
            vec![a]
        } else {
            Vec::new()
        };
    }
    [
        kurbo::Rect::new(a.x0, a.y0, a.x1, overlap.y0),
        kurbo::Rect::new(a.x0, overlap.y1, a.x1, a.y1),
        kurbo::Rect::new(a.x0, overlap.y0, overlap.x0, overlap.y1),
        kurbo::Rect::new(overlap.x1, overlap.y0, a.x1, overlap.y1),
    ]
    .into_iter()
    .filter(|rect| rect.width() > 0.0 && rect.height() > 0.0)
    .collect()
}

/// The patches to draw `damage` (whole pixels, inside a `width` by `height` target) in:
/// rectangles near each other share one (see `group_damage`). `None` when they would cover
/// so much of the target that drawing into it costs no more.
///
/// On a Galaxy Tab A (Mali-G71) a pass into the whole target cost 8.3 ms however little
/// it drew, while a patch costs about its share of a whole-screen draw plus its copy: a
/// 1200x679 video (36% of the window) took 15 ms through a patch, and frames came late.
/// The two meet near a fifth of the window.
fn plan_patches(
    damage: &[kurbo::Rect],
    width: u32,
    height: u32,
    most: f64,
) -> Option<Vec<DamageGroup>> {
    let groups = group_damage(damage);
    let area: f64 = groups.iter().map(|(bounds, _)| bounds.area()).sum();
    (area <= width as f64 * height as f64 * most).then_some(groups)
}

/// The share of the window above which damage is drawn into the target (see
/// `plan_patches`)
const MOST_OF_WINDOW: f64 = 0.2;

/// Keep what `painter` draws next to `damage`, until the layer is popped.
fn clip_to_damage(painter: &mut impl PaintScene, damage: &[kurbo::Rect]) {
    // One rectangle clips as a rectangle, which vello_gpu does without masking what is
    // drawn; a path clip turns every fill under it into alpha strips across the damage
    if let [rect] = damage {
        painter.push_clip_layer(peniko::Fill::NonZero, kurbo::Affine::IDENTITY, rect);
    } else {
        let mut clip = kurbo::BezPath::new();
        for rect in damage {
            clip.extend(kurbo::Shape::path_elements(rect, 0.1));
        }
        painter.push_clip_layer(peniko::Fill::NonZero, kurbo::Affine::IDENTITY, &clip);
    }
}

/// The side of a patch that covers `length` pixels. Sizes are rounded up so that a
/// frame's patches reuse the last frames' textures (making a texture took several
/// milliseconds on a Mali-G71, and a scroll's strip is a little taller or shorter every
/// frame): to a power of two while small, and to a multiple of 128 beyond 256, where a
/// power of two could nearly double what is cleared and drawn (a 1200x679 video's
/// patch was 2048x1024, 16 ms of a Galaxy Tab A's GPU a frame where 8 drew it).
fn patch_side(length: u32) -> u32 {
    const MIN: u32 = 64;
    const STEP: u32 = 128;
    if length <= 2 * STEP {
        length.next_power_of_two().max(MIN)
    } else {
        length.div_ceil(STEP) * STEP
    }
}

/// Damage rectangles drawn in one patch, and their bounds.
type DamageGroup = (kurbo::Rect, Vec<kurbo::Rect>);

/// Draw `scene` into a patch for each of `groups`, a small texture cleared and drawn
/// whole, and copy each damaged rectangle into `target`.
#[allow(clippy::too_many_arguments)]
fn draw_patches(
    renderer: &mut VelloGpuRenderer,
    scene: &VelloGpuScene,
    resources: &mut Resources,
    encoder: &mut wgpu::CommandEncoder,
    device: &wgpu::Device,
    target: &wgpu::Texture,
    pool: &mut Vec<wgpu::Texture>,
    bindings: &vello_gpu::TextureBindings,
    groups: &[DamageGroup],
) {
    /// Patches start on vello's grid of 4 by 4 pixel tiles, so that no tile is split
    /// between two of them.
    const TILE: u32 = 4;
    let mut used = vec![false; pool.len()];
    for (bounds, rects) in groups {
        let x0 = bounds.x0 as u32 / TILE * TILE;
        let y0 = bounds.y0 as u32 / TILE * TILE;
        let width = patch_side(bounds.x1 as u32 - x0);
        let height = patch_side(bounds.y1 as u32 - y0);
        let index = match (0..pool.len())
            .find(|&i| !used[i] && pool[i].width() == width && pool[i].height() == height)
        {
            Some(index) => index,
            None => {
                pool.push(device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Damage patch"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: target.format(),
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                }));
                used.push(false);
                pool.len() - 1
            }
        };
        used[index] = true;
        let patch = &pool[index];
        let view = patch.create_view(&TextureViewDescriptor::default());
        // Cleared to transparent, as the damage of the target would be
        let mut options = RenderOptions::default();
        options.target_init = TargetInit::Clear(ClearSettings::Viewport {
            color: peniko::color::AlphaColor::TRANSPARENT,
        });
        options.offset = (-(x0 as i32), -(y0 as i32));
        renderer
            .render(
                scene,
                resources,
                encoder,
                RenderTarget {
                    view: &view,
                    depth_view: None,
                },
                bindings,
                options,
            )
            .expect("failed to render a damage patch");
        let at = |texture, x: u32, y: u32| wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d { x, y, z: 0 },
            aspect: wgpu::TextureAspect::All,
        };
        for rect in rects {
            let (x, y) = (rect.x0 as u32, rect.y0 as u32);
            encoder.copy_texture_to_texture(
                at(patch, x - x0, y - y0),
                at(target, x, y),
                wgpu::Extent3d {
                    width: rect.width() as u32,
                    height: rect.height() as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    // Patches of sizes this frame did not need, once there are many
    if pool.len() > 8 {
        let mut used = used.into_iter();
        pool.retain(|_| used.next().unwrap_or(false));
    }
}

/// `damage` (whole pixels) in groups, each with its bounds: rectangles whose bounds would
/// cover little more than they do share one.
fn group_damage(damage: &[kurbo::Rect]) -> Vec<DamageGroup> {
    // How much more than its rectangles a group's bounds may cover: a patch of its own
    // costs a render pass and a scene preparation
    let slack = |covered: f64| (64.0 * 64.0f64).max(covered * 0.25);
    let mut groups: Vec<(kurbo::Rect, Vec<kurbo::Rect>, f64)> = damage
        .iter()
        .filter(|rect| rect.width() > 0.0 && rect.height() > 0.0)
        .map(|rect| (*rect, vec![*rect], rect.area()))
        .collect();
    // Many small rectangles: one group, rather than a slow search
    if groups.len() > 48 {
        let bounds = groups
            .iter()
            .fold(groups[0].0, |bounds, group| bounds.union(group.0));
        return vec![(bounds, damage.to_vec())];
    }
    loop {
        let mut best: Option<(usize, usize, f64)> = None;
        for i in 0..groups.len() {
            for j in i + 1..groups.len() {
                let covered = groups[i].2 + groups[j].2;
                let waste = groups[i].0.union(groups[j].0).area() - covered;
                if waste <= slack(covered) && best.is_none_or(|(_, _, least)| waste < least) {
                    best = Some((i, j, waste));
                }
            }
        }
        let Some((i, j, _)) = best else {
            break;
        };
        let (bounds, rects, covered) = groups.swap_remove(j);
        groups[i].0 = groups[i].0.union(bounds);
        groups[i].1.extend(rects);
        groups[i].2 += covered;
    }
    groups
        .into_iter()
        .map(|(bounds, rects, _)| (bounds, rects))
        .collect()
}

/// Whether the paint-skip list (`BLITZ_PAINT_SKIP`, or on Android `files/paint-skip` in the
/// app's data, as Blitz's paint timing reads it) names `kind`: a measuring switch.
/// Copy three one-pixel columns of `target` (the sidebar's edge, the middle and the
/// right edge) into buffers, and return what maps them once the frame is submitted and
/// prints the dark runs in them.
#[cfg(feature = "log_frame_times")]
fn probe_columns<R>(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::Texture,
    report: R,
) -> impl FnOnce() + use<R>
where
    R: Fn(u64, u32, Vec<(usize, usize)>) + Clone + Send + 'static,
{
    use std::sync::atomic::{AtomicU64, Ordering};
    static FRAME: AtomicU64 = AtomicU64::new(0);
    let frame = FRAME.fetch_add(1, Ordering::Relaxed);
    let (width, height) = (target.width(), target.height());
    let columns: Vec<u32> = [width / 4, width * 5 / 8, width - 8]
        .into_iter()
        .filter(|&x| x < width)
        .collect();
    let buffers: Vec<(u32, wgpu::Buffer)> = columns
        .into_iter()
        .map(|x| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Frame probe"),
                size: 256 * u64::from(height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: target,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y: 0, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            (x, buffer)
        })
        .collect();
    move || {
        for (x, buffer) in buffers {
            let mapped = buffer.clone();
            let report = report.clone();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    if result.is_err() {
                        return;
                    }
                    let Ok(data) = mapped.slice(..).get_mapped_range() else {
                        return;
                    };
                    let mut runs = Vec::new();
                    let mut start = None;
                    for y in 0..=height as usize {
                        let dark = y < height as usize && {
                            let p = &data[y * 256..y * 256 + 4];
                            p[3] < 128
                                || (u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])) < 120
                        };
                        match (dark, start) {
                            (true, None) => start = Some(y),
                            (false, Some(from)) => {
                                if y - from >= 48 {
                                    runs.push((from, y));
                                }
                                start = None;
                            }
                            _ => {}
                        }
                    }
                    drop(data);
                    mapped.unmap();
                    // Now and then an empty report, to show the probe runs
                    if !runs.is_empty() || frame.is_multiple_of(120) {
                        report(frame, x, runs);
                    }
                });
        }
    }
}

#[cfg(feature = "log_frame_times")]
fn paint_skip_lists(kind: &str) -> bool {
    let list = std::env::var("BLITZ_PAINT_SKIP").ok().or_else(|| {
        let package = std::fs::read_to_string("/proc/self/cmdline").ok()?;
        let package = package.trim_end_matches('\0');
        std::fs::read_to_string(format!("/data/data/{package}/files/paint-skip")).ok()
    });
    list.is_some_and(|list| list.split_whitespace().any(|item| item == kind))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
/// The tests' readback of a whole W x H texture (64 x 48)
#[cfg(test)]
fn tests_read(handle: &wgpu_context::DeviceHandle, texture: &wgpu::Texture) -> Vec<u8> {
    tests::read(handle, texture)
}

#[cfg(test)]
mod tests {
    use super::{Spare, move_into_spare, patch_side};

    use kurbo::Rect;
    use wgpu::TextureViewDescriptor;
    use wgpu_context::DeviceHandle;

    const W: u32 = 64;
    const H: u32 = 48;

    pub(super) fn read(handle: &DeviceHandle, texture: &wgpu::Texture) -> Vec<u8> {
        let buffer = handle.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (W * H * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = handle.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(W * 4),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        handle.queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        handle
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        buffer.slice(..).get_mapped_range().unwrap().to_vec()
    }

    /// Draw `rect` with pixels made from `seed`, into the texture and the model.
    fn draw(
        handle: &DeviceHandle,
        texture: &wgpu::Texture,
        model: &mut [u8],
        rect: Rect,
        seed: u32,
    ) {
        let (x0, y0, x1, y1) = (
            rect.x0 as u32,
            rect.y0 as u32,
            rect.x1 as u32,
            rect.y1 as u32,
        );
        let mut pixels = Vec::new();
        for y in y0..y1 {
            for x in x0..x1 {
                let value = (x * 7 + y * 13 + seed * 31) as u8;
                let pixel = [value, value.wrapping_mul(3), seed as u8, 255];
                let i = ((y * W + x) * 4) as usize;
                model[i..i + 4].copy_from_slice(&pixel);
                pixels.extend_from_slice(&pixel);
            }
        }
        handle.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: x0, y: y0, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((x1 - x0) * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: x1 - x0,
                height: y1 - y0,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Frames of scrolls (moves into the spare and swaps, as `render_damaged` makes them)
    /// with other damage between, against a model of the pixels moved on the CPU.
    #[test]
    fn moves_through_the_spare_keep_the_frame() {
        let instance = wgpu::Instance::default();
        let Ok(handle) = pollster::block_on(DeviceHandle::new_from_compatible_surface(
            instance, None, None, None,
        )) else {
            eprintln!("Skipping GPU spare test: no adapter/device available");
            return;
        };
        let texture = handle.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let mut target = texture.create_view(&TextureViewDescriptor::default());
        let mut spare: Option<Spare> = None;
        let mut model = vec![0u8; (W * H * 4) as usize];
        draw(
            &handle,
            target.texture(),
            &mut model,
            Rect::new(0.0, 0.0, 64.0, 48.0),
            1,
        );
        let port = Rect::new(8.0, 6.0, 56.0, 40.0);
        // (dy, other damage outside the port)
        let frames: [(i32, Option<Rect>); 7] = [
            (-5, None),
            (-3, Some(Rect::new(0.0, 0.0, 64.0, 4.0))),
            (4, None),
            (0, Some(Rect::new(58.0, 10.0, 62.0, 30.0))),
            (-7, Some(Rect::new(2.0, 42.0, 20.0, 46.0))),
            (2, None),
            (-1, None),
        ];
        for (frame, (dy, other)) in frames.into_iter().enumerate() {
            let seed = frame as u32 + 2;
            let mut damage = Vec::new();
            if dy != 0 {
                let mut encoder = handle.device.create_command_encoder(&Default::default());
                let region = move_into_spare(
                    &handle.device,
                    &mut encoder,
                    target.texture(),
                    &mut spare,
                    port,
                    0,
                    dy,
                )
                .unwrap();
                handle.queue.submit([encoder.finish()]);
                let spare = spare.as_mut().unwrap();
                std::mem::swap(&mut target, &mut spare.view);
                spare.stale = Some(vec![region]);
                // The model moves the port's pixels
                let old = model.clone();
                for y in port.y0 as i32..port.y1 as i32 {
                    let from = y - dy;
                    if from < port.y0 as i32 || from >= port.y1 as i32 {
                        continue;
                    }
                    for x in port.x0 as u32..port.x1 as u32 {
                        let to = ((y as u32 * W + x) * 4) as usize;
                        let src = ((from as u32 * W + x) * 4) as usize;
                        model[to..to + 4].copy_from_slice(&old[src..src + 4]);
                    }
                }
                // What the move uncovered, drawn by the frame
                damage.push(if dy < 0 {
                    Rect::new(port.x0, port.y1 + dy as f64, port.x1, port.y1)
                } else {
                    Rect::new(port.x0, port.y0, port.x1, port.y0 + dy as f64)
                });
            }
            damage.extend(other);
            for rect in &damage {
                draw(&handle, target.texture(), &mut model, *rect, seed);
            }
            if let Some(spare) = &mut spare {
                spare.note_drawn(Some(&damage));
            }
            let pixels = read(&handle, target.texture());
            let wrong = (0..(W * H) as usize)
                .filter(|i| pixels[i * 4..i * 4 + 4] != model[i * 4..i * 4 + 4])
                .count();
            assert_eq!(wrong, 0, "frame {frame}: {wrong} pixels differ");
        }
    }

    #[test]
    fn patch_sides_round_up_without_doubling() {
        assert_eq!(patch_side(1), 64);
        assert_eq!(patch_side(100), 128);
        assert_eq!(patch_side(256), 256);
        assert_eq!(patch_side(257), 384);
        assert_eq!(patch_side(679), 768);
        assert_eq!(patch_side(1200), 1280);
        // A strip a pixel taller or shorter keeps its texture
        assert_eq!(patch_side(1190), patch_side(1201));
    }

    /// The frame probe finds a band of black across a white frame, in each column.
    #[cfg(feature = "log_frame_times")]
    #[test]
    fn the_probe_finds_a_black_band() {
        use std::sync::{Arc, Mutex};
        let instance = wgpu::Instance::default();
        let Ok(handle) = pollster::block_on(DeviceHandle::new_from_compatible_surface(
            instance, None, None, None,
        )) else {
            eprintln!("Skipping GPU probe test: no adapter/device available");
            return;
        };
        let texture = handle.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 400,
                height: 300,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // White, with black rows 100..180
        let pixels: Vec<u8> = (0..300u32)
            .flat_map(|y| {
                let value = if (100..180).contains(&y) { 0 } else { 255 };
                std::iter::repeat_n([value, value, value, 255], 400).flatten()
            })
            .collect();
        handle.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1600),
                rows_per_image: Some(300),
            },
            texture.size(),
        );
        let found = Arc::new(Mutex::new(Vec::new()));
        let sink = found.clone();
        let mut encoder = handle.device.create_command_encoder(&Default::default());
        let probe =
            super::probe_columns(&handle.device, &mut encoder, &texture, move |_, x, runs| {
                sink.lock().unwrap().push((x, runs));
            });
        handle.queue.submit([encoder.finish()]);
        probe();
        handle
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let mut found: Vec<_> = found
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, runs)| !runs.is_empty())
            .cloned()
            .collect();
        found.sort();
        assert_eq!(
            found,
            vec![
                (100, vec![(100, 180)]),
                (250, vec![(100, 180)]),
                (392, vec![(100, 180)])
            ]
        );
    }
}

#[cfg(test)]
mod layered_tests {
    use super::super::layered::{Phase, Routing};
    use super::super::scene::{ExternalTextures, ImageManager, VelloGpuScenePainter};
    use super::{LayerTextures, clear_rects, clearing};
    use crate::common::ImageCache;
    use anyrender::{AntiAliasing, PaintScene};
    use kurbo::{Affine, Rect};
    use peniko::{Color, Fill};
    use wgpu::TextureFormat;
    use wgpu_context::DeviceHandle;

    const W: u32 = 64;
    const H: u32 = 48;
    /// The scroller's port
    const PORT: Rect = Rect::new(10.0, 8.0, 50.0, 40.0);

    /// A page with a striped backdrop, a scroller of half-transparent shapes scrolled
    /// `scroll` px down, a bar drawn over it, and a box beneath it whose color is `tint`.
    fn page(painter: &mut impl PaintScene, scroll: f64, tint: u8, marked: bool) {
        for i in 0..16 {
            painter.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::from_rgb8((i * 15) as u8, 90, 200 - (i * 9) as u8),
                None,
                &Rect::new(
                    f64::from(i) * 4.0,
                    0.0,
                    f64::from(i) * 4.0 + 4.0,
                    f64::from(H),
                ),
                AntiAliasing::Enabled,
            );
        }
        painter.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::from_rgb8(tint, 20, 20),
            None,
            &Rect::new(30.0, 30.0, 60.0, 46.0),
            AntiAliasing::Enabled,
        );
        painter.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &PORT);
        if marked {
            painter.begin_layer_content();
        }
        let content = Affine::translate((PORT.x0, PORT.y0 - scroll));
        for row in 0..12 {
            let y = f64::from(row) * 9.0;
            painter.fill(
                Fill::NonZero,
                content,
                Color::from_rgba8(250, 240 - row as u8 * 15, 40, 140),
                None,
                &kurbo::RoundedRect::new(3.0, y + 1.0, 37.0, y + 7.5, 2.5),
                AntiAliasing::Enabled,
            );
            painter.fill(
                Fill::NonZero,
                content,
                Color::from_rgba8(20, 40, 250, 200),
                None,
                &kurbo::Circle::new((20.0 + f64::from(row % 3) * 9.0, y + 4.3), 2.7),
                AntiAliasing::Enabled,
            );
        }
        if marked {
            painter.end_layer_content();
        }
        // A scrollbar over the content
        painter.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::from_rgba8(255, 255, 255, 160),
            None,
            &Rect::new(
                PORT.x1 - 3.0,
                PORT.y0 + 2.0 + scroll / 4.0,
                PORT.x1 - 1.0,
                PORT.y0 + 14.0 + scroll / 4.0,
            ),
            AntiAliasing::Enabled,
        );
        painter.pop_layer();
    }

    fn read(handle: &DeviceHandle, texture: &wgpu::Texture) -> Vec<u8> {
        super::tests_read(handle, texture)
    }

    /// Frames drawn in layers, the content moved and its strips drawn, something beneath
    /// changed between, match the same frames drawn whole.
    #[test]
    fn a_frame_drawn_in_layers_matches_one_drawn_whole() {
        let instance = wgpu::Instance::default();
        let Ok(handle) = pollster::block_on(DeviceHandle::new_from_compatible_surface(
            instance, None, None, None,
        )) else {
            eprintln!("Skipping GPU layered test: no adapter/device available");
            return;
        };
        let format = TextureFormat::Rgba8Unorm;
        let (mut renderer, mut resources) = vello_gpu::Renderer::new(
            &handle.device,
            &handle.queue,
            &vello_gpu::RenderTargetConfig {
                format,
                width: W as u16,
                height: H as u16,
            },
        );
        let mut cache = ImageCache::default();
        let mut bindings = ExternalTextures::default();
        let depth = renderer.create_depth_texture_view(&vello_gpu::RenderSize {
            width: W as u16,
            height: H as u16,
        });
        let target = |label| {
            handle.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: W,
                    height: H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let (whole, kept) = (target("whole"), target("kept window"));
        let window = Rect::new(0.0, 0.0, f64::from(W), f64::from(H));
        let mut layers: Option<LayerTextures> = None;
        let mut last_scroll = 0.0;
        // (scroll, tint beneath): a first frame, scrolls both ways, a change beneath
        for (frame, (scroll, tint)) in
            [(0.0, 100), (5.0, 100), (13.0, 100), (13.0, 200), (2.0, 200)]
                .into_iter()
                .enumerate()
        {
            let first = frame == 0;
            // Drawn whole
            let mut scene = vello_gpu::Scene::new(W as u16, H as u16);
            let mut painter = VelloGpuScenePainter::new(
                &mut scene,
                ImageManager::new(
                    &mut resources,
                    &handle.device,
                    &handle.queue,
                    &mut cache,
                    &mut bindings,
                ),
                &handle,
            );
            page(&mut painter, scroll, tint, false);
            drop(painter);
            let mut encoder = handle.device.create_command_encoder(&Default::default());
            renderer
                .render(
                    &scene,
                    &mut resources,
                    &mut encoder,
                    vello_gpu::RenderTarget {
                        view: &whole.create_view(&Default::default()),
                        depth_view: Some(&depth),
                    },
                    bindings.bindings(),
                    vello_gpu::RenderOptions::default(),
                )
                .unwrap();
            handle.queue.submit([encoder.finish()]);

            // Drawn in layers, as `render_frame` draws them
            let (mut textures, _) = LayerTextures::fit(
                layers.take(),
                &handle.device,
                &mut renderer,
                format,
                (W, H),
                (PORT.width() as u32, PORT.height() as u32),
            );
            let dy = (last_scroll - scroll) as i32;
            last_scroll = scroll;
            let layer_bounds = Rect::new(0.0, 0.0, PORT.width(), PORT.height());
            let (beneath, layer, window_damage) = if first {
                (None, None, None)
            } else {
                let strip = if dy < 0 {
                    Rect::new(
                        0.0,
                        layer_bounds.y1 + f64::from(dy),
                        layer_bounds.x1,
                        layer_bounds.y1,
                    )
                } else {
                    Rect::new(0.0, 0.0, layer_bounds.x1, f64::from(dy))
                };
                let changed = Rect::new(30.0, 30.0, 60.0, 46.0);
                (
                    Some(vec![changed]),
                    Some(vec![
                        strip,
                        (changed - PORT.origin().to_vec2()).intersect(layer_bounds),
                    ]),
                    Some(vec![PORT, changed]),
                )
            };
            bindings.insert(textures.beneath_id, textures.beneath.clone());
            bindings.insert(textures.layer_id, textures.layer.clone());
            let mut scene = vello_gpu::Scene::new(W as u16, H as u16);
            let mut painter = VelloGpuScenePainter::new(
                &mut scene,
                ImageManager::new(
                    &mut resources,
                    &handle.device,
                    &handle.queue,
                    &mut cache,
                    &mut bindings,
                ),
                &handle,
            );
            painter.start_routing(Routing {
                phase: Phase::Beneath,
                open: Vec::new(),
                waiting: vec![
                    vello_gpu::Scene::new(PORT.width() as u16, PORT.height() as u16),
                    vello_gpu::Scene::new(W as u16, H as u16),
                ],
                beneath: None,
                layer: None,
                port: PORT,
                window,
                beneath_image: textures.beneath_id,
                layer_image: textures.layer_id,
                beneath_damage: beneath.clone(),
                layer_damage: layer.clone(),
                window_damage: window_damage.clone(),
                base_color: None,
            });
            page(&mut painter, scroll, tint, true);
            let (beneath_scene, layer_scene) = painter.finish_routing().unwrap();
            drop(painter);
            let mut encoder = handle.device.create_command_encoder(&Default::default());
            renderer
                .render(
                    &beneath_scene,
                    &mut resources,
                    &mut encoder,
                    vello_gpu::RenderTarget {
                        view: &textures.beneath,
                        depth_view: Some(&depth),
                    },
                    bindings.bindings(),
                    clearing(&clear_rects(beneath.as_deref())),
                )
                .unwrap();
            if dy != 0 && !first {
                textures.shift(&mut encoder, 0, dy);
            }
            renderer
                .render(
                    &layer_scene.expect("the content was drawn"),
                    &mut resources,
                    &mut encoder,
                    vello_gpu::RenderTarget {
                        view: &textures.layer,
                        depth_view: Some(&textures.layer_depth),
                    },
                    bindings.bindings(),
                    clearing(&clear_rects(layer.as_deref())),
                )
                .unwrap();
            bindings.insert(textures.beneath_id, textures.beneath.clone());
            bindings.insert(textures.layer_id, textures.layer.clone());
            renderer
                .render(
                    &scene,
                    &mut resources,
                    &mut encoder,
                    vello_gpu::RenderTarget {
                        view: &kept.create_view(&Default::default()),
                        depth_view: Some(&depth),
                    },
                    bindings.bindings(),
                    clearing(&clear_rects(window_damage.as_deref())),
                )
                .unwrap();
            handle.queue.submit([encoder.finish()]);
            layers = Some(textures);

            let (expected, got) = (read(&handle, &whole), read(&handle, &kept));
            let worst = expected
                .iter()
                .zip(&got)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            if worst > 3 {
                let (mut x0, mut y0, mut x1, mut y1) = (W, H, 0, 0);
                for (i, (a, b)) in expected.chunks(4).zip(got.chunks(4)).enumerate() {
                    if a.iter().zip(b).any(|(a, b)| a.abs_diff(*b) > 3) {
                        let (x, y) = (i as u32 % W, i as u32 / W);
                        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                    }
                }
                let at = |x: u32, y: u32| {
                    let i = ((y * W + x) * 4) as usize;
                    (&expected[i..i + 4], &got[i..i + 4])
                };
                eprintln!(
                    "differs in {x0},{y0}..{x1},{y1}; at 2,2 {:?}; at 20,20 {:?}; at 35,35 {:?}",
                    at(2, 2),
                    at(20, 20),
                    at(35, 35)
                );
            }
            assert!(
                worst <= 3,
                "frame {frame} (scroll {scroll}): drawn in layers it differs by up to {worst}"
            );
        }
    }
}
