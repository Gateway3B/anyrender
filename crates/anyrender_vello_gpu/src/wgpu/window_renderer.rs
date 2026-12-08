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
    /// Where a shift copies the region through: a texture cannot be copied onto an
    /// overlapping part of itself.
    shift_scratch: Option<wgpu::Texture>,
    /// Small textures a kept frame's damage is drawn into before it is copied into the
    /// target (see `draw_patches`), reused from frame to frame.
    patches: Vec<wgpu::Texture>,
    #[cfg(feature = "log_frame_times")]
    gpu_timer: Option<super::gpu_timer::GpuTimer>,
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
                    shift_scratch: None,
                    patches: Vec::new(),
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
                active.shift_scratch = None;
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
        let RenderState::Active(state) = &mut self.render_state else {
            return;
        };

        let render_surface = &mut state.render_surface;
        let (width, height) = (render_surface.config.width, render_surface.config.height);
        // Draw only the damage when the last frame is still in the target, in whole pixels.
        let kept = self.config.keep_frames && state.frame_kept;
        let window = kurbo::Rect::new(0.0, 0.0, width as f64, height as f64);
        let damage: Option<Vec<kurbo::Rect>> = damage.filter(|_| kept).map(|rects| {
            rects
                .iter()
                .map(|rect| rect.expand().intersect(window))
                .filter(|rect| rect.width() > 0.0 && rect.height() > 0.0)
                .collect()
        });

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
        };
        // A kept frame's damage is drawn into small textures (patches) and copied into
        // place: a render pass over the whole target loads and stores all of it (on a tiled
        // GPU, the whole screen's memory), however little it draws. The copies keep the
        // scene to the damage; drawn into the target instead, it is clipped to it.
        // Measuring: `no-patch` in the paint-skip list draws into the target.
        #[cfg(feature = "log_frame_times")]
        let patches_on = !paint_skip_lists("no-patch");
        #[cfg(not(feature = "log_frame_times"))]
        let patches_on = true;
        let patches = damage
            .as_deref()
            .filter(|_| patches_on)
            .and_then(|rects| plan_patches(rects, width, height));
        let clipped = match (&damage, &patches) {
            (Some(rects), None) => {
                clip_to_damage(&mut scene_painter, rects);
                true
            }
            _ => false,
        };
        if self.config.base_color != Color::TRANSPARENT {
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
        draw_fn(&mut scene_painter, damage.as_deref());
        if clipped {
            scene_painter.pop_layer();
        }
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
        if let Some((rect, dx, dy)) = state.pending_shift.take()
            && kept
        {
            shift_texture(
                render_surface.device(),
                &mut encoder,
                texture_view.texture(),
                &mut state.shift_scratch,
                rect,
                dx,
                dy,
            );
        }
        #[cfg(feature = "log_frame_times")]
        if let Some(gpu_timer) = &mut state.gpu_timer {
            gpu_timer.shifted(&mut encoder);
        }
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
        render_surface.queue().submit([encoder.finish()]);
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

/// Move what `target` shows inside `rect` by (`dx`, `dy`) pixels, within `rect`, through
/// `scratch` (made, or made again, to match `target`).
fn shift_texture(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::Texture,
    scratch: &mut Option<wgpu::Texture>,
    rect: kurbo::Rect,
    dx: i32,
    dy: i32,
) {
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
        return;
    }
    let fits = scratch.as_ref().is_some_and(|scratch| {
        scratch.width() == target.width()
            && scratch.height() == target.height()
            && scratch.format() == target.format()
    });
    if !fits {
        *scratch = Some(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Scroll shift"),
            size: target.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target.format(),
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }));
    }
    let scratch = scratch.as_ref().expect("made above");
    let extent = wgpu::Extent3d {
        width: (sx1 - sx0) as u32,
        height: (sy1 - sy0) as u32,
        depth_or_array_layers: 1,
    };
    let at = |texture, x: i64, y: i64| wgpu::TexelCopyTextureInfo {
        texture,
        mip_level: 0,
        origin: wgpu::Origin3d {
            x: x as u32,
            y: y as u32,
            z: 0,
        },
        aspect: wgpu::TextureAspect::All,
    };
    encoder.copy_texture_to_texture(at(target, sx0, sy0), at(scratch, sx0, sy0), extent);
    encoder.copy_texture_to_texture(
        at(scratch, sx0, sy0),
        at(target, sx0 + dx, sy0 + dy),
        extent,
    );
}

/// The patches to draw `damage` (whole pixels, inside a `width` by `height` target) in:
/// rectangles near each other share one (see `group_damage`). `None` when they would cover
/// so much of the target that drawing into it costs no more.
fn plan_patches(damage: &[kurbo::Rect], width: u32, height: u32) -> Option<Vec<DamageGroup>> {
    let groups = group_damage(damage);
    let area: f64 = groups.iter().map(|(bounds, _)| bounds.area()).sum();
    (area <= width as f64 * height as f64 * 0.5).then_some(groups)
}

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
    /// Patch sizes round up to this, so that a strip a few pixels taller or shorter than
    /// the last frame's reuses its texture.
    const STEP: u32 = 16;
    /// Patches start on vello's grid of 4 by 4 pixel tiles, so that no tile is split
    /// between two of them.
    const TILE: u32 = 4;
    let mut used = vec![false; pool.len()];
    for (bounds, rects) in groups {
        let x0 = bounds.x0 as u32 / TILE * TILE;
        let y0 = bounds.y0 as u32 / TILE * TILE;
        let width = (bounds.x1 as u32 - x0).div_ceil(STEP) * STEP;
        let height = (bounds.y1 as u32 - y0).div_ceil(STEP) * STEP;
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
#[cfg(feature = "log_frame_times")]
fn paint_skip_lists(kind: &str) -> bool {
    let list = std::env::var("BLITZ_PAINT_SKIP").ok().or_else(|| {
        let package = std::fs::read_to_string("/proc/self/cmdline").ok()?;
        let package = package.trim_end_matches('\0');
        std::fs::read_to_string(format!("/data/data/{package}/files/paint-skip")).ok()
    });
    list.is_some_and(|list| list.split_whitespace().any(|item| item == kind))
}
