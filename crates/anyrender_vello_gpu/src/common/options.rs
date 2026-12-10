use peniko::Color;
use vello_gpu::RenderSettings;
use wgpu::{Features, Limits};

#[derive(Clone)]
#[non_exhaustive]
pub struct VelloGpuRendererOptions {
    pub features: Option<Features>,
    pub limits: Option<Limits>,
    pub render_settings: RenderSettings,
    pub base_color: Color,
    /// Alpha mode used when compositing the window surface.
    pub composite_alpha_mode: anyrender::CompositeAlphaMode,
    /// Maximum number of frames the presentation engine may queue ahead of the
    /// display. Each queued frame requires a window-sized swapchain surface, so
    /// lower values reduce memory usage and input latency at the cost of less
    /// buffering to absorb slow frames.
    pub desired_maximum_frame_latency: u32,
    /// Whether to cache rasterized glyphs in Vello's glyph atlas.
    ///
    /// Defaults to `false`.
    ///
    /// Note: Vello considers atlas-backed glyph caching experimental.
    pub glyph_caching: bool,
    /// Whether to keep each frame, so that the next one can draw only what changed
    /// ([`WindowRenderer::render_damaged`](anyrender::WindowRenderer::render_damaged)).
    /// Frames are then drawn to a texture of their own and copied to the window.
    ///
    /// Defaults to `false`. Not on Apple platforms, which draw straight to the window.
    pub keep_frames: bool,
    /// Whether to draw frames in layers when asked
    /// ([`WindowRenderer::render_layered`](anyrender::WindowRenderer::render_layered)): a
    /// scroller's content in a texture of its own, moved by a scroll. Needs `keep_frames`.
    ///
    /// Defaults to `false`: measured on a phone (2026-12-09), composing the two textures
    /// through Vello's image fills cost more than it saved.
    pub layers: bool,
    /// A directory to keep the GPU driver's compiled pipelines in between runs (Vulkan
    /// only), so that a start after the first skips compiling them: on an old Mali that
    /// took over a second with the window black.
    ///
    /// Defaults to `None`, compiling them on every start.
    pub pipeline_cache_dir: Option<std::path::PathBuf>,
}

impl Default for VelloGpuRendererOptions {
    fn default() -> Self {
        Self {
            features: None,
            limits: None,
            render_settings: RenderSettings::default(),
            base_color: Color::WHITE,
            composite_alpha_mode: anyrender::CompositeAlphaMode::Auto,
            desired_maximum_frame_latency: 1,
            glyph_caching: false,
            keep_frames: false,
            layers: false,
            pipeline_cache_dir: None,
        }
    }
}

impl VelloGpuRendererOptions {
    pub fn new() -> Self {
        // Within default of RenderSettings there are calls to non const methods so no const for new
        Self::default()
    }

    pub fn features(self, features: Features) -> Self {
        Self {
            features: Some(features),
            ..self
        }
    }

    pub fn limits(self, limits: Limits) -> Self {
        Self {
            limits: Some(limits),
            ..self
        }
    }

    pub fn render_settings(self, render_settings: RenderSettings) -> Self {
        Self {
            render_settings,
            ..self
        }
    }

    pub fn base_color(self, base_color: Color) -> Self {
        Self { base_color, ..self }
    }

    pub fn composite_alpha_mode(self, composite_alpha_mode: anyrender::CompositeAlphaMode) -> Self {
        Self {
            composite_alpha_mode,
            ..self
        }
    }

    pub fn desired_maximum_frame_latency(self, desired_maximum_frame_latency: u32) -> Self {
        Self {
            desired_maximum_frame_latency,
            ..self
        }
    }

    /// Enable or disable caching of rasterized glyphs in Vello's glyph atlas.
    ///
    /// Defaults to `false`.
    ///
    /// Note: Vello considers atlas-backed glyph caching experimental.
    pub fn glyph_caching(self, glyph_caching: bool) -> Self {
        Self {
            glyph_caching,
            ..self
        }
    }

    pub fn keep_frames(self, keep_frames: bool) -> Self {
        Self {
            keep_frames,
            ..self
        }
    }

    pub fn layers(self, layers: bool) -> Self {
        Self { layers, ..self }
    }

    pub fn pipeline_cache_dir(self, pipeline_cache_dir: impl Into<std::path::PathBuf>) -> Self {
        Self {
            pipeline_cache_dir: Some(pipeline_cache_dir.into()),
            ..self
        }
    }
}

impl From<anyrender::RendererConfig> for VelloGpuRendererOptions {
    fn from(config: anyrender::RendererConfig) -> Self {
        Self {
            base_color: config.base_color.unwrap_or(Color::WHITE),
            composite_alpha_mode: config.composite_alpha_mode.unwrap_or_default(),
            ..Default::default()
        }
    }
}
