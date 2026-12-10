//! 2D drawing abstraction that allows applications/frameworks to support many rendering backends through
//! a unified API.
//!
//! ### Painting a scene
//!
//! The core abstraction in AnyRender is the [`PaintScene`] trait.
//!
//! [`PaintScene`] is a "sink" which accepts drawing commands:
//!
//!   - Applications and libraries draw by pushing commands into a [`PaintScene`]
//!   - Backends execute those commands to produce an output
//!
//! ### Rendering to surface or buffer
//!
//! In addition to PaintScene, there is:
//!
//!   - The [`ImageRenderer`] trait which provides an abstraction for rendering to a `Vec<u8>` RGBA8 buffer.
//!   - The [`WindowRenderer`] trait which provides an abstraction for rendering to a surface/window
//!
//! ### SVG
//!
//! The [anyrender_svg](https://docs.rs/anyrender_svg) crate allows SVGs to be rendered using AnyRender
//!
//! ### WASM support
//!
//! Wgpu adapter/device/surface initialization is fundamentally async on the web. To avoid
//! deadlocking the JS event loop, [`WindowRenderer::resume`] takes an `on_ready` callback:
//! GPU backends spawn the init on `wasm_bindgen_futures::spawn_local` and invoke the callback
//! once the surface is live. The embedder then calls [`WindowRenderer::complete_resume`] to
//! transition the renderer to the active state. On native targets the same code path runs
//! inline (`pollster::block_on` on the GPU backends), so callers see no behavioural difference.
//!
//! ### Backends
//!
//! Currently existing backends are:
//!
//! - [anyrender_vello_gpu](https://docs.rs/anyrender_vello_gpu) which draws using [vello_gpu](https://docs.rs/vello_gpu)
//! - [anyrender_vello_cpu](https://docs.rs/anyrender_vello_cpu) which draws using [vello_cpu](https://docs.rs/vello_cpu)
//! - [anyrender_vello](https://docs.rs/anyrender_vello) which draws using [vello](https://docs.rs/vello)
//! - [anyrender_skia](https://crates.io/crates/anyrender_skia) which draws using Skia (via the [skia-safe](https://github.com/rust-skia/rust-skia) crate)

#![allow(clippy::collapsible_if)]

use kurbo::{Affine, Rect, Shape, Stroke, Vec2};
use peniko::{BlendMode, Color, Fill, FontData, ImageBrushRef, StyleRef};
use std::{any::Any, sync::Arc};

pub mod filters;
pub use filters::Filter;
pub mod wasm_send_sync;
pub use wasm_send_sync::*;
pub mod types;
pub use types::*;
mod shapes;
pub use shapes::*;
mod box_shadow;
pub use box_shadow::*;
mod null_backend;
pub use null_backend::*;
pub mod recording;
pub use recording::Scene;
mod pattern;
pub use pattern::*;

mod resource_id;
pub use resource_id::ResourceId;

#[cfg(feature = "serde")]
mod svg_path_parser;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum RegisterResourceErrorKind {
    /// The `RenderContext` you tried to register the resource with does not support the kind of resource
    UnsupportedResourceKind,
    /// Some other kind of error occured
    Other,
    /// This backend has not implemented resource registration
    Unimplemented,
    /// The `RenderContext` you tried to register the resource is not currently active
    NotActive,
}

#[derive(Debug, Clone)]
pub struct RegisterResourceError {
    /// The kind of error that occurred when registering the resource
    pub kind: RegisterResourceErrorKind,
    /// An optional detailed error message
    pub message: Option<String>,
}

impl From<RegisterResourceErrorKind> for RegisterResourceError {
    fn from(kind: RegisterResourceErrorKind) -> Self {
        Self {
            kind,
            message: None,
        }
    }
}

pub trait RenderContext {
    fn try_register_custom_resource(
        &mut self,
        resource: Box<dyn Any>,
    ) -> Result<ResourceId, RegisterResourceError> {
        let _ = resource;
        Err(RegisterResourceErrorKind::Unimplemented.into())
    }
    fn unregister_resource(&mut self, resource_id: ResourceId) {
        let _ = resource_id;
    }

    /// Render `scene` once into a texture of its own, `width` by `height` device pixels
    /// from its origin, transparent where it draws nothing, and register it as a resource
    /// that a [`Paint::Resource`] brush draws.
    ///
    /// Drawing the texture again costs one textured fill, where replaying the scene costs
    /// every command in it again: for content that moves or fades but does not change (a
    /// view transition's snapshots). `None` where the renderer cannot; draw the scene
    /// itself then. Unregister the resource when done with it.
    fn render_to_resource(
        &mut self,
        scene: &recording::Scene,
        width: u32,
        height: u32,
    ) -> Option<ResourceId> {
        let _ = (scene, width, height);
        None
    }

    /// Return a type-erased context type that is passed to custom widgets
    /// in order to enable them to render renderer-specific content
    fn renderer_specific_context(&self) -> Option<Box<dyn Any>> {
        None
    }
}

/// Abstraction for rendering a scene to a window
pub trait WindowRenderer: RenderContext {
    type ScenePainter<'a>: PaintScene
    where
        Self: 'a;

    /// Begin resuming the renderer. `on_ready` fires when initialization completes —
    /// synchronously inside `resume` on native, asynchronously (via
    /// `wasm_bindgen_futures::spawn_local`) on `wasm32-unknown-unknown`. After it
    /// fires, the embedder must call [`complete_resume`](Self::complete_resume) to
    /// transition the renderer to the active state. Backends that are polled
    /// instead don't call `on_ready`; see [`is_pending`](Self::is_pending).
    fn resume<F: FnOnce() + 'static>(
        &mut self,
        window: Arc<dyn WindowHandle>,
        width: u32,
        height: u32,
        on_ready: F,
    );

    /// Finalize a previously-initiated resume. Returns `true` once the renderer is
    /// active and ready to render. Idempotent on already-active renderers; returns
    /// `false` if a pending init has not yet produced a result.
    ///
    /// Backends whose `resume` finishes synchronously inline should return `true`
    /// directly. There is intentionally no default: forgetting to override this on
    /// an async-init backend would silently no-op rendering.
    fn complete_resume(&mut self) -> bool;

    fn suspend(&mut self);
    fn is_active(&self) -> bool;

    /// Returns `true` while a resume is in flight (after `resume` but before
    /// `complete_resume` has succeeded). Defaults to `false` for backends with
    /// synchronous initialization.
    ///
    /// Some backends (e.g. WebGL, whose shaders compile in the background) do
    /// their remaining setup inside `complete_resume` and don't call `on_ready`.
    /// While this returns `true`, the embedder should keep calling
    /// `complete_resume` (e.g. once per redraw) until it returns `true`.
    fn is_pending(&self) -> bool {
        false
    }

    /// Whether this renderer draws the backdrop filters of layers
    /// ([`PaintScene::push_layer`]'s `backdrop_filter`). One that ignores them has nothing
    /// to draw again inside a filtered layer when what is behind it changes.
    fn draws_backdrop_filters(&self) -> bool {
        false
    }

    fn set_size(&mut self, width: u32, height: u32);
    fn render<F: FnOnce(&mut Self::ScenePainter<'_>)>(&mut self, draw_fn: F);

    /// Like [`render`](Self::render), when only `damage` (rectangles in physical pixels of
    /// the window, which may overlap) changed since the last frame this renderer drew, or
    /// everything with `None`.
    ///
    /// `draw_fn` is told what it has to paint: `Some` rectangles when the renderer kept the
    /// last frame and will draw the scene over it with only those cleared, or `None` when
    /// it needs the whole frame. With rectangles, the renderer keeps what the scene draws
    /// to them (the scene need not clip), and the scene can leave out what lies wholly
    /// outside them. The default keeps nothing.
    fn render_damaged<F: FnOnce(&mut Self::ScenePainter<'_>, Option<&[kurbo::Rect]>)>(
        &mut self,
        damage: Option<&[kurbo::Rect]>,
        draw_fn: F,
    ) {
        let _ = damage;
        self.render(|painter| draw_fn(painter, None));
    }

    /// Before the next [`render_damaged`](Self::render_damaged), move what the kept frame
    /// shows inside `rect` (physical pixels of the window) by `dx` and `dy` whole pixels,
    /// within `rect`: a scroll, whose content would otherwise be painted again whole. What
    /// the move uncovers is left undefined; the caller damages it. Returns whether it
    /// will happen: without a kept frame there is nothing to move, and the caller must
    /// damage `rect` instead. The default keeps nothing.
    fn shift_kept(&mut self, rect: kurbo::Rect, dx: i32, dy: i32) -> bool {
        let _ = (rect, dx, dy);
        false
    }

    /// Whether this renderer draws frames in layers ([`render_layered`](Self::render_layered)).
    fn draws_layers(&self) -> bool {
        false
    }

    /// Draw a frame in layers: one scroller's content in a layer of its own, kept from
    /// frame to frame, which a scroll moves without painting it again, and composited over
    /// what is beneath it. `draw_fn` paints the whole scene, marking where the scroller's
    /// content begins and ends ([`PaintScene::begin_layer_content`]); it is told what it
    /// has to paint, in physical pixels of the window (`None` for everything), as in
    /// [`render_damaged`](Self::render_damaged). Returns `false`, having drawn nothing,
    /// where the renderer does not draw layers: the caller draws the frame another way.
    ///
    /// The frame drawn is the one the scene would draw on its own, whenever what is beneath
    /// the content reaches it only through the content's transparency: nothing between them
    /// blends with it, filters it or masks it.
    fn render_layered<F: FnOnce(&mut Self::ScenePainter<'_>, Option<&[kurbo::Rect]>)>(
        &mut self,
        frame: &LayeredFrame<'_>,
        draw_fn: F,
    ) -> bool {
        let _ = (frame, draw_fn);
        false
    }
}

/// A frame drawn in layers (see [`WindowRenderer::render_layered`]). Rectangles are in
/// whole physical pixels; `None` damage is all of it.
#[derive(Clone, Copy, Debug)]
pub struct LayeredFrame<'a> {
    /// Where the scroller's content shows, in the window: its scrollport, cut to what clips it.
    pub port: kurbo::Rect,
    /// How far the content moved since the last frame drawn in layers (a scroll).
    pub shift: (i32, i32),
    /// The layer starts afresh (a new scroller, or a port moved or resized): everything in
    /// it and beneath it is drawn.
    pub reset: bool,
    /// What changed beneath the content, in the window.
    pub beneath: Option<&'a [kurbo::Rect]>,
    /// What changed in the content after the move, from the port's top left.
    pub layer: Option<&'a [kurbo::Rect]>,
    /// What changed in the window: everything above, and what is drawn over the content.
    pub window: Option<&'a [kurbo::Rect]>,
    /// What the scene has to paint, in the window: what changed beneath, the layer's
    /// damage there, and what is drawn over the port where the window composites it again
    /// (the rest of the port is the two textures). `None` for everything.
    pub paint: Option<&'a [kurbo::Rect]>,
}

/// Abstraction for rendering a scene to an image buffer.
///
/// Buffers hold RGBA8 pixels. Whether they are premultiplied depends on the backend:
/// `anyrender_vello_cpu`, `anyrender_skia` and `anyrender_tiny_skia` write premultiplied alpha,
/// while `anyrender_vello` writes unpremultiplied alpha.
pub trait ImageRenderer: RenderContext {
    type ScenePainter<'a>: PaintScene
    where
        Self: 'a;
    fn new(width: u32, height: u32) -> Self;
    fn resize(&mut self, width: u32, height: u32);
    fn reset(&mut self);
    fn render_to_vec<F: FnOnce(&mut Self::ScenePainter<'_>)>(
        &mut self,
        draw_fn: F,
        vec: &mut Vec<u8>,
    );
    fn render<F: FnOnce(&mut Self::ScenePainter<'_>)>(&mut self, draw_fn: F, buffer: &mut [u8]);
}

/// Draw a scene to a buffer using an `ImageRenderer`
pub fn render_to_buffer<R: ImageRenderer, F: FnOnce(&mut R::ScenePainter<'_>)>(
    draw_fn: F,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity((width * height * 4) as usize);
    let mut renderer = R::new(width, height);
    renderer.render_to_vec(draw_fn, &mut buf);

    buf
}

/// Abstraction for drawing a 2D scene
pub trait PaintScene: RenderContext {
    /// Removes all content from the scene
    fn reset(&mut self);

    /// Pushes a new layer clipped by the specified shape and composed with previous layers using the specified blend mode.
    /// The fill rule determines which parts of the clip shape are inside the clipping region.
    /// Every drawing command after this call will be clipped by the shape until the layer is popped.
    /// However, the transforms are not saved or modified by the layer stack.
    #[allow(clippy::too_many_arguments)]
    fn push_layer(
        &mut self,
        fill: Fill,
        blend: impl Into<BlendMode>,
        alpha: f32,
        transform: Affine,
        clip: &impl Shape,
        filter: Option<Arc<Filter>>,
        backdrop_filter: Option<Arc<Filter>>,
    );

    /// Pushes a new clip layer clipped by the specified shape.
    /// The fill rule determines which parts of the clip shape are inside the clipping region.
    /// Every drawing command after this call will be clipped by the shape until the layer is popped.
    /// However, the transforms are not saved or modified by the layer stack.
    fn push_clip_layer(&mut self, fill: Fill, transform: Affine, clip: &impl Shape);

    /// Pushes a new mask layer clipped by the specified shape.
    /// Content drawn until the layer is popped is used as a mask for the content drawn before it
    /// in the enclosing layer, converted to a mask according to `mode`. Everything outside of the
    /// clip shape counts as fully masked, so content of the enclosing layer outside of it is removed.
    /// However, the transforms are not saved or modified by the layer stack.
    fn push_mask_layer(&mut self, fill: Fill, mode: MaskMode, transform: Affine, clip: &impl Shape);

    /// Pops the current layer.
    fn pop_layer(&mut self);

    /// Strokes a shape using the specified style and brush.
    fn stroke<'a>(
        &mut self,
        style: &Stroke,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        anti_aliasing: AntiAliasing,
    );

    /// Fills a shape using the specified style and brush.
    fn fill<'a>(
        &mut self,
        style: Fill,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        anti_aliasing: AntiAliasing,
    );

    /// Draws a run of glyphs.
    ///
    /// `glyph_transform` acts on each sized glyph in y-down space, relative to its own origin,
    /// before placement at its run position. `transform` acts on the positioned run.
    #[allow(clippy::too_many_arguments)]
    fn draw_glyphs<'a, 's: 'a>(
        &'s mut self,
        font: &'a FontData,
        font_size: f32,
        hint: bool,
        normalized_coords: &'a [NormalizedCoord],
        embolden: kurbo::Vec2,
        style: impl Into<StyleRef<'a>>,
        brush: impl Into<PaintRef<'a>>,
        brush_alpha: f32,
        transform: Affine,
        glyph_transform: Option<Affine>,
        glyphs: impl Iterator<Item = Glyph> + Clone,
        anti_aliasing: AntiAliasing,
    );

    /// Draw a box shadow cast by `box_shape`, as specified by CSS `box-shadow`.
    ///
    /// The shape of the shadow is `box_shape` grown by `spread` (or for an inset shadow, shrunk by
    /// `spread`), with its corner radii adjusted as specified by CSS (see
    /// [`NonUniformRoundedRect::spread`]), and translated by `offset`. It is then blurred by a
    /// gaussian filter with a standard deviation of `std_dev`. A CSS blur radius `b` corresponds
    /// to a `std_dev` of `b / 2`.
    ///
    /// `kind` determines where the shadow is painted: see [`BoxShadowKind`]. Everything is
    /// transformed by `transform`.
    #[allow(clippy::too_many_arguments)]
    fn draw_box_shadow(
        &mut self,
        transform: Affine,
        box_shape: &NonUniformRoundedRect,
        offset: Vec2,
        spread: f64,
        std_dev: f64,
        color: Color,
        kind: BoxShadowKind,
    );

    // --- Provided methods

    /// Marks where the content of a layered frame's scroller begins: what is drawn from
    /// here to [`end_layer_content`](Self::end_layer_content) goes into the scroller's
    /// layer (see [`WindowRenderer::render_layered`]), what came before beneath it, and
    /// what comes after over it. A painter that passes its commands on to another must pass
    /// these on too. The default does nothing: a frame not drawn in layers ignores them.
    fn begin_layer_content(&mut self) {}

    /// Marks where the content of a layered frame's scroller ends (see
    /// [`begin_layer_content`](Self::begin_layer_content)).
    fn end_layer_content(&mut self) {}

    /// Append a recorded Scene Fragment to the current scene
    fn append_scene(&mut self, scene: Scene, scene_transform: Affine) {
        scene.replay(self, scene_transform);
    }

    /// Utility method to draw an image at it's natural size. For more advanced image drawing use the `fill` method
    fn draw_image(&mut self, image: ImageBrushRef, transform: Affine) {
        self.fill(
            Fill::NonZero,
            transform,
            image,
            None,
            &Rect::new(
                0.0,
                0.0,
                image.image.width as f64,
                image.image.height as f64,
            ),
            AntiAliasing::Enabled,
        );
    }
}
