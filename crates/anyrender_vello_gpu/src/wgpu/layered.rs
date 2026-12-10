//! A frame drawn in layers (`WindowRenderer::render_layered`): one scroller's content in a
//! texture of its own, kept from frame to frame, over a texture of what is beneath it.
//!
//! The painter is handed one scene, the whole frame, with the scroller's content marked
//! (`PaintScene::begin_layer_content` and `end_layer_content`). It routes what comes before
//! the content into the *beneath* scene, the content into the *layer* scene (moved to the
//! port's top left), and what comes after into the *window* scene, which starts by drawing
//! the beneath texture and then the layer's at the port. Clips and effects open when the
//! content begins are closed in the beneath scene and opened again in the window scene
//! around the layer's image, so the layer is clipped as the content would have been.

use anyrender::{PaintRef, PaintScene, ResourceId};
use kurbo::{Affine, BezPath, Rect};
use peniko::ImageBrush;
use peniko::{BlendMode, Fill};
use std::sync::Arc;

use super::scene::VelloGpuScenePainter;

/// Which scene the painter is drawing into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Beneath,
    Layer,
    Window,
}

/// A layer pushed while drawing beneath the content, to push again around the layer.
#[derive(Clone)]
pub(crate) enum OpenLayer {
    Layer {
        fill: Fill,
        blend: BlendMode,
        alpha: f32,
        transform: Affine,
        clip: BezPath,
        filter: Option<Arc<anyrender::Filter>>,
        backdrop_filter: Option<Arc<anyrender::Filter>>,
    },
    Clip {
        fill: Fill,
        transform: Affine,
        clip: BezPath,
    },
    Mask {
        fill: Fill,
        mode: anyrender::MaskMode,
        transform: Affine,
        clip: BezPath,
    },
}

/// The routing of a frame drawn in layers.
pub(crate) struct Routing {
    pub(crate) phase: Phase,
    /// The layers open beneath the content, outermost first (only while drawing beneath)
    pub(crate) open: Vec<OpenLayer>,
    /// The scenes not being drawn into: first the layer's (port-sized) and the window's
    /// to come, then, once drawn, the beneath and layer scenes.
    pub(crate) waiting: Vec<vello_gpu::Scene>,
    /// The beneath scene once finished, then the layer scene
    pub(crate) beneath: Option<vello_gpu::Scene>,
    pub(crate) layer: Option<vello_gpu::Scene>,
    /// Where the layer shows in the window, in whole pixels
    pub(crate) port: Rect,
    pub(crate) window: Rect,
    pub(crate) beneath_image: ResourceId,
    pub(crate) layer_image: ResourceId,
    /// What each scene draws: `None` for all of it
    pub(crate) beneath_damage: Option<Vec<Rect>>,
    pub(crate) layer_damage: Option<Vec<Rect>>,
    pub(crate) window_damage: Option<Vec<Rect>>,
    /// The base color the beneath texture starts from, where it has one
    pub(crate) base_color: Option<peniko::Color>,
}

/// A clip to the union of `rects`, as one path.
fn rects_path(rects: &[Rect]) -> BezPath {
    let mut path = BezPath::new();
    for rect in rects {
        path.extend(kurbo::Shape::path_elements(rect, 0.1));
    }
    path
}

impl VelloGpuScenePainter<'_> {
    /// Start routing a frame drawn in layers: the painter draws beneath the content first.
    pub(crate) fn start_routing(&mut self, routing: Routing) {
        self.routing = Some(routing);
        let routing = self.routing.as_ref().unwrap();
        let damage = routing.beneath_damage.clone();
        let base = routing.base_color;
        let window = routing.window;
        if let Some(rects) = &damage {
            self.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &rects_path(rects));
        }
        if let Some(color) = base {
            for rect in damage.as_deref().unwrap_or(std::slice::from_ref(&window)) {
                self.fill(
                    Fill::NonZero,
                    Affine::IDENTITY,
                    color,
                    None,
                    rect,
                    anyrender::AntiAliasing::Enabled,
                );
            }
        }
        // Layers from here on are the page's: recorded, to open again around the layer
        self.routing.as_mut().unwrap().open.clear();
    }

    /// Note a layer pushed (`kind`), while drawing beneath the content.
    pub(crate) fn note_push(&mut self, layer: impl FnOnce() -> OpenLayer) {
        if let Some(routing) = &mut self.routing
            && routing.phase == Phase::Beneath
        {
            routing.open.push(layer());
        }
    }

    /// Note a layer popped, while drawing beneath the content.
    pub(crate) fn note_pop(&mut self) {
        if let Some(routing) = &mut self.routing
            && routing.phase == Phase::Beneath
        {
            routing.open.pop();
        }
    }

    fn pop_all(&mut self) {
        while !self.layer_stack.is_empty() {
            self.pop_layer();
        }
    }

    pub(crate) fn begin_routed_content(&mut self) {
        let Some(routing) = &mut self.routing else {
            return;
        };
        if routing.phase != Phase::Beneath {
            return;
        }
        let open = std::mem::take(&mut routing.open);
        // Close the beneath scene: the page's layers, then its damage clip
        self.pop_all();
        let routing = self.routing.as_mut().unwrap();
        routing.phase = Phase::Layer;
        routing.open = open;
        let mut layer = routing.waiting.remove(0);
        std::mem::swap(self.scene, &mut layer);
        routing.beneath = Some(layer);
        let port = routing.port;
        let damage = routing.layer_damage.clone();
        self.origin = Affine::translate((-port.x0, -port.y0));
        if let Some(rects) = &damage {
            // In the layer's own pixels: the origin's move undone
            self.push_clip_layer(
                Fill::NonZero,
                Affine::translate((port.x0, port.y0)),
                &rects_path(rects),
            );
        }
    }

    pub(crate) fn end_routed_content(&mut self) {
        let Some(routing) = &self.routing else {
            return;
        };
        if routing.phase != Phase::Layer {
            return;
        }
        self.pop_all();
        self.origin = Affine::IDENTITY;
        let routing = self.routing.as_mut().unwrap();
        routing.phase = Phase::Window;
        let mut window = routing.waiting.remove(0);
        std::mem::swap(self.scene, &mut window);
        routing.layer = Some(window);
        self.start_window_scene(true);
    }

    /// Start the window scene: its damage clip, the beneath texture, and (when the
    /// content was drawn) the layer inside the layers open around it.
    fn start_window_scene(&mut self, with_layer: bool) {
        let routing = self.routing.as_ref().unwrap();
        let damage = routing.window_damage.clone();
        let window = routing.window;
        let port = routing.port;
        let (beneath, layer) = (routing.beneath_image, routing.layer_image);
        let open = routing.open.clone();
        if let Some(rects) = &damage {
            self.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &rects_path(rects));
        }
        let image = |id| {
            PaintRef::Resource(ImageBrush {
                image: id,
                sampler: Default::default(),
            })
        };
        self.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            image(beneath),
            None,
            &window,
            anyrender::AntiAliasing::Enabled,
        );
        if !with_layer {
            return;
        }
        for layer in &open {
            match layer {
                OpenLayer::Layer {
                    fill,
                    blend,
                    alpha,
                    transform,
                    clip,
                    filter,
                    backdrop_filter,
                } => self.push_layer(
                    *fill,
                    *blend,
                    *alpha,
                    *transform,
                    clip,
                    filter.clone(),
                    backdrop_filter.clone(),
                ),
                OpenLayer::Clip {
                    fill,
                    transform,
                    clip,
                } => self.push_clip_layer(*fill, *transform, clip),
                OpenLayer::Mask {
                    fill,
                    mode,
                    transform,
                    clip,
                } => self.push_mask_layer(*fill, *mode, *transform, clip),
            }
        }
        self.fill(
            Fill::NonZero,
            Affine::translate((port.x0, port.y0)),
            image(layer),
            None,
            &Rect::new(0.0, 0.0, port.width(), port.height()),
            anyrender::AntiAliasing::Enabled,
        );
    }

    /// Finish routing: the painter's scene is the window's, and the beneath and layer
    /// scenes are returned (the layer's `None` when the content was not drawn this frame,
    /// which leaves the layer as it was).
    pub(crate) fn finish_routing(
        &mut self,
    ) -> Option<(vello_gpu::Scene, Option<vello_gpu::Scene>)> {
        let phase = self.routing.as_ref()?.phase;
        match phase {
            Phase::Beneath => {
                // The scroller was not drawn: the window is the beneath texture there
                self.pop_all();
                let routing = self.routing.as_mut().unwrap();
                routing.waiting.remove(0);
                let mut window = routing.waiting.remove(0);
                std::mem::swap(self.scene, &mut window);
                routing.beneath = Some(window);
                routing.phase = Phase::Window;
                self.start_window_scene(false);
                self.pop_all();
            }
            Phase::Layer => {
                self.end_routed_content();
                self.pop_all();
            }
            Phase::Window => self.pop_all(),
        }
        let routing = self.routing.take()?;
        Some((routing.beneath?, routing.layer))
    }
}
