use anyrender::filters::component_transfer::TransferFunction;
use anyrender::filters::composite::CompositeOperator;
use anyrender::filters::{
    EdgeMode, Filter, FilterEffect, FilterId, FilterInput, FilterInputs, FilterSource,
};
use kurbo::Vec2;
use peniko::color::AlphaColor;
use vello_common::filter_effects::FilterPrimitive;

/// The filter as one vello_gpu primitive, or `None` to draw the content unfiltered.
///
/// Vello GPU applies one primitive to the layer's content. A graph of several
/// steps is only taken when it is a drop shadow spelled out step by step (see
/// [`as_drop_shadow`]); anything else is drawn unfiltered, as applying one of
/// its steps to everything is worse than none (a logo whose shadow chain
/// begins with a blur came out entirely blurred).
pub(crate) fn convert_filter(filter: &Filter) -> Option<vello_common::filter_effects::Filter> {
    let primitive = match filter.nodes() {
        [node] if reads_content(&node.inputs) => convert_filter_effect(&node.effect)?,
        _ => as_drop_shadow(filter)?,
    };
    Some(vello_common::filter_effects::Filter::from_primitive(
        primitive,
    ))
}

/// Whether a primitive works on the layer's own pixels (`SourceGraphic`, which a
/// primitive with no input also means), as the one primitive vello_gpu applies does.
fn reads_content(inputs: &FilterInputs) -> bool {
    matches!(
        inputs.primary,
        None | Some(FilterInput::Source(FilterSource::SourceGraphic))
    ) && inputs.secondary.is_none()
}

/// The shadow SVG writes out by hand (`feGaussianBlur` of `SourceAlpha`, `feOffset`,
/// an optional `feComponentTransfer` scaling alpha, `feMerge` of that under
/// `SourceGraphic`), as the drop shadow it is: black at the alpha's scale.
fn as_drop_shadow(filter: &Filter) -> Option<FilterPrimitive> {
    let nodes = filter.nodes();
    let node = |id: FilterId| nodes.get(usize::from(id.0));
    // Pass-throughs that only forward a result (a merge of one input)
    let mut output = node(filter.output())?;
    while let (FilterEffect::Offset(offset), Some(FilterInput::Result(id))) =
        (&output.effect, &output.inputs.primary)
    {
        if *offset != Vec2::ZERO {
            break;
        }
        output = node(*id)?;
    }
    // The content over the shadow
    let FilterEffect::Composite(CompositeOperator::Over) = output.effect else {
        return None;
    };
    let (Some(FilterInput::Source(FilterSource::SourceGraphic)), Some(FilterInput::Result(shadow))) =
        (&output.inputs.primary, &output.inputs.secondary)
    else {
        return None;
    };
    let (mut dx, mut dy, mut alpha) = (0.0, 0.0, 1.0);
    let mut step = node(*shadow)?;
    loop {
        let input = match (&step.effect, &step.inputs.primary) {
            (FilterEffect::Offset(offset), Some(FilterInput::Result(id))) => {
                dx += offset.x as f32;
                dy += offset.y as f32;
                *id
            }
            (FilterEffect::ComponentTransfer(transfer), Some(FilterInput::Result(id))) => {
                let identity =
                    |function: &TransferFunction| matches!(function, TransferFunction::Identity);
                let TransferFunction::Linear(linear) = &transfer.alpha_function else {
                    return None;
                };
                if !(identity(&transfer.red_function)
                    && identity(&transfer.green_function)
                    && identity(&transfer.blue_function)
                    && linear.intercept == 0.0)
                {
                    return None;
                }
                alpha *= linear.slope;
                *id
            }
            (
                FilterEffect::GaussianBlur(blur),
                Some(FilterInput::Source(FilterSource::SourceAlpha)),
            ) if blur.std_deviation_x == blur.std_deviation_y => {
                return Some(FilterPrimitive::DropShadow {
                    dx,
                    dy,
                    std_deviation: blur.std_deviation_x,
                    color: AlphaColor::new([0.0, 0.0, 0.0, alpha.clamp(0.0, 1.0)]),
                    edge_mode: convert_edge_mode(blur.edge_mode),
                });
            }
            _ => return None,
        };
        step = node(input)?;
    }
}

pub(crate) fn convert_filter_effect(effect: &FilterEffect) -> Option<FilterPrimitive> {
    Some(match effect {
        FilterEffect::Flood(color) => FilterPrimitive::Flood { color: *color },
        FilterEffect::GaussianBlur(blur) => FilterPrimitive::GaussianBlur {
            std_deviation_x: blur.std_deviation_x,
            std_deviation_y: blur.std_deviation_y,
            edge_mode: convert_edge_mode(blur.edge_mode),
        },
        // Vello has one standard deviation for both axes.
        FilterEffect::DropShadow(shadow) if shadow.std_deviation_x != shadow.std_deviation_y => {
            return None;
        }
        FilterEffect::DropShadow(shadow) => FilterPrimitive::DropShadow {
            dx: shadow.dx,
            dy: shadow.dy,
            std_deviation: shadow.std_deviation_x,
            color: shadow.color,
            edge_mode: convert_edge_mode(shadow.edge_mode),
        },
        FilterEffect::Offset(offset) => FilterPrimitive::Offset {
            dx: offset.x as f32,
            dy: offset.y as f32,
        },
        FilterEffect::ColorMatrix(_matrix) => return None, //FilterPrimitive::ColorMatrix { matrix: matrix.0 },
        FilterEffect::Blend(_mode) => return None,         //FilterPrimitive::Blend { mode: *mode },
        FilterEffect::ComponentTransfer(_component_transfer_filter) => return None,
        FilterEffect::Composite(_composite_operator) => return None,
        FilterEffect::Morphology(_morphology_filter) => return None,
        FilterEffect::ConvolveMatrix(_convolution_kernel) => return None,
        FilterEffect::Turbulence(_turbulence_filter) => return None,
        FilterEffect::DisplacementMap(_displacement_map_filter) => return None,
        FilterEffect::Image(_external_image_source) => return None,
        FilterEffect::Tile => return None,
        FilterEffect::DiffuseLighting(_diffuse_lighting_filter) => return None,
        FilterEffect::SpecularLighting(_specular_lighting_filter) => return None,
    })
}

fn convert_edge_mode(edge_mode: EdgeMode) -> vello_common::filter_effects::EdgeMode {
    match edge_mode {
        EdgeMode::Duplicate => vello_common::filter_effects::EdgeMode::Duplicate,
        EdgeMode::Wrap => vello_common::filter_effects::EdgeMode::Wrap,
        EdgeMode::Mirror => vello_common::filter_effects::EdgeMode::Mirror,
        EdgeMode::None => vello_common::filter_effects::EdgeMode::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyrender::filters::blur::GaussianBlurFilter;
    use anyrender::filters::component_transfer::{ComponentTransferFilter, LinearTransferFunction};
    use kurbo::Rect;

    fn blur(std_deviation: f32) -> FilterEffect {
        FilterEffect::GaussianBlur(GaussianBlurFilter {
            std_deviation_x: std_deviation,
            std_deviation_y: std_deviation,
            edge_mode: EdgeMode::None,
        })
    }

    fn source(source: FilterSource) -> FilterInputs {
        FilterInputs::single(FilterInput::Source(source))
    }

    fn result(id: FilterId) -> FilterInputs {
        FilterInputs::single(FilterInput::Result(id))
    }

    /// `feGaussianBlur in=SourceAlpha` → `feOffset` → `feComponentTransfer` (alpha) →
    /// `feMerge` of it and `SourceGraphic`, as Greenside's logo writes its shadow.
    fn shadow_chain(blur_input: FilterSource) -> Filter {
        let mut graph = Filter::new(Rect::new(0.0, 0.0, 200.0, 200.0));
        let blurred = graph.add(blur(3.0), source(blur_input));
        let offset = graph.add(FilterEffect::Offset(Vec2::new(2.0, 2.0)), result(blurred));
        let faded = graph.add(
            FilterEffect::ComponentTransfer(ComponentTransferFilter {
                red_function: TransferFunction::Identity,
                green_function: TransferFunction::Identity,
                blue_function: TransferFunction::Identity,
                alpha_function: TransferFunction::Linear(LinearTransferFunction {
                    slope: 0.3,
                    intercept: 0.0,
                }),
            }),
            result(offset),
        );
        graph.add(
            FilterEffect::Composite(CompositeOperator::Over),
            FilterInputs::dual(
                FilterInput::Source(FilterSource::SourceGraphic),
                FilterInput::Result(faded),
            ),
        );
        graph
    }

    #[test]
    fn a_shadow_spelled_out_is_a_drop_shadow() {
        let primitive = as_drop_shadow(&shadow_chain(FilterSource::SourceAlpha));
        let Some(FilterPrimitive::DropShadow {
            dx,
            dy,
            std_deviation,
            color,
            ..
        }) = primitive
        else {
            panic!("not a drop shadow: {primitive:?}");
        };
        assert_eq!((dx, dy, std_deviation), (2.0, 2.0, 3.0));
        assert_eq!(color.components, [0.0, 0.0, 0.0, 0.3]);
        assert!(convert_filter(&shadow_chain(FilterSource::SourceAlpha)).is_some());
    }

    #[test]
    fn a_graph_it_cannot_express_is_drawn_unfiltered() {
        // A blur of the content itself merged over the content is no drop shadow
        assert!(convert_filter(&shadow_chain(FilterSource::SourceGraphic)).is_none());
        // One step that reads the alpha would blur the content if applied to it
        let mut alpha_only = Filter::new(Rect::new(0.0, 0.0, 10.0, 10.0));
        alpha_only.add(blur(2.0), source(FilterSource::SourceAlpha));
        assert!(convert_filter(&alpha_only).is_none());
    }

    #[test]
    fn one_step_on_the_content_is_kept() {
        let mut graph = Filter::new(Rect::new(0.0, 0.0, 10.0, 10.0));
        graph.add(blur(2.0), source(FilterSource::SourceGraphic));
        assert!(convert_filter(&graph).is_some());
    }
}
