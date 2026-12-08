#![cfg(not(target_arch = "wasm32"))]
//! A scene drawn into a small target with an offset (`RenderOptions::offset`) matches the
//! same part of the scene drawn whole: the renderer draws a kept frame's damage that way.

use anyrender::{AntiAliasing, PaintScene};
use anyrender_vello_gpu::{ExternalTextures, ImageCache, ImageManager, VelloGpuScenePainter};
use kurbo::{Affine, Circle, Rect, RoundedRect, Stroke};
use peniko::{Color, Fill};
use vello_gpu::{RenderOptions, RenderTarget, RenderTargetConfig, Renderer, Resources, Scene};
use wgpu_context::{BufferRenderer, BufferRendererConfig, DeviceHandle};

const WIDTH: u32 = 600;
const HEIGHT: u32 = 200;

fn draw(kind: &str, painter: &mut impl PaintScene) {
    let aa = AntiAliasing::Enabled;
    for i in 0..6 {
        let y = 10.3 + i as f64 * 31.7;
        let row = Rect::new(20.4, y, 570.6, y + 25.2);
        match kind {
            "rect" => painter.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::WHITE,
                None,
                &row,
                aa,
            ),
            "rounded" => painter.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::WHITE,
                None,
                &RoundedRect::from_rect(row, 6.5),
                aa,
            ),
            "shadow" => painter.draw_box_shadow(
                Affine::IDENTITY,
                &RoundedRect::from_rect(row, 6.5).into(),
                kurbo::Vec2::new(0.0, 2.0),
                0.0,
                4.0,
                Color::from_rgba8(0, 0, 0, 120),
                anyrender::BoxShadowKind::Outset,
            ),
            "stroke" => painter.stroke(
                &Stroke::new(1.5),
                Affine::IDENTITY,
                Color::WHITE,
                None,
                &row,
                aa,
            ),
            "layer" => {
                painter.push_layer(
                    Fill::NonZero,
                    peniko::Mix::Normal,
                    0.8,
                    Affine::IDENTITY,
                    &Rect::new(0.0, 0.0, 600.0, 200.0),
                    None,
                    None,
                );
                painter.draw_box_shadow(
                    Affine::IDENTITY,
                    &RoundedRect::from_rect(row, 6.5).into(),
                    kurbo::Vec2::new(0.0, 2.0),
                    0.0,
                    4.0,
                    Color::from_rgba8(0, 0, 0, 120),
                    anyrender::BoxShadowKind::Outset,
                );
                painter.fill(
                    Fill::NonZero,
                    Affine::IDENTITY,
                    Color::WHITE,
                    None,
                    &row,
                    aa,
                );
                painter.pop_layer();
            }
            _ => painter.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::WHITE,
                None,
                &Circle::new((40.0 + i as f64 * 97.3, y + 12.0), 11.7),
                aa,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render(
    handle: &DeviceHandle,
    renderer: &mut Renderer,
    resources: &mut Resources,
    scene: &Scene,
    textures: &ExternalTextures,
    width: u32,
    height: u32,
    offset: (i32, i32),
) -> Vec<u8> {
    let target = BufferRenderer::new(
        BufferRendererConfig {
            width,
            height,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        },
        handle.clone(),
        0,
    );
    let mut encoder = handle.device.create_command_encoder(&Default::default());
    let mut options = RenderOptions::default();
    options.offset = offset;
    renderer
        .render(
            scene,
            resources,
            &mut encoder,
            RenderTarget {
                view: &target.target_texture_view(),
                depth_view: None,
            },
            textures.bindings(),
            options,
        )
        .unwrap();
    handle.queue.submit([encoder.finish()]);
    let mut pixels = vec![0; (width * height * 4) as usize];
    target.copy_texture_to_buffer(&mut pixels);
    pixels
}

#[test]
fn offset_patches_match_the_whole_scene() {
    let instance = wgpu::Instance::default();
    let Ok(handle) = pollster::block_on(DeviceHandle::new_from_compatible_surface(
        instance, None, None, None,
    )) else {
        eprintln!("Skipping GPU patch test: no adapter/device available");
        return;
    };
    let (mut renderer, mut resources) = Renderer::new(
        &handle.device,
        &handle.queue,
        &RenderTargetConfig {
            format: wgpu::TextureFormat::Rgba8Unorm,
            width: WIDTH as u16,
            height: HEIGHT as u16,
        },
    );
    let mut cache = ImageCache::default();
    let mut textures = ExternalTextures::default();
    let mut failures = Vec::new();
    for kind in ["rect", "rounded", "shadow", "stroke", "circle", "layer"] {
        let mut scene = Scene::new(WIDTH as u16, HEIGHT as u16);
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
        draw(kind, &mut painter);
        drop(painter);
        let whole = render(
            &handle,
            &mut renderer,
            &mut resources,
            &scene,
            &textures,
            WIDTH,
            HEIGHT,
            (0, 0),
        );
        for (x0, y0, w, h) in [
            (256, 40, 96, 48),
            (68, 40, 96, 48),
            (324, 36, 240, 32),
            (4, 0, 16, 200),
            (1, 3, 33, 50),
        ] {
            let patch = render(
                &handle,
                &mut renderer,
                &mut resources,
                &scene,
                &textures,
                w,
                h,
                (-(x0 as i32), -(y0 as i32)),
            );
            let mut wrong = 0;
            let mut first = None;
            for y in 0..h {
                for x in 0..w {
                    let p = ((y * w + x) * 4) as usize;
                    let q = (((y + y0) * WIDTH + x + x0) * 4) as usize;
                    if patch[p..p + 4]
                        .iter()
                        .zip(&whole[q..q + 4])
                        .any(|(a, b)| a.abs_diff(*b) > 3)
                    {
                        wrong += 1;
                        first.get_or_insert((x + x0, y + y0, &patch[p..p + 4], &whole[q..q + 4]));
                    }
                }
            }
            if wrong > 0 {
                failures.push(format!(
                    "{kind} at ({x0}, {y0}) {w}x{h}: {wrong} pixels differ, first {:?}",
                    first.map(|(x, y, a, b)| (x, y, a.to_vec(), b.to_vec()))
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Several patches drawn with one encoder, as a frame with several damaged places is.
#[test]
fn patches_in_one_encoder_match_the_whole_scene() {
    let instance = wgpu::Instance::default();
    let Ok(handle) = pollster::block_on(DeviceHandle::new_from_compatible_surface(
        instance, None, None, None,
    )) else {
        eprintln!("Skipping GPU patch test: no adapter/device available");
        return;
    };
    let (mut renderer, mut resources) = Renderer::new(
        &handle.device,
        &handle.queue,
        &RenderTargetConfig {
            format: wgpu::TextureFormat::Rgba8Unorm,
            width: WIDTH as u16,
            height: HEIGHT as u16,
        },
    );
    let mut cache = ImageCache::default();
    let mut textures = ExternalTextures::default();
    let mut scene = Scene::new(WIDTH as u16, HEIGHT as u16);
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
    for kind in ["shadow", "rect", "rounded", "stroke", "circle", "layer"] {
        draw(kind, &mut painter);
    }
    drop(painter);
    let whole = render(
        &handle,
        &mut renderer,
        &mut resources,
        &scene,
        &textures,
        WIDTH,
        HEIGHT,
        (0, 0),
    );
    let patches = [(324, 168, 240, 32), (4, 0, 16, 200), (564, 0, 32, 200)];
    let targets: Vec<_> = patches
        .iter()
        .map(|&(_, _, w, h)| {
            BufferRenderer::new(
                BufferRendererConfig {
                    width: w,
                    height: h,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                },
                handle.clone(),
                0,
            )
        })
        .collect();
    let mut encoder = handle.device.create_command_encoder(&Default::default());
    for (&(x0, y0, _, _), target) in patches.iter().zip(&targets) {
        let mut options = RenderOptions::default();
        options.offset = (-(x0 as i32), -(y0 as i32));
        renderer
            .render(
                &scene,
                &mut resources,
                &mut encoder,
                RenderTarget {
                    view: &target.target_texture_view(),
                    depth_view: None,
                },
                textures.bindings(),
                options,
            )
            .unwrap();
    }
    handle.queue.submit([encoder.finish()]);
    let mut failures = Vec::new();
    for (&(x0, y0, w, h), target) in patches.iter().zip(&targets) {
        let mut patch = vec![0; (w * h * 4) as usize];
        target.copy_texture_to_buffer(&mut patch);
        let mut wrong = 0;
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let q = (((y + y0) * WIDTH + x + x0) * 4) as usize;
                if patch[p..p + 4]
                    .iter()
                    .zip(&whole[q..q + 4])
                    .any(|(a, b)| a.abs_diff(*b) > 3)
                {
                    wrong += 1;
                    eprintln!(
                        "({}, {}): {:?} vs {:?}",
                        x + x0,
                        y + y0,
                        &patch[p..p + 4],
                        &whole[q..q + 4]
                    );
                }
            }
        }
        if wrong > 0 {
            failures.push(format!("({x0}, {y0}) {w}x{h}: {wrong} pixels differ"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
