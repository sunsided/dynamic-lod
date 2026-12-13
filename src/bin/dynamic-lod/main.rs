//! The experiment as an app: a Triceratops skeleton that keeps its detail where you look at
//! it from close by.
//!
//! ```sh
//! cargo run --release -- [MESH] [--place skull|horn|tail|whole] [--sizes | --clusters]
//!                        [--edges] [--flat] [--error PIXELS] [--hold PLACE]
//!                        [--no-culling] [--screenshot OUT.png]
//! ```

#![forbid(unsafe_code)]

mod args;
mod panel;
mod theme;

use args::Args;
use dynamic_lod::{
    Camera, ClusterLod, Culled, Culling, Draw, LodView, Mesh, Orbit, Policy, Renderer, Shading,
    Style, Viewport,
};
use game_toolkit::prelude::*;
use glam::Vec3;
use panel::Stats;
use std::path::{Path, PathBuf};
use web_time::Instant;
use winit::event::WindowEvent;

/// The mesh in the browser, relative to `assets`.
const WEB_MESH: &str = "triceratops.mesh";

/// Radians per pixel of mouse movement.
const TURN_SPEED: f32 = 0.005;

/// Distance factor per line of scrolling.
const ZOOM_STEP: f32 = 0.88;

/// The size of the overview as a fraction of the 3D area.
const OVERVIEW_SIZE: f32 = 0.36;

/// Distance of the overview from the corner, in points.
const OVERVIEW_MARGIN: f32 = 20.0;

/// Where the overview looks from: the side of the skeleton, all of it in view.
const OVERVIEW: Orbit = Orbit {
    target: Vec3::new(0.0, 0.0, 0.5),
    yaw: 1.3,
    pitch: 0.15,
    distance: 9.4,
};

/// Seconds after the start at which `--screenshot` captures the window.
const SCREENSHOT_DELAY: f32 = 2.0;

/// Places that the camera can go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// The face, with the tail far behind it.
    Skull,
    /// The tip of a brow horn, from very close.
    Horn,
    /// The end of the tail, with the skull far behind it.
    Tail,
    /// The whole skeleton.
    Whole,
}

impl Place {
    /// All places, in the order of their buttons.
    const ALL: [Self; 4] = [Self::Skull, Self::Horn, Self::Tail, Self::Whole];

    /// The label of the button.
    const fn name(self) -> &'static str {
        match self {
            Self::Skull => "Skull",
            Self::Horn => "Horn",
            Self::Tail => "Tail",
            Self::Whole => "Whole",
        }
    }

    /// Where the camera goes.
    const fn orbit(self) -> Orbit {
        let (target, yaw, pitch, distance) = match self {
            Self::Skull => (Vec3::new(0.4, -0.3, 2.0), 0.65, 0.1, 2.3),
            Self::Horn => (Vec3::new(0.09, -0.2, 2.8), 0.9, 0.2, 0.5),
            Self::Tail => (Vec3::new(0.65, -0.36, -2.6), 2.5, 0.2, 1.0),
            Self::Whole => (Vec3::new(0.0, -0.1, 0.0), 1.0, 0.2, 7.6),
        };

        Orbit {
            target,
            yaw,
            pitch,
            distance,
        }
    }
}

/// What the panel changes.
#[derive(Clone, Copy, Debug)]
struct Controls {
    /// The largest error on screen in pixels.
    threshold: f32,
    /// How the distance is measured.
    policy: Policy,
    /// What not to draw.
    culling: Culling,
    /// How the main view is drawn.
    style: Style,
    /// Keep the triangles that were chosen for an earlier camera.
    hold: bool,
    /// Show the second view in the corner.
    overview: bool,
}

/// The clusters chosen in a frame.
#[derive(Default)]
struct Selection {
    /// The cut for [`Policy::PerPart`].
    per_part: Vec<u32>,
    /// The cut for [`Policy::WholeMesh`].
    whole_mesh: Vec<u32>,
    /// The part of the current policy's cut that passed the culling on the CPU.
    visible: Vec<u32>,
    /// What did not pass.
    culled: Culled,
}

impl Selection {
    /// The cut for `policy`.
    fn cut(&self, policy: Policy) -> &[u32] {
        match policy {
            Policy::PerPart => &self.per_part,
            Policy::WholeMesh => &self.whole_mesh,
        }
    }

    /// Chooses the detail for `lod_camera` and what of it `camera` sees in a view of the
    /// given size.
    fn update(
        &mut self,
        lod: &ClusterLod,
        lod_camera: &Camera,
        camera: &Camera,
        viewport: Viewport,
        controls: &Controls,
    ) {
        #[expect(clippy::cast_precision_loss, reason = "pixel counts are small")]
        let view = LodView::new(lod_camera, viewport.height as f32, controls.threshold);
        lod.select(&view, Policy::PerPart, &mut self.per_part);
        lod.select(&view, Policy::WholeMesh, &mut self.whole_mesh);

        let cut = match controls.policy {
            Policy::PerPart => &self.per_part,
            Policy::WholeMesh => &self.whole_mesh,
        };
        self.culled = lod.cull(
            cut,
            camera,
            viewport.aspect(),
            controls.culling,
            &mut self.visible,
        );
    }
}

/// The mesh in all its levels of detail, ready to draw.
struct Scene {
    /// Draws the mesh.
    renderer: Renderer,
    /// The levels of detail to choose from.
    lod: ClusterLod,
    /// The clusters of this frame.
    selection: Selection,
}

/// The app.
struct App {
    /// Draws the panel.
    ui: Ui,
    /// The mesh.
    scene: Scene,
    /// Whether the mouse is over the panel.
    over_panel: bool,
    /// Where the camera is.
    orbit: Orbit,
    /// Where the camera is going.
    goal: Orbit,
    /// Where the camera is that the detail is chosen for.
    lod_orbit: Orbit,
    /// The state of the panel.
    controls: Controls,
    /// The numbers in the panel.
    stats: Stats,
    /// Where to save a screenshot, until it is taken.
    screenshot: Option<PathBuf>,
    /// Quit a second after the screenshot.
    quitting: bool,
    /// Seconds since the start.
    shown_for: f32,
}

impl Game for App {
    fn init(ctx: &mut Context) -> Result<Self> {
        let args = Args::parse(std::env::args().skip(1))?;
        let start = Instant::now();
        let (mesh, lod) =
            open(ctx, &args.mesh).map_err(|e| anyhow::anyhow!("{}: {e}", args.mesh.display()))?;
        let scene = Scene {
            renderer: Renderer::new(ctx.gfx.device(), &mesh, &lod, &theme::size_palette())?,
            lod,
            selection: Selection::default(),
        };
        log::info!(
            "{} triangles, {} clusters in {} levels, loaded in {:.0} ms",
            mesh.triangle_count(),
            scene.lod.clusters.len(),
            scene.lod.level_count,
            start.elapsed().as_secs_f32() * 1e3
        );

        let ui = Ui::new(&ctx.gfx)?;
        theme::apply(&ui.ctx);

        let orbit = args.place.orbit();
        Ok(Self {
            ui,
            over_panel: false,
            orbit,
            goal: orbit,
            lod_orbit: args.hold.unwrap_or(args.place).orbit(),
            controls: Controls {
                threshold: args.error,
                policy: Policy::PerPart,
                culling: Culling {
                    frustum: args.culling,
                    backface: args.culling,
                    occlusion: args.culling,
                },
                style: Style {
                    shading: args.shading,
                    wireframe: args.edges,
                    faceted: args.flat,
                },
                hold: args.hold.is_some(),
                overview: true,
            },
            stats: Stats {
                original: mesh.triangle_count(),
                adapter: ctx.gfx.adapter_info().name.clone(),
                ..Stats::default()
            },
            scene,
            screenshot: args.screenshot,
            quitting: false,
            shown_for: 0.0,
        })
    }

    fn raw_window_event(&mut self, _ctx: &mut Context, event: &WindowEvent) -> bool {
        let consumed = self.ui.on_window_event(event);
        if let WindowEvent::CursorMoved { position, .. } = event {
            let width = f64::from(panel::WIDTH * self.ui.ctx.pixels_per_point());
            self.over_panel = position.x < width;
        }

        // egui learns where the pointer is only in its next frame. A quick press on the panel
        // must not turn the camera.
        let pressed = matches!(
            event,
            WindowEvent::MouseInput { .. } | WindowEvent::MouseWheel { .. }
        );
        consumed || (pressed && self.over_panel)
    }

    fn update(&mut self, ctx: &mut Context, dt: f32) {
        if ctx.input.key_pressed(Key::Escape) {
            ctx.quit();
        }

        self.steer(&ctx.input);
        self.orbit.approach(&self.goal, dt);
        if !self.controls.hold {
            self.lod_orbit = self.orbit;
        }

        self.shown_for += dt;
        self.take_screenshot(ctx);
    }

    fn render(&mut self, ctx: &mut Context, frame: &mut Frame) {
        let scale = self.ui.ctx.pixels_per_point();
        let (main, overview) = layout(ctx.gfx.size(), scale);
        self.choose_clusters(main, ctx.time.fps);
        self.draw_scene(ctx, frame, main, overview);
        self.draw_ui(ctx, frame, main, overview);
    }
}

impl App {
    /// Whether the overview is on screen. While the detail is held, the main view takes over
    /// its job.
    fn overview_visible(&self) -> bool {
        self.controls.overview && !self.controls.hold
    }

    /// Moves the camera's goal with the mouse.
    fn steer(&mut self, input: &Input) {
        let (dx, dy) = input.mouse_delta();
        if input.mouse_held(MouseButton::Left) {
            self.goal.turn(-dx * TURN_SPEED, dy * TURN_SPEED);
        }

        if input.mouse_held(MouseButton::Right) || input.mouse_held(MouseButton::Middle) {
            let height = self.ui.ctx.content_rect().height() * self.ui.ctx.pixels_per_point();
            self.goal.pan(-dx / height, dy / height);
        }

        let (_, lines) = input.scroll();
        self.goal.zoom(ZOOM_STEP.powf(lines));
    }

    /// Updates the selection and the numbers for a main view of the given size.
    fn choose_clusters(&mut self, viewport: Viewport, fps: f32) {
        let Scene {
            lod,
            selection,
            renderer,
        } = &mut self.scene;
        let start = Instant::now();
        let (lod_camera, camera) = (self.lod_orbit.camera(), self.orbit.camera());
        selection.update(lod, &lod_camera, &camera, viewport, &self.controls);
        let select_ms = start.elapsed().as_secs_f32() * 1e3;

        self.stats = Stats {
            per_part: lod.triangles(&selection.per_part),
            whole_mesh: lod.triangles(&selection.whole_mesh),
            culled: selection.culled,
            occlusion: renderer.occlusion(),
            per_size: lod.triangles_per_size(selection.cut(self.controls.policy)),
            // Smoothed, so that the number is readable.
            select_ms: self.stats.select_ms + (select_ms - self.stats.select_ms) * 0.05,
            fps,
            ..std::mem::take(&mut self.stats)
        };
    }

    /// Draws the main view and the overview.
    fn draw_scene(
        &mut self,
        ctx: &mut Context,
        frame: &mut Frame,
        main: Viewport,
        overview: Viewport,
    ) {
        let overview_visible = self.overview_visible();
        let scene = &mut self.scene;
        let main = Draw {
            viewport: main,
            camera: self.orbit.camera(),
            clusters: &scene.selection.visible,
            style: self.controls.style,
        };
        let overview = overview_visible.then(|| Draw {
            viewport: overview,
            camera: OVERVIEW.camera(),
            clusters: scene.selection.cut(self.controls.policy),
            style: Style {
                shading: Shading::Size,
                ..Style::default()
            },
        });
        let occlusion = self.controls.culling.occlusion;
        let renderer = &mut scene.renderer;
        frame.custom(&mut ctx.gfx, |pass| {
            renderer.render(pass, &main, occlusion, overview.as_ref());
        });
    }

    /// Draws the panel and the lines over the 3D views.
    fn draw_ui(&mut self, ctx: &mut Context, frame: &mut Frame, main: Viewport, inset: Viewport) {
        let scale = self.ui.ctx.pixels_per_point();
        let (rect, observer) = if self.overview_visible() {
            (to_points(inset, scale), OVERVIEW.camera())
        } else {
            (to_points(main, scale), self.orbit.camera())
        };
        let overview_visible = self.overview_visible();
        let subject = self.lod_orbit;
        let (controls, stats) = (&mut self.controls, &self.stats);

        let mut destination = None;
        self.ui.run(&mut ctx.gfx, frame, |ectx| {
            if overview_visible || controls.hold {
                panel::frustum(ectx, rect, &observer, &subject, main.aspect());
            }
            if overview_visible {
                panel::overview_frame(ectx, rect);
            }

            destination = panel::show(ectx, controls, stats).or(destination);
        });

        if let Some(place) = destination {
            self.goal = place.orbit();
            self.orbit.unwind(&self.goal);
        }
    }

    /// Takes the screenshot once it is due, and quits a second later.
    fn take_screenshot(&mut self, ctx: &mut Context) {
        if self.shown_for >= SCREENSHOT_DELAY
            && let Some(path) = self.screenshot.take()
        {
            log::info!("{:?}", self.stats);
            ctx.gfx.request_screenshot(path);
            self.quitting = true;
        }

        if self.quitting && self.shown_for >= SCREENSHOT_DELAY + 1.0 {
            ctx.quit();
        }
    }
}

/// The main view, to the right of the panel, and the overview in its bottom right corner,
/// for a window of `size` pixels with `scale` pixels per point.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "pixel counts are small, and the cast saturates"
)]
fn layout((width, height): (u32, u32), scale: f32) -> (Viewport, Viewport) {
    let panel = ((panel::WIDTH * scale) as u32).min(width.saturating_sub(1));
    let main = Viewport {
        x: panel,
        y: 0,
        width: width - panel,
        height,
    };

    let part = |n: u32| (n as f32 * OVERVIEW_SIZE) as u32;
    let margin = (OVERVIEW_MARGIN * scale) as u32;
    let (w, h) = (part(main.width), part(main.height));
    let overview = Viewport {
        x: width.saturating_sub(w + margin),
        y: height.saturating_sub(h + margin),
        width: w,
        height: h,
    };

    (main, overview)
}

/// A viewport in egui's units.
#[expect(clippy::cast_precision_loss, reason = "pixel counts are small")]
fn to_points(viewport: Viewport, scale: f32) -> egui::Rect {
    let point = |x: u32, y: u32| egui::pos2(x as f32 / scale, y as f32 / scale);
    let Viewport {
        x,
        y,
        width,
        height,
    } = viewport;

    egui::Rect::from_min_max(point(x, y), point(x + width, y + height))
}

/// Reads the mesh file at `path`.
#[cfg(not(target_arch = "wasm32"))]
fn open(_ctx: &Context, path: &Path) -> Result<(Mesh, ClusterLod)> {
    Ok(dynamic_lod::load(path)?)
}

/// Reads the mesh file that the browser has fetched, whatever the `path`.
#[cfg(target_arch = "wasm32")]
fn open(ctx: &Context, _path: &Path) -> Result<(Mesh, ClusterLod)> {
    Ok(dynamic_lod::decode(&ctx.assets.read(WEB_MESH)?)?)
}

fn main() -> Result<()> {
    // In the browser, game-toolkit logs to the console.
    #[cfg(not(target_arch = "wasm32"))]
    env_logger::init_from_env(
        env_logger::Env::default().default_filter_or("error,dynamic_lod=info"),
    );
    run::<App>(AppConfig {
        title: "Dynamic LOD".into(),
        width: 1440,
        height: 900,
        msaa_samples: 4,
        web_preload: Some(vec![WEB_MESH.into()]),
        canvas_id: Some("game".into()),
        web_css_size: true,
        power_preference: if cfg!(target_arch = "wasm32") {
            // The GPU that draws the browser itself. On some laptops with two, Chrome can't show
            // pictures from the other one and the device gets lost.
            wgpu::PowerPreference::LowPower
        } else {
            wgpu::PowerPreference::HighPerformance
        },
        backends: if cfg!(target_arch = "wasm32") {
            // WebGL has no compute shaders.
            wgpu::Backends::BROWSER_WEBGPU
        } else {
            wgpu::Backends::PRIMARY
        },
        ..Default::default()
    })
}
