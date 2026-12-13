//! The control panel on the left and the overlays on the 3D views.

use crate::theme::{self, AMBER, BONE, GROUND, LINE, MUTED, WELL};
use crate::{Controls, Place};
use dynamic_lod::{
    Camera, Culled, Culling, Occlusion, Orbit, Policy, SIZE_CLASSES, Shading, size_class_edge,
};
use game_toolkit::prelude::egui::{
    self, Align, Align2, Color32, Context, FontId, Id, Layout, Margin, Pos2, Rect, RichText, Sense,
    Stroke, StrokeKind, Ui, pos2, vec2,
};
use glam::Vec3;

/// Width of the panel in points.
pub const WIDTH: f32 = 340.0;

/// Space between the panel's edge and its contents in points.
const MARGIN: i8 = 20;

/// The range of the error slider in pixels.
const ERROR_RANGE: std::ops::RangeInclusive<f32> = 0.1..=100.0;

/// Numbers to show.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Triangles of the original mesh.
    pub original: usize,
    /// Triangles that cover the whole mesh when each part has its own detail.
    pub per_part: usize,
    /// Triangles that cover the whole mesh when all parts are as fine as the nearest.
    pub whole_mesh: usize,
    /// Triangles that the CPU dropped in the main view.
    pub culled: Culled,
    /// Triangles that the GPU drew and dropped in the main view, some frames ago.
    pub occlusion: Occlusion,
    /// Triangles of the current choice per size class, before culling.
    pub per_size: [usize; SIZE_CLASSES],
    /// Time to choose and cull the clusters, in milliseconds.
    pub select_ms: f32,
    /// Frames per second.
    pub fps: f32,
    /// Name of the GPU.
    pub adapter: String,
}

/// Shows the panel. Returns the place to go to when a button for one was clicked.
pub fn show(ctx: &Context, controls: &mut Controls, stats: &Stats) -> Option<Place> {
    let height = ctx.content_rect().height();
    let mut destination = None;
    egui::Area::new(Id::unique("panel"))
        .fixed_pos(Pos2::ZERO)
        .movable(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(GROUND)
                .inner_margin(Margin::same(MARGIN))
                .show(ui, |ui| {
                    let margin = 2.0 * f32::from(MARGIN);
                    ui.set_width(WIDTH - margin);
                    ui.set_height(height - margin);
                    // Takes no space, so that it does not cut off the numbers.
                    ui.spacing_mut().scroll = egui::style::ScrollStyle::floating();
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        destination = contents(ui, controls, stats);
                    });
                });
        });

    destination
}

/// The panel from top to bottom.
fn contents(ui: &mut Ui, controls: &mut Controls, stats: &Stats) -> Option<Place> {
    headline(ui, stats);

    section(ui, "To cover the whole skeleton");
    coverage(ui, controls.policy, stats);

    section(ui, "Allowed error");
    error_slider(ui, &mut controls.threshold);
    choice(
        ui,
        &mut controls.policy,
        [
            (Policy::PerPart, "Each part"),
            (Policy::WholeMesh, "All like nearest"),
        ],
    );

    section(ui, "Leave out");
    culling(ui, &mut controls.culling, stats);

    section(ui, "Triangles by edge length");
    size_chart(ui, stats);

    section(ui, "Surface");
    choice(
        ui,
        &mut controls.style.shading,
        [
            (Shading::Material, "Bone"),
            (Shading::Size, "Sizes"),
            (Shading::Cluster, "Clusters"),
        ],
    );
    ui.horizontal(|ui| {
        ui.checkbox(&mut controls.style.wireframe, "Edges");
        ui.checkbox(&mut controls.style.faceted, "Flat shading");
    });

    section(ui, "Camera");
    let destination = places(ui);
    ui.horizontal(|ui| {
        ui.checkbox(&mut controls.hold, "Hold detail while I move")
            .on_hover_text("Keeps the triangles chosen for the current camera, so you can go and look at the far side.");
        ui.add_enabled(
            !controls.hold,
            egui::Checkbox::new(&mut controls.overview, "Overview"),
        );
    });

    ui.add_space(10.0);
    footer(ui, stats);

    destination
}

/// The triangle count of this frame.
fn headline(ui: &mut Ui, stats: &Stats) {
    ui.spacing_mut().item_spacing.y = 2.0;
    ui.label(RichText::new("Triceratops horridus").color(MUTED));
    ui.label(
        RichText::new(short(stats.occlusion.drawn))
            .size(52.0)
            .color(BONE),
    );
    ui.label("triangles drawn in this view");
    ui.spacing_mut().item_spacing.y = 8.0;
}

/// A heading with space above.
fn section(ui: &mut Ui, title: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new(title).strong().color(BONE));
}

/// Compares the triangle counts of the two policies and the original.
fn coverage(ui: &mut Ui, policy: Policy, stats: &Stats) {
    let color = |p: Policy| if p == policy { AMBER } else { MUTED };
    for (name, triangles, color) in [
        ("Each part", stats.per_part, color(Policy::PerPart)),
        (
            "All like nearest",
            stats.whole_mesh,
            color(Policy::WholeMesh),
        ),
        ("Original", stats.original, MUTED),
    ] {
        let (rect, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), 30.0), Sense::hover());
        let painter = ui.painter();
        let font = FontId::proportional(13.0);
        painter.text(rect.left_top(), Align2::LEFT_TOP, name, font.clone(), color);
        painter.text(
            rect.right_top(),
            Align2::RIGHT_TOP,
            short(triangles),
            font,
            color,
        );

        let bar = Rect::from_min_max(pos2(rect.left(), rect.bottom() - 8.0), rect.right_bottom());
        painter.rect_filled(bar, 3.0, WELL);
        let mut filled = bar;
        filled.set_width((bar.width() * fraction(triangles, stats.original)).max(2.0));
        painter.rect_filled(filled, 3.0, color);

        let text = format!("{name}: {triangles} triangles");
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, text.clone()));
    }
}

/// Switches for the kinds of culling, each with the number of triangles it drops.
fn culling(ui: &mut Ui, culling: &mut Culling, stats: &Stats) {
    let interact_height = ui.spacing().interact_size.y;
    ui.spacing_mut().item_spacing.y = 4.0;
    ui.spacing_mut().interact_size.y = 18.0;
    for (enabled, name, triangles) in [
        (
            &mut culling.frustum,
            "Outside the view",
            stats.culled.outside,
        ),
        (
            &mut culling.backface,
            "Facing away",
            stats.culled.backfacing,
        ),
        (
            &mut culling.occlusion,
            "Hidden behind others",
            stats.occlusion.hidden,
        ),
    ] {
        ui.horizontal(|ui| {
            ui.checkbox(enabled, name);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(short(triangles)).size(13.0).color(MUTED));
            });
        });
    }
    ui.spacing_mut().item_spacing.y = 8.0;
    ui.spacing_mut().interact_size.y = interact_height;
}

/// The slider for the allowed error.
fn error_slider(ui: &mut Ui, threshold: &mut f32) {
    ui.spacing_mut().slider_width = ui.available_width() - 80.0;
    ui.add(
        egui::Slider::new(threshold, ERROR_RANGE)
            .logarithmic(true)
            .max_decimals(1)
            .suffix(" px"),
    )
    .on_hover_text(
        "How far a simplified surface may be off on screen. Below 1 px you can't see it.",
    );
}

/// A row of equally wide buttons, one of which is selected.
fn choice<T: PartialEq + Copy, const N: usize>(
    ui: &mut Ui,
    value: &mut T,
    options: [(T, &str); N],
) {
    ui.columns(N, |columns| {
        for (ui, (option, name)) in columns.iter_mut().zip(options) {
            let selected = *value == option;
            let text = RichText::new(name).color(if selected { GROUND } else { BONE });
            let button = egui::Button::new(text)
                .fill(if selected { AMBER } else { WELL })
                .selected(selected);
            if ui.add_sized([ui.available_width(), 30.0], button).clicked() {
                *value = option;
            }
        }
    });
}

/// Bars with the number of triangles per size, in the colours of the "Sizes" surface.
fn size_chart(ui: &mut Ui, stats: &Stats) {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 56.0), Sense::hover());
    let most = stats.per_size.iter().copied().max().unwrap_or(0);
    #[expect(clippy::cast_precision_loss, reason = "there are few classes")]
    let step = rect.width() / SIZE_CLASSES as f32;

    let mut hovered = None;
    let mut left = rect.left();
    for (class, &triangles) in stats.per_size.iter().enumerate() {
        let slot = Rect::from_min_size(pos2(left, rect.top()), vec2(step, rect.height()));
        left += step;
        if response.hover_pos().is_some_and(|p| slot.contains(p)) {
            hovered = Some((class, triangles));
        }

        let mut bar = slot.shrink2(vec2(1.5, 0.0));
        bar.set_top(bar.bottom() - (bar.height() * fraction(triangles, most)).max(2.0));
        let color = if triangles > 0 {
            theme::size_color(class)
        } else {
            WELL
        };
        ui.painter().rect_filled(bar, 2.0, color);
    }

    ui.horizontal(|ui| {
        let millimetres = |class: usize| format!("{:.0} mm", size_class_edge(class) * 1e3);
        ui.label(RichText::new(millimetres(0)).small().color(MUTED));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let last = format!("over {}", millimetres(SIZE_CLASSES - 2));
            ui.label(RichText::new(last).small().color(MUTED));
        });
    });

    if let Some((class, triangles)) = hovered {
        let size = if class + 1 < SIZE_CLASSES {
            format!("up to {:.1} mm", size_class_edge(class) * 1e3)
        } else {
            "larger than all others".into()
        };
        response.on_hover_text(format!("{} triangles with edges {size}", short(triangles)));
    }
}

/// Buttons that move the camera.
fn places(ui: &mut Ui) -> Option<Place> {
    let mut destination = None;
    ui.columns(Place::ALL.len(), |columns| {
        for (ui, place) in columns.iter_mut().zip(Place::ALL) {
            let button = egui::Button::new(place.name());
            if ui.add_sized([ui.available_width(), 30.0], button).clicked() {
                destination = Some(place);
            }
        }
    });

    destination
}

/// Speed, GPU and mouse help.
fn footer(ui: &mut Ui, stats: &Stats) {
    ui.spacing_mut().item_spacing.y = 3.0;
    for line in [
        format!(
            "{:.0} fps, {:.2} ms to choose the triangles",
            stats.fps, stats.select_ms
        ),
        stats.adapter.clone(),
        "Drag to turn, right-drag to move, scroll to zoom".into(),
    ] {
        ui.label(RichText::new(line).small().color(MUTED));
    }
}

/// Frames the overview and names it.
pub fn overview_frame(ctx: &Context, rect: Rect) {
    let painter = ctx.layer_painter(egui::LayerId::background());
    painter.rect_stroke(rect, 0.0, Stroke::new(1.0, LINE), StrokeKind::Outside);
    painter.text(
        rect.left_top() + vec2(12.0, 10.0),
        Align2::LEFT_TOP,
        "Triangle size; what is left out is dark",
        FontId::proportional(13.0),
        BONE,
    );
}

/// Draws what the camera at `subject` sees as a wire pyramid, down to its target, into the
/// view of `camera` at `rect`.
pub fn frustum(ctx: &Context, rect: Rect, camera: &Camera, subject: &Orbit, subject_aspect: f32) {
    let matrix = camera.view_projection(rect.aspect_ratio());
    let project = |p: Vec3| {
        let clip = matrix * p.extend(1.0);
        let (x, y) = (clip.x / clip.w, clip.y / clip.w);
        (clip.w > Camera::NEAR)
            .then(|| rect.center() + vec2(x * 0.5 * rect.width(), -y * 0.5 * rect.height()))
    };

    let painter = ctx
        .layer_painter(egui::LayerId::background())
        .with_clip_rect(rect);
    let line = |a: Vec3, b: Vec3| {
        if let (Some(a), Some(b)) = (project(a), project(b)) {
            painter.line_segment([a, b], Stroke::new(1.5, BONE));
        }
    };

    let eye = subject.camera().position;
    let corners = subject
        .camera()
        .frustum_corners(subject_aspect, subject.distance);
    for (i, &corner) in corners.iter().enumerate() {
        line(eye, corner);
        line(corner, corners[(i + 1) % corners.len()]);
    }

    if let Some(eye) = project(eye) {
        painter.circle(eye, 4.0, AMBER, Stroke::new(1.0, Color32::BLACK));
    }
}

/// `part / whole`, or 0 when `whole` is 0.
#[expect(clippy::cast_precision_loss, reason = "only for the length of a bar")]
fn fraction(part: usize, whole: usize) -> f32 {
    part as f32 / whole.max(1) as f32
}

/// A count with three significant digits: `87`, `4.12 k`, `1.98 M`.
#[expect(clippy::cast_precision_loss, reason = "rounded for display anyway")]
fn short(n: usize) -> String {
    let (value, unit) = match n {
        0..1_000 => return n.to_string(),
        1_000..1_000_000 => (n as f64 / 1e3, "k"),
        _ => (n as f64 / 1e6, "M"),
    };
    let decimals = match value {
        ..10.0 => 2,
        ..100.0 => 1,
        _ => 0,
    };

    format!("{value:.decimals$} {unit}")
}

#[cfg(test)]
mod tests {
    use super::short;

    #[test]
    fn short_keeps_three_digits() {
        assert_eq!(short(87), "87");
        assert_eq!(short(4_123), "4.12 k");
        assert_eq!(short(41_234), "41.2 k");
        assert_eq!(short(412_345), "412 k");
        assert_eq!(short(1_980_000), "1.98 M");
    }
}
