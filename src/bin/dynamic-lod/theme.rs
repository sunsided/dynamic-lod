//! Colours and widget styles.

use dynamic_lod::SIZE_CLASSES;
use game_toolkit::prelude::egui::{
    Color32, Context, CornerRadius, FontId, Stroke, TextStyle, Theme, Visuals, vec2,
};

/// Background of the panel.
pub const GROUND: Color32 = Color32::from_rgb(0x12, 0x17, 0x1a);

/// Background of controls and empty bars.
pub const WELL: Color32 = Color32::from_rgb(0x1e, 0x26, 0x2a);

/// Lines between areas.
pub const LINE: Color32 = Color32::from_rgb(0x30, 0x3b, 0x40);

/// Text and the largest numbers.
pub const BONE: Color32 = Color32::from_rgb(0xec, 0xe4, 0xd4);

/// Labels and units.
pub const MUTED: Color32 = Color32::from_rgb(0x9a, 0xa5, 0xa9);

/// What is selected or being changed.
pub const AMBER: Color32 = Color32::from_rgb(0xf0, 0xb0, 0x4a);

/// The colours from the smallest to the largest triangles; the classes in between are mixed.
const SIZE_STOPS: [[f32; 3]; 7] = [
    [255.0, 226.0, 122.0],
    [255.0, 152.0, 62.0],
    [236.0, 78.0, 96.0],
    [172.0, 66.0, 168.0],
    [92.0, 82.0, 208.0],
    [44.0, 146.0, 212.0],
    [70.0, 204.0, 180.0],
];

/// sRGB colour of a size class, with components from 0 to 1.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "tiny, non-negative numbers"
)]
fn size_rgb(class: usize) -> [f32; 3] {
    let last = SIZE_STOPS.len() - 1;
    let t = class as f32 / (SIZE_CLASSES - 1) as f32 * last as f32;
    let i = (t as usize).min(last - 1);
    let mix = t - i as f32;

    std::array::from_fn(|c| (SIZE_STOPS[i][c] * (1.0 - mix) + SIZE_STOPS[i + 1][c] * mix) / 255.0)
}

/// Colour of a size class for the panel.
pub fn size_color(class: usize) -> Color32 {
    let [r, g, b] = size_rgb(class);
    egui_rgb(r, g, b)
}

/// An opaque colour from sRGB components from 0 to 1.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the cast saturates"
)]
fn egui_rgb(r: f32, g: f32, b: f32) -> Color32 {
    let byte = |x: f32| (x * 255.0).round() as u8;
    Color32::from_rgb(byte(r), byte(g), byte(b))
}

/// The same colours as linear RGB for the renderer.
pub fn size_palette() -> [[f32; 3]; SIZE_CLASSES] {
    std::array::from_fn(|class| size_rgb(class).map(|x| x.powf(2.2)))
}

/// Sets fonts, spacing and colours.
pub fn apply(ctx: &Context) {
    ctx.set_theme(Theme::Dark);
    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (TextStyle::Small, FontId::proportional(12.0)),
            (TextStyle::Body, FontId::proportional(14.0)),
            (TextStyle::Button, FontId::proportional(14.0)),
            (TextStyle::Heading, FontId::proportional(22.0)),
            (TextStyle::Monospace, FontId::monospace(12.0)),
        ]
        .into();
        style.spacing.item_spacing = vec2(8.0, 8.0);
        style.spacing.button_padding = vec2(10.0, 6.0);
        style.spacing.interact_size.y = 28.0;
        style.spacing.slider_rail_height = 6.0;
        style.visuals = visuals();
    });
}

/// Colours and corners of the built-in widgets.
fn visuals() -> Visuals {
    let mut visuals = Visuals::dark();
    visuals.override_text_color = None;
    visuals.slider_trailing_fill = true;
    visuals.selection.bg_fill = AMBER;
    visuals.selection.stroke = Stroke::new(1.0, GROUND);
    visuals.window_fill = GROUND;
    visuals.window_stroke = Stroke::new(1.0, LINE);

    let widgets = &mut visuals.widgets;
    for (state, fill, text) in [
        (&mut widgets.noninteractive, GROUND, BONE),
        (&mut widgets.inactive, WELL, BONE),
        (&mut widgets.hovered, LINE, Color32::WHITE),
        (&mut widgets.active, LINE, Color32::WHITE),
        (&mut widgets.open, LINE, BONE),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.fg_stroke = Stroke::new(1.0, text);
        state.bg_stroke = Stroke::new(1.0, LINE);
        state.corner_radius = CornerRadius::same(5);
        state.expansion = 0.0;
    }
    // Keyboard focus uses the hovered or active outline, so those must be visible.
    widgets.hovered.bg_stroke = Stroke::new(1.0, MUTED);
    widgets.active.bg_stroke = Stroke::new(1.0, AMBER);

    visuals
}
