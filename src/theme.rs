use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};

pub const DEFAULT_UI_HUE_DEG: f32 = 216.0;
pub const DEFAULT_UI_SATURATION: f32 = 1.0;
pub const UI_HUE_STORAGE_KEY: &str = "dungeonwalls_ui_hue_deg";
pub const UI_SAT_STORAGE_KEY: &str = "dungeonwalls_ui_saturation";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UiTheme {
    pub hue_deg: f32,
    /// Saturation multiplier in [0.0, 1.5] (1.0 = default intensity, 0.0 = grayscale).
    pub saturation: f32,
}

impl Default for UiTheme {
    fn default() -> Self {
        Self {
            hue_deg: DEFAULT_UI_HUE_DEG,
            saturation: DEFAULT_UI_SATURATION,
        }
    }
}

pub const UI_HUE_PRESETS: [(&str, f32); 6] = [
    ("Blue", 216.0),
    ("Teal", 182.0),
    ("Emerald", 142.0),
    ("Amber", 34.0),
    ("Crimson", 350.0),
    ("Violet", 275.0),
];

pub fn rgb_to_hsl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let r = r.clamp(0.0, 1.0);
    let g = g.clamp(0.0, 1.0);
    let b = b.clamp(0.0, 1.0);

    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = 0.5 * (max + min);
    let d = max - min;

    if d < 1e-6 {
        return (0.0, 0.0, l);
    }

    let s = if l > 0.5 {
        d / (2.0 - max - min)
    } else {
        d / (max + min)
    };

    let mut h = if (max - r).abs() < 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() < 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h *= 60.0;
    (h.rem_euclid(360.0), s.clamp(0.0, 1.0), l.clamp(0.0, 1.0))
}

fn hue_to_rgb_chan(p: f32, q: f32, t: f32) -> f32 {
    let t = t.rem_euclid(1.0);
    if t < 1.0 / 6.0 {
        return p + (q - p) * 6.0 * t;
    }
    if t < 0.5 {
        return q;
    }
    if t < 2.0 / 3.0 {
        return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    }
    p
}

pub fn hsl_to_rgb(h_deg: f32, s: f32, l: f32) -> (f32, f32, f32) {
    let h = h_deg.rem_euclid(360.0) / 360.0;
    let s = s.clamp(0.0, 1.0);
    let l = l.clamp(0.0, 1.0);

    if s < 1e-6 {
        return (l, l, l);
    }

    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    let r = hue_to_rgb_chan(p, q, h + 1.0 / 3.0);
    let g = hue_to_rgb_chan(p, q, h);
    let b = hue_to_rgb_chan(p, q, h - 1.0 / 3.0);
    (r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0))
}

pub fn shift_color32(base: Color32, theme: UiTheme) -> Color32 {
    let delta = theme.hue_deg - DEFAULT_UI_HUE_DEG;
    let sat_scale = theme.saturation.clamp(0.0, 1.5);
    if delta.abs() < 0.01 && (sat_scale - 1.0).abs() < 1e-4 {
        return base;
    }
    let [r, g, b, a] = base.to_srgba_unmultiplied();
    let (h, s, l) = rgb_to_hsl(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0);
    if s < 1e-4 {
        return base;
    }
    let h2 = (h + delta).rem_euclid(360.0);
    let s2 = (s * sat_scale).clamp(0.0, 1.0);
    let (r2, g2, b2) = hsl_to_rgb(h2, s2, l);
    Color32::from_rgba_unmultiplied(
        (r2 * 255.0).round().clamp(0.0, 255.0) as u8,
        (g2 * 255.0).round().clamp(0.0, 255.0) as u8,
        (b2 * 255.0).round().clamp(0.0, 255.0) as u8,
        a,
    )
}

pub fn shift_rgb_f32(base: [f32; 3], theme: UiTheme) -> [f32; 3] {
    let delta = theme.hue_deg - DEFAULT_UI_HUE_DEG;
    let sat_scale = theme.saturation.clamp(0.0, 1.5);
    if delta.abs() < 0.01 && (sat_scale - 1.0).abs() < 1e-4 {
        return base;
    }
    let (h, s, l) = rgb_to_hsl(base[0], base[1], base[2]);
    if s < 1e-4 {
        return base;
    }
    let h2 = (h + delta).rem_euclid(360.0);
    let s2 = (s * sat_scale).clamp(0.0, 1.0);
    let (r2, g2, b2) = hsl_to_rgb(h2, s2, l);
    [r2, g2, b2]
}

pub fn hue_swatch_color(theme: UiTheme) -> Color32 {
    let sat = (0.72 * theme.saturation).clamp(0.0, 1.0);
    let (r, g, b) = hsl_to_rgb(theme.hue_deg, sat, 0.52);
    Color32::from_rgb(
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
    )
}

pub fn build_egui_visuals(theme: UiTheme) -> egui::Visuals {
    let s = |r: u8, g: u8, b: u8| shift_color32(Color32::from_rgb(r, g, b), theme);

    let mut v = egui::Visuals::dark();
    v.panel_fill = s(22, 26, 34);
    v.window_fill = s(26, 31, 41);
    v.window_stroke.color = s(62, 74, 96);
    v.faint_bg_color = s(28, 34, 45);
    v.extreme_bg_color = s(16, 19, 25);
    v.code_bg_color = s(32, 38, 50);
    v.hyperlink_color = s(110, 185, 255);

    v.selection.bg_fill = s(44, 86, 146);
    v.selection.stroke.color = s(170, 215, 255);

    v.widgets.noninteractive.bg_fill = s(28, 33, 44);
    v.widgets.noninteractive.weak_bg_fill = s(28, 33, 44);
    v.widgets.noninteractive.bg_stroke.color = s(56, 66, 86);
    v.widgets.noninteractive.fg_stroke.color = Color32::from_rgb(205, 210, 218);

    v.widgets.inactive.bg_fill = s(38, 45, 60);
    v.widgets.inactive.weak_bg_fill = s(34, 40, 54);
    v.widgets.inactive.bg_stroke.color = s(64, 76, 98);
    v.widgets.inactive.fg_stroke.color = Color32::from_rgb(225, 230, 238);

    v.widgets.hovered.bg_fill = s(50, 62, 86);
    v.widgets.hovered.weak_bg_fill = s(44, 54, 74);
    v.widgets.hovered.bg_stroke.color = s(105, 165, 230);
    v.widgets.hovered.fg_stroke.color = Color32::WHITE;

    v.widgets.active.bg_fill = s(58, 92, 144);
    v.widgets.active.weak_bg_fill = s(50, 78, 122);
    v.widgets.active.bg_stroke.color = s(140, 200, 255);
    v.widgets.active.fg_stroke.color = Color32::WHITE;

    v.widgets.open.bg_fill = s(42, 52, 72);
    v.widgets.open.weak_bg_fill = s(38, 46, 64);
    v.widgets.open.bg_stroke.color = s(95, 140, 196);
    v.widgets.open.fg_stroke.color = Color32::WHITE;

    v
}

pub fn draw_hue_bar(ui: &mut egui::Ui, theme: &mut UiTheme) -> bool {
    let desired_w = ui.available_width().max(120.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(desired_w, 14.0), Sense::click_and_drag());

    let mut changed = false;
    if response.clicked() || response.dragged() {
        if let Some(pos) = response.interact_pointer_pos() {
            let t = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
            let next = (t * 360.0).round();
            if (next - theme.hue_deg).abs() > 0.01 {
                theme.hue_deg = next;
                changed = true;
            }
        }
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        let sat = (0.72 * theme.saturation).clamp(0.0, 1.0);
        let steps = 72usize;
        let step_w = rect.width() / steps as f32;
        for i in 0..steps {
            let h = ((i as f32 + 0.5) / steps as f32) * 360.0;
            let (r, g, b) = hsl_to_rgb(h, sat, 0.48);
            let col = Color32::from_rgb(
                (r * 255.0).round() as u8,
                (g * 255.0).round() as u8,
                (b * 255.0).round() as u8,
            );
            let x0 = rect.left() + i as f32 * step_w;
            let x1 = if i + 1 == steps {
                rect.right()
            } else {
                x0 + step_w + 0.6
            };
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(x0, rect.top()), Pos2::new(x1, rect.bottom())),
                0.0,
                col,
            );
        }

        painter.rect_stroke(
            rect,
            3.0,
            Stroke::new(1.0_f32, Color32::from_rgb(130, 138, 150)),
        );

        let cursor_t = (theme.hue_deg / 360.0).clamp(0.0, 1.0);
        let cx = rect.left() + cursor_t * rect.width();
        painter.line_segment(
            [Pos2::new(cx, rect.top() - 1.0), Pos2::new(cx, rect.bottom() + 1.0)],
            Stroke::new(2.2_f32, Color32::WHITE),
        );
    }

    changed
}
