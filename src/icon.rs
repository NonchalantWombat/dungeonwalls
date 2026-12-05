use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};

use crate::theme::{shift_color32, UiTheme};

/// Draw a crisp, DPI-scalable castle battlement / dungeon wall emblem in the UI.
pub fn draw_dungeonwalls_icon(ui: &mut egui::Ui, size: f32, ui_theme: UiTheme) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    let painter = ui.painter_at(rect);

    let ox = rect.left();
    let oy = rect.top();
    let p = |nx: f32, ny: f32| Pos2::new(ox + nx * size, oy + ny * size);

    let fill_dark = shift_color32(Color32::from_rgb(36, 68, 118), ui_theme);
    let fill_mid = shift_color32(Color32::from_rgb(56, 108, 178), ui_theme);
    let fill_light = shift_color32(Color32::from_rgb(92, 156, 228), ui_theme);
    let accent = Color32::from_rgb(242, 214, 112);

    // Lower main stone wall block
    painter.add(egui::Shape::convex_polygon(
        vec![p(0.12, 0.36), p(0.88, 0.36), p(0.88, 0.86), p(0.12, 0.86)],
        fill_dark,
        Stroke::NONE,
    ));

    // Upper stone course highlight
    painter.add(egui::Shape::convex_polygon(
        vec![p(0.12, 0.36), p(0.88, 0.36), p(0.88, 0.60), p(0.12, 0.60)],
        fill_mid,
        Stroke::NONE,
    ));

    // Three merlons (battlement teeth)
    let merlons = [
        (0.12_f32, 0.31_f32),
        (0.405_f32, 0.595_f32),
        (0.69_f32, 0.88_f32),
    ];
    for (x0, x1) in merlons {
        painter.add(egui::Shape::convex_polygon(
            vec![p(x0, 0.16), p(x1, 0.16), p(x1, 0.36), p(x0, 0.36)],
            fill_light,
            Stroke::NONE,
        ));
    }

    let edge = Stroke::new(
        (size * 0.045).max(1.0),
        shift_color32(Color32::from_rgb(220, 236, 255), ui_theme),
    );
    let mortar = Stroke::new((size * 0.036).max(1.0), accent);

    // Mortar courses
    painter.line_segment([p(0.12, 0.60), p(0.88, 0.60)], mortar);
    painter.line_segment([p(0.38, 0.36), p(0.38, 0.60)], edge);
    painter.line_segment([p(0.64, 0.36), p(0.64, 0.60)], edge);
    painter.line_segment([p(0.50, 0.60), p(0.50, 0.86)], edge);
    painter.line_segment([p(0.26, 0.60), p(0.26, 0.86)], edge);
    painter.line_segment([p(0.74, 0.60), p(0.74, 0.86)], edge);

    // Outer battlement silhouette
    let outline = vec![
        p(0.12, 0.16),
        p(0.31, 0.16),
        p(0.31, 0.36),
        p(0.405, 0.36),
        p(0.405, 0.16),
        p(0.595, 0.16),
        p(0.595, 0.36),
        p(0.69, 0.36),
        p(0.69, 0.16),
        p(0.88, 0.16),
        p(0.88, 0.86),
        p(0.12, 0.86),
    ];
    painter.add(egui::Shape::closed_line(outline, edge));

    response.on_hover_text("DungeonWalls v1.0 — 3D Tabletop Dungeon Wall Generator")
}

/// Generate a 64x64 RGBA window icon of the battlement emblem for native OS taskbars.
#[cfg(not(target_arch = "wasm32"))]
pub fn create_window_icon() -> egui::IconData {
    let size: usize = 64;
    let mut rgba = vec![0u8; size * size * 4];

    for y in 0..size {
        let ny = (y as f32 + 0.5) / size as f32;
        for x in 0..size {
            let nx = (x as f32 + 0.5) / size as f32;
            let in_base = (0.12..=0.88).contains(&nx) && (0.36..=0.86).contains(&ny);
            let in_merlon = ((0.12..=0.31).contains(&nx)
                || (0.405..=0.595).contains(&nx)
                || (0.69..=0.88).contains(&nx))
                && (0.16..=0.36).contains(&ny);

            if !in_base && !in_merlon {
                continue;
            }

            let mut color = if in_merlon {
                [92u8, 156, 228, 255]
            } else if ny < 0.60 {
                [56u8, 108, 178, 255]
            } else {
                [36u8, 68, 118, 255]
            };

            let on_mortar = (ny - 0.60).abs() < 0.025 && (0.12..=0.88).contains(&nx);
            let on_border = (nx - 0.12).abs() < 0.025
                || (nx - 0.88).abs() < 0.025
                || (ny - 0.86).abs() < 0.025
                || (in_merlon && (ny - 0.16).abs() < 0.025);

            if on_mortar {
                color = [242, 214, 112, 255];
            } else if on_border {
                color = [220, 236, 255, 255];
            }

            let idx = (y * size + x) * 4;
            rgba[idx..idx + 4].copy_from_slice(&color);
        }
    }

    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}
