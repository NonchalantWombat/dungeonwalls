use eframe::egui::{self, Color32};

pub const UI_THEME_STORAGE_KEY: &str = "dungeonwalls_ui_theme";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UiTheme {
    #[default]
    SlateBlue,
    ObsidianGold,
    ForestMoss,
    CrimsonKeep,
    AmethystDusk,
    WarmEspresso,
}

#[derive(Debug, Clone, Copy)]
pub struct ThemePalette {
    pub swatch: Color32,
    pub list_bg: Color32,
    pub list_stroke: Color32,
    pub canvas_backdrop: Color32,
    pub board_fill: Color32,
    pub grid_minor: Color32,
    pub grid_major: Color32,
    pub grid_border: Color32,
    pub axis_label: Color32,
    pub wall_fill: Color32,
    pub wall_fill_selected: Color32,
    pub wall_outline: Color32,
    pub wall_outline_selected: Color32,
    pub line_straight: Color32,
    pub line_freehand: Color32,
    pub door_marker: Color32,
    pub door_marker_selected: Color32,
    pub badge_unselected: Color32,
    pub draft_stroke: Color32,
    pub draft_fill: Color32,
    pub marquee_fill: Color32,
    pub marquee_stroke: Color32,
    pub grid_3d_minor: [f32; 3],
    pub grid_3d_major: [f32; 3],
    pub grid_3d_border: [f32; 3],
    pub icon_dark: Color32,
    pub icon_mid: Color32,
    pub icon_light: Color32,
    pub icon_edge: Color32,
    pub icon_accent: Color32,
    pub default_wall_color: [f32; 3],
    pub default_top_color: [f32; 3],
}

struct ChromeSpec {
    panel_fill: Color32,
    window_fill: Color32,
    window_stroke: Color32,
    faint_bg: Color32,
    extreme_bg: Color32,
    code_bg: Color32,
    hyperlink: Color32,
    sel_bg: Color32,
    sel_stroke: Color32,
    widget_bg: Color32,
    widget_weak_bg: Color32,
    widget_stroke: Color32,
    hover_bg: Color32,
    hover_stroke: Color32,
    active_bg: Color32,
    active_stroke: Color32,
}

fn build_tinted_visuals(spec: ChromeSpec) -> egui::Visuals {
    let mut v = egui::Visuals::dark();
    v.panel_fill = spec.panel_fill;
    v.window_fill = spec.window_fill;
    v.window_stroke.color = spec.window_stroke;
    v.faint_bg_color = spec.faint_bg;
    v.extreme_bg_color = spec.extreme_bg;
    v.code_bg_color = spec.code_bg;
    v.hyperlink_color = spec.hyperlink;

    v.selection.bg_fill = spec.sel_bg;
    v.selection.stroke.color = spec.sel_stroke;

    v.widgets.noninteractive.bg_fill = spec.panel_fill;
    v.widgets.noninteractive.weak_bg_fill = spec.faint_bg;
    v.widgets.noninteractive.bg_stroke.color = spec.widget_stroke;
    v.widgets.noninteractive.fg_stroke.color = Color32::from_rgb(206, 209, 214);

    v.widgets.inactive.bg_fill = spec.widget_bg;
    v.widgets.inactive.weak_bg_fill = spec.widget_weak_bg;
    v.widgets.inactive.bg_stroke.color = spec.widget_stroke;
    v.widgets.inactive.fg_stroke.color = Color32::from_rgb(228, 230, 234);

    v.widgets.hovered.bg_fill = spec.hover_bg;
    v.widgets.hovered.weak_bg_fill = spec.hover_bg;
    v.widgets.hovered.bg_stroke.color = spec.hover_stroke;
    v.widgets.hovered.fg_stroke.color = Color32::WHITE;

    v.widgets.active.bg_fill = spec.active_bg;
    v.widgets.active.weak_bg_fill = spec.active_bg;
    v.widgets.active.bg_stroke.color = spec.active_stroke;
    v.widgets.active.fg_stroke.color = Color32::WHITE;

    v.widgets.open.bg_fill = spec.hover_bg;
    v.widgets.open.weak_bg_fill = spec.widget_bg;
    v.widgets.open.bg_stroke.color = spec.hover_stroke;
    v.widgets.open.fg_stroke.color = Color32::WHITE;

    v
}

impl UiTheme {
    pub const ALL: [UiTheme; 6] = [
        UiTheme::SlateBlue,
        UiTheme::ObsidianGold,
        UiTheme::ForestMoss,
        UiTheme::CrimsonKeep,
        UiTheme::AmethystDusk,
        UiTheme::WarmEspresso,
    ];

    pub fn label(self) -> &'static str {
        match self {
            UiTheme::SlateBlue => "Slate Blue (Default)",
            UiTheme::ObsidianGold => "Obsidian & Gold",
            UiTheme::ForestMoss => "Forest Moss",
            UiTheme::CrimsonKeep => "Crimson Keep",
            UiTheme::AmethystDusk => "Amethyst Dusk",
            UiTheme::WarmEspresso => "Warm Espresso",
        }
    }

    pub fn storage_key(self) -> &'static str {
        match self {
            UiTheme::SlateBlue => "slate_blue",
            UiTheme::ObsidianGold => "obsidian_gold",
            UiTheme::ForestMoss => "forest_moss",
            UiTheme::CrimsonKeep => "crimson_keep",
            UiTheme::AmethystDusk => "amethyst_dusk",
            UiTheme::WarmEspresso => "warm_espresso",
        }
    }

    pub fn from_storage_key(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.storage_key() == s.trim())
    }

    pub fn palette(self) -> ThemePalette {
        match self {
            UiTheme::SlateBlue => ThemePalette {
                swatch: Color32::from_rgb(92, 156, 228),
                list_bg: Color32::from_rgb(20, 23, 30),
                list_stroke: Color32::from_rgb(72, 82, 102),
                canvas_backdrop: Color32::from_rgb(24, 27, 34),
                board_fill: Color32::from_rgb(30, 35, 46),
                grid_minor: Color32::from_rgb(39, 46, 59),
                grid_major: Color32::from_rgb(58, 70, 92),
                grid_border: Color32::from_rgb(95, 138, 196),
                axis_label: Color32::from_rgb(138, 152, 176),
                wall_fill: Color32::from_rgba_unmultiplied(92, 138, 196, 52),
                wall_fill_selected: Color32::from_rgba_unmultiplied(105, 195, 255, 78),
                wall_outline: Color32::from_rgb(95, 130, 175),
                wall_outline_selected: Color32::from_rgb(130, 215, 255),
                line_straight: Color32::from_rgb(107, 200, 255),
                line_freehand: Color32::from_rgb(242, 193, 90),
                door_marker: Color32::from_rgb(242, 165, 75),
                door_marker_selected: Color32::from_rgb(255, 205, 105),
                badge_unselected: Color32::from_rgb(180, 195, 220),
                draft_stroke: Color32::from_rgb(125, 225, 255),
                draft_fill: Color32::from_rgba_unmultiplied(105, 195, 255, 45),
                marquee_fill: Color32::from_rgba_unmultiplied(115, 200, 255, 36),
                marquee_stroke: Color32::from_rgb(115, 200, 255),
                grid_3d_minor: [0.18, 0.21, 0.27],
                grid_3d_major: [0.30, 0.36, 0.46],
                grid_3d_border: [0.46, 0.65, 0.88],
                icon_dark: Color32::from_rgb(36, 68, 118),
                icon_mid: Color32::from_rgb(56, 108, 178),
                icon_light: Color32::from_rgb(92, 156, 228),
                icon_edge: Color32::from_rgb(220, 236, 255),
                icon_accent: Color32::from_rgb(242, 214, 112),
                default_wall_color: [0.56, 0.59, 0.64],
                default_top_color: [0.38, 0.46, 0.58],
            },
            UiTheme::ObsidianGold => ThemePalette {
                swatch: Color32::from_rgb(212, 168, 82),
                list_bg: Color32::from_rgb(21, 20, 23),
                list_stroke: Color32::from_rgb(92, 78, 52),
                canvas_backdrop: Color32::from_rgb(22, 21, 24),
                board_fill: Color32::from_rgb(30, 29, 34),
                grid_minor: Color32::from_rgb(42, 39, 44),
                grid_major: Color32::from_rgb(66, 60, 56),
                grid_border: Color32::from_rgb(188, 148, 78),
                axis_label: Color32::from_rgb(176, 158, 126),
                wall_fill: Color32::from_rgba_unmultiplied(178, 142, 76, 54),
                wall_fill_selected: Color32::from_rgba_unmultiplied(235, 192, 102, 82),
                wall_outline: Color32::from_rgb(166, 134, 78),
                wall_outline_selected: Color32::from_rgb(245, 208, 122),
                line_straight: Color32::from_rgb(226, 184, 96),
                line_freehand: Color32::from_rgb(122, 204, 188),
                door_marker: Color32::from_rgb(232, 132, 92),
                door_marker_selected: Color32::from_rgb(252, 168, 124),
                badge_unselected: Color32::from_rgb(208, 192, 158),
                draft_stroke: Color32::from_rgb(242, 206, 120),
                draft_fill: Color32::from_rgba_unmultiplied(212, 168, 82, 46),
                marquee_fill: Color32::from_rgba_unmultiplied(218, 178, 96, 36),
                marquee_stroke: Color32::from_rgb(218, 178, 96),
                grid_3d_minor: [0.22, 0.20, 0.21],
                grid_3d_major: [0.38, 0.34, 0.29],
                grid_3d_border: [0.78, 0.62, 0.33],
                icon_dark: Color32::from_rgb(68, 56, 36),
                icon_mid: Color32::from_rgb(116, 92, 52),
                icon_light: Color32::from_rgb(184, 146, 76),
                icon_edge: Color32::from_rgb(248, 232, 192),
                icon_accent: Color32::from_rgb(128, 214, 196),
                default_wall_color: [0.48, 0.46, 0.44],
                default_top_color: [0.68, 0.56, 0.34],
            },
            UiTheme::ForestMoss => ThemePalette {
                swatch: Color32::from_rgb(104, 176, 134),
                list_bg: Color32::from_rgb(18, 25, 22),
                list_stroke: Color32::from_rgb(64, 92, 78),
                canvas_backdrop: Color32::from_rgb(20, 27, 24),
                board_fill: Color32::from_rgb(26, 36, 31),
                grid_minor: Color32::from_rgb(36, 49, 43),
                grid_major: Color32::from_rgb(54, 76, 65),
                grid_border: Color32::from_rgb(98, 164, 126),
                axis_label: Color32::from_rgb(138, 172, 152),
                wall_fill: Color32::from_rgba_unmultiplied(88, 154, 118, 54),
                wall_fill_selected: Color32::from_rgba_unmultiplied(128, 218, 164, 80),
                wall_outline: Color32::from_rgb(92, 148, 116),
                wall_outline_selected: Color32::from_rgb(142, 228, 176),
                line_straight: Color32::from_rgb(118, 212, 156),
                line_freehand: Color32::from_rgb(232, 188, 102),
                door_marker: Color32::from_rgb(236, 158, 86),
                door_marker_selected: Color32::from_rgb(252, 196, 118),
                badge_unselected: Color32::from_rgb(176, 208, 188),
                draft_stroke: Color32::from_rgb(140, 226, 174),
                draft_fill: Color32::from_rgba_unmultiplied(104, 186, 138, 46),
                marquee_fill: Color32::from_rgba_unmultiplied(116, 204, 152, 36),
                marquee_stroke: Color32::from_rgb(116, 204, 152),
                grid_3d_minor: [0.16, 0.22, 0.19],
                grid_3d_major: [0.27, 0.39, 0.33],
                grid_3d_border: [0.43, 0.72, 0.55],
                icon_dark: Color32::from_rgb(34, 72, 54),
                icon_mid: Color32::from_rgb(54, 112, 82),
                icon_light: Color32::from_rgb(94, 164, 124),
                icon_edge: Color32::from_rgb(214, 242, 224),
                icon_accent: Color32::from_rgb(238, 204, 116),
                default_wall_color: [0.50, 0.58, 0.52],
                default_top_color: [0.34, 0.47, 0.39],
            },
            UiTheme::CrimsonKeep => ThemePalette {
                swatch: Color32::from_rgb(198, 92, 108),
                list_bg: Color32::from_rgb(26, 20, 23),
                list_stroke: Color32::from_rgb(98, 64, 74),
                canvas_backdrop: Color32::from_rgb(28, 22, 25),
                board_fill: Color32::from_rgb(38, 29, 34),
                grid_minor: Color32::from_rgb(50, 38, 44),
                grid_major: Color32::from_rgb(76, 56, 65),
                grid_border: Color32::from_rgb(184, 96, 114),
                axis_label: Color32::from_rgb(178, 144, 154),
                wall_fill: Color32::from_rgba_unmultiplied(178, 86, 104, 54),
                wall_fill_selected: Color32::from_rgba_unmultiplied(238, 128, 148, 80),
                wall_outline: Color32::from_rgb(168, 88, 104),
                wall_outline_selected: Color32::from_rgb(246, 148, 166),
                line_straight: Color32::from_rgb(228, 118, 138),
                line_freehand: Color32::from_rgb(126, 198, 232),
                door_marker: Color32::from_rgb(242, 196, 104),
                door_marker_selected: Color32::from_rgb(255, 224, 140),
                badge_unselected: Color32::from_rgb(212, 178, 186),
                draft_stroke: Color32::from_rgb(242, 140, 158),
                draft_fill: Color32::from_rgba_unmultiplied(212, 102, 122, 46),
                marquee_fill: Color32::from_rgba_unmultiplied(220, 114, 134, 36),
                marquee_stroke: Color32::from_rgb(220, 114, 134),
                grid_3d_minor: [0.24, 0.18, 0.21],
                grid_3d_major: [0.40, 0.29, 0.34],
                grid_3d_border: [0.78, 0.42, 0.49],
                icon_dark: Color32::from_rgb(86, 36, 48),
                icon_mid: Color32::from_rgb(134, 54, 72),
                icon_light: Color32::from_rgb(196, 88, 108),
                icon_edge: Color32::from_rgb(248, 222, 228),
                icon_accent: Color32::from_rgb(244, 212, 118),
                default_wall_color: [0.60, 0.51, 0.53],
                default_top_color: [0.58, 0.34, 0.39],
            },
            UiTheme::AmethystDusk => ThemePalette {
                swatch: Color32::from_rgb(148, 124, 224),
                list_bg: Color32::from_rgb(22, 20, 30),
                list_stroke: Color32::from_rgb(82, 72, 116),
                canvas_backdrop: Color32::from_rgb(24, 22, 33),
                board_fill: Color32::from_rgb(32, 29, 44),
                grid_minor: Color32::from_rgb(44, 40, 60),
                grid_major: Color32::from_rgb(68, 62, 92),
                grid_border: Color32::from_rgb(138, 118, 208),
                axis_label: Color32::from_rgb(162, 150, 196),
                wall_fill: Color32::from_rgba_unmultiplied(132, 112, 198, 54),
                wall_fill_selected: Color32::from_rgba_unmultiplied(178, 158, 248, 80),
                wall_outline: Color32::from_rgb(126, 108, 186),
                wall_outline_selected: Color32::from_rgb(194, 176, 255),
                line_straight: Color32::from_rgb(168, 148, 242),
                line_freehand: Color32::from_rgb(240, 196, 112),
                door_marker: Color32::from_rgb(242, 165, 92),
                door_marker_selected: Color32::from_rgb(255, 205, 128),
                badge_unselected: Color32::from_rgb(194, 184, 224),
                draft_stroke: Color32::from_rgb(188, 168, 252),
                draft_fill: Color32::from_rgba_unmultiplied(148, 128, 228, 46),
                marquee_fill: Color32::from_rgba_unmultiplied(162, 142, 236, 36),
                marquee_stroke: Color32::from_rgb(162, 142, 236),
                grid_3d_minor: [0.21, 0.19, 0.28],
                grid_3d_major: [0.35, 0.31, 0.46],
                grid_3d_border: [0.60, 0.52, 0.86],
                icon_dark: Color32::from_rgb(54, 44, 98),
                icon_mid: Color32::from_rgb(86, 70, 148),
                icon_light: Color32::from_rgb(138, 116, 212),
                icon_edge: Color32::from_rgb(232, 224, 255),
                icon_accent: Color32::from_rgb(244, 212, 116),
                default_wall_color: [0.55, 0.53, 0.63],
                default_top_color: [0.44, 0.39, 0.62],
            },
            UiTheme::WarmEspresso => ThemePalette {
                swatch: Color32::from_rgb(198, 132, 92),
                list_bg: Color32::from_rgb(26, 22, 19),
                list_stroke: Color32::from_rgb(96, 76, 62),
                canvas_backdrop: Color32::from_rgb(28, 24, 21),
                board_fill: Color32::from_rgb(38, 32, 28),
                grid_minor: Color32::from_rgb(50, 42, 37),
                grid_major: Color32::from_rgb(76, 64, 56),
                grid_border: Color32::from_rgb(184, 126, 92),
                axis_label: Color32::from_rgb(178, 154, 138),
                wall_fill: Color32::from_rgba_unmultiplied(178, 120, 86, 54),
                wall_fill_selected: Color32::from_rgba_unmultiplied(232, 166, 122, 82),
                wall_outline: Color32::from_rgb(168, 116, 86),
                wall_outline_selected: Color32::from_rgb(242, 182, 140),
                line_straight: Color32::from_rgb(222, 154, 110),
                line_freehand: Color32::from_rgb(126, 196, 182),
                door_marker: Color32::from_rgb(245, 204, 120),
                door_marker_selected: Color32::from_rgb(255, 226, 152),
                badge_unselected: Color32::from_rgb(210, 188, 172),
                draft_stroke: Color32::from_rgb(236, 176, 132),
                draft_fill: Color32::from_rgba_unmultiplied(198, 136, 96, 46),
                marquee_fill: Color32::from_rgba_unmultiplied(212, 148, 108, 36),
                marquee_stroke: Color32::from_rgb(212, 148, 108),
                grid_3d_minor: [0.24, 0.20, 0.17],
                grid_3d_major: [0.39, 0.33, 0.28],
                grid_3d_border: [0.76, 0.54, 0.40],
                icon_dark: Color32::from_rgb(84, 52, 36),
                icon_mid: Color32::from_rgb(132, 82, 56),
                icon_light: Color32::from_rgb(192, 126, 88),
                icon_edge: Color32::from_rgb(246, 228, 214),
                icon_accent: Color32::from_rgb(242, 210, 120),
                default_wall_color: [0.62, 0.54, 0.48],
                default_top_color: [0.54, 0.39, 0.31],
            },
        }
    }

    pub fn build_egui_visuals(self) -> egui::Visuals {
        match self {
            UiTheme::SlateBlue => egui::Visuals::dark(),
            UiTheme::ObsidianGold => build_tinted_visuals(ChromeSpec {
                panel_fill: Color32::from_rgb(24, 23, 25),
                window_fill: Color32::from_rgb(28, 27, 30),
                window_stroke: Color32::from_rgb(82, 70, 48),
                faint_bg: Color32::from_rgb(31, 29, 32),
                extreme_bg: Color32::from_rgb(16, 15, 18),
                code_bg: Color32::from_rgb(36, 33, 35),
                hyperlink: Color32::from_rgb(228, 188, 102),
                sel_bg: Color32::from_rgb(112, 84, 34),
                sel_stroke: Color32::from_rgb(238, 198, 114),
                widget_bg: Color32::from_rgb(42, 39, 41),
                widget_weak_bg: Color32::from_rgb(35, 33, 35),
                widget_stroke: Color32::from_rgb(78, 68, 52),
                hover_bg: Color32::from_rgb(58, 52, 46),
                hover_stroke: Color32::from_rgb(196, 158, 84),
                active_bg: Color32::from_rgb(92, 74, 42),
                active_stroke: Color32::from_rgb(238, 198, 114),
            }),
            UiTheme::ForestMoss => build_tinted_visuals(ChromeSpec {
                panel_fill: Color32::from_rgb(21, 27, 24),
                window_fill: Color32::from_rgb(25, 32, 28),
                window_stroke: Color32::from_rgb(58, 84, 70),
                faint_bg: Color32::from_rgb(27, 35, 31),
                extreme_bg: Color32::from_rgb(14, 19, 17),
                code_bg: Color32::from_rgb(30, 40, 35),
                hyperlink: Color32::from_rgb(118, 212, 156),
                sel_bg: Color32::from_rgb(38, 88, 64),
                sel_stroke: Color32::from_rgb(142, 224, 174),
                widget_bg: Color32::from_rgb(34, 46, 40),
                widget_weak_bg: Color32::from_rgb(29, 39, 34),
                widget_stroke: Color32::from_rgb(58, 82, 69),
                hover_bg: Color32::from_rgb(44, 64, 54),
                hover_stroke: Color32::from_rgb(104, 176, 134),
                active_bg: Color32::from_rgb(48, 92, 68),
                active_stroke: Color32::from_rgb(142, 224, 174),
            }),
            UiTheme::CrimsonKeep => build_tinted_visuals(ChromeSpec {
                panel_fill: Color32::from_rgb(28, 22, 25),
                window_fill: Color32::from_rgb(33, 25, 29),
                window_stroke: Color32::from_rgb(92, 58, 68),
                faint_bg: Color32::from_rgb(35, 27, 31),
                extreme_bg: Color32::from_rgb(19, 14, 17),
                code_bg: Color32::from_rgb(42, 31, 36),
                hyperlink: Color32::from_rgb(232, 126, 146),
                sel_bg: Color32::from_rgb(104, 42, 56),
                sel_stroke: Color32::from_rgb(242, 146, 164),
                widget_bg: Color32::from_rgb(46, 35, 40),
                widget_weak_bg: Color32::from_rgb(39, 30, 34),
                widget_stroke: Color32::from_rgb(86, 58, 66),
                hover_bg: Color32::from_rgb(64, 44, 52),
                hover_stroke: Color32::from_rgb(198, 102, 120),
                active_bg: Color32::from_rgb(102, 48, 62),
                active_stroke: Color32::from_rgb(242, 146, 164),
            }),
            UiTheme::AmethystDusk => build_tinted_visuals(ChromeSpec {
                panel_fill: Color32::from_rgb(24, 22, 33),
                window_fill: Color32::from_rgb(28, 26, 39),
                window_stroke: Color32::from_rgb(76, 68, 108),
                faint_bg: Color32::from_rgb(31, 28, 42),
                extreme_bg: Color32::from_rgb(16, 15, 23),
                code_bg: Color32::from_rgb(36, 33, 49),
                hyperlink: Color32::from_rgb(174, 154, 246),
                sel_bg: Color32::from_rgb(68, 56, 122),
                sel_stroke: Color32::from_rgb(194, 176, 255),
                widget_bg: Color32::from_rgb(40, 37, 56),
                widget_weak_bg: Color32::from_rgb(34, 31, 47),
                widget_stroke: Color32::from_rgb(74, 66, 104),
                hover_bg: Color32::from_rgb(54, 48, 78),
                hover_stroke: Color32::from_rgb(148, 128, 226),
                active_bg: Color32::from_rgb(76, 64, 126),
                active_stroke: Color32::from_rgb(194, 176, 255),
            }),
            UiTheme::WarmEspresso => build_tinted_visuals(ChromeSpec {
                panel_fill: Color32::from_rgb(28, 24, 21),
                window_fill: Color32::from_rgb(33, 28, 24),
                window_stroke: Color32::from_rgb(88, 70, 58),
                faint_bg: Color32::from_rgb(35, 30, 26),
                extreme_bg: Color32::from_rgb(19, 16, 14),
                code_bg: Color32::from_rgb(42, 35, 30),
                hyperlink: Color32::from_rgb(226, 158, 114),
                sel_bg: Color32::from_rgb(104, 66, 44),
                sel_stroke: Color32::from_rgb(242, 182, 140),
                widget_bg: Color32::from_rgb(46, 38, 33),
                widget_weak_bg: Color32::from_rgb(39, 33, 29),
                widget_stroke: Color32::from_rgb(84, 68, 56),
                hover_bg: Color32::from_rgb(64, 52, 44),
                hover_stroke: Color32::from_rgb(194, 134, 96),
                active_bg: Color32::from_rgb(98, 66, 46),
                active_stroke: Color32::from_rgb(242, 182, 140),
            }),
        }
    }
}
