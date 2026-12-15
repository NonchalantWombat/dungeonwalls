use serde::{Deserialize, Serialize};

pub const MM_PER_INCH: f32 = 25.4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViewMode {
    View2D,
    View3D,
    Split,
}

impl ViewMode {
    pub fn label(self) -> &'static str {
        match self {
            ViewMode::View2D => "2D Blueprint",
            ViewMode::View3D => "3D Model",
            ViewMode::Split => "Split (2D + 3D)",
        }
    }

    pub fn shows_2d(self) -> bool {
        matches!(self, ViewMode::View2D | ViewMode::Split)
    }

    pub fn shows_3d(self) -> bool {
        matches!(self, ViewMode::View3D | ViewMode::Split)
    }

    pub fn toggle_2d(self) -> Self {
        match self {
            ViewMode::View2D => ViewMode::View2D,
            ViewMode::View3D => ViewMode::Split,
            ViewMode::Split => ViewMode::View3D,
        }
    }

    pub fn toggle_3d(self) -> Self {
        match self {
            ViewMode::View2D => ViewMode::Split,
            ViewMode::View3D => ViewMode::View3D,
            ViewMode::Split => ViewMode::View2D,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrawTool {
    Select,
    StraightLine,
    Freehand,
    Rectangle,
    Circle,
    Polygon,
    Door,
    Window,
    Column,
}

impl DrawTool {
    pub const ALL: [DrawTool; 9] = [
        DrawTool::Select,
        DrawTool::StraightLine,
        DrawTool::Freehand,
        DrawTool::Rectangle,
        DrawTool::Circle,
        DrawTool::Polygon,
        DrawTool::Door,
        DrawTool::Window,
        DrawTool::Column,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DrawTool::Select => "Select",
            DrawTool::StraightLine => "Straight Line",
            DrawTool::Freehand => "Freehand",
            DrawTool::Rectangle => "Rectangle",
            DrawTool::Circle => "Circle",
            DrawTool::Polygon => "Polygon",
            DrawTool::Door => "Door",
            DrawTool::Window => "Window",
            DrawTool::Column => "Column",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            DrawTool::Select => "Click to select, drag to move, or drag handles to reshape (V)",
            DrawTool::StraightLine => "Click snapped points; click start to close, double-click/Enter/right-click to finish (L)",
            DrawTool::Freehand => "Press and drag to draw organic curve; close near start (F)",
            DrawTool::Rectangle => "Press and drag corner-to-corner to draw a rectangle (R)",
            DrawTool::Circle => "Press center and drag radius to draw a circle (C)",
            DrawTool::Polygon => "Click vertices (or drag regular polygon) to draw an enclosed polygon (P)",
            DrawTool::Door => "Click any non-filled wall to add a doorway break; right-click a door to remove it (D)",
            DrawTool::Window => "Click any non-filled wall to add a window cutout; right-click a window to remove it (W)",
            DrawTool::Column => "Click any wall vertex to add a stone or wood accent column; right-click a column to remove it (K)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PolygonToolMode {
    FreeClick,
    Regular { sides: u32 },
}

impl Default for PolygonToolMode {
    fn default() -> Self {
        PolygonToolMode::Regular { sides: 6 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FillMode {
    Hollow,
    Filled,
    Rocks,
    Roof,
}

impl FillMode {
    pub fn label(self) -> &'static str {
        match self {
            FillMode::Hollow => "Hollow",
            FillMode::Filled => "Filled",
            FillMode::Rocks => "Rocks",
            FillMode::Roof => "Roof",
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            FillMode::Hollow => "H",
            FillMode::Filled => "F",
            FillMode::Rocks => "R",
            FillMode::Roof => "Rf",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PresetTexture {
    None,
    StoneBrick,
    Cobblestone,
    WoodPlanks,
    CaveRock,
    Custom,
}

impl PresetTexture {
    pub const BUILTIN: [PresetTexture; 5] = [
        PresetTexture::None,
        PresetTexture::StoneBrick,
        PresetTexture::Cobblestone,
        PresetTexture::WoodPlanks,
        PresetTexture::CaveRock,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PresetTexture::None => "None (Flat)",
            PresetTexture::StoneBrick => "Stone Brick",
            PresetTexture::Cobblestone => "Cobblestone",
            PresetTexture::WoodPlanks => "Wood Planks",
            PresetTexture::CaveRock => "Cave Rock",
            PresetTexture::Custom => "Custom Image",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildPlatePreset {
    Default8x8,
    BambuA1Mini,
    Ender3K1,
    PrusaMk4s,
    PrusaCoreOne,
    BambuP1s,
    CrealityK1Max,
    BambuH2c,
    PrusaXl,
}

impl BuildPlatePreset {
    pub const ALL: [BuildPlatePreset; 9] = [
        BuildPlatePreset::Default8x8,
        BuildPlatePreset::BambuA1Mini,
        BuildPlatePreset::Ender3K1,
        BuildPlatePreset::PrusaMk4s,
        BuildPlatePreset::PrusaCoreOne,
        BuildPlatePreset::BambuP1s,
        BuildPlatePreset::CrealityK1Max,
        BuildPlatePreset::BambuH2c,
        BuildPlatePreset::PrusaXl,
    ];

    pub fn size_mm(self) -> (f32, f32) {
        match self {
            BuildPlatePreset::Default8x8 => (203.2, 203.2),
            BuildPlatePreset::BambuA1Mini => (180.0, 180.0),
            BuildPlatePreset::Ender3K1 => (220.0, 220.0),
            BuildPlatePreset::PrusaMk4s => (250.0, 210.0),
            BuildPlatePreset::PrusaCoreOne => (250.0, 220.0),
            BuildPlatePreset::BambuP1s => (256.0, 256.0),
            BuildPlatePreset::CrealityK1Max => (300.0, 300.0),
            BuildPlatePreset::BambuH2c => (330.0, 320.0),
            BuildPlatePreset::PrusaXl => (360.0, 360.0),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            BuildPlatePreset::Default8x8 => "Default (8.0×8.0\" / 203×203 mm)",
            BuildPlatePreset::BambuA1Mini => "Bambu A1 mini (180×180 mm / 7.1×7.1\")",
            BuildPlatePreset::Ender3K1 => "Ender 3 / K1 (220×220 mm / 8.7×8.7\")",
            BuildPlatePreset::PrusaMk4s => "Prusa MK4S (250×210 mm / 9.8×8.3\")",
            BuildPlatePreset::PrusaCoreOne => "Prusa CORE One (250×220 mm / 9.8×8.7\")",
            BuildPlatePreset::BambuP1s => "Bambu P1S / X1C / A1 (256×256 mm / 10.1×10.1\")",
            BuildPlatePreset::CrealityK1Max => "Creality K1 Max (300×300 mm / 11.8×11.8\")",
            BuildPlatePreset::BambuH2c => "Bambu H2C (330×320 mm / 13.0×12.6\")",
            BuildPlatePreset::PrusaXl => "Prusa XL (360×360 mm / 14.2×14.2\")",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            BuildPlatePreset::Default8x8 => "Default (8×8\")",
            BuildPlatePreset::BambuA1Mini => "Bambu A1 mini (180×180 mm)",
            BuildPlatePreset::Ender3K1 => "Ender 3 / K1 (220×220 mm)",
            BuildPlatePreset::PrusaMk4s => "Prusa MK4S (250×210 mm)",
            BuildPlatePreset::PrusaCoreOne => "Prusa CORE One (250×220 mm)",
            BuildPlatePreset::BambuP1s => "Bambu P1S / X1C (256×256 mm)",
            BuildPlatePreset::CrealityK1Max => "Creality K1 Max (300×300 mm)",
            BuildPlatePreset::BambuH2c => "Bambu H2C (330×320 mm)",
            BuildPlatePreset::PrusaXl => "Prusa XL (360×360 mm)",
        }
    }

    pub fn detect(grid: &GridConfig) -> Option<BuildPlatePreset> {
        let cur_w = grid.width_mm();
        let cur_h = grid.height_mm();
        Self::ALL.into_iter().find(|&p| {
            let (pw, ph) = p.size_mm();
            (cur_w - pw).abs() < 0.6 && (cur_h - ph).abs() < 0.6
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridConfig {
    pub width_squares: f32,
    pub height_squares: f32,
    pub square_size_in: f32,
    pub snap_increment: f32,
}

impl Default for GridConfig {
    fn default() -> Self {
        Self {
            width_squares: 8.0,
            height_squares: 8.0,
            square_size_in: 1.0,
            snap_increment: 0.25,
        }
    }
}

impl GridConfig {
    pub fn square_size_mm(&self) -> f32 {
        self.square_size_in * MM_PER_INCH
    }

    pub fn width_in(&self) -> f32 {
        self.width_squares * self.square_size_in
    }

    pub fn height_in(&self) -> f32 {
        self.height_squares * self.square_size_in
    }

    pub fn width_mm(&self) -> f32 {
        self.width_squares * self.square_size_mm()
    }

    pub fn height_mm(&self) -> f32 {
        self.height_squares * self.square_size_mm()
    }

    pub fn apply_build_plate(&mut self, preset: BuildPlatePreset) {
        let (w_mm, h_mm) = preset.size_mm();
        let sq_mm = self.square_size_mm().max(1.0);
        self.width_squares = (w_mm / sq_mm).clamp(1.0, 30.0);
        self.height_squares = (h_mm / sq_mm).clamp(1.0, 30.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TopStyle {
    #[default]
    Flat,
    Jagged,
    Domed,
}

impl TopStyle {
    pub const ALL: [TopStyle; 3] = [TopStyle::Flat, TopStyle::Jagged, TopStyle::Domed];

    pub fn label(self) -> &'static str {
        match self {
            TopStyle::Flat => "Flat",
            TopStyle::Jagged => "Jagged",
            TopStyle::Domed => "Domed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DoorFrameStyle {
    #[default]
    None,
    WoodenPillars,
    StoneColumns,
    StonePilasters,
    CavePillars,
}

impl DoorFrameStyle {
    pub const ALL: [DoorFrameStyle; 5] = [
        DoorFrameStyle::None,
        DoorFrameStyle::WoodenPillars,
        DoorFrameStyle::StoneColumns,
        DoorFrameStyle::StonePilasters,
        DoorFrameStyle::CavePillars,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DoorFrameStyle::None => "None (Open Break)",
            DoorFrameStyle::WoodenPillars => "Wooden Pillars",
            DoorFrameStyle::StoneColumns => "Stone Columns",
            DoorFrameStyle::StonePilasters => "Stone Pilasters",
            DoorFrameStyle::CavePillars => "Rough Stone Pillars",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            DoorFrameStyle::None => "None",
            DoorFrameStyle::WoodenPillars => "Wooden Pillars",
            DoorFrameStyle::StoneColumns => "Stone Columns",
            DoorFrameStyle::StonePilasters => "Stone Pilasters",
            DoorFrameStyle::CavePillars => "Rough Stone",
        }
    }

    pub fn lintel_label(self) -> &'static str {
        match self {
            DoorFrameStyle::None => "Top Beam / Arch",
            DoorFrameStyle::WoodenPillars => "Wooden Lintel Beam",
            DoorFrameStyle::StoneColumns => "Stone Archway",
            DoorFrameStyle::StonePilasters => "Keystone Lintel",
            DoorFrameStyle::CavePillars => "Rough Rock Arch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WindowFrameStyle {
    None,
    #[default]
    WoodenFrame,
    WoodenMullions,
    StoneFrame,
    DungeonBars,
}

impl WindowFrameStyle {
    pub const ALL: [WindowFrameStyle; 5] = [
        WindowFrameStyle::None,
        WindowFrameStyle::WoodenFrame,
        WindowFrameStyle::WoodenMullions,
        WindowFrameStyle::StoneFrame,
        WindowFrameStyle::DungeonBars,
    ];

    pub fn label(self) -> &'static str {
        match self {
            WindowFrameStyle::None => "None (Open Cutout)",
            WindowFrameStyle::WoodenFrame => "Wooden Frame",
            WindowFrameStyle::WoodenMullions => "Wooden Mullions",
            WindowFrameStyle::StoneFrame => "Stone Frame",
            WindowFrameStyle::DungeonBars => "Stone + Iron Bars",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            WindowFrameStyle::None => "None",
            WindowFrameStyle::WoodenFrame => "Wooden",
            WindowFrameStyle::WoodenMullions => "Wood + Cross",
            WindowFrameStyle::StoneFrame => "Stone",
            WindowFrameStyle::DungeonBars => "Iron Bars",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WindowShape {
    #[default]
    Square,
    PointedArch,
    RoundArch,
    Triangular,
}

impl WindowShape {
    pub const ALL: [WindowShape; 4] = [
        WindowShape::Square,
        WindowShape::PointedArch,
        WindowShape::RoundArch,
        WindowShape::Triangular,
    ];

    pub fn label(self) -> &'static str {
        match self {
            WindowShape::Square => "Square",
            WindowShape::PointedArch => "Pointed Arch (Gothic)",
            WindowShape::RoundArch => "Round Arch",
            WindowShape::Triangular => "Triangular (Gable)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            WindowShape::Square => "Square",
            WindowShape::PointedArch => "Pointed Arch",
            WindowShape::RoundArch => "Round Arch",
            WindowShape::Triangular => "Triangular",
        }
    }
}

fn default_jagged_amp() -> f32 {
    6.0
}
fn default_jagged_freq() -> f32 {
    1.0
}
fn default_dome_height() -> f32 {
    15.0
}
fn default_dome_roundness() -> f32 {
    0.5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WallConfig {
    pub thickness_mm: f32,
    pub height_mm: f32,
    #[serde(default)]
    pub top_style: TopStyle,
    #[serde(default = "default_jagged_amp")]
    pub jagged_amplitude_mm: f32,
    #[serde(default = "default_jagged_freq")]
    pub jagged_frequency: f32,
    #[serde(default = "default_dome_height")]
    pub dome_height_mm: f32,
    #[serde(default = "default_dome_roundness")]
    pub dome_roundness: f32,
    #[serde(default)]
    pub door_frame_style: DoorFrameStyle,
    #[serde(default)]
    pub door_frame_lintel: bool,
    #[serde(default)]
    pub window_frame_style: WindowFrameStyle,
    #[serde(default)]
    pub window_shape: WindowShape,
}

impl Default for WallConfig {
    fn default() -> Self {
        Self {
            thickness_mm: 6.35, // 0.25 inch
            height_mm: 50.8,    // 2.0 inch
            top_style: TopStyle::Flat,
            jagged_amplitude_mm: default_jagged_amp(),
            jagged_frequency: default_jagged_freq(),
            dome_height_mm: default_dome_height(),
            dome_roundness: default_dome_roundness(),
            door_frame_style: DoorFrameStyle::None,
            door_frame_lintel: false,
            window_frame_style: WindowFrameStyle::default(),
            window_shape: WindowShape::default(),
        }
    }
}

fn default_grime_depth_mm() -> f32 {
    0.65
}
fn default_grime_scale_mm() -> f32 {
    16.0
}
fn default_grime_roughness() -> f32 {
    0.55
}
fn default_grime_wear() -> f32 {
    0.35
}
fn default_grime_base_buildup() -> f32 {
    0.45
}
fn default_grime_seed() -> u32 {
    1337
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextureConfig {
    pub preset: PresetTexture,
    pub custom_name: Option<String>,
    pub relief_depth_mm: f32,
    pub tile_size_in: f32,
    pub invert: bool,
    pub contrast: f32,
    pub blur_passes: u32,
    pub texture_top: bool,
    pub mesh_step_mm: f32,
    #[serde(default)]
    pub grime_enabled: bool,
    #[serde(default = "default_grime_depth_mm")]
    pub grime_depth_mm: f32,
    #[serde(default = "default_grime_scale_mm")]
    pub grime_scale_mm: f32,
    #[serde(default = "default_grime_roughness")]
    pub grime_roughness: f32,
    #[serde(default = "default_grime_wear")]
    pub grime_wear: f32,
    #[serde(default = "default_grime_base_buildup")]
    pub grime_base_buildup: f32,
    #[serde(default = "default_grime_seed")]
    pub grime_seed: u32,
}

impl TextureConfig {
    /// Returns true if the organic grime/weathering layer alters geometry on walls or tops.
    pub fn has_grime_effect(&self, has_base_hm: bool) -> bool {
        self.grime_enabled
            && (self.grime_depth_mm > 0.01 || (has_base_hm && self.grime_wear > 0.01))
    }
}

impl Default for TextureConfig {
    fn default() -> Self {
        Self {
            preset: PresetTexture::StoneBrick,
            custom_name: None,
            relief_depth_mm: 1.2,
            tile_size_in: 1.0,
            invert: false,
            contrast: 1.0,
            blur_passes: 0,
            texture_top: false,
            mesh_step_mm: 0.6,
            grime_enabled: false,
            grime_depth_mm: default_grime_depth_mm(),
            grime_scale_mm: default_grime_scale_mm(),
            grime_roughness: default_grime_roughness(),
            grime_wear: default_grime_wear(),
            grime_base_buildup: default_grime_base_buildup(),
            grime_seed: default_grime_seed(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegularPolyInfo {
    pub center: [f32; 2],
    pub radius: f32,
    pub sides: u32,
    pub rotation_rad: f32,
}

impl RegularPolyInfo {
    pub fn compute_points(&self) -> Vec<[f32; 2]> {
        let sides = self.sides.max(3) as usize;
        let r = self.radius.max(0.05);
        (0..sides)
            .map(|i| {
                let ang = self.rotation_rad + (i as f32) * (std::f32::consts::TAU / sides as f32);
                [
                    self.center[0] + ang.cos() * r,
                    self.center[1] + ang.sin() * r,
                ]
            })
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ShapeKind {
    StraightPolyline {
        points: Vec<[f32; 2]>,
        closed: bool,
    },
    FreehandSquiggle {
        points: Vec<[f32; 2]>,
        closed: bool,
        smooth_passes: u32,
        snap_points: bool,
    },
    Rectangle {
        min: [f32; 2],
        max: [f32; 2],
        #[serde(default)]
        rotation_rad: f32,
    },
    Circle {
        center: [f32; 2],
        radius: f32,
        segments: u32,
    },
    Polygon {
        points: Vec<[f32; 2]>,
        #[serde(default)]
        holes: Vec<Vec<[f32; 2]>>,
        #[serde(default)]
        regular_info: Option<RegularPolyInfo>,
    },
}

impl ShapeKind {
    pub fn type_tag(&self) -> &'static str {
        match self {
            ShapeKind::StraightPolyline { .. } => "Line",
            ShapeKind::FreehandSquiggle { .. } => "Freehand",
            ShapeKind::Rectangle { .. } => "Rect",
            ShapeKind::Circle { .. } => "Circle",
            ShapeKind::Polygon { .. } => "Poly",
        }
    }

    pub fn is_enclosed(&self) -> bool {
        match self {
            ShapeKind::Rectangle { .. }
            | ShapeKind::Circle { .. }
            | ShapeKind::Polygon { .. } => true,
            ShapeKind::StraightPolyline { points, closed }
            | ShapeKind::FreehandSquiggle { points, closed, .. } => *closed && points.len() >= 3,
        }
    }

    pub fn is_open_line(&self) -> bool {
        match self {
            ShapeKind::StraightPolyline { points, closed }
            | ShapeKind::FreehandSquiggle { points, closed, .. } => !*closed && points.len() >= 2,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WallDoor {
    pub id: u64,
    /// Normalized position along the object's centerline perimeter in [0.0, 1.0].
    pub t: f32,
    /// Opening width in grid squares (e.g. 1.0 = 1" = 25.4 mm standard doorway).
    pub width_squares: f32,
    #[serde(default)]
    pub custom_frame: Option<DoorFrameStyle>,
    #[serde(default)]
    pub custom_lintel: Option<bool>,
}

impl WallDoor {
    pub fn new(id: u64, t: f32, width_squares: f32) -> Self {
        Self {
            id,
            t,
            width_squares,
            custom_frame: None,
            custom_lintel: None,
        }
    }

    #[allow(dead_code)]
    pub fn effective_frame(&self, wall: &WallConfig) -> DoorFrameStyle {
        self.custom_frame.unwrap_or(wall.door_frame_style)
    }

    #[allow(dead_code)]
    pub fn effective_lintel(&self, wall: &WallConfig) -> bool {
        self.custom_lintel.unwrap_or(wall.door_frame_lintel)
    }
}

fn default_window_height_mm() -> f32 {
    18.0
}
fn default_window_sill_mm() -> f32 {
    18.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WallWindow {
    pub id: u64,
    /// Normalized position along the object's centerline perimeter in [0.0, 1.0].
    pub t: f32,
    /// Opening width in grid squares (e.g. 0.75 = 0.75" = 19.05 mm).
    pub width_squares: f32,
    /// Clear opening height in mm.
    #[serde(default = "default_window_height_mm")]
    pub height_mm: f32,
    /// Bottom sill elevation above Z=0 in mm.
    #[serde(default = "default_window_sill_mm")]
    pub sill_height_mm: f32,
    #[serde(default)]
    pub custom_frame: Option<WindowFrameStyle>,
    #[serde(default)]
    pub custom_shape: Option<WindowShape>,
}

impl WallWindow {
    pub fn new(
        id: u64,
        t: f32,
        width_squares: f32,
        height_mm: f32,
        sill_height_mm: f32,
    ) -> Self {
        Self {
            id,
            t,
            width_squares,
            height_mm,
            sill_height_mm,
            custom_frame: None,
            custom_shape: None,
        }
    }

    #[allow(dead_code)]
    pub fn effective_frame(&self, wall: &WallConfig) -> WindowFrameStyle {
        self.custom_frame.unwrap_or(wall.window_frame_style)
    }

    #[allow(dead_code)]
    pub fn effective_shape(&self, wall: &WallConfig) -> WindowShape {
        self.custom_shape.unwrap_or(wall.window_shape)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FloorTexture {
    None,
    #[default]
    Cobblestone,
    WoodPlanks,
    Flagstone,
    CaveRock,
}

impl FloorTexture {
    pub const ALL: [FloorTexture; 5] = [
        FloorTexture::None,
        FloorTexture::Cobblestone,
        FloorTexture::WoodPlanks,
        FloorTexture::Flagstone,
        FloorTexture::CaveRock,
    ];

    pub fn label(self) -> &'static str {
        match self {
            FloorTexture::None => "None (Smooth)",
            FloorTexture::Cobblestone => "Cobblestone",
            FloorTexture::WoodPlanks => "Wood Planks",
            FloorTexture::Flagstone => "Flagstone",
            FloorTexture::CaveRock => "Cave Rock",
        }
    }

    pub fn to_preset(self) -> PresetTexture {
        match self {
            FloorTexture::None => PresetTexture::None,
            FloorTexture::Cobblestone => PresetTexture::Cobblestone,
            FloorTexture::WoodPlanks => PresetTexture::WoodPlanks,
            FloorTexture::Flagstone => PresetTexture::StoneBrick,
            FloorTexture::CaveRock => PresetTexture::CaveRock,
        }
    }
}

fn default_floor_thickness_mm() -> f32 {
    3.5
}
fn default_floor_relief_mm() -> f32 {
    0.85
}
fn default_floor_tile_in() -> f32 {
    1.0
}
fn default_floor_show_grid() -> bool {
    true
}
fn default_floor_grid_depth_mm() -> f32 {
    0.75
}
fn default_floor_grid_width_mm() -> f32 {
    1.1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FloorConfig {
    #[serde(default)]
    pub texture: FloorTexture,
    #[serde(default = "default_floor_thickness_mm")]
    pub thickness_mm: f32,
    #[serde(default = "default_floor_relief_mm")]
    pub relief_depth_mm: f32,
    #[serde(default = "default_floor_tile_in")]
    pub tile_size_in: f32,
    #[serde(default = "default_floor_show_grid")]
    pub show_grid: bool,
    #[serde(default = "default_floor_grid_depth_mm")]
    pub grid_depth_mm: f32,
    #[serde(default = "default_floor_grid_width_mm")]
    pub grid_width_mm: f32,
}

impl Default for FloorConfig {
    fn default() -> Self {
        Self {
            texture: FloorTexture::default(),
            thickness_mm: default_floor_thickness_mm(),
            relief_depth_mm: default_floor_relief_mm(),
            tile_size_in: default_floor_tile_in(),
            show_grid: default_floor_show_grid(),
            grid_depth_mm: default_floor_grid_depth_mm(),
            grid_width_mm: default_floor_grid_width_mm(),
        }
    }
}

fn default_rocks_density() -> f32 {
    0.65
}
fn default_rocks_min_size_mm() -> f32 {
    5.5
}
fn default_rocks_max_size_mm() -> f32 {
    16.0
}
fn default_rocks_max_height_mm() -> f32 {
    22.0
}
fn default_rocks_jaggedness() -> f32 {
    0.55
}
fn default_rocks_seed() -> u32 {
    42
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RocksConfig {
    #[serde(default = "default_rocks_density")]
    pub density: f32,
    #[serde(default = "default_rocks_min_size_mm")]
    pub min_size_mm: f32,
    #[serde(default = "default_rocks_max_size_mm")]
    pub max_size_mm: f32,
    #[serde(default = "default_rocks_max_height_mm")]
    pub max_height_mm: f32,
    #[serde(default = "default_rocks_jaggedness")]
    pub jaggedness: f32,
    #[serde(default = "default_rocks_seed")]
    pub seed: u32,
}

impl Default for RocksConfig {
    fn default() -> Self {
        Self {
            density: default_rocks_density(),
            min_size_mm: default_rocks_min_size_mm(),
            max_size_mm: default_rocks_max_size_mm(),
            max_height_mm: default_rocks_max_height_mm(),
            jaggedness: default_rocks_jaggedness(),
            seed: default_rocks_seed(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RectRoofStyle {
    #[default]
    Pyramidal,
    Gable,
    Gambrel,
    Shed,
}

impl RectRoofStyle {
    pub const ALL: [RectRoofStyle; 4] = [
        RectRoofStyle::Pyramidal,
        RectRoofStyle::Gable,
        RectRoofStyle::Gambrel,
        RectRoofStyle::Shed,
    ];

    pub fn label(self) -> &'static str {
        match self {
            RectRoofStyle::Pyramidal => "Pyramidal",
            RectRoofStyle::Gable => "Gable",
            RectRoofStyle::Gambrel => "Gambrel",
            RectRoofStyle::Shed => "Shed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RoofTexture {
    #[default]
    Shingles,
    Stone,
    Wood,
}

impl RoofTexture {
    pub const ALL: [RoofTexture; 3] = [RoofTexture::Shingles, RoofTexture::Stone, RoofTexture::Wood];

    pub fn label(self) -> &'static str {
        match self {
            RoofTexture::Shingles => "Roof Shingles",
            RoofTexture::Stone => "Stone",
            RoofTexture::Wood => "Wood",
        }
    }
}

fn default_roof_height_mm() -> f32 {
    28.0
}
fn default_roof_eave_height_mm() -> f32 {
    2.5
}
fn default_roof_relief_mm() -> f32 {
    1.1
}
fn default_roof_tile_in() -> f32 {
    1.0
}
fn default_roof_strut_width_mm() -> f32 {
    3.6
}
fn default_roof_circle_struts() -> u32 {
    8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoofConfig {
    #[serde(default)]
    pub rect_style: RectRoofStyle,
    #[serde(default)]
    pub orientation: u8,
    #[serde(default)]
    pub texture: RoofTexture,
    #[serde(default = "default_roof_height_mm")]
    pub roof_height_mm: f32,
    #[serde(default = "default_roof_eave_height_mm")]
    pub eave_height_mm: f32,
    #[serde(default = "default_roof_relief_mm")]
    pub relief_depth_mm: f32,
    #[serde(default = "default_roof_tile_in")]
    pub tile_size_in: f32,
    #[serde(default)]
    pub stone_struts: bool,
    #[serde(default = "default_roof_strut_width_mm")]
    pub strut_width_mm: f32,
    #[serde(default = "default_roof_circle_struts")]
    pub circle_strut_count: u32,
}

impl Default for RoofConfig {
    fn default() -> Self {
        Self {
            rect_style: RectRoofStyle::Pyramidal,
            orientation: 0,
            texture: RoofTexture::Shingles,
            roof_height_mm: default_roof_height_mm(),
            eave_height_mm: default_roof_eave_height_mm(),
            relief_depth_mm: default_roof_relief_mm(),
            tile_size_in: default_roof_tile_in(),
            stone_struts: false,
            strut_width_mm: default_roof_strut_width_mm(),
            circle_strut_count: default_roof_circle_struts(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ColumnShape {
    #[default]
    Cylinder,
    Square,
}

impl ColumnShape {
    pub const ALL: [ColumnShape; 2] = [ColumnShape::Cylinder, ColumnShape::Square];

    pub fn label(self) -> &'static str {
        match self {
            ColumnShape::Cylinder => "Cylinder",
            ColumnShape::Square => "Square",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ColumnMaterial {
    #[default]
    Stone,
    Wood,
}

impl ColumnMaterial {
    pub const ALL: [ColumnMaterial; 2] = [ColumnMaterial::Stone, ColumnMaterial::Wood];

    pub fn label(self) -> &'static str {
        match self {
            ColumnMaterial::Stone => "Stone",
            ColumnMaterial::Wood => "Wood",
        }
    }
}

fn default_column_size_mm() -> f32 {
    12.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WallColumn {
    pub id: u64,
    pub vertex_idx: usize,
    #[serde(default)]
    pub shape: ColumnShape,
    #[serde(default)]
    pub material: ColumnMaterial,
    #[serde(default = "default_column_size_mm")]
    pub size_mm: f32,
    #[serde(default)]
    pub custom_height_mm: Option<f32>,
}

impl WallColumn {
    pub fn new(
        id: u64,
        vertex_idx: usize,
        shape: ColumnShape,
        material: ColumnMaterial,
        size_mm: f32,
    ) -> Self {
        Self {
            id,
            vertex_idx,
            shape,
            material,
            size_mm,
            custom_height_mm: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopParamsOverride {
    pub jagged_amplitude_mm: f32,
    pub jagged_frequency: f32,
    pub dome_height_mm: f32,
    pub dome_roundness: f32,
}

impl TopParamsOverride {
    pub fn from_wall(wall: &WallConfig) -> Self {
        Self {
            jagged_amplitude_mm: wall.jagged_amplitude_mm,
            jagged_frequency: wall.jagged_frequency,
            dome_height_mm: wall.dome_height_mm,
            dome_roundness: wall.dome_roundness,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurfaceReliefOverride {
    pub preset: PresetTexture,
    pub relief_depth_mm: f32,
    pub tile_size_in: f32,
    pub invert: bool,
    pub contrast: f32,
    pub blur_passes: u32,
    pub texture_top: bool,
}

impl SurfaceReliefOverride {
    pub fn from_texture(tex: &TextureConfig) -> Self {
        Self {
            preset: tex.preset,
            relief_depth_mm: tex.relief_depth_mm,
            tile_size_in: tex.tile_size_in,
            invert: tex.invert,
            contrast: tex.contrast,
            blur_passes: tex.blur_passes,
            texture_top: tex.texture_top,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrimeOverride {
    pub enabled: bool,
    pub depth_mm: f32,
    pub scale_mm: f32,
    pub roughness: f32,
    pub wear: f32,
    pub base_buildup: f32,
    pub seed: u32,
}

impl GrimeOverride {
    pub fn from_texture(tex: &TextureConfig) -> Self {
        Self {
            enabled: tex.grime_enabled,
            depth_mm: tex.grime_depth_mm,
            scale_mm: tex.grime_scale_mm,
            roughness: tex.grime_roughness,
            wear: tex.grime_wear,
            base_buildup: tex.grime_base_buildup,
            seed: tex.grime_seed,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DoorSettingsOverride {
    pub frame_style: DoorFrameStyle,
    pub lintel: bool,
}

impl DoorSettingsOverride {
    pub fn from_wall(wall: &WallConfig) -> Self {
        Self {
            frame_style: wall.door_frame_style,
            lintel: wall.door_frame_lintel,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WindowSettingsOverride {
    pub frame_style: WindowFrameStyle,
    pub shape: WindowShape,
}

impl WindowSettingsOverride {
    pub fn from_wall(wall: &WallConfig) -> Self {
        Self {
            frame_style: wall.window_frame_style,
            shape: wall.window_shape,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ObjectOverrides {
    #[serde(default)]
    pub top_params: Option<TopParamsOverride>,
    #[serde(default)]
    pub relief: Option<SurfaceReliefOverride>,
    #[serde(default)]
    pub grime: Option<GrimeOverride>,
    #[serde(default)]
    pub doors: Option<DoorSettingsOverride>,
    #[serde(default)]
    pub windows: Option<WindowSettingsOverride>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalOverrides {
    #[serde(default)]
    pub thickness: bool,
    #[serde(default)]
    pub height: bool,
    #[serde(default)]
    pub top_style: bool,
    #[serde(default)]
    pub relief: bool,
    #[serde(default)]
    pub grime: bool,
    #[serde(default)]
    pub doors: bool,
    #[serde(default)]
    pub windows: bool,
}

fn default_floor_count() -> u32 {
    1
}
fn default_lower_floor_opacity() -> f32 {
    0.25
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildingFloorsConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_floor_count")]
    pub count: u32,
    #[serde(default)]
    pub active_floor: u32,
    #[serde(default = "default_lower_floor_opacity")]
    pub lower_floor_opacity: f32,
}

impl Default for BuildingFloorsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            count: default_floor_count(),
            active_floor: 0,
            lower_floor_opacity: default_lower_floor_opacity(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorObject {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    #[serde(default)]
    pub floor_level: u32,
    pub kind: ShapeKind,
    pub fill_mode: FillMode,
    pub custom_height_mm: Option<f32>,
    pub custom_thickness_mm: Option<f32>,
    #[serde(default)]
    pub custom_top_style: Option<TopStyle>,
    #[serde(default)]
    pub overrides: ObjectOverrides,
    #[serde(default)]
    pub doors: Vec<WallDoor>,
    #[serde(default)]
    pub windows: Vec<WallWindow>,
    #[serde(default)]
    pub floor: Option<FloorConfig>,
    #[serde(default)]
    pub rocks: RocksConfig,
    #[serde(default)]
    pub roof: RoofConfig,
    #[serde(default)]
    pub columns: Vec<WallColumn>,
}

impl VectorObject {
    pub fn supports_doors(&self) -> bool {
        !self.kind.is_enclosed() || self.fill_mode == FillMode::Hollow
    }

    pub fn supports_floor(&self) -> bool {
        self.kind.is_enclosed() && self.fill_mode == FillMode::Hollow
    }

    pub fn is_rocks(&self) -> bool {
        self.kind.is_enclosed() && self.fill_mode == FillMode::Rocks
    }

    pub fn supports_roof(&self) -> bool {
        if let ShapeKind::Polygon { holes, .. } = &self.kind {
            if !holes.is_empty() {
                return false;
            }
        }
        self.kind.is_enclosed()
    }

    pub fn is_roof(&self) -> bool {
        self.supports_roof() && self.fill_mode == FillMode::Roof
    }

    pub fn supports_columns(&self) -> bool {
        !self.is_rocks()
    }

    #[allow(dead_code)]
    pub fn effective_top_style(&self, wall: &WallConfig) -> TopStyle {
        let style = self.custom_top_style.unwrap_or(wall.top_style);
        if style == TopStyle::Domed
            && !(self.kind.is_enclosed() && self.fill_mode == FillMode::Filled)
        {
            TopStyle::Flat
        } else {
            style
        }
    }

    pub fn effective_thickness_mm(&self, scene: &SceneConfig) -> f32 {
        if scene.global_overrides.thickness {
            scene.wall.thickness_mm
        } else {
            self.custom_thickness_mm.unwrap_or(scene.wall.thickness_mm)
        }
    }

    pub fn effective_height_mm(&self, scene: &SceneConfig) -> f32 {
        if scene.global_overrides.height {
            scene.wall.height_mm
        } else {
            self.custom_height_mm.unwrap_or(scene.wall.height_mm)
        }
    }

    pub fn effective_top_config(&self, scene: &SceneConfig) -> (TopStyle, f32, f32, f32, f32) {
        let mut style = if scene.global_overrides.top_style {
            scene.wall.top_style
        } else {
            self.custom_top_style.unwrap_or(scene.wall.top_style)
        };
        if style == TopStyle::Domed
            && !(self.kind.is_enclosed() && self.fill_mode == FillMode::Filled)
        {
            style = TopStyle::Flat;
        }
        if scene.global_overrides.top_style {
            (
                style,
                scene.wall.jagged_amplitude_mm,
                scene.wall.jagged_frequency,
                scene.wall.dome_height_mm,
                scene.wall.dome_roundness,
            )
        } else if let Some(tp) = &self.overrides.top_params {
            (
                style,
                tp.jagged_amplitude_mm,
                tp.jagged_frequency,
                tp.dome_height_mm,
                tp.dome_roundness,
            )
        } else {
            (
                style,
                scene.wall.jagged_amplitude_mm,
                scene.wall.jagged_frequency,
                scene.wall.dome_height_mm,
                scene.wall.dome_roundness,
            )
        }
    }

    pub fn effective_texture_config(&self, scene: &SceneConfig) -> TextureConfig {
        let mut tex = scene.texture.clone();
        if !scene.global_overrides.relief {
            if let Some(rel) = &self.overrides.relief {
                tex.preset = rel.preset;
                tex.relief_depth_mm = rel.relief_depth_mm;
                tex.tile_size_in = rel.tile_size_in;
                tex.invert = rel.invert;
                tex.contrast = rel.contrast;
                tex.blur_passes = rel.blur_passes;
                tex.texture_top = rel.texture_top;
            }
        }
        if !scene.global_overrides.grime {
            if let Some(gr) = &self.overrides.grime {
                tex.grime_enabled = gr.enabled;
                tex.grime_depth_mm = gr.depth_mm;
                tex.grime_scale_mm = gr.scale_mm;
                tex.grime_roughness = gr.roughness;
                tex.grime_wear = gr.wear;
                tex.grime_base_buildup = gr.base_buildup;
                tex.grime_seed = gr.seed;
            }
        }
        tex
    }

    pub fn effective_door_defaults(&self, scene: &SceneConfig) -> (DoorFrameStyle, bool) {
        if scene.global_overrides.doors {
            (scene.wall.door_frame_style, scene.wall.door_frame_lintel)
        } else if let Some(d) = self.overrides.doors {
            (d.frame_style, d.lintel)
        } else {
            (scene.wall.door_frame_style, scene.wall.door_frame_lintel)
        }
    }

    pub fn effective_door_frame(&self, door: &WallDoor, scene: &SceneConfig) -> DoorFrameStyle {
        if scene.global_overrides.doors {
            scene.wall.door_frame_style
        } else {
            door.custom_frame
                .unwrap_or_else(|| self.effective_door_defaults(scene).0)
        }
    }

    pub fn effective_door_lintel(&self, door: &WallDoor, scene: &SceneConfig) -> bool {
        if scene.global_overrides.doors {
            scene.wall.door_frame_lintel
        } else {
            door.custom_lintel
                .unwrap_or_else(|| self.effective_door_defaults(scene).1)
        }
    }

    pub fn effective_window_defaults(&self, scene: &SceneConfig) -> (WindowFrameStyle, WindowShape) {
        if scene.global_overrides.windows {
            (scene.wall.window_frame_style, scene.wall.window_shape)
        } else if let Some(w) = self.overrides.windows {
            (w.frame_style, w.shape)
        } else {
            (scene.wall.window_frame_style, scene.wall.window_shape)
        }
    }

    pub fn effective_window_frame(&self, win: &WallWindow, scene: &SceneConfig) -> WindowFrameStyle {
        if scene.global_overrides.windows {
            scene.wall.window_frame_style
        } else {
            win.custom_frame
                .unwrap_or_else(|| self.effective_window_defaults(scene).0)
        }
    }

    pub fn effective_window_shape(&self, win: &WallWindow, scene: &SceneConfig) -> WindowShape {
        if scene.global_overrides.windows {
            scene.wall.window_shape
        } else {
            win.custom_shape
                .unwrap_or_else(|| self.effective_window_defaults(scene).1)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceImageConfig {
    pub name: Option<String>,
    pub visible: bool,
    pub show_in_2d: bool,
    pub show_in_3d: bool,
    pub opacity: f32,
    pub width_squares: f32,
    pub offset_x: f32,
    pub offset_y: f32,
}

impl Default for ReferenceImageConfig {
    fn default() -> Self {
        Self {
            name: None,
            visible: true,
            show_in_2d: true,
            show_in_3d: true,
            opacity: 0.55,
            width_squares: 8.0,
            offset_x: 0.0,
            offset_y: 0.0,
        }
    }
}

impl ReferenceImageConfig {
    pub fn world_bounds_grid(
        &self,
        grid: &GridConfig,
        img_w: u32,
        img_h: u32,
    ) -> ([f32; 2], [f32; 2]) {
        let aspect = (img_w.max(1) as f32) / (img_h.max(1) as f32);
        let w = self.width_squares.max(0.25);
        let h = w / aspect;
        let cx = grid.width_squares * 0.5 + self.offset_x;
        let cy = grid.height_squares * 0.5 + self.offset_y;
        ([cx - w * 0.5, cy - h * 0.5], [cx + w * 0.5, cy + h * 0.5])
    }

    pub fn fit_to_grid(&mut self, grid: &GridConfig, img_w: u32, img_h: u32) {
        let aspect = (img_w.max(1) as f32) / (img_h.max(1) as f32);
        let gw = grid.width_squares.max(1.0);
        let gh = grid.height_squares.max(1.0);
        self.offset_x = 0.0;
        self.offset_y = 0.0;
        self.width_squares = if aspect >= gw / gh { gw } else { gh * aspect };
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneConfig {
    pub grid: GridConfig,
    pub wall: WallConfig,
    pub texture: TextureConfig,
    pub objects: Vec<VectorObject>,
    pub next_id: u64,
    pub wall_color: [f32; 3],
    pub top_color: [f32; 3],
    #[serde(default)]
    pub reference_image: ReferenceImageConfig,
    #[serde(default)]
    pub global_overrides: GlobalOverrides,
    #[serde(default)]
    pub floors: BuildingFloorsConfig,
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self::demo_scene()
    }
}

impl SceneConfig {
    #[allow(dead_code)]
    pub fn empty() -> Self {
        Self {
            grid: GridConfig::default(),
            wall: WallConfig::default(),
            texture: TextureConfig::default(),
            objects: Vec::new(),
            next_id: 1,
            wall_color: [0.56, 0.59, 0.64],
            top_color: [0.38, 0.46, 0.58],
            reference_image: ReferenceImageConfig::default(),
            global_overrides: GlobalOverrides::default(),
            floors: BuildingFloorsConfig::default(),
        }
    }

    pub fn effective_active_floor(&self) -> u32 {
        if self.floors.enabled {
            self.floors.active_floor.min(self.floors.count.max(1) - 1)
        } else {
            0
        }
    }

    pub fn floor_step_height_mm(&self) -> f32 {
        (self.wall.height_mm - 0.02).max(1.0)
    }

    pub fn floor_base_z_mm(&self, floor_level: u32) -> f32 {
        if floor_level == 0 {
            0.0
        } else {
            (floor_level as f32) * self.floor_step_height_mm()
        }
    }

    pub fn is_object_on_active_floors(&self, obj: &VectorObject) -> bool {
        obj.floor_level == 0 || (self.floors.enabled && obj.floor_level < self.floors.count)
    }

    pub fn is_object_active_in_scene(&self, obj: &VectorObject) -> bool {
        obj.visible && self.is_object_on_active_floors(obj)
    }

    pub fn object_reaches_floor(&self, obj: &VectorObject, target_floor: u32) -> bool {
        let obj_h = if obj.is_roof() {
            obj.roof.eave_height_mm.max(0.8) + obj.roof.roof_height_mm
        } else {
            obj.effective_height_mm(self)
        };
        obj.floor_level < target_floor
            && (self.floor_base_z_mm(obj.floor_level) + obj_h)
                > (self.floor_base_z_mm(target_floor) + 0.5)
    }

    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn add_object(&mut self, name: String, kind: ShapeKind, fill_mode: FillMode) -> u64 {
        let id = self.alloc_id();
        let floor_level = self.effective_active_floor();
        self.objects.push(VectorObject {
            id,
            name,
            visible: true,
            floor_level,
            kind,
            fill_mode,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig {
                seed: (id as u32).wrapping_mul(97).wrapping_add(42),
                ..RocksConfig::default()
            },
            roof: RoofConfig::default(),
            columns: Vec::new(),
        });
        id
    }

    pub fn demo_scene() -> Self {
        const DEMO_JSON: &str = include_str!("default_demo_layout.json");
        serde_json::from_str(DEMO_JSON)
            .expect("embedded default_demo_layout.json should deserialize")
    }
}
