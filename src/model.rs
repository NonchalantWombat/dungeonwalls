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
}

impl DrawTool {
    pub const ALL: [DrawTool; 8] = [
        DrawTool::Select,
        DrawTool::StraightLine,
        DrawTool::Freehand,
        DrawTool::Rectangle,
        DrawTool::Circle,
        DrawTool::Polygon,
        DrawTool::Door,
        DrawTool::Window,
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
}

impl FillMode {
    pub fn label(self) -> &'static str {
        match self {
            FillMode::Hollow => "Hollow",
            FillMode::Filled => "Filled",
            FillMode::Rocks => "Rocks",
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            FillMode::Hollow => "H",
            FillMode::Filled => "F",
            FillMode::Rocks => "R",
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridConfig {
    pub width_squares: u32,
    pub height_squares: u32,
    pub square_size_in: f32,
    pub snap_increment: f32,
}

impl Default for GridConfig {
    fn default() -> Self {
        Self {
            width_squares: 8,
            height_squares: 8,
            square_size_in: 1.0,
            snap_increment: 0.25,
        }
    }
}

impl GridConfig {
    pub fn square_size_mm(&self) -> f32 {
        self.square_size_in * MM_PER_INCH
    }

    pub fn width_mm(&self) -> f32 {
        self.width_squares as f32 * self.square_size_mm()
    }

    pub fn height_mm(&self) -> f32 {
        self.height_squares as f32 * self.square_size_mm()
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
    },
    Circle {
        center: [f32; 2],
        radius: f32,
        segments: u32,
    },
    Polygon {
        points: Vec<[f32; 2]>,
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

    pub fn effective_frame(&self, wall: &WallConfig) -> DoorFrameStyle {
        self.custom_frame.unwrap_or(wall.door_frame_style)
    }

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
        }
    }

    pub fn effective_frame(&self, wall: &WallConfig) -> WindowFrameStyle {
        self.custom_frame.unwrap_or(wall.window_frame_style)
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorObject {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub kind: ShapeKind,
    pub fill_mode: FillMode,
    pub custom_height_mm: Option<f32>,
    pub custom_thickness_mm: Option<f32>,
    #[serde(default)]
    pub custom_top_style: Option<TopStyle>,
    #[serde(default)]
    pub doors: Vec<WallDoor>,
    #[serde(default)]
    pub windows: Vec<WallWindow>,
    #[serde(default)]
    pub floor: Option<FloorConfig>,
    #[serde(default)]
    pub rocks: RocksConfig,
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
        let cx = grid.width_squares as f32 * 0.5 + self.offset_x;
        let cy = grid.height_squares as f32 * 0.5 + self.offset_y;
        ([cx - w * 0.5, cy - h * 0.5], [cx + w * 0.5, cy + h * 0.5])
    }

    pub fn fit_to_grid(&mut self, grid: &GridConfig, img_w: u32, img_h: u32) {
        let aspect = (img_w.max(1) as f32) / (img_h.max(1) as f32);
        let gw = grid.width_squares.max(1) as f32;
        let gh = grid.height_squares.max(1) as f32;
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
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self::demo_scene()
    }
}

impl SceneConfig {
    pub fn empty() -> Self {
        Self {
            grid: GridConfig::default(),
            wall: WallConfig::default(),
            texture: TextureConfig::default(),
            objects: Vec::new(),
            next_id: 1,
            wall_color: [0.58, 0.57, 0.54],
            top_color: [0.44, 0.47, 0.52],
            reference_image: ReferenceImageConfig::default(),
        }
    }

    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn add_object(&mut self, name: String, kind: ShapeKind, fill_mode: FillMode) -> u64 {
        let id = self.alloc_id();
        self.objects.push(VectorObject {
            id,
            name,
            visible: true,
            kind,
            fill_mode,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig {
                seed: (id as u32).wrapping_mul(97).wrapping_add(42),
                ..RocksConfig::default()
            },
        });
        id
    }

    pub fn demo_scene() -> Self {
        let mut scene = Self::empty();
        scene.add_object(
            "Guard Room".into(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.5, 4.5],
            },
            FillMode::Hollow,
        );
        scene.add_object(
            "Stone Pillar".into(),
            ShapeKind::Circle {
                center: [6.0, 2.5],
                radius: 0.75,
                segments: 32,
            },
            FillMode::Filled,
        );
        scene.add_object(
            "Corridor Wall".into(),
            ShapeKind::StraightPolyline {
                points: vec![[4.5, 4.5], [6.5, 4.5], [6.5, 6.5]],
                closed: false,
            },
            FillMode::Hollow,
        );
        scene.add_object(
            "Cavern Wall".into(),
            ShapeKind::FreehandSquiggle {
                points: vec![
                    [1.0, 5.5],
                    [1.35, 6.1],
                    [1.85, 6.35],
                    [2.4, 6.2],
                    [2.9, 6.65],
                    [3.5, 7.0],
                ],
                closed: false,
                smooth_passes: 2,
                snap_points: false,
            },
            FillMode::Hollow,
        );
        scene
    }
}
