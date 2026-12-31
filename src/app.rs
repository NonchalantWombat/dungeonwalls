use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use eframe::egui;

use crate::canvas_2d::{
    Canvas2DAction, Canvas2DState, CanvasTouchOptions, ColumnToolParams, ConnectorToolParams,
    PinHoleToolParams, WindowToolParams,
};
use crate::export_zip::{build_scene_zip, sanitize_filename, StlFormat};
use crate::geometry_2d::{
    boolean_enclosed_objects, delete_object_vertex, merge_open_lines, snap_point_for_grid,
    BooleanOp,
};
use crate::heightmap::{Heightmap, ReferenceImageData};
use crate::icon::draw_dungeonwalls_icon;
use crate::mesh_gen::{
    build_floor_mesh, build_scene_mesh, build_scene_mesh_with_options, build_single_object_mesh,
    MeshBuildOptions, WallMesh, DEFAULT_PREVIEW_VERTEX_BUDGET, MOBILE_PREVIEW_VERTEX_BUDGET,
};
use crate::model::{
    BuildPlatePreset, ColumnMaterial, ColumnShape, ConnectorMaterial, DetailTextureMode,
    DoorFrameStyle, DoorSettingsOverride, DrawTool, FillMode, FloorConfig, FloorTexture, GridType,
    GrimeOverride, LadderConfig, LayoutMode, PolyRoofStyle, PolygonToolMode, PresetTexture,
    RailingMaterial, RectRoofStyle, RocksConfig, RoofConfig, RoofTexture, SceneConfig, ShapeKind,
    StairsConfig, SurfaceReliefOverride, TopParamsOverride, TopStyle, ViewMode, WindowFrameStyle,
    WindowSettingsOverride, WindowShape, MAX_FLOORS, MM_PER_INCH,
};
use crate::stl::{to_ascii_stl, to_binary_stl};
use crate::theme::{ThemePalette, UiTheme, UI_THEME_STORAGE_KEY};
use crate::viewport::{pick_object_id, OrbitCamera, RefPlaneQuad, WallGlRenderer};

enum AsyncEvent {
    LoadedImage { name: String, bytes: Vec<u8> },
    LoadedReferenceImages {
        start_floor: u32,
        files: Vec<(String, Vec<u8>)>,
    },
    LoadedScene(SceneConfig),
    Status(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MergeKind {
    EnclosedShapes,
    OpenLines,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum MobileDrawer {
    #[default]
    None,
    Tools,
    Settings,
    Objects,
    FileExport,
}

pub struct DungeonWallsApp {
    scene: SceneConfig,
    undo_stack: Vec<SceneConfig>,
    redo_stack: Vec<SceneConfig>,

    view_mode: ViewMode,
    split_ratio: f32,
    active_tool: DrawTool,
    polygon_mode: PolygonToolMode,
    door_width_squares: f32,
    door_height_pct: f32,
    window_width_squares: f32,
    window_height_pct: f32,
    column_shape: ColumnShape,
    column_material: ColumnMaterial,
    column_size_mm: f32,
    pin_hole_diameter_mm: f32,
    pin_hole_depth_mm: f32,
    connector_facing_quadrant: u8,
    stairs_material: ConnectorMaterial,
    ladder_material: ConnectorMaterial,
    stairs_spiral_mode: bool,
    spiral_stairs_radius: f32,
    spiral_stairs_width: f32,
    spiral_stairs_sweep_deg: f32,
    spiral_stairs_clockwise: bool,
    stairs_length: f32,
    stairs_width: f32,
    duplicate_on_new_floor: bool,
    selected_ids: Vec<u64>,
    clipboard_objects: Vec<crate::model::VectorObject>,
    paste_serial: u32,

    canvas_2d: Canvas2DState,
    camera: OrbitCamera,
    wireframe: bool,
    geometry_only_preview: bool,
    auto_preview_lod: bool,

    custom_heightmap: Option<Heightmap>,
    active_heightmap: Option<Heightmap>,
    heightmap_preview_tex: Option<egui::TextureHandle>,

    ref_images: HashMap<u32, Arc<ReferenceImageData>>,
    ref_image_texes: HashMap<u32, egui::TextureHandle>,
    ref_image_generations: HashMap<u32, u64>,
    dirty_ref_floors: HashSet<u32>,
    next_ref_gen: u64,

    mesh: Arc<WallMesh>,
    mesh_generation: u64,
    grid_generation: u64,
    dirty_mesh: bool,
    dirty_heightmap: bool,

    show_export_zip_window: bool,
    ui_theme: UiTheme,
    applied_ui_theme: Option<UiTheme>,
    is_compact_layout: bool,
    applied_compact_style: Option<bool>,
    mobile_view_initialized: bool,
    mobile_drawer: MobileDrawer,
    touch_multi_select: bool,
    touch_erase_mode: bool,
    viewport_3d_mt_cooldown: u8,
    export_selected_ids: HashSet<u64>,
    export_include_combined: bool,
    export_include_per_floor: bool,
    export_ground_floors_to_zero: bool,
    export_include_layout_config: bool,
    export_stl_format: StlFormat,

    status_message: String,
    gl_renderer: Arc<Mutex<Option<WallGlRenderer>>>,
    async_inbox: Arc<Mutex<Vec<AsyncEvent>>>,
}

impl DungeonWallsApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let ui_theme = cc
            .storage
            .and_then(|s| s.get_string(UI_THEME_STORAGE_KEY))
            .and_then(|s| UiTheme::from_storage_key(&s))
            .unwrap_or_default();
        let pal = ui_theme.palette();

        let mut scene = SceneConfig::demo_scene();
        scene.wall_color = pal.default_wall_color;
        scene.top_color = pal.default_top_color;
        let mut export_selected_ids = HashSet::new();
        for o in &scene.objects {
            export_selected_ids.insert(o.id);
        }

        let mut active_heightmap = Heightmap::from_preset(scene.texture.preset);
        if let Some(hm) = &mut active_heightmap {
            hm.apply_processing(
                scene.texture.contrast,
                scene.texture.invert,
                scene.texture.blur_passes,
            );
        }

        let camera = OrbitCamera::for_grid(
            scene.grid.width_mm(),
            scene.grid.height_mm(),
            scene.wall.height_mm,
        );
        let gl_renderer = cc.gl.as_ref().map(|gl| WallGlRenderer::new(gl));

        Self {
            scene,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            view_mode: ViewMode::Split,
            split_ratio: 0.5,
            active_tool: DrawTool::Select,
            polygon_mode: PolygonToolMode::default(),
            door_width_squares: 1.0,
            door_height_pct: 100.0,
            window_width_squares: 0.75,
            window_height_pct: 50.0,
            column_shape: ColumnShape::Cylinder,
            column_material: ColumnMaterial::Stone,
            column_size_mm: 12.0,
            pin_hole_diameter_mm: 2.5,
            pin_hole_depth_mm: 3.0,
            connector_facing_quadrant: 0,
            stairs_material: ConnectorMaterial::Stone,
            ladder_material: ConnectorMaterial::Wood,
            stairs_spiral_mode: false,
            spiral_stairs_radius: 1.5,
            spiral_stairs_width: 1.0,
            spiral_stairs_sweep_deg: 270.0,
            spiral_stairs_clockwise: false,
            stairs_length: 2.0,
            stairs_width: 1.0,
            duplicate_on_new_floor: false,
            selected_ids: Vec::new(),
            clipboard_objects: Vec::new(),
            paste_serial: 0,
            canvas_2d: Canvas2DState::default(),
            camera,
            wireframe: false,
            geometry_only_preview: false,
            auto_preview_lod: true,
            custom_heightmap: None,
            active_heightmap,
            heightmap_preview_tex: None,
            ref_images: HashMap::new(),
            ref_image_texes: HashMap::new(),
            ref_image_generations: HashMap::new(),
            dirty_ref_floors: HashSet::new(),
            next_ref_gen: 1,
            mesh: Arc::new(WallMesh::default()),
            mesh_generation: 1,
            grid_generation: 1,
            dirty_mesh: true,
            dirty_heightmap: true,
            show_export_zip_window: false,
            ui_theme,
            applied_ui_theme: None,
            is_compact_layout: false,
            applied_compact_style: None,
            mobile_view_initialized: false,
            mobile_drawer: MobileDrawer::None,
            touch_multi_select: false,
            touch_erase_mode: false,
            viewport_3d_mt_cooldown: 0,
            export_selected_ids,
            export_include_combined: true,
            export_include_per_floor: true,
            export_ground_floors_to_zero: true,
            export_include_layout_config: true,
            export_stl_format: StlFormat::Binary,
            status_message:
                "DungeonWalls v1.2 ready — draw in 2D Blueprint or switch to 3D Model to inspect & export."
                    .into(),
            gl_renderer: Arc::new(Mutex::new(gl_renderer)),
            async_inbox: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_undo(&mut self, snapshot: SceneConfig) {
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > 50 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    fn perform_undo(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.scene.clone());
            self.scene = prev;
            self.sync_selection_and_export();
            self.dirty_heightmap = true;
            self.dirty_mesh = true;
            self.grid_generation += 1;
            self.status_message = "Undid last change.".into();
        }
    }

    fn perform_redo(&mut self) {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(self.scene.clone());
            self.scene = next;
            self.sync_selection_and_export();
            self.dirty_heightmap = true;
            self.dirty_mesh = true;
            self.grid_generation += 1;
            self.status_message = "Redid change.".into();
        }
    }

    fn primary_selected_id(&self) -> Option<u64> {
        self.selected_ids.last().copied()
    }

    fn selected_merge_kind(&self) -> Option<MergeKind> {
        let mut count = 0usize;
        let mut all_enclosed = true;
        let mut all_open_lines = true;
        let mut same_floor = true;
        let mut first_floor: Option<u32> = None;
        for obj in &self.scene.objects {
            if self.selected_ids.contains(&obj.id) {
                count += 1;
                if let Some(f) = first_floor {
                    if f != obj.floor_level {
                        same_floor = false;
                    }
                } else {
                    first_floor = Some(obj.floor_level);
                }
                if !obj.supports_boolean() {
                    all_enclosed = false;
                }
                if !obj.kind.is_open_line() {
                    all_open_lines = false;
                }
            }
        }
        if count < 2 || !same_floor {
            None
        } else if all_enclosed {
            Some(MergeKind::EnclosedShapes)
        } else if all_open_lines {
            Some(MergeKind::OpenLines)
        } else {
            None
        }
    }

    fn can_merge_selected(&self) -> bool {
        self.selected_merge_kind().is_some()
    }

    fn delete_selected_vertex(&mut self) -> bool {
        let Some((obj_id, v_idx)) = self.canvas_2d.selected_vertex else {
            return false;
        };
        if self.selected_ids.len() != 1 || self.selected_ids[0] != obj_id {
            self.canvas_2d.clear_selected_vertex();
            return false;
        }
        let prev = self.scene.clone();
        let res = self
            .scene
            .objects
            .iter_mut()
            .find(|o| o.id == obj_id)
            .map(|obj| delete_object_vertex(obj, v_idx));
        match res {
            Some(Ok(msg)) => {
                self.push_undo(prev);
                self.canvas_2d.clear_selected_vertex();
                self.dirty_mesh = true;
                self.status_message = msg;
                true
            }
            Some(Err(msg)) => {
                self.status_message = msg;
                true
            }
            None => {
                self.canvas_2d.clear_selected_vertex();
                false
            }
        }
    }

    fn select_all_on_active_floor(&mut self) {
        self.canvas_2d.cancel_draft();
        let active_floor = self.scene.effective_active_floor();
        let ids = self.scene.active_floor_object_ids();
        let count = ids.len();
        self.selected_ids = ids;
        self.status_message = if count == 0 {
            format!("No visible objects on Floor {} to select.", active_floor + 1)
        } else if self.scene.floors.enabled {
            format!("Selected all {count} object(s) on Floor {}.", active_floor + 1)
        } else {
            format!("Selected all {count} object(s).")
        };
    }

    fn copy_selected_objects(&mut self) {
        let copies: Vec<crate::model::VectorObject> = self
            .selected_ids
            .iter()
            .filter_map(|id| self.scene.objects.iter().find(|o| o.id == *id).cloned())
            .collect();
        if copies.is_empty() {
            return;
        }
        let count = copies.len();
        self.clipboard_objects = copies;
        self.paste_serial = 0;
        self.status_message = format!("Copied {count} object(s). Press Ctrl+V to paste.");
    }

    fn paste_clipboard_objects(&mut self) {
        if self.clipboard_objects.is_empty() {
            return;
        }
        self.push_undo(self.scene.clone());
        self.paste_serial = self.paste_serial.saturating_add(1);
        let target_floor = self.scene.effective_active_floor();
        let cross_floor_first = self.paste_serial == 1
            && self
                .clipboard_objects
                .iter()
                .all(|o| o.floor_level != target_floor);
        let delta = if cross_floor_first {
            glam::Vec2::ZERO
        } else {
            glam::Vec2::splat(0.5 * self.paste_serial as f32)
        };

        let mut new_ids = Vec::with_capacity(self.clipboard_objects.len());
        let cloned = self.clipboard_objects.clone();
        for mut copy in cloned {
            copy.id = self.scene.alloc_id();
            for d in &mut copy.doors {
                d.id = self.scene.alloc_id();
            }
            for w in &mut copy.windows {
                w.id = self.scene.alloc_id();
            }
            for c in &mut copy.columns {
                c.id = self.scene.alloc_id();
            }
            for p in &mut copy.pin_holes {
                p.id = self.scene.alloc_id();
            }
            copy.floor_level = target_floor;
            copy.visible = true;
            if !copy.name.ends_with(" Copy") {
                copy.name = format!("{} Copy", copy.name);
            }
            if delta.length_squared() > 0.0 {
                crate::geometry_2d::translate_object(&mut copy, delta);
            }
            self.export_selected_ids.insert(copy.id);
            new_ids.push(copy.id);
            self.scene.objects.push(copy);
        }

        let count = new_ids.len();
        self.selected_ids = new_ids;
        self.dirty_mesh = true;
        self.status_message = format!("Pasted {count} object(s).");
    }

    fn add_new_upper_floor(&mut self, duplicate_from_current: bool) {
        if self.scene.floors.count >= crate::model::MAX_FLOORS {
            return;
        }
        self.push_undo(self.scene.clone());
        let src_floor = self.scene.effective_active_floor();
        self.scene.floors.enabled = true;
        self.scene.floors.count =
            (self.scene.floors.count.max(1) + 1).min(crate::model::MAX_FLOORS);
        let nf = self.scene.floors.count - 1;
        self.scene.floors.active_floor = nf;
        self.scene.floors.set_floor_visible(nf, true);
        if duplicate_from_current {
            let new_ids = self.scene.duplicate_floor_objects(src_floor, nf);
            for &id in &new_ids {
                self.export_selected_ids.insert(id);
            }
            let count = new_ids.len();
            self.selected_ids = new_ids;
            self.status_message = format!(
                "Added Floor {} with {} duplicated element(s) from Floor {}.",
                nf + 1,
                count,
                src_floor + 1
            );
        } else {
            self.selected_ids.retain(|id| {
                self.scene
                    .objects
                    .iter()
                    .any(|o| o.id == *id && o.floor_level == nf)
            });
            self.status_message = format!(
                "Added Floor {} at Z = {:.1} mm.",
                nf + 1,
                self.scene.floor_base_z_mm(nf)
            );
        }
        self.grid_generation += 1;
        self.dirty_mesh = true;
        self.camera.target.z = self.scene.floor_base_z_mm(nf) + self.scene.wall.height_mm * 0.35;
    }

    fn perform_boolean_selected(&mut self, op: BooleanOp) {
        let selected_refs: Vec<&crate::model::VectorObject> = self
            .selected_ids
            .iter()
            .filter_map(|id| self.scene.objects.iter().find(|o| o.id == *id))
            .collect();
        let src_count = selected_refs.len();
        if src_count < 2 || self.selected_merge_kind() != Some(MergeKind::EnclosedShapes) {
            self.status_message =
                "Select at least two enclosed shapes on the same floor for Boolean operations."
                    .into();
            return;
        }

        match boolean_enclosed_objects(&selected_refs, op) {
            Ok(results) => {
                let base = selected_refs[0];
                let fill_mode = base.fill_mode;
                let donor_floor_level = base.floor_level;
                let custom_h = base.custom_height_mm;
                let custom_t = base.custom_thickness_mm;
                let custom_top = base.custom_top_style;
                let donor_overrides = base.overrides.clone();
                let donor_floor = if base.is_standalone_floor() {
                    Some(base.floor.clone().unwrap_or_default())
                } else {
                    None
                };
                let donor_rocks = base.rocks.clone();
                let donor_roof = base.roof.clone();

                let consumed: HashSet<u64> = self.selected_ids.iter().copied().collect();
                self.push_undo(self.scene.clone());
                self.scene.objects.retain(|o| !consumed.contains(&o.id));
                self.export_selected_ids.retain(|id| !consumed.contains(id));

                let prefix = if fill_mode == FillMode::Floor {
                    "Floor"
                } else {
                    match op {
                        BooleanOp::Union => "Merged Shape",
                        BooleanOp::Subtract => "Subtracted Shape",
                        BooleanOp::Intersect => "Intersected Shape",
                    }
                };

                let mut hole_total = 0usize;
                let mut new_ids = Vec::with_capacity(results.len());
                for res in results {
                    hole_total += res.holes.len();
                    let out_fill_mode = if fill_mode == FillMode::Roof && !res.holes.is_empty() {
                        FillMode::Filled
                    } else {
                        fill_mode
                    };
                    let id = self.scene.alloc_id();
                    let n = self.scene.objects.len() + 1;
                    self.scene.objects.push(crate::model::VectorObject {
                        id,
                        name: format!("{prefix} {n}"),
                        visible: true,
                        floor_level: donor_floor_level,
                        kind: ShapeKind::Polygon {
                            points: res.outer,
                            holes: res.holes,
                            regular_info: None,
                        },
                        fill_mode: out_fill_mode,
                        custom_height_mm: custom_h,
                        custom_thickness_mm: custom_t,
                        custom_top_style: custom_top,
                        overrides: donor_overrides.clone(),
                        doors: Vec::new(),
                        windows: Vec::new(),
                        floor: donor_floor.clone(),
                        rocks: donor_rocks.clone(),
                        roof: donor_roof.clone(),
                        columns: Vec::new(),
                        pin_holes: Vec::new(),
                        stairs: StairsConfig::default(),
                        ladder: LadderConfig::default(),
                    });
                    self.export_selected_ids.insert(id);
                    new_ids.push(id);
                }

                let out_count = new_ids.len();
                self.selected_ids = new_ids;
                self.dirty_mesh = true;
                let hole_note = if hole_total > 0 {
                    format!(" ({hole_total} interior hole(s))")
                } else {
                    String::new()
                };
                self.status_message = match op {
                    BooleanOp::Union => format!(
                        "Union combined {src_count} shapes into {out_count} profile(s){hole_note}."
                    ),
                    BooleanOp::Subtract => format!(
                        "Subtracted cutter(s) from base -> {out_count} profile(s){hole_note}."
                    ),
                    BooleanOp::Intersect => format!(
                        "Intersected {src_count} shapes -> {out_count} profile(s){hole_note}."
                    ),
                };
            }
            Err(msg) => {
                self.status_message = msg;
            }
        }
    }

    fn perform_merge_selected(&mut self) {
        let merge_kind = self.selected_merge_kind();
        let selected_refs: Vec<&crate::model::VectorObject> = self
            .selected_ids
            .iter()
            .filter_map(|id| self.scene.objects.iter().find(|o| o.id == *id))
            .collect();
        let src_count = selected_refs.len();
        if src_count < 2 {
            self.status_message =
                "Select at least two enclosed shapes or open vector lines to merge.".into();
            return;
        }

        match merge_kind {
            Some(MergeKind::EnclosedShapes) => self.perform_boolean_selected(BooleanOp::Union),
            Some(MergeKind::OpenLines) => match merge_open_lines(&selected_refs) {
                Ok(chains) => {
                    let primary_id = self.primary_selected_id();
                    let mut replaced_ids: HashSet<u64> = HashSet::new();
                    let mut new_records = Vec::new();
                    for chain in chains {
                        if chain.source_indices.len() >= 2 {
                            let donor = primary_id
                                .and_then(|pid| {
                                    chain
                                        .source_indices
                                        .iter()
                                        .map(|&idx| selected_refs[idx])
                                        .find(|o| o.id == pid)
                                })
                                .unwrap_or(selected_refs[chain.source_indices[0]]);
                            for &idx in &chain.source_indices {
                                replaced_ids.insert(selected_refs[idx].id);
                            }
                            new_records.push((
                                chain.kind,
                                donor.floor_level,
                                donor.fill_mode,
                                donor.custom_height_mm,
                                donor.custom_thickness_mm,
                                donor.custom_top_style,
                                donor.overrides.clone(),
                            ));
                        }
                    }

                    let merged_src_count = replaced_ids.len();
                    let untouched = src_count.saturating_sub(merged_src_count);

                    self.push_undo(self.scene.clone());
                    self.scene
                        .objects
                        .retain(|o| !replaced_ids.contains(&o.id));

                    let mut new_ids = Vec::with_capacity(new_records.len());
                    for (kind, floor_level, fill_mode, custom_h, custom_t, custom_top, donor_ov) in
                        new_records
                    {
                        let id = self.scene.alloc_id();
                        let n = self.scene.objects.len() + 1;
                        let name = if kind.is_enclosed() {
                            format!("Merged Loop {n}")
                        } else {
                            format!("Merged Chain {n}")
                        };
                        self.scene.objects.push(crate::model::VectorObject {
                            id,
                            name,
                            visible: true,
                            floor_level,
                            kind,
                            fill_mode,
                            custom_height_mm: custom_h,
                            custom_thickness_mm: custom_t,
                            custom_top_style: custom_top,
                            overrides: donor_ov,
                            doors: Vec::new(),
                            windows: Vec::new(),
                            floor: None,
                            rocks: RocksConfig::default(),
                            roof: RoofConfig::default(),
                            columns: Vec::new(),
                            pin_holes: Vec::new(),
                            stairs: StairsConfig::default(),
                            ladder: LadderConfig::default(),
                        });
                        self.export_selected_ids.insert(id);
                        new_ids.push(id);
                    }

                    let out_count = new_ids.len();
                    self.selected_ids = new_ids;
                    self.dirty_mesh = true;
                    self.status_message = if untouched > 0 {
                        format!(
                            "Merged {merged_src_count} vector lines into {out_count} chain(s) ({untouched} unconnected or branching line(s) left separate)."
                        )
                    } else {
                        format!(
                            "Merged {merged_src_count} vector lines into {out_count} continuous chain(s)."
                        )
                    };
                }
                Err(msg) => {
                    self.status_message = msg;
                }
            },
            None => {
                self.status_message =
                    "Select 2+ enclosed shapes or 2+ open vector lines to merge.".into();
            }
        }
    }

    fn sync_selection_and_export(&mut self) {
        self.selected_ids
            .retain(|id| self.scene.objects.iter().any(|o| o.id == *id));
        for o in &self.scene.objects {
            self.export_selected_ids.insert(o.id);
        }
    }

    fn rebuild_ref_tex_if_needed(&mut self, ctx: &egui::Context) {
        if self.dirty_ref_floors.is_empty() {
            return;
        }
        let floors: Vec<u32> = self.dirty_ref_floors.drain().collect();
        for floor in floors {
            if let Some(data) = self.ref_images.get(&floor) {
                let img = egui::ColorImage::from_rgba_unmultiplied(
                    [data.width as usize, data.height as usize],
                    &data.rgba,
                );
                let tex = ctx.load_texture(
                    format!("dungeonwalls_ref_battlemap_f{floor}"),
                    img,
                    egui::TextureOptions::LINEAR,
                );
                self.ref_image_texes.insert(floor, tex);
            } else {
                self.ref_image_texes.remove(&floor);
            }
        }
    }

    fn rebuild_heightmap_if_needed(&mut self, ctx: &egui::Context) {
        if !self.dirty_heightmap {
            return;
        }
        let mut hm = match self.scene.texture.preset {
            PresetTexture::None => None,
            PresetTexture::Custom => self.custom_heightmap.clone(),
            preset => Heightmap::from_preset(preset),
        };
        if let Some(h) = &mut hm {
            h.apply_processing(
                self.scene.texture.contrast,
                self.scene.texture.invert,
                self.scene.texture.blur_passes,
            );
            let sz = 112usize;
            let rgba = h.to_preview_rgba(sz);
            let img = egui::ColorImage::from_rgba_unmultiplied([sz, sz], &rgba);
            self.heightmap_preview_tex = Some(ctx.load_texture(
                "dungeonwalls_hm_preview",
                img,
                egui::TextureOptions::LINEAR,
            ));
        } else {
            self.heightmap_preview_tex = None;
        }
        self.active_heightmap = hm;
        self.dirty_heightmap = false;
        self.dirty_mesh = true;
    }

    fn preview_mesh_options(&self) -> MeshBuildOptions {
        let budget = if self.is_compact_layout {
            MOBILE_PREVIEW_VERTEX_BUDGET
        } else {
            DEFAULT_PREVIEW_VERTEX_BUDGET
        };
        MeshBuildOptions {
            geometry_only: self.geometry_only_preview,
            respect_floor_visibility: true,
            preview_vertex_budget: if self.auto_preview_lod {
                Some(budget)
            } else {
                None
            },
        }
    }

    fn rebuild_mesh_now(&mut self) {
        let mesh = build_scene_mesh_with_options(
            &self.scene,
            self.active_heightmap.as_ref(),
            self.preview_mesh_options(),
        );
        if let Some(w) = mesh.warnings.first() {
            self.status_message = format!("Note: {w}");
        }
        self.mesh = Arc::new(mesh);
        self.mesh_generation += 1;
        self.dirty_mesh = false;
    }

    fn build_full_export_scene_mesh(&mut self) -> WallMesh {
        if self.geometry_only_preview
            || self.scene.floors.has_hidden_floors()
            || self.mesh.preview_lod.is_some()
        {
            build_scene_mesh(&self.scene, self.active_heightmap.as_ref())
        } else {
            if self.dirty_mesh {
                self.rebuild_mesh_now();
            }
            self.mesh.as_ref().clone()
        }
    }

    fn poll_async_events(&mut self) {
        let events: Vec<AsyncEvent> = {
            let mut guard = self.async_inbox.lock().unwrap();
            std::mem::take(&mut *guard)
        };
        for ev in events {
            match ev {
                AsyncEvent::LoadedImage { name, bytes } => {
                    match Heightmap::from_image_bytes(&bytes) {
                        Ok(hm) => {
                            let w = hm.width;
                            let h = hm.height;
                            self.custom_heightmap = Some(hm);
                            self.scene.texture.preset = PresetTexture::Custom;
                            self.scene.texture.custom_name = Some(name.clone());
                            self.dirty_heightmap = true;
                            self.dirty_mesh = true;
                            self.status_message =
                                format!("Loaded heightmap image '{name}' ({w}×{h} px).");
                        }
                        Err(e) => {
                            self.status_message = e;
                        }
                    }
                }
                AsyncEvent::LoadedReferenceImages {
                    start_floor,
                    mut files,
                } => {
                    if files.len() > 1 {
                        files.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
                    }
                    let mut imported: Vec<(u32, String, u32, u32)> = Vec::new();
                    let mut errors: Vec<String> = Vec::new();
                    let mut skipped_over_max = 0usize;
                    let prev_floors_enabled = self.scene.floors.enabled;
                    let prev_floors_count = self.scene.floors.count;

                    for (idx, (name, bytes)) in files.into_iter().enumerate() {
                        let target_floor = start_floor.saturating_add(idx as u32);
                        if target_floor >= MAX_FLOORS {
                            skipped_over_max += 1;
                            continue;
                        }
                        match ReferenceImageData::from_image_bytes(&bytes) {
                            Ok(data) => {
                                let w = data.width;
                                let h = data.height;
                                if target_floor > 0 {
                                    self.scene.floors.enabled = true;
                                    self.scene.floors.count = self
                                        .scene
                                        .floors
                                        .count
                                        .max(target_floor + 1)
                                        .min(MAX_FLOORS);
                                    self.scene.floors.set_floor_visible(target_floor, true);
                                }
                                let grid_snap = self.scene.grid.clone();
                                let cfg = self.scene.reference_image_for_floor_mut(target_floor);
                                cfg.name = Some(name.clone());
                                cfg.visible = true;
                                cfg.fit_to_grid(&grid_snap, w, h);
                                self.ref_images.insert(target_floor, Arc::new(data));
                                self.next_ref_gen += 1;
                                self.ref_image_generations
                                    .insert(target_floor, self.next_ref_gen);
                                self.dirty_ref_floors.insert(target_floor);
                                imported.push((target_floor, name, w, h));
                            }
                            Err(e) => {
                                errors.push(format!("{name}: {e}"));
                            }
                        }
                    }

                    if self.scene.floors.enabled != prev_floors_enabled
                        || self.scene.floors.count != prev_floors_count
                    {
                        self.dirty_mesh = true;
                        self.grid_generation += 1;
                    }

                    if imported.len() == 1 && errors.is_empty() && skipped_over_max == 0 {
                        let (fl, ref name, w, h) = imported[0];
                        self.status_message = format!(
                            "Imported battlemap '{name}' ({w}×{h} px) onto Floor {}.",
                            fl + 1
                        );
                    } else if !imported.is_empty() {
                        let first_fl = imported.first().map(|x| x.0 + 1).unwrap_or(1);
                        let last_fl = imported.last().map(|x| x.0 + 1).unwrap_or(first_fl);
                        let range_txt = if first_fl == last_fl {
                            format!("Floor {first_fl}")
                        } else {
                            format!("Floors {first_fl}–{last_fl}")
                        };
                        let mut msg = format!(
                            "Imported {} battlemap(s) onto {range_txt}.",
                            imported.len()
                        );
                        if skipped_over_max > 0 {
                            msg.push_str(&format!(
                                " Skipped {skipped_over_max} past max ({MAX_FLOORS} floors)."
                            ));
                        }
                        if !errors.is_empty() {
                            msg.push_str(&format!(" {} failed.", errors.len()));
                        }
                        self.status_message = msg;
                    } else if !errors.is_empty() {
                        self.status_message = errors.join(" | ");
                    } else if skipped_over_max > 0 {
                        self.status_message = format!(
                            "Skipped {skipped_over_max} image(s): exceeds max of {MAX_FLOORS} floors."
                        );
                    }
                }
                AsyncEvent::LoadedScene(loaded) => {
                    self.push_undo(self.scene.clone());
                    self.scene = loaded;
                    self.selected_ids = self
                        .scene
                        .objects
                        .first()
                        .map(|o| vec![o.id])
                        .unwrap_or_default();
                    self.export_selected_ids.clear();
                    for o in &self.scene.objects {
                        self.export_selected_ids.insert(o.id);
                    }
                    if self.scene.texture.preset == PresetTexture::Custom
                        && self.custom_heightmap.is_none()
                    {
                        self.scene.texture.preset = PresetTexture::StoneBrick;
                    }
                    self.dirty_heightmap = true;
                    self.dirty_mesh = true;
                    self.grid_generation += 1;
                    self.canvas_2d.initialized_fit = false;
                    self.camera = OrbitCamera::for_grid(
                        self.scene.grid.width_mm(),
                        self.scene.grid.height_mm(),
                        self.scene.wall.height_mm,
                    );
                    self.status_message = format!(
                        "Loaded layout with {} object(s).",
                        self.scene.objects.len()
                    );
                }
                AsyncEvent::Status(msg) => {
                    self.status_message = msg;
                }
            }
        }
    }

    fn trigger_open_image(&self) {
        let inbox = self.async_inbox.clone();
        spawn_file_pick(
            "Open Repeating Texture Image",
            &["png", "jpg", "jpeg", "bmp", "webp", "tga"],
            move |name, bytes| {
                inbox
                    .lock()
                    .unwrap()
                    .push(AsyncEvent::LoadedImage { name, bytes });
            },
        );
    }

    fn trigger_open_reference_image(&self) {
        let start_floor = self.scene.effective_active_floor();
        let inbox = self.async_inbox.clone();
        let title = format!("Import Battlemap Image(s) for Floor {}+", start_floor + 1);
        spawn_multi_file_pick(
            &title,
            &["png", "jpg", "jpeg", "bmp", "webp", "tga"],
            move |files| {
                inbox
                    .lock()
                    .unwrap()
                    .push(AsyncEvent::LoadedReferenceImages { start_floor, files });
            },
        );
    }

    fn trigger_export_stl(&mut self, format: StlFormat) {
        let export_mesh = self.build_full_export_scene_mesh();
        let stem = "dungeonwalls_scene";
        let default_name = format!("{stem}.stl");
        let bytes = match format {
            StlFormat::Binary => to_binary_stl(&export_mesh, "DungeonWalls v1.2 Scene (mm)"),
            StlFormat::Ascii => to_ascii_stl(&export_mesh, stem).into_bytes(),
        };
        let inbox = self.async_inbox.clone();
        spawn_file_save(&default_name, &["stl"], bytes, move |msg| {
            inbox.lock().unwrap().push(AsyncEvent::Status(msg));
        });
    }

    fn trigger_export_selected_zip(&mut self) {
        if self.dirty_mesh {
            self.rebuild_mesh_now();
        }
        let mut items: Vec<(String, WallMesh)> = Vec::new();
        for obj in &self.scene.objects {
            if self.export_selected_ids.contains(&obj.id)
                && self.scene.is_object_active_in_scene(obj)
            {
                let m = build_single_object_mesh(
                    &self.scene,
                    obj,
                    self.active_heightmap.as_ref(),
                );
                if m.triangle_count() > 0 {
                    let stem = format!("{}_{}", sanitize_filename(&obj.name), obj.id);
                    items.push((stem, m));
                }
            }
        }
        if self.export_include_per_floor {
            let active_floor_count = if self.scene.floors.enabled {
                self.scene.floors.count.max(1)
            } else {
                1
            };
            for floor_level in 0..active_floor_count {
                let floor_mesh = build_floor_mesh(
                    &self.scene,
                    floor_level,
                    self.active_heightmap.as_ref(),
                    self.export_ground_floors_to_zero,
                );
                if floor_mesh.triangle_count() > 0 {
                    items.push((format!("floor_{}_combined", floor_level + 1), floor_mesh));
                }
            }
        }
        if self.export_include_combined {
            let full_mesh = self.build_full_export_scene_mesh();
            if full_mesh.triangle_count() > 0 {
                items.push(("dungeonwalls_combined_scene".into(), full_mesh));
            }
        }
        let layout_json = if self.export_include_layout_config {
            match serde_json::to_vec_pretty(&self.scene) {
                Ok(b) => Some(b),
                Err(e) => {
                    self.status_message = format!("Failed to serialize layout config: {e}");
                    return;
                }
            }
        } else {
            None
        };
        if items.is_empty() && layout_json.is_none() {
            self.status_message = "No visible geometry or layout config selected for ZIP export.".into();
            return;
        }
        match build_scene_zip(&items, self.export_stl_format, layout_json.as_deref()) {
            Ok(zip_bytes) => {
                let count = items.len();
                let fmt = self.export_stl_format.label();
                let layout_note = if layout_json.is_some() {
                    " + layout config"
                } else {
                    ""
                };
                let inbox = self.async_inbox.clone();
                spawn_file_save("dungeonwalls_models.zip", &["zip"], zip_bytes, move |msg| {
                    inbox.lock().unwrap().push(AsyncEvent::Status(format!(
                        "{msg} ({count} STL files, {fmt}{layout_note})"
                    )));
                });
            }
            Err(e) => {
                self.status_message = format!("ZIP export failed: {e}");
            }
        }
    }

    fn trigger_save_layout(&self) {
        match serde_json::to_vec_pretty(&self.scene) {
            Ok(bytes) => {
                let inbox = self.async_inbox.clone();
                spawn_file_save("dungeonwalls_layout.json", &["json"], bytes, move |msg| {
                    inbox.lock().unwrap().push(AsyncEvent::Status(msg));
                });
            }
            Err(e) => {
                self.async_inbox
                    .lock()
                    .unwrap()
                    .push(AsyncEvent::Status(format!("Serialize failed: {e}")));
            }
        }
    }

    fn trigger_load_layout(&self) {
        let inbox = self.async_inbox.clone();
        spawn_file_pick("Load DungeonWalls Layout", &["json"], move |_name, bytes| {
            match serde_json::from_slice::<SceneConfig>(&bytes) {
                Ok(scene) => inbox.lock().unwrap().push(AsyncEvent::LoadedScene(scene)),
                Err(e) => inbox
                    .lock()
                    .unwrap()
                    .push(AsyncEvent::Status(format!("Invalid layout JSON: {e}"))),
            }
        });
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Tab) {
                self.view_mode = match self.view_mode {
                    ViewMode::View2D => ViewMode::Split,
                    ViewMode::Split => ViewMode::View3D,
                    ViewMode::View3D => ViewMode::View2D,
                };
            }
            let wants_copy = (i.modifiers.command && i.key_pressed(egui::Key::C))
                || i.events.iter().any(|e| matches!(e, egui::Event::Copy));
            let wants_paste = (i.modifiers.command && i.key_pressed(egui::Key::V))
                || i.events.iter().any(|e| matches!(e, egui::Event::Paste(_)));

            if i.modifiers.command && i.key_pressed(egui::Key::Z) {
                if i.modifiers.shift {
                    self.perform_redo();
                } else {
                    self.perform_undo();
                }
            } else if i.modifiers.command && i.key_pressed(egui::Key::Y) {
                self.perform_redo();
            } else if i.modifiers.command && i.key_pressed(egui::Key::A) {
                self.select_all_on_active_floor();
            } else if wants_copy && !self.selected_ids.is_empty() {
                self.copy_selected_objects();
            } else if wants_paste && !self.clipboard_objects.is_empty() {
                self.paste_clipboard_objects();
            } else if !i.modifiers.any() {
                if i.key_pressed(egui::Key::Escape) {
                    let had_draft = self.canvas_2d.has_active_draft();
                    let was_other_tool = self.active_tool != DrawTool::Select;
                    self.canvas_2d.cancel_draft();
                    if was_other_tool {
                        self.active_tool = DrawTool::Select;
                        self.status_message = if had_draft {
                            "Cancelled drawing and returned to Select tool.".into()
                        } else {
                            "Returned to Select tool.".into()
                        };
                    } else if had_draft {
                        self.status_message = "Cancelled action.".into();
                    } else if self.canvas_2d.selected_vertex.is_some() {
                        self.canvas_2d.clear_selected_vertex();
                        self.status_message = "Deselected vertex.".into();
                    }
                } else if i.key_pressed(egui::Key::V) {
                    self.active_tool = DrawTool::Select;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::L) {
                    self.active_tool = DrawTool::StraightLine;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::F) {
                    self.active_tool = DrawTool::Freehand;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::R) {
                    self.active_tool = DrawTool::Rectangle;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::C) {
                    self.active_tool = DrawTool::Circle;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::P) {
                    self.active_tool = DrawTool::Polygon;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::B) {
                    self.active_tool = DrawTool::Floor;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::D) {
                    self.active_tool = DrawTool::Door;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::W) {
                    self.active_tool = DrawTool::Window;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::K) {
                    self.active_tool = DrawTool::Column;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::H) {
                    self.active_tool = DrawTool::PinHole;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::S) {
                    self.active_tool = DrawTool::Stairs;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::E) {
                    self.active_tool = DrawTool::Ladder;
                    self.canvas_2d.cancel_draft();
                } else if i.key_pressed(egui::Key::M) && self.can_merge_selected() {
                    self.perform_merge_selected();
                } else if (i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace))
                    && self.view_mode.shows_2d()
                {
                    if self.delete_selected_vertex() {
                        // Deleted selected 2D vertex (breaking enclosed shape into open vector if applicable)
                    } else if !self.selected_ids.is_empty() {
                        self.push_undo(self.scene.clone());
                        let del_count = self.selected_ids.len();
                        self.scene
                            .objects
                            .retain(|o| !self.selected_ids.contains(&o.id));
                        self.selected_ids.clear();
                        self.dirty_mesh = true;
                        self.status_message = format!("Deleted {del_count} selected object(s).");
                    }
                }
            }
        });
    }

    fn show_2d_pane(&mut self, ui: &mut egui::Ui) {
        let pane_rect = ui.available_rect_before_wrap();
        let mut pending_undo: Option<SceneConfig> = None;
        let mut sel = std::mem::take(&mut self.selected_ids);
        let active_f = self.scene.effective_active_floor();
        let ref_tex = match (
            self.ref_image_texes.get(&active_f),
            self.ref_images.get(&active_f),
        ) {
            (Some(tex), Some(data)) => Some((tex, data.width, data.height)),
            _ => None,
        };
        let action = self.canvas_2d.show(
            ui,
            &mut self.scene,
            self.active_tool,
            self.polygon_mode,
            self.door_width_squares,
            self.door_height_pct,
            WindowToolParams {
                width_squares: self.window_width_squares,
                height_pct: self.window_height_pct,
            },
            ColumnToolParams {
                shape: self.column_shape,
                material: self.column_material,
                size_mm: self.column_size_mm,
            },
            PinHoleToolParams {
                diameter_mm: self.pin_hole_diameter_mm,
                depth_mm: self.pin_hole_depth_mm,
            },
            ConnectorToolParams {
                facing_quadrant: self.connector_facing_quadrant,
                stairs_material: self.stairs_material,
                ladder_material: self.ladder_material,
                stairs_spiral: self.stairs_spiral_mode,
                spiral_radius: self.spiral_stairs_radius,
                spiral_width: self.spiral_stairs_width,
                spiral_sweep_deg: self.spiral_stairs_sweep_deg,
                spiral_clockwise: self.spiral_stairs_clockwise,
                stairs_length: self.stairs_length,
                stairs_width: self.stairs_width,
            },
            CanvasTouchOptions {
                touch_friendly: self.is_compact_layout,
                multi_select: self.touch_multi_select,
                erase_mode: self.touch_erase_mode,
            },
            self.ui_theme,
            &mut sel,
            ref_tex,
            &mut |snap| {
                pending_undo = Some(snap.clone());
            },
        );
        self.selected_ids = sel;
        if let Some(snap) = pending_undo {
            self.push_undo(snap);
        }
        match action {
            Canvas2DAction::None | Canvas2DAction::SelectionChanged => {}
            Canvas2DAction::RotateConnectorFacing => {
                self.connector_facing_quadrant = (self.connector_facing_quadrant + 1) % 4;
                let dir_lbl = match self.connector_facing_quadrant % 4 {
                    0 => "East (+X)",
                    1 => "North (+Y)",
                    2 => "West (-X)",
                    _ => "South (-Y)",
                };
                self.status_message = format!("Rotated placement direction to {dir_lbl}.");
            }
            Canvas2DAction::Status(msg) => {
                self.status_message = msg;
            }
            Canvas2DAction::SceneModified { status, .. } => {
                self.sync_selection_and_export();
                self.dirty_mesh = true;
                if let Some(msg) = status {
                    self.status_message = msg;
                }
            }
        }
        if self.is_compact_layout && self.mobile_drawer == MobileDrawer::None {
            self.show_floating_pane_zoom_controls(ui, pane_rect, true);
        }
    }

    fn show_3d_pane(&mut self, ui: &mut egui::Ui) {
        let (rect, response) =
            ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        let aspect = rect.width() / rect.height().max(1.0);

        // Multi-touch 2-finger pan & pinch zoom
        let mt = ui.input(|i| i.multi_touch());
        if let Some(mt) = mt {
            if response.hovered() || response.dragged() || rect.contains(mt.start_pos) {
                self.camera.pan(mt.translation_delta.x, mt.translation_delta.y);
                if (mt.zoom_delta - 1.0).abs() > 1e-4 {
                    self.camera.distance =
                        (self.camera.distance / mt.zoom_delta).clamp(30.0, 6500.0);
                }
                self.viewport_3d_mt_cooldown = 4;
            }
        } else if self.viewport_3d_mt_cooldown > 0 {
            self.viewport_3d_mt_cooldown -= 1;
        }

        let single_touch_ok = mt.is_none() && self.viewport_3d_mt_cooldown == 0;
        if single_touch_ok && response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            self.camera.yaw -= delta.x * 0.009;
            self.camera.pitch = (self.camera.pitch + delta.y * 0.009).clamp(0.05, 1.54);
        }
        if single_touch_ok
            && (response.dragged_by(egui::PointerButton::Secondary)
                || response.dragged_by(egui::PointerButton::Middle))
        {
            let delta = response.drag_delta();
            self.camera.pan(delta.x, delta.y);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.camera.distance =
                    (self.camera.distance * (1.0 - scroll * 0.002)).clamp(30.0, 6500.0);
            }
        }
        let active_floor = self.scene.effective_active_floor();
        let active_floor_z = self.scene.floor_base_z_mm(active_floor);
        let lower_opacity = self.scene.floors.lower_floor_opacity;

        if single_touch_ok && response.double_clicked() {
            self.camera = OrbitCamera::for_grid(
                self.scene.grid.width_mm(),
                self.scene.grid.height_mm(),
                self.scene.wall.height_mm,
            );
            self.camera.target.z = active_floor_z + self.scene.wall.height_mm * 0.35;
        } else if single_touch_ok && response.clicked_by(egui::PointerButton::Primary) {
            if let Some(pos) = response.interact_pointer_pos() {
                let ndc_x = ((pos.x - rect.left()) / rect.width().max(1.0)) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((pos.y - rect.top()) / rect.height().max(1.0)) * 2.0;
                let (ray_origin, ray_dir) = self.camera.ndc_ray(ndc_x, ndc_y, aspect);
                let hit_id = pick_object_id(&self.mesh, ray_origin, ray_dir);
                let multi = self.touch_multi_select
                    || ui.input(|i| i.modifiers.shift || i.modifiers.ctrl || i.modifiers.command);
                if let Some(id) = hit_id.filter(|id| {
                    self.scene
                        .objects
                        .iter()
                        .any(|o| o.id == *id && self.scene.is_object_active_in_scene(o))
                }) {
                    if multi {
                        if let Some(pos_i) = self.selected_ids.iter().position(|x| *x == id) {
                            self.selected_ids.remove(pos_i);
                        } else {
                            self.selected_ids.push(id);
                        }
                    } else {
                        self.selected_ids = vec![id];
                    }
                    if let Some(obj) = self.scene.objects.iter().find(|o| o.id == id) {
                        self.status_message = if self.scene.floors.enabled {
                            format!(
                                "Selected '{}' (Floor {}) in 3D view.",
                                obj.name,
                                obj.floor_level + 1
                            )
                        } else {
                            format!("Selected '{}' in 3D view.", obj.name)
                        };
                    }
                } else if !multi {
                    self.selected_ids.clear();
                }
            }
        }

        let camera = self.camera;
        let mesh = self.mesh.clone();
        let grid = self.scene.grid.clone();
        let mesh_gen = self.mesh_generation;
        let grid_gen = self.grid_generation;
        let wall_color = self.scene.wall_color;
        let top_color = self.scene.top_color;
        let ui_theme = self.ui_theme;
        let selected_ids = self.selected_ids.clone();
        let wireframe = self.wireframe;
        let mut ref_upload: Vec<(u32, Arc<ReferenceImageData>, u64)> = self
            .ref_images
            .iter()
            .map(|(&fl, data)| {
                let gen = self.ref_image_generations.get(&fl).copied().unwrap_or(0);
                (fl, data.clone(), gen)
            })
            .collect();
        ref_upload.sort_by_key(|(fl, _, _)| *fl);
        let sq_mm = self.scene.grid.square_size_mm();
        let mut ref_planes: Vec<RefPlaneQuad> = Vec::new();
        for f in 0..MAX_FLOORS {
            let Some(data) = self.ref_images.get(&f) else {
                continue;
            };
            if !self.scene.is_floor_view_visible(f) {
                continue;
            }
            let Some(cfg) = self.scene.reference_image_for_floor(f) else {
                continue;
            };
            if !cfg.visible || !cfg.show_in_3d {
                continue;
            }
            let (gmin, gmax) = cfg.world_bounds_grid(&self.scene.grid, data.width, data.height);
            let z_mm = if f == 0 {
                -0.05
            } else {
                self.scene.floor_base_z_mm(f) + 0.02
            };
            let opacity = if f < active_floor {
                (cfg.opacity * lower_opacity).clamp(0.02, 1.0)
            } else {
                cfg.opacity.clamp(0.0, 1.0)
            };
            ref_planes.push(RefPlaneQuad {
                floor_level: f,
                z_mm,
                min_mm: [gmin[0] * sq_mm, gmin[1] * sq_mm],
                max_mm: [gmax[0] * sq_mm, gmax[1] * sq_mm],
                opacity,
            });
        }
        let renderer_arc = self.gl_renderer.clone();

        let callback = egui::PaintCallback {
            rect,
            callback: Arc::new(eframe::egui_glow::CallbackFn::new(
                move |_info, painter| {
                    let gl = painter.gl();
                    let mut guard = renderer_arc.lock().unwrap();
                    if let Some(renderer) = guard.as_mut() {
                        renderer.upload_reference_images_if_needed(gl, &ref_upload);
                        renderer.upload_grid_if_needed(
                            gl,
                            &grid,
                            grid_gen,
                            ui_theme,
                            active_floor_z,
                        );
                        renderer.upload_mesh_if_needed(gl, &mesh, mesh_gen, wireframe);
                        renderer.paint(
                            gl,
                            aspect,
                            camera,
                            wall_color,
                            top_color,
                            &selected_ids,
                            &ref_planes,
                            wireframe,
                            active_floor_z,
                            lower_opacity,
                        );
                    }
                },
            )),
        };
        ui.painter().add(callback);
        if self.is_compact_layout && self.mobile_drawer == MobileDrawer::None {
            self.show_floating_pane_zoom_controls(ui, rect, false);
        }
    }

    fn show_floating_pane_zoom_controls(
        &mut self,
        ui: &mut egui::Ui,
        pane_rect: egui::Rect,
        is_2d: bool,
    ) {
        let pal = self.ui_theme.palette();
        let btn_size = egui::vec2(32.0, 28.0);
        let pad = 8.0_f32;
        let overlay_w = btn_size.x * 3.0 + 18.0;
        let overlay_h = btn_size.y + 8.0;
        let origin = egui::Pos2::new(
            (pane_rect.right() - overlay_w - pad).max(pane_rect.left() + 4.0),
            (pane_rect.bottom() - overlay_h - pad).max(pane_rect.top() + 4.0),
        );
        let area_id = ui.id().with(if is_2d { "mob_zoom_2d" } else { "mob_zoom_3d" });
        egui::Area::new(area_id)
            .fixed_pos(origin)
            .order(egui::Order::Middle)
            .show(ui.ctx(), |ui| {
                egui::Frame::none()
                    .fill(pal.list_bg.gamma_multiply(0.90))
                    .stroke(egui::Stroke::new(1.0_f32, pal.list_stroke))
                    .rounding(egui::Rounding::same(6.0))
                    .inner_margin(egui::Margin::same(4.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if ui.add_sized(btn_size, egui::Button::new("−")).clicked() {
                                if is_2d {
                                    self.canvas_2d.zoom_by(0.8);
                                } else {
                                    self.camera.distance =
                                        (self.camera.distance * 1.25).clamp(30.0, 6500.0);
                                }
                            }
                            if ui.add_sized(btn_size, egui::Button::new("+")).clicked() {
                                if is_2d {
                                    self.canvas_2d.zoom_by(1.25);
                                } else {
                                    self.camera.distance =
                                        (self.camera.distance * 0.8).clamp(30.0, 6500.0);
                                }
                            }
                            if ui.add_sized(btn_size, egui::Button::new("Fit")).clicked() {
                                if is_2d {
                                    self.canvas_2d.initialized_fit = false;
                                } else {
                                    let active_f = self.scene.effective_active_floor();
                                    self.camera = OrbitCamera::for_grid(
                                        self.scene.grid.width_mm(),
                                        self.scene.grid.height_mm(),
                                        self.scene.wall.height_mm,
                                    );
                                    self.camera.target.z = self.scene.floor_base_z_mm(active_f)
                                        + self.scene.wall.height_mm * 0.35;
                                }
                            }
                        });
                    });
            });
    }

    fn tool_has_params(tool: DrawTool) -> bool {
        matches!(
            tool,
            DrawTool::Polygon
                | DrawTool::Door
                | DrawTool::Window
                | DrawTool::Column
                | DrawTool::PinHole
                | DrawTool::Stairs
                | DrawTool::Ladder
        )
    }

    fn show_active_tool_params(&mut self, ui: &mut egui::Ui) {
        if self.active_tool == DrawTool::Polygon {
            ui.separator();
            let is_free = matches!(self.polygon_mode, PolygonToolMode::FreeClick);
            if ui.selectable_label(is_free, "Free-Click").clicked() {
                self.polygon_mode = PolygonToolMode::FreeClick;
                self.canvas_2d.cancel_draft();
            }
            let sides = match self.polygon_mode {
                PolygonToolMode::Regular { sides } => sides,
                PolygonToolMode::FreeClick => 6,
            };
            if ui
                .selectable_label(!is_free, "Regular")
                .on_hover_text("Drag out a regular N-sided polygon")
                .clicked()
            {
                self.polygon_mode = PolygonToolMode::Regular { sides };
                self.canvas_2d.cancel_draft();
            }
            if let PolygonToolMode::Regular { sides: ref mut s } = self.polygon_mode {
                ui.add(egui::DragValue::new(s).range(3..=12).suffix(" sides"));
            }
        }
        if self.active_tool == DrawTool::Door {
            ui.separator();
            ui.label("Door Width:");
            ui.add(
                egui::DragValue::new(&mut self.door_width_squares)
                    .range(0.25..=4.0)
                    .speed(0.05)
                    .suffix(" sq"),
            );
            ui.small(format!(
                "({:.1} mm)",
                self.door_width_squares * self.scene.grid.square_size_mm()
            ));
            ui.label("Height:");
            ui.add(
                egui::Slider::new(&mut self.door_height_pct, 20.0..=100.0)
                    .step_by(1.0)
                    .max_decimals(0)
                    .suffix("%"),
            )
            .on_hover_text("Door opening height (% of wall height), locked to the floor");
            ui.label("Frame:");
            egui::ComboBox::from_id_salt("toolbar_door_frame")
                .width(115.0)
                .selected_text(self.scene.wall.door_frame_style.short_label())
                .show_ui(ui, |ui| {
                    for style in DoorFrameStyle::ALL {
                        if ui
                            .selectable_value(
                                &mut self.scene.wall.door_frame_style,
                                style,
                                style.label(),
                            )
                            .changed()
                        {
                            self.dirty_mesh = true;
                        }
                    }
                });
            if self.scene.wall.door_frame_style != DoorFrameStyle::None
                && ui
                    .checkbox(&mut self.scene.wall.door_frame_lintel, "Beam / Arch")
                    .on_hover_text("Add an overhead beam, stone arch, or lintel spanning the doorway")
                    .changed()
            {
                self.dirty_mesh = true;
            }
            ui.checkbox(&mut self.scene.grid.midpoint_snap, "Midpoint Snap").on_hover_text(
                "Snap doors to the exact center of straight wall segments (overrides grid snap)",
            );
        }
        if self.active_tool == DrawTool::Window {
            ui.separator();
            ui.label("Width:");
            ui.add(
                egui::DragValue::new(&mut self.window_width_squares)
                    .range(0.25..=4.0)
                    .speed(0.05)
                    .suffix(" sq"),
            );
            ui.label("Height:");
            ui.add(
                egui::Slider::new(&mut self.window_height_pct, 20.0..=100.0)
                    .step_by(1.0)
                    .max_decimals(0)
                    .suffix("%"),
            )
            .on_hover_text(
                "Scales window height (20–100% of available vertical space), centered at the vertical midpoint of the face",
            );
            ui.label("Frame:");
            egui::ComboBox::from_id_salt("toolbar_window_frame")
                .width(115.0)
                .selected_text(self.scene.wall.window_frame_style.short_label())
                .show_ui(ui, |ui| {
                    for style in WindowFrameStyle::ALL {
                        if ui
                            .selectable_value(
                                &mut self.scene.wall.window_frame_style,
                                style,
                                style.label(),
                            )
                            .changed()
                        {
                            self.dirty_mesh = true;
                        }
                    }
                });
            ui.label("Shape:");
            egui::ComboBox::from_id_salt("toolbar_window_shape")
                .width(105.0)
                .selected_text(self.scene.wall.window_shape.short_label())
                .show_ui(ui, |ui| {
                    for shape in WindowShape::ALL {
                        if ui
                            .selectable_value(&mut self.scene.wall.window_shape, shape, shape.label())
                            .changed()
                        {
                            self.dirty_mesh = true;
                        }
                    }
                });
            ui.checkbox(&mut self.scene.grid.midpoint_snap, "Midpoint Snap").on_hover_text(
                "Snap windows to the exact center of straight wall segments (overrides grid snap)",
            );
        }
        if self.active_tool == DrawTool::Column {
            ui.separator();
            ui.label("Shape:");
            egui::ComboBox::from_id_salt("toolbar_column_shape")
                .width(85.0)
                .selected_text(self.column_shape.label())
                .show_ui(ui, |ui| {
                    for shape in ColumnShape::ALL {
                        ui.selectable_value(&mut self.column_shape, shape, shape.label());
                    }
                });
            ui.label("Material:");
            egui::ComboBox::from_id_salt("toolbar_column_material")
                .width(72.0)
                .selected_text(self.column_material.label())
                .show_ui(ui, |ui| {
                    for mat in ColumnMaterial::ALL {
                        ui.selectable_value(&mut self.column_material, mat, mat.label());
                    }
                });
            ui.label("Size:");
            ui.add(
                egui::DragValue::new(&mut self.column_size_mm)
                    .range(4.0..=35.0)
                    .speed(0.5)
                    .suffix(" mm"),
            );
        }
        if self.active_tool == DrawTool::PinHole {
            ui.separator();
            ui.label("Dia:");
            ui.add(
                egui::DragValue::new(&mut self.pin_hole_diameter_mm)
                    .range(1.0..=8.0)
                    .speed(0.1)
                    .fixed_decimals(1)
                    .suffix(" mm"),
            )
            .on_hover_text("Pin hole diameter (2.5 mm fits 1.75 mm filament dowels)");
            ui.label("Depth:");
            ui.add(
                egui::DragValue::new(&mut self.pin_hole_depth_mm)
                    .range(1.0..=15.0)
                    .speed(0.2)
                    .fixed_decimals(1)
                    .suffix(" mm"),
            )
            .on_hover_text("Blind hole depth into top wall and matching underside above");
        }
        if self.active_tool == DrawTool::Stairs || self.active_tool == DrawTool::Ladder {
            ui.separator();
            let is_stairs = self.active_tool == DrawTool::Stairs;
            if is_stairs {
                ui.selectable_value(&mut self.stairs_spiral_mode, false, "Straight");
                ui.selectable_value(&mut self.stairs_spiral_mode, true, "Spiral");
            }
            if is_stairs && self.stairs_spiral_mode {
                ui.label("R:");
                ui.add(
                    egui::DragValue::new(&mut self.spiral_stairs_radius)
                        .range(0.5..=8.0)
                        .speed(0.05)
                        .fixed_decimals(2)
                        .suffix("\""),
                );
                if self.spiral_stairs_width > self.spiral_stairs_radius {
                    self.spiral_stairs_width = self.spiral_stairs_radius;
                }
                ui.label("W:");
                ui.add(
                    egui::DragValue::new(&mut self.spiral_stairs_width)
                        .range(0.25..=self.spiral_stairs_radius)
                        .speed(0.05)
                        .fixed_decimals(2)
                        .suffix("\""),
                );
                ui.label("Sweep:");
                ui.add(
                    egui::DragValue::new(&mut self.spiral_stairs_sweep_deg)
                        .range(45.0..=360.0)
                        .speed(1.0)
                        .fixed_decimals(0)
                        .suffix("°"),
                );
                ui.checkbox(&mut self.spiral_stairs_clockwise, "CW");
            } else {
                if is_stairs {
                    ui.label("L:");
                    ui.add(
                        egui::DragValue::new(&mut self.stairs_length)
                            .range(0.5..=20.0)
                            .speed(0.05)
                            .fixed_decimals(2)
                            .suffix(" sq"),
                    );
                    ui.label("W:");
                    ui.add(
                        egui::DragValue::new(&mut self.stairs_width)
                            .range(0.25..=12.0)
                            .speed(0.05)
                            .fixed_decimals(2)
                            .suffix(" sq"),
                    );
                }
                let dir_lbl = match self.connector_facing_quadrant % 4 {
                    0 => "East",
                    1 => "North",
                    2 => "West",
                    _ => "South",
                };
                ui.label(format!("Facing: {dir_lbl}"));
            }
            if ui
                .button("Rotate 90°")
                .on_hover_text("Rotate placement direction 90° (or right-click canvas)")
                .clicked()
            {
                self.connector_facing_quadrant = (self.connector_facing_quadrant + 1) % 4;
            }
            ui.label("Material:");
            let mat_ref = if is_stairs {
                &mut self.stairs_material
            } else {
                &mut self.ladder_material
            };
            egui::ComboBox::from_id_salt("toolbar_connector_mat")
                .width(72.0)
                .selected_text(mat_ref.label())
                .show_ui(ui, |ui| {
                    for mat in ConnectorMaterial::ALL {
                        ui.selectable_value(mat_ref, mat, mat.label());
                    }
                });
        }
    }

    fn show_external_links(&self, ui: &mut egui::Ui, ctx: &egui::Context, compact: bool) {
        let two_rows = !compact && ctx.screen_rect().width() < 1360.0;

        let make_tip_btn = |min_w: f32, h: f32, font_sz: f32| {
            egui::Button::new(
                egui::RichText::new("Open to Tips ☕")
                    .color(egui::Color32::BLACK)
                    .strong()
                    .size(font_sz),
            )
            .fill(egui::Color32::from_rgb(0xFF, 0xDD, 0x00))
            .stroke(egui::Stroke::new(1.0_f32, egui::Color32::BLACK))
            .rounding(egui::Rounding::same(6.0))
            .min_size(egui::vec2(min_w, h))
        };

        let make_gh_btn = |min_w: f32, h: f32, font_sz: f32| {
            egui::Button::new(
                egui::RichText::new("GitHub")
                    .color(egui::Color32::WHITE)
                    .strong()
                    .size(font_sz),
            )
            .fill(egui::Color32::from_rgb(0x24, 0x29, 0x2F))
            .stroke(egui::Stroke::new(
                1.0_f32,
                egui::Color32::from_rgb(0x6E, 0x76, 0x81),
            ))
            .rounding(egui::Rounding::same(6.0))
            .min_size(egui::vec2(min_w, h))
        };

        let make_discord_btn = |min_w: f32, h: f32, font_sz: f32| {
            egui::Button::new(
                egui::RichText::new("Discord")
                    .color(egui::Color32::WHITE)
                    .strong()
                    .size(font_sz),
            )
            .fill(egui::Color32::from_rgb(0x58, 0x65, 0xF2))
            .stroke(egui::Stroke::new(
                1.0_f32,
                egui::Color32::from_rgb(0x8E, 0xA1, 0xE1),
            ))
            .rounding(egui::Rounding::same(6.0))
            .min_size(egui::vec2(min_w, h))
        };

        let make_dice_btn = |min_w: f32, h: f32, font_sz: f32| {
            egui::Button::new(
                egui::RichText::new("DiceCraft")
                    .color(egui::Color32::from_rgb(0xDC, 0xEC, 0xFF))
                    .strong()
                    .size(font_sz),
            )
            .fill(egui::Color32::from_rgb(0x24, 0x44, 0x76))
            .stroke(egui::Stroke::new(
                1.0_f32,
                egui::Color32::from_rgb(0x5C, 0x9C, 0xE4),
            ))
            .rounding(egui::Rounding::same(6.0))
            .min_size(egui::vec2(min_w, h))
        };

        if two_rows {
            let h = 24.0_f32;
            let font_sz = 12.5_f32;
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(make_tip_btn(122.0, h, font_sz))
                        .on_hover_text("Support DungeonWalls on Buy Me a Coffee")
                        .clicked()
                    {
                        open_external_url_safe(
                            ctx,
                            "https://www.buymeacoffee.com/NonchalantWombat",
                        );
                    }
                    if ui
                        .add(make_dice_btn(110.0, h, font_sz))
                        .on_hover_text("Design 3D-printable polyhedral dice at dicecraft.studio")
                        .clicked()
                    {
                        open_external_url_safe(ctx, "https://dicecraft.studio");
                    }
                });
                ui.horizontal(|ui| {
                    if ui
                        .add(make_gh_btn(122.0, h, font_sz))
                        .on_hover_text(
                            "View source & releases on GitHub (NonchalantWombat/dungeonwalls)",
                        )
                        .clicked()
                    {
                        open_external_url_safe(
                            ctx,
                            "https://github.com/NonchalantWombat/dungeonwalls",
                        );
                    }
                    if ui
                        .add(make_discord_btn(110.0, h, font_sz))
                        .on_hover_text("Join the community on Discord (opens in a new tab)")
                        .clicked()
                    {
                        open_external_url_safe(ctx, &discord_invite_url());
                    }
                });
            });
            return;
        }

        let h = if compact { 30.0 } else { 32.0 };
        let font_sz = if compact { 12.5 } else { 14.0 };

        if ui
            .add(make_tip_btn(if compact { 112.0 } else { 130.0 }, h, font_sz))
            .on_hover_text("Support DungeonWalls on Buy Me a Coffee")
            .clicked()
        {
            open_external_url_safe(ctx, "https://www.buymeacoffee.com/NonchalantWombat");
        }

        if ui
            .add(make_gh_btn(if compact { 68.0 } else { 78.0 }, h, font_sz))
            .on_hover_text("View source & releases on GitHub (NonchalantWombat/dungeonwalls)")
            .clicked()
        {
            open_external_url_safe(ctx, "https://github.com/NonchalantWombat/dungeonwalls");
        }

        if ui
            .add(make_discord_btn(if compact { 72.0 } else { 82.0 }, h, font_sz))
            .on_hover_text("Join the community on Discord (opens in a new tab)")
            .clicked()
        {
            open_external_url_safe(ctx, &discord_invite_url());
        }

        if ui
            .add(make_dice_btn(if compact { 80.0 } else { 92.0 }, h, font_sz))
            .on_hover_text("Design 3D-printable polyhedral dice at dicecraft.studio")
            .clicked()
        {
            open_external_url_safe(ctx, "https://dicecraft.studio");
        }
    }

    fn show_mobile_tools_drawer_contents(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Drawing Tools").strong());
        egui::Grid::new("mobile_tools_grid")
            .num_columns(2)
            .spacing([6.0, 6.0])
            .show(ui, |ui| {
                for (i, tool) in DrawTool::ALL.iter().copied().enumerate() {
                    let selected = self.active_tool == tool;
                    if ui
                        .add_sized(
                            egui::vec2(120.0, 32.0),
                            egui::SelectableLabel::new(selected, tool.label()),
                        )
                        .clicked()
                    {
                        if self.active_tool != tool {
                            self.canvas_2d.cancel_draft();
                            self.active_tool = tool;
                            self.touch_erase_mode = false;
                            if !self.view_mode.shows_2d() {
                                self.view_mode = ViewMode::View2D;
                            }
                        }
                        if !Self::tool_has_params(tool) {
                            self.mobile_drawer = MobileDrawer::None;
                        }
                    }
                    if i % 2 == 1 {
                        ui.end_row();
                    }
                }
            });

        if self.active_tool == DrawTool::Select {
            ui.add_space(6.0);
            ui.checkbox(&mut self.touch_multi_select, "Multi-Select Mode")
                .on_hover_text("Tap multiple objects to select for Merge / Union / Subtract / Intersect");
        } else if matches!(
            self.active_tool,
            DrawTool::Door | DrawTool::Window | DrawTool::Column | DrawTool::PinHole
        ) {
            ui.add_space(6.0);
            ui.checkbox(&mut self.touch_erase_mode, "Tap to Erase Existing")
                .on_hover_text("When ON, tapping an existing door/window/column/pin hole removes it");
        }

        if Self::tool_has_params(self.active_tool) {
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(format!("{} Options", self.active_tool.label())).strong(),
            );
            ui.horizontal_wrapped(|ui| {
                self.show_active_tool_params(ui);
            });
        }
    }

    fn show_mobile_file_export_contents(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.strong("File & Layout");
        ui.horizontal_wrapped(|ui| {
            if ui.button("Save Layout").clicked() {
                self.trigger_save_layout();
                self.mobile_drawer = MobileDrawer::None;
            }
            if ui.button("Load Layout").clicked() {
                self.trigger_load_layout();
                self.mobile_drawer = MobileDrawer::None;
            }
            if ui
                .button("Import Battlemap…")
                .on_hover_text(
                    "Import battlemap image(s) onto the active floor (multiple files assign sequentially upward)",
                )
                .clicked()
            {
                self.trigger_open_reference_image();
                self.mobile_drawer = MobileDrawer::None;
            }
            if ui.button("Demo").clicked() {
                self.push_undo(self.scene.clone());
                self.scene = SceneConfig::demo_scene();
                let pal = self.ui_theme.palette();
                self.scene.wall_color = pal.default_wall_color;
                self.scene.top_color = pal.default_top_color;
                self.sync_selection_and_export();
                self.dirty_heightmap = true;
                self.dirty_mesh = true;
                self.grid_generation += 1;
                self.canvas_2d.initialized_fit = false;
                self.camera = OrbitCamera::for_grid(
                    self.scene.grid.width_mm(),
                    self.scene.grid.height_mm(),
                    self.scene.wall.height_mm,
                );
                self.status_message = "Loaded D&D demo dungeon layout.".into();
                self.mobile_drawer = MobileDrawer::None;
            }
            if ui.button("Clear").clicked() {
                self.push_undo(self.scene.clone());
                self.scene.objects.clear();
                self.selected_ids.clear();
                self.dirty_mesh = true;
                self.status_message = "Cleared all objects.".into();
                self.mobile_drawer = MobileDrawer::None;
            }
        });

        ui.separator();
        ui.strong("Export 3D Models");
        ui.horizontal_wrapped(|ui| {
            if ui.button("Export STL (Binary)").clicked() {
                self.trigger_export_stl(StlFormat::Binary);
            }
            if ui.button("Export STL (ASCII)").clicked() {
                self.trigger_export_stl(StlFormat::Ascii);
            }
            if ui.button("Export Pieces (.zip)…").clicked() {
                self.show_export_zip_window = true;
                self.mobile_drawer = MobileDrawer::None;
            }
        });

        ui.separator();
        ui.strong("Preview Options");
        ui.horizontal_wrapped(|ui| {
            if ui.button("Reset View").clicked() {
                self.canvas_2d.initialized_fit = false;
                self.camera = OrbitCamera::for_grid(
                    self.scene.grid.width_mm(),
                    self.scene.grid.height_mm(),
                    self.scene.wall.height_mm,
                );
            }
            ui.checkbox(&mut self.wireframe, "Wireframe");
            if ui.checkbox(&mut self.geometry_only_preview, "No Textures (Fast)").changed() {
                self.dirty_mesh = true;
            }
            if ui
                .add_enabled(
                    !self.geometry_only_preview,
                    egui::Checkbox::new(&mut self.auto_preview_lod, "Auto LOD"),
                )
                .changed()
            {
                self.dirty_mesh = true;
            }
        });

        if self.scene.floors.enabled {
            ui.separator();
            ui.strong("Building Floors");
            let active_f = self.scene.effective_active_floor();
            ui.horizontal_wrapped(|ui| {
                for f in 0..self.scene.floors.count.max(1) {
                    if ui
                        .selectable_label(active_f == f, format!("F{}", f + 1))
                        .clicked()
                    {
                        self.scene.floors.active_floor = f;
                        if !self.scene.floors.is_floor_visible(f) {
                            self.scene.floors.set_floor_visible(f, true);
                            self.dirty_mesh = true;
                        }
                        self.grid_generation += 1;
                        self.camera.target.z =
                            self.scene.floor_base_z_mm(f) + self.scene.wall.height_mm * 0.35;
                    }
                }
                if self.scene.floors.count < crate::model::MAX_FLOORS {
                    if ui.small_button("+").clicked() {
                        self.add_new_upper_floor(self.duplicate_on_new_floor);
                    }
                    if ui.small_button("+Copy").clicked() {
                        self.add_new_upper_floor(true);
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("Active Only").clicked() {
                    self.scene.floors.show_only_floor(active_f);
                    self.dirty_mesh = true;
                    self.grid_generation += 1;
                }
                if ui.small_button("Show All").clicked() {
                    self.scene.floors.show_all_floors();
                    self.dirty_mesh = true;
                    self.grid_generation += 1;
                }
            });
        }

        ui.separator();
        ui.strong("Scene Info");
        let gl_err = self
            .gl_renderer
            .lock()
            .ok()
            .and_then(|g| g.as_ref().and_then(|r| r.last_upload_error().map(str::to_string)));
        if let Some(err) = gl_err {
            ui.colored_label(egui::Color32::from_rgb(245, 110, 100), err);
        } else {
            ui.small(&self.status_message);
        }
        ui.small(format!(
            "{:.1}\" × {:.1}\" ({:.0} × {:.0} mm) | {} objs | {} tris | {} verts",
            self.scene.grid.width_in(),
            self.scene.grid.height_in(),
            self.scene.grid.width_mm(),
            self.scene.grid.height_mm(),
            self.scene.objects.len(),
            self.mesh.triangle_count(),
            self.mesh.vertices.len(),
        ));
        if let Some(lod) = self.mesh.preview_lod {
            ui.colored_label(
                egui::Color32::from_rgb(242, 186, 92),
                format!(
                    "Auto LOD {:.1}× ({:.2} mm preview step; exports keep {:.2} mm)",
                    lod.scale_factor, lod.effective_step_mm, lod.base_step_mm
                ),
            );
        }

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            self.show_external_links(ui, ctx, true);
        });
    }

    fn show_mobile_drawer_overlay(
        &mut self,
        ctx: &egui::Context,
        layout: LayoutMode,
        top_bottom: f32,
        bottom_top: f32,
    ) {
        let screen = ctx.screen_rect();
        let pal = self.ui_theme.palette();
        let (title, pos, drawer_w, drawer_h) = if layout.landscape {
            let w = (screen.width() * 0.45).clamp(260.0, 350.0).min(screen.width() - 12.0);
            let h = (bottom_top - top_bottom - 10.0).max(160.0);
            let (title, x) = match self.mobile_drawer {
                MobileDrawer::Tools => ("Tools", screen.left() + 6.0),
                MobileDrawer::Settings => ("Settings", screen.left() + 6.0),
                MobileDrawer::Objects => ("Objects", screen.right() - w - 6.0),
                MobileDrawer::FileExport => ("Menu & Export", screen.right() - w - 6.0),
                MobileDrawer::None => return,
            };
            (title, egui::Pos2::new(x, top_bottom + 4.0), w, h)
        } else {
            let w = (screen.width() - 12.0).max(200.0);
            let avail_h = (bottom_top - top_bottom - 10.0).max(180.0);
            let h = (screen.height() * 0.56).clamp(220.0, avail_h);
            let title = match self.mobile_drawer {
                MobileDrawer::Tools => "Tools",
                MobileDrawer::Settings => "Settings",
                MobileDrawer::Objects => "Objects",
                MobileDrawer::FileExport => "Menu & Export",
                MobileDrawer::None => return,
            };
            (
                title,
                egui::Pos2::new(screen.left() + 6.0, bottom_top - h - 4.0),
                w,
                h,
            )
        };

        let mut close_clicked = false;
        egui::Area::new(egui::Id::new("mobile_overlay_drawer"))
            .fixed_pos(pos)
            .order(egui::Order::Foreground)
            .interactable(true)
            .show(ctx, |ui| {
                egui::Frame::none()
                    .fill(ctx.style().visuals.panel_fill)
                    .stroke(egui::Stroke::new(1.2_f32, pal.wall_outline_selected))
                    .rounding(egui::Rounding::same(8.0))
                    .inner_margin(egui::Margin::same(8.0))
                    .show(ui, |ui| {
                        ui.set_width((drawer_w - 16.0).max(180.0));
                        ui.set_max_height((drawer_h - 16.0).max(120.0));
                        ui.horizontal(|ui| {
                            ui.strong(title);
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button("✕ Close").clicked() {
                                        close_clicked = true;
                                    }
                                },
                            );
                        });
                        ui.separator();
                        let scroll_h = (drawer_h - 54.0).max(80.0);
                        egui::ScrollArea::vertical()
                            .id_salt(("mobile_drawer_scroll", title))
                            .max_height(scroll_h)
                            .auto_shrink([false, false])
                            .show(ui, |ui| match self.mobile_drawer {
                                MobileDrawer::Tools => self.show_mobile_tools_drawer_contents(ui),
                                MobileDrawer::Settings => self.show_global_panel_contents(ui),
                                MobileDrawer::Objects => self.show_object_panel_contents(ui),
                                MobileDrawer::FileExport => {
                                    self.show_mobile_file_export_contents(ui, ctx)
                                }
                                MobileDrawer::None => {}
                            });
                    });
            });
        if close_clicked {
            self.mobile_drawer = MobileDrawer::None;
        }
    }

    fn show_central_viewport(&mut self, ctx: &egui::Context, layout: LayoutMode) {
        let stack_vertical = layout.compact && !layout.landscape;
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(self.ui_theme.palette().canvas_backdrop))
            .show(ctx, |ui| match self.view_mode {
                ViewMode::View2D => self.show_2d_pane(ui),
                ViewMode::View3D => self.show_3d_pane(ui),
                ViewMode::Split if stack_vertical => {
                    let total_rect = ui.available_rect_before_wrap();
                    let sep_h = 8.0_f32;
                    let usable_h = (total_rect.height() - sep_h).max(2.0);
                    let min_pane = (usable_h * 0.2).min(100.0);
                    let top_h = (usable_h * self.split_ratio)
                        .clamp(min_pane, (usable_h - min_pane).max(min_pane));

                    let top_rect = egui::Rect::from_min_max(
                        total_rect.min,
                        egui::Pos2::new(total_rect.right(), total_rect.top() + top_h),
                    );
                    let sep_rect = egui::Rect::from_min_max(
                        egui::Pos2::new(total_rect.left(), top_rect.bottom()),
                        egui::Pos2::new(total_rect.right(), top_rect.bottom() + sep_h),
                    );
                    let bot_rect = egui::Rect::from_min_max(
                        egui::Pos2::new(total_rect.left(), sep_rect.bottom()),
                        total_rect.max,
                    );

                    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(top_rect), |ui| {
                        ui.set_clip_rect(top_rect);
                        self.show_2d_pane(ui);
                    });
                    if self.dirty_mesh {
                        self.rebuild_mesh_now();
                    }
                    let sep_resp = ui.interact(
                        sep_rect,
                        ui.id().with("view_mode_split_divider_v"),
                        egui::Sense::click_and_drag(),
                    );
                    if sep_resp.hovered() || sep_resp.dragged() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
                    }
                    if sep_resp.dragged() {
                        self.split_ratio =
                            ((top_h + sep_resp.drag_delta().y) / usable_h).clamp(0.2, 0.8);
                    }
                    if sep_resp.double_clicked() {
                        self.split_ratio = 0.5;
                    }
                    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(bot_rect), |ui| {
                        ui.set_clip_rect(bot_rect);
                        self.show_3d_pane(ui);
                    });

                    let pal = self.ui_theme.palette();
                    let painter = ui.painter();
                    painter.rect_filled(sep_rect, 0.0, pal.list_bg);
                    let grip_col = if sep_resp.hovered() || sep_resp.dragged() {
                        pal.wall_outline_selected
                    } else {
                        pal.list_stroke
                    };
                    let grip_rect =
                        egui::Rect::from_center_size(sep_rect.center(), egui::vec2(36.0, 2.5));
                    painter.rect_filled(grip_rect, 1.0, grip_col);
                    ui.advance_cursor_after_rect(total_rect);
                }
                ViewMode::Split => {
                    let total_rect = ui.available_rect_before_wrap();
                    let sep_w = 6.0_f32;
                    let usable_w = (total_rect.width() - sep_w).max(2.0);
                    let min_pane = (usable_w * 0.2).min(140.0);
                    let left_w = (usable_w * self.split_ratio)
                        .clamp(min_pane, (usable_w - min_pane).max(min_pane));

                    let left_rect = egui::Rect::from_min_max(
                        total_rect.min,
                        egui::Pos2::new(total_rect.left() + left_w, total_rect.bottom()),
                    );
                    let sep_rect = egui::Rect::from_min_max(
                        egui::Pos2::new(left_rect.right(), total_rect.top()),
                        egui::Pos2::new(left_rect.right() + sep_w, total_rect.bottom()),
                    );
                    let right_rect = egui::Rect::from_min_max(
                        egui::Pos2::new(sep_rect.right(), total_rect.top()),
                        total_rect.max,
                    );

                    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(left_rect), |ui| {
                        ui.set_clip_rect(left_rect);
                        self.show_2d_pane(ui);
                    });

                    if self.dirty_mesh {
                        self.rebuild_mesh_now();
                    }

                    let sep_resp = ui.interact(
                        sep_rect,
                        ui.id().with("view_mode_split_divider"),
                        egui::Sense::click_and_drag(),
                    );
                    if sep_resp.hovered() || sep_resp.dragged() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                    }
                    if sep_resp.dragged() {
                        self.split_ratio =
                            ((left_w + sep_resp.drag_delta().x) / usable_w).clamp(0.2, 0.8);
                    }
                    if sep_resp.double_clicked() {
                        self.split_ratio = 0.5;
                    }

                    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(right_rect), |ui| {
                        ui.set_clip_rect(right_rect);
                        self.show_3d_pane(ui);
                    });

                    let pal = self.ui_theme.palette();
                    let painter = ui.painter();
                    painter.rect_filled(sep_rect, 0.0, pal.list_bg);
                    let grip_col = if sep_resp.hovered() || sep_resp.dragged() {
                        pal.wall_outline_selected
                    } else {
                        pal.list_stroke
                    };
                    let grip_rect =
                        egui::Rect::from_center_size(sep_rect.center(), egui::vec2(2.0, 32.0));
                    painter.rect_filled(grip_rect, 1.0, grip_col);

                    for (pane_rect, tag) in [(left_rect, "2D"), (right_rect, "3D")] {
                        let badge_rect = egui::Rect::from_min_size(
                            egui::Pos2::new(pane_rect.right() - 34.0, pane_rect.top() + 8.0),
                            egui::vec2(26.0, 18.0),
                        );
                        painter.rect_filled(badge_rect, 4.0, pal.list_bg);
                        painter.rect_stroke(
                            badge_rect,
                            4.0,
                            egui::Stroke::new(1.0_f32, pal.list_stroke),
                        );
                        painter.text(
                            badge_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            tag,
                            egui::FontId::proportional(10.5),
                            pal.axis_label,
                        );
                    }

                    ui.advance_cursor_after_rect(total_rect);
                }
            });
    }
}

impl eframe::App for DungeonWallsApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        storage.set_string(
            UI_THEME_STORAGE_KEY,
            self.ui_theme.storage_key().to_string(),
        );
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let screen = ctx.screen_rect();
        let layout = LayoutMode::from_viewport(screen.width(), screen.height());
        if self.is_compact_layout != layout.compact {
            self.is_compact_layout = layout.compact;
            if self.auto_preview_lod {
                self.dirty_mesh = true;
            }
            if !layout.compact {
                self.mobile_drawer = MobileDrawer::None;
                self.touch_multi_select = false;
                self.touch_erase_mode = false;
            }
        }
        if layout.compact && !self.mobile_view_initialized {
            self.view_mode = ViewMode::View2D;
            self.mobile_view_initialized = true;
        }
        if self.applied_ui_theme != Some(self.ui_theme) {
            ctx.set_visuals(self.ui_theme.build_egui_visuals());
            self.applied_ui_theme = Some(self.ui_theme);
            self.applied_compact_style = None;
            self.grid_generation += 1;
        }
        if self.applied_compact_style != Some(layout.compact) {
            ctx.style_mut(|s| {
                if layout.compact {
                    s.spacing.interact_size.y = 28.0;
                    s.spacing.item_spacing = egui::vec2(6.0, 5.0);
                    s.spacing.slider_width = 130.0;
                } else {
                    s.spacing.interact_size.y = 18.0;
                    s.spacing.item_spacing = egui::vec2(8.0, 3.0);
                    s.spacing.slider_width = 100.0;
                }
            });
            self.applied_compact_style = Some(layout.compact);
        }

        self.poll_async_events();
        self.handle_shortcuts(ctx);
        self.rebuild_heightmap_if_needed(ctx);
        self.rebuild_ref_tex_if_needed(ctx);

        if self.dirty_mesh && self.view_mode.shows_3d() {
            self.rebuild_mesh_now();
        }

        let mut top_bar_bottom = screen.top();
        let mut bottom_bar_top = screen.bottom();

        if layout.compact {
            // Compact Top Bar (single horizontal row for both landscape & portrait mobile)
            let top_resp = egui::TopBottomPanel::top("mobile_top_bar").show(ctx, |ui| {
                ui.add_space(1.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if ui
                        .selectable_label(self.view_mode == ViewMode::View2D, "2D")
                        .clicked()
                    {
                        self.view_mode = ViewMode::View2D;
                    }
                    if ui
                        .selectable_label(self.view_mode == ViewMode::View3D, "3D")
                        .clicked()
                    {
                        self.view_mode = ViewMode::View3D;
                        if self.dirty_mesh {
                            self.rebuild_mesh_now();
                        }
                    }
                    if ui
                        .selectable_label(self.view_mode == ViewMode::Split, "Split")
                        .clicked()
                    {
                        self.view_mode = ViewMode::Split;
                        if self.dirty_mesh {
                            self.rebuild_mesh_now();
                        }
                    }

                    if layout.landscape {
                        ui.separator();
                        let t_open = self.mobile_drawer == MobileDrawer::Tools;
                        if ui
                            .selectable_label(t_open, format!("Tool: {}", self.active_tool.label()))
                            .clicked()
                        {
                            self.mobile_drawer = if t_open {
                                MobileDrawer::None
                            } else {
                                MobileDrawer::Tools
                            };
                        }
                    }

                    ui.separator();
                    if ui
                        .add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo"))
                        .clicked()
                    {
                        self.perform_undo();
                    }
                    if ui
                        .add_enabled(!self.redo_stack.is_empty(), egui::Button::new("Redo"))
                        .clicked()
                    {
                        self.perform_redo();
                    }

                    // Contextual touch action pills (replace right-click / Shift shortcuts)
                    if let Some((pt_count, is_poly)) = self.canvas_2d.active_polyline_point_count() {
                        let min_pts = if is_poly { 3 } else { 2 };
                        if pt_count >= min_pts && ui.button("Done").clicked() {
                            let mut pending_undo: Option<SceneConfig> = None;
                            let mut sel = std::mem::take(&mut self.selected_ids);
                            if let Some(Canvas2DAction::SceneModified { status, .. }) =
                                self.canvas_2d.finish_polyline_draft(
                                    &mut self.scene,
                                    &mut sel,
                                    &mut |snap| pending_undo = Some(snap.clone()),
                                )
                            {
                                self.selected_ids = sel;
                                if let Some(snap) = pending_undo {
                                    self.push_undo(snap);
                                }
                                self.sync_selection_and_export();
                                self.dirty_mesh = true;
                                if let Some(msg) = status {
                                    self.status_message = msg;
                                }
                            } else {
                                self.selected_ids = sel;
                            }
                        }
                        if pt_count >= 3 && ui.button("Close").clicked() {
                            let mut pending_undo: Option<SceneConfig> = None;
                            let mut sel = std::mem::take(&mut self.selected_ids);
                            if let Some(Canvas2DAction::SceneModified { status, .. }) =
                                self.canvas_2d.close_polyline_draft(
                                    &mut self.scene,
                                    &mut sel,
                                    &mut |snap| pending_undo = Some(snap.clone()),
                                )
                            {
                                self.selected_ids = sel;
                                if let Some(snap) = pending_undo {
                                    self.push_undo(snap);
                                }
                                self.sync_selection_and_export();
                                self.dirty_mesh = true;
                                if let Some(msg) = status {
                                    self.status_message = msg;
                                }
                            } else {
                                self.selected_ids = sel;
                            }
                        }
                        if ui.button("Cancel").clicked() {
                            self.canvas_2d.cancel_draft();
                        }
                    } else if matches!(self.active_tool, DrawTool::Stairs | DrawTool::Ladder) {
                        if ui.button("Rotate 90°").clicked() {
                            self.connector_facing_quadrant =
                                (self.connector_facing_quadrant + 1) % 4;
                        }
                    } else if matches!(
                        self.active_tool,
                        DrawTool::Door | DrawTool::Window | DrawTool::Column | DrawTool::PinHole
                    ) {
                        let e_lbl = if self.touch_erase_mode {
                            egui::RichText::new("Erase ON")
                                .color(egui::Color32::from_rgb(255, 130, 120))
                                .strong()
                        } else {
                            egui::RichText::new("Erase")
                        };
                        if ui.selectable_label(self.touch_erase_mode, e_lbl).clicked() {
                            self.touch_erase_mode = !self.touch_erase_mode;
                        }
                    } else if self.active_tool == DrawTool::Select {
                        if ui
                            .selectable_label(self.touch_multi_select, "Multi")
                            .clicked()
                        {
                            self.touch_multi_select = !self.touch_multi_select;
                        }
                        if !self.selected_ids.is_empty()
                            && ui.button("Del").clicked()
                        {
                            self.push_undo(self.scene.clone());
                            self.scene
                                .objects
                                .retain(|o| !self.selected_ids.contains(&o.id));
                            self.selected_ids.clear();
                            self.dirty_mesh = true;
                            self.status_message = "Deleted selected object(s).".into();
                        }
                    }

                    if self.scene.floors.enabled {
                        ui.separator();
                        let active_f = self.scene.effective_active_floor();
                        let max_f = self.scene.floors.count.max(1) - 1;
                        if ui
                            .add_enabled(active_f > 0, egui::Button::new("<"))
                            .clicked()
                        {
                            let nf = active_f - 1;
                            self.scene.floors.active_floor = nf;
                            if !self.scene.floors.is_floor_visible(nf) {
                                self.scene.floors.set_floor_visible(nf, true);
                                self.dirty_mesh = true;
                            }
                            self.grid_generation += 1;
                            self.camera.target.z =
                                self.scene.floor_base_z_mm(nf) + self.scene.wall.height_mm * 0.35;
                        }
                        ui.label(format!("F{}", active_f + 1));
                        if ui
                            .add_enabled(active_f < max_f, egui::Button::new(">"))
                            .clicked()
                        {
                            let nf = active_f + 1;
                            self.scene.floors.active_floor = nf;
                            if !self.scene.floors.is_floor_visible(nf) {
                                self.scene.floors.set_floor_visible(nf, true);
                                self.dirty_mesh = true;
                            }
                            self.grid_generation += 1;
                            self.camera.target.z =
                                self.scene.floor_base_z_mm(nf) + self.scene.wall.height_mm * 0.35;
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let m_open = self.mobile_drawer == MobileDrawer::FileExport;
                        if ui.selectable_label(m_open, "Menu").clicked() {
                            self.mobile_drawer = if m_open {
                                MobileDrawer::None
                            } else {
                                MobileDrawer::FileExport
                            };
                        }
                        if layout.landscape {
                            let o_open = self.mobile_drawer == MobileDrawer::Objects;
                            let o_lbl = format!("Objs ({})", self.scene.objects.len());
                            if ui.selectable_label(o_open, o_lbl).clicked() {
                                self.mobile_drawer = if o_open {
                                    MobileDrawer::None
                                } else {
                                    MobileDrawer::Objects
                                };
                            }
                            let s_open = self.mobile_drawer == MobileDrawer::Settings;
                            if ui.selectable_label(s_open, "Settings").clicked() {
                                self.mobile_drawer = if s_open {
                                    MobileDrawer::None
                                } else {
                                    MobileDrawer::Settings
                                };
                            }
                            if let Some(lod) = self.mesh.preview_lod {
                                ui.colored_label(
                                    egui::Color32::from_rgb(242, 186, 92),
                                    format!("LOD {:.1}×", lod.scale_factor),
                                );
                            }
                        }
                    });
                });
                ui.add_space(1.0);
            });
            top_bar_bottom = top_resp.response.rect.bottom();

            // Portrait-only thumb-friendly bottom navigation bar
            if !layout.landscape {
                let bot_resp = egui::TopBottomPanel::bottom("mobile_bottom_bar").show(ctx, |ui| {
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        let btn_w = ((ui.available_width() - 18.0) / 4.0).max(60.0);
                        let h = 32.0_f32;
                        for (drawer, label) in [
                            (MobileDrawer::Tools, "Tools".to_string()),
                            (MobileDrawer::Settings, "Settings".to_string()),
                            (
                                MobileDrawer::Objects,
                                format!("Objs ({})", self.scene.objects.len()),
                            ),
                        ] {
                            let active = self.mobile_drawer == drawer;
                            if ui
                                .add_sized(egui::vec2(btn_w, h), egui::SelectableLabel::new(active, label))
                                .clicked()
                            {
                                self.mobile_drawer = if active {
                                    MobileDrawer::None
                                } else {
                                    drawer
                                };
                            }
                        }
                        if ui
                            .add_sized(egui::vec2(btn_w, h), egui::Button::new("Fit"))
                            .clicked()
                        {
                            self.canvas_2d.initialized_fit = false;
                            let active_f = self.scene.effective_active_floor();
                            self.camera = OrbitCamera::for_grid(
                                self.scene.grid.width_mm(),
                                self.scene.grid.height_mm(),
                                self.scene.wall.height_mm,
                            );
                            self.camera.target.z =
                                self.scene.floor_base_z_mm(active_f) + self.scene.wall.height_mm * 0.35;
                        }
                    });
                    ui.add_space(2.0);
                });
                bottom_bar_top = bot_resp.response.rect.top();
            }
        } else {
            // Desktop Top toolbar (DiceCraft 2-row studio layout + top-right Tips / GitHub / Discord / DiceCraft links)
            egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    draw_dungeonwalls_icon(ui, 52.0, self.ui_theme);
                    ui.separator();

                    let ext_links_reserve = if ctx.screen_rect().width() < 1360.0 {
                        256.0
                    } else {
                        420.0
                    };
                    let mid_max_w = (ui.available_width() - ext_links_reserve).max(240.0);
                    ui.vertical(|ui| {
                        ui.set_max_width(mid_max_w);
                        // Row 1: View Mode Toggle (2D / 3D / Split) + 2D Vector Tools + Undo/Redo + Demo/Clear
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .selectable_label(
                                    self.view_mode.shows_2d(),
                                    egui::RichText::new("2D Blueprint").strong(),
                                )
                                .on_hover_text(
                                    "Toggle 2D Blueprint pane (leave both on for side-by-side split view)",
                                )
                                .clicked()
                            {
                                let next = self.view_mode.toggle_2d();
                                if next != self.view_mode {
                                    self.view_mode = next;
                                    self.status_message = format!("View mode: {}.", next.label());
                                }
                            }
                            if ui
                                .selectable_label(
                                    self.view_mode.shows_3d(),
                                    egui::RichText::new("3D Model").strong(),
                                )
                                .on_hover_text(
                                    "Toggle 3D Model pane (leave both on for side-by-side split view)",
                                )
                                .clicked()
                            {
                                let next = self.view_mode.toggle_3d();
                                if next != self.view_mode {
                                    self.view_mode = next;
                                    if next.shows_3d() && self.dirty_mesh {
                                        self.rebuild_mesh_now();
                                    }
                                    self.status_message = format!("View mode: {}.", next.label());
                                }
                            }

                            ui.separator();
                            for tool in DrawTool::ALL {
                                let selected = self.active_tool == tool;
                                let resp = ui
                                    .selectable_label(selected, tool.label())
                                    .on_hover_text(tool.hint());
                                if resp.clicked() && self.active_tool != tool {
                                    self.canvas_2d.cancel_draft();
                                    self.active_tool = tool;
                                    if !self.view_mode.shows_2d() {
                                        self.view_mode = ViewMode::View2D;
                                    }
                                }
                            }

                            self.show_active_tool_params(ui);

                            ui.separator();
                            let merge_kind = self.selected_merge_kind();
                            let can_merge = merge_kind.is_some();
                            let can_bool = merge_kind == Some(MergeKind::EnclosedShapes);
                            if ui
                                .add_enabled(can_merge, egui::Button::new("Merge / Union"))
                                .on_hover_text(
                                    "Union 2+ overlapping enclosed shapes (preserving holes), or join 2+ endpoint-connected lines into a chain (M)",
                                )
                                .clicked()
                            {
                                self.perform_merge_selected();
                            }
                            if ui
                                .add_enabled(can_bool, egui::Button::new("Subtract"))
                                .on_hover_text(
                                    "Cut the 2nd+ selected enclosed shapes out of the 1st selected base shape (supports interior holes like a torus/donut)",
                                )
                                .clicked()
                            {
                                self.perform_boolean_selected(BooleanOp::Subtract);
                            }
                            if ui
                                .add_enabled(can_bool, egui::Button::new("Intersect"))
                                .on_hover_text(
                                    "Keep only the overlapping area shared by all selected enclosed shapes (e.g., lens/ellipse from two circles)",
                                )
                                .clicked()
                            {
                                self.perform_boolean_selected(BooleanOp::Intersect);
                            }

                            ui.separator();
                            if ui
                                .add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo"))
                                .clicked()
                            {
                                self.perform_undo();
                            }
                            if ui
                                .add_enabled(!self.redo_stack.is_empty(), egui::Button::new("Redo"))
                                .clicked()
                            {
                                self.perform_redo();
                            }

                            ui.separator();
                            if ui
                                .button("Demo")
                                .on_hover_text("Load sample D&D room, pillar, wall, and cavern")
                                .clicked()
                            {
                                self.push_undo(self.scene.clone());
                                self.scene = SceneConfig::demo_scene();
                                let pal = self.ui_theme.palette();
                                self.scene.wall_color = pal.default_wall_color;
                                self.scene.top_color = pal.default_top_color;
                                self.sync_selection_and_export();
                                self.dirty_heightmap = true;
                                self.dirty_mesh = true;
                                self.grid_generation += 1;
                                self.canvas_2d.initialized_fit = false;
                                self.camera = OrbitCamera::for_grid(
                                    self.scene.grid.width_mm(),
                                    self.scene.grid.height_mm(),
                                    self.scene.wall.height_mm,
                                );
                                self.status_message = "Loaded D&D demo dungeon layout.".into();
                            }
                            if ui
                                .button("Clear")
                                .on_hover_text("Remove all vector objects from the scene")
                                .clicked()
                            {
                                self.push_undo(self.scene.clone());
                                self.scene.objects.clear();
                                self.selected_ids.clear();
                                self.dirty_mesh = true;
                                self.status_message = "Cleared all objects.".into();
                            }
                        });

                        // Row 2: STL Export, Presets, and View controls
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("Export STL (Binary)").clicked() {
                                self.trigger_export_stl(StlFormat::Binary);
                            }
                            if ui.button("Export STL (ASCII)").clicked() {
                                self.trigger_export_stl(StlFormat::Ascii);
                            }
                            if ui
                                .selectable_label(self.show_export_zip_window, "Export Pieces (.zip)…")
                                .on_hover_text("Export individual wall pieces and combined scene as .zip")
                                .clicked()
                            {
                                self.show_export_zip_window = !self.show_export_zip_window;
                            }

                            ui.separator();
                            if ui.button("Save Layout").clicked() {
                                self.trigger_save_layout();
                            }
                            if ui.button("Load Layout").clicked() {
                                self.trigger_load_layout();
                            }
                            if ui
                                .button("Import Battlemap…")
                                .on_hover_text(
                                    "Import battlemap image(s) onto the active floor (multiple files assign sequentially to upper floors)",
                                )
                                .clicked()
                            {
                                self.trigger_open_reference_image();
                            }

                            ui.separator();
                            if ui.button("Reset View").clicked() {
                                self.canvas_2d.initialized_fit = false;
                                self.camera = OrbitCamera::for_grid(
                                    self.scene.grid.width_mm(),
                                    self.scene.grid.height_mm(),
                                    self.scene.wall.height_mm,
                                );
                            }
                            if self.view_mode.shows_3d() {
                                ui.checkbox(&mut self.wireframe, "Wireframe");
                                if ui
                                    .checkbox(&mut self.geometry_only_preview, "No Textures (Fast)")
                                    .on_hover_text(
                                        "Disable surface textures, grime, floor grooves, and fine roof/rock tessellation in 3D preview for higher framerate (STL/ZIP exports keep full textures).",
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                    self.status_message = if self.geometry_only_preview {
                                        "Fast geometry-only 3D preview enabled (textures skipped in viewport; exports keep full detail).".into()
                                    } else {
                                        "Restored full textured 3D preview.".into()
                                    };
                                }
                                if ui
                                    .add_enabled(
                                        !self.geometry_only_preview,
                                        egui::Checkbox::new(&mut self.auto_preview_lod, "Auto LOD"),
                                    )
                                    .on_hover_text(
                                        "Automatically coarsen 3D preview tessellation when large multi-floor scenes exceed the ~1.5M vertex viewport budget to prevent GPU buffer overflow. STL/ZIP exports always keep 100% full detail.",
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                    self.status_message = if self.auto_preview_lod {
                                        "Auto 3D preview LOD enabled (1.5M vertex budget; exports stay full resolution).".into()
                                    } else {
                                        "Auto 3D preview LOD disabled (full viewport detail; very large scenes may exceed GPU buffer limits).".into()
                                    };
                                }
                            }
                            if self.scene.floors.enabled {
                                ui.separator();
                                let active_f = self.scene.effective_active_floor();
                                ui.label("Floor:");
                                for f in 0..self.scene.floors.count.max(1) {
                                    let f_vis = self.scene.floors.is_floor_visible(f);
                                    let f_lbl = if f_vis {
                                        egui::RichText::new(format!("F{}", f + 1))
                                    } else {
                                        egui::RichText::new(format!("F{}", f + 1))
                                            .color(egui::Color32::from_gray(120))
                                    };
                                    let f_tip = if f_vis {
                                        format!(
                                            "Switch to Floor {} (Z = {:.1} mm)",
                                            f + 1,
                                            self.scene.floor_base_z_mm(f)
                                        )
                                    } else {
                                        format!(
                                            "Floor {} view is currently hidden (click to switch to and show Floor {}, Z = {:.1} mm)",
                                            f + 1,
                                            f + 1,
                                            self.scene.floor_base_z_mm(f)
                                        )
                                    };
                                    if ui
                                        .selectable_label(active_f == f, f_lbl)
                                        .on_hover_text(f_tip)
                                        .clicked()
                                    {
                                        self.scene.floors.active_floor = f;
                                        if !self.scene.floors.is_floor_visible(f) {
                                            self.scene.floors.set_floor_visible(f, true);
                                            self.dirty_mesh = true;
                                        }
                                        self.grid_generation += 1;
                                        self.camera.target.z =
                                            self.scene.floor_base_z_mm(f) + self.scene.wall.height_mm * 0.35;
                                    }
                                }
                                if self.scene.floors.count < crate::model::MAX_FLOORS {
                                    if ui
                                        .small_button("+")
                                        .on_hover_text(if self.duplicate_on_new_floor {
                                            "Add another upper floor duplicating current floor elements"
                                        } else {
                                            "Add another upper floor"
                                        })
                                        .clicked()
                                    {
                                        self.add_new_upper_floor(self.duplicate_on_new_floor);
                                    }
                                    if ui
                                        .small_button("+Copy")
                                        .on_hover_text(
                                            "Add another upper floor copying all elements from the active floor",
                                        )
                                        .clicked()
                                    {
                                        self.add_new_upper_floor(true);
                                    }
                                }
                            }
                        });
                    });

                    // Farthest right of the upper menu region
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        self.show_external_links(ui, ctx, false);
                    });
                });
                ui.add_space(2.0);
            });
        }

        // Batch Export Pieces (.zip) Modal Window
        if self.show_export_zip_window {
            let mut open = self.show_export_zip_window;
            let mut do_export_zip = false;
            let max_w = (screen.width() - 20.0).max(220.0);
            egui::Window::new("Export Scene Pieces (.zip)")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .default_width(340.0_f32.min(max_w))
                .max_width(max_w)
                .show(ctx, |ui| {
                    ui.label("Select wall objects to package as individual .stl files:");
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.button("Select All").clicked() {
                            for o in &self.scene.objects {
                                self.export_selected_ids.insert(o.id);
                            }
                        }
                        if ui.button("Select None").clicked() {
                            self.export_selected_ids.clear();
                        }
                    });
                    ui.separator();
                    let show_floor_tag = self.scene.floors.enabled && self.scene.floors.count > 1;
                    egui::ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                        for o in &self.scene.objects {
                            let mut checked = self.export_selected_ids.contains(&o.id);
                            let row_label = if show_floor_tag {
                                format!("{} [{} · F{}]", o.name, o.kind.type_tag(), o.floor_level + 1)
                            } else {
                                format!("{} [{}]", o.name, o.kind.type_tag())
                            };
                            if ui.checkbox(&mut checked, row_label).changed() {
                                if checked {
                                    self.export_selected_ids.insert(o.id);
                                } else {
                                    self.export_selected_ids.remove(&o.id);
                                }
                            }
                        }
                    });
                    ui.separator();
                    ui.checkbox(
                        &mut self.export_include_combined,
                        "Include combined scene STL",
                    );
                    let active_floor_count = if self.scene.floors.enabled {
                        self.scene.floors.count.max(1)
                    } else {
                        1
                    };
                    let non_empty_floors = (0..active_floor_count)
                        .filter(|&lvl| {
                            self.scene.objects.iter().any(|o| {
                                self.scene.is_object_active_in_scene(o) && o.floor_level == lvl
                            })
                        })
                        .count();
                    let floor_label = if non_empty_floors == 1 {
                        "Include combined STL per floor (1 active floor)".to_string()
                    } else {
                        format!("Include combined STL per floor ({non_empty_floors} active floors)")
                    };
                    ui.checkbox(&mut self.export_include_per_floor, floor_label)
                        .on_hover_text(
                            "Bundles one combined .stl file per active floor with geometry (floor_1_combined.stl, floor_2_combined.stl, ...).",
                        );
                    if self.export_include_per_floor && active_floor_count > 1 {
                        ui.indent("ground_floors_indent", |ui| {
                            ui.checkbox(
                                &mut self.export_ground_floors_to_zero,
                                "Ground upper floors to Z = 0 for 3D printing",
                            )
                            .on_hover_text(
                                "Shifts Floor 2+ down to Z = 0 mm so each exported floor sits flat on a build plate. Uncheck to keep stacked world Z elevation.",
                            );
                        });
                    }
                    ui.checkbox(
                        &mut self.export_include_layout_config,
                        "Include layout config (dungeonwalls_layout.json)",
                    );
                    ui.add_space(4.0);
                    ui.label("STL Format:");
                    ui.horizontal(|ui| {
                        for fmt in [StlFormat::Binary, StlFormat::Ascii] {
                            ui.selectable_value(&mut self.export_stl_format, fmt, fmt.label());
                        }
                    });
                    ui.add_space(6.0);
                    if ui.button("Export Selected as .zip").clicked() {
                        do_export_zip = true;
                    }
                });
            self.show_export_zip_window = open;
            if do_export_zip {
                self.trigger_export_selected_zip();
            }
        }

        // Bottom Status Bar (desktop only; compact mobile shows status/info inside Menu & top bar)
        if !layout.compact {
            egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let gl_err = self
                        .gl_renderer
                        .lock()
                        .ok()
                        .and_then(|g| g.as_ref().and_then(|r| r.last_upload_error().map(str::to_string)));
                    if let Some(err) = gl_err {
                        ui.colored_label(egui::Color32::from_rgb(245, 110, 100), err);
                    } else {
                        ui.label(&self.status_message);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let w_in = self.scene.grid.width_in();
                        let h_in = self.scene.grid.height_in();
                        ui.label(format!(
                            "{:.1}\" × {:.1}\" ({:.0} × {:.0} mm)  |  {} objects  |  {} tris  |  {} verts",
                            w_in,
                            h_in,
                            self.scene.grid.width_mm(),
                            self.scene.grid.height_mm(),
                            self.scene.objects.len(),
                            self.mesh.triangle_count(),
                            self.mesh.vertices.len(),
                        ));
                        if let Some(lod) = self.mesh.preview_lod {
                            ui.separator();
                            ui.colored_label(
                                egui::Color32::from_rgb(242, 186, 92),
                                format!("LOD {:.1}× ({:.2} mm)", lod.scale_factor, lod.effective_step_mm),
                            )
                            .on_hover_text(format!(
                                "Auto 3D preview LOD active:\nEstimated full scene: ~{} verts (budget: {} verts)\nPreview mesh step: {:.2} mm → {:.2} mm\nSTL/ZIP exports always use full {:.2} mm detail.",
                                lod.estimated_full_verts,
                                lod.vertex_budget,
                                lod.base_step_mm,
                                lod.effective_step_mm,
                                lod.base_step_mm,
                            ));
                        }
                    });
                });
            });

            // Desktop Left & Right Sidebars (reuse exact same panel content helpers as mobile drawers)
            egui::SidePanel::left("global_panel")
                .resizable(true)
                .default_width(275.0)
                .show(ctx, |ui| {
                    self.show_global_panel_contents(ui);
                });
            egui::SidePanel::right("object_panel")
                .resizable(true)
                .default_width(270.0)
                .show(ctx, |ui| {
                    self.show_object_panel_contents(ui);
                });
        }

        // Central Panel: 2D Blueprint Canvas, 3D Model Viewport, or Split
        self.show_central_viewport(ctx, layout);

        // Mobile overlay drawer sheet (landscape side sheet / portrait bottom sheet)
        if layout.compact && self.mobile_drawer != MobileDrawer::None {
            self.show_mobile_drawer_overlay(ctx, layout, top_bar_bottom, bottom_bar_top);
        }
    }

    fn on_exit(&mut self, gl: Option<&eframe::glow::Context>) {
        if let Some(gl) = gl {
            if let Some(renderer) = self.gl_renderer.lock().unwrap().take() {
                renderer.destroy(gl);
            }
        }
    }
}

impl DungeonWallsApp {
    fn show_global_panel_contents(&mut self, ui: &mut egui::Ui) {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let mut open_img_clicked = false;
                    let mut open_ref_clicked = false;
                    let left_pal = self.ui_theme.palette();
                    let lock_badge = ("Global Lock", egui::Color32::from_rgb(242, 186, 92));
                    let on_badge_col = left_pal.line_straight;

                    submenu_card(
                        ui,
                        "global_floorplan_menu",
                        "Floorplan & Grid",
                        None,
                        true,
                        &left_pal,
                        |ui| {
                            ui.label("Floorplan / Printer Plate");
                            let cur_plate_label = BuildPlatePreset::detect(&self.scene.grid)
                                .map(|p| p.short_label())
                                .unwrap_or("Custom");
                            let mut chosen_plate: Option<BuildPlatePreset> = None;
                            egui::ComboBox::from_id_salt("build_plate_preset_combo")
                                .width(220.0)
                                .selected_text(cur_plate_label)
                                .show_ui(ui, |ui| {
                                    let cur_plate = BuildPlatePreset::detect(&self.scene.grid);
                                    for preset in BuildPlatePreset::ALL {
                                        if ui
                                            .selectable_label(cur_plate == Some(preset), preset.label())
                                            .clicked()
                                        {
                                            chosen_plate = Some(preset);
                                        }
                                    }
                                });
                            if let Some(preset) = chosen_plate {
                                self.push_undo(self.scene.clone());
                                self.scene.grid.apply_build_plate(preset);
                                self.grid_generation += 1;
                                self.dirty_mesh = true;
                                self.canvas_2d.initialized_fit = false;
                                self.camera = OrbitCamera::for_grid(
                                    self.scene.grid.width_mm(),
                                    self.scene.grid.height_mm(),
                                    self.scene.wall.height_mm,
                                );
                                self.status_message = format!("Floorplan set to {}.", preset.label());
                            }
                            ui.add_space(4.0);

                            ui.label("Grid Style");
                            ui.horizontal(|ui| {
                                for gt in GridType::ALL {
                                    let active = self.scene.grid.grid_type == gt;
                                    if ui.selectable_label(active, gt.label()).clicked() && !active
                                    {
                                        self.push_undo(self.scene.clone());
                                        self.scene.grid.grid_type = gt;
                                        self.grid_generation += 1;
                                        self.dirty_mesh = true;
                                        self.status_message =
                                            format!("Grid style switched to {}.", gt.label());
                                    }
                                }
                            });
                            ui.add_space(4.0);

                            ui.label("Grid Width (squares)");
                            if ui
                                .add(
                                    egui::Slider::new(
                                        &mut self.scene.grid.width_squares,
                                        1.0..=crate::model::MAX_GRID_SQUARES,
                                    )
                                        .step_by(0.25)
                                        .max_decimals(2)
                                        .suffix(" sq"),
                                )
                                .changed()
                            {
                                self.grid_generation += 1;
                                self.dirty_mesh = true;
                            }

                            ui.label("Grid Height (squares)");
                            if ui
                                .add(
                                    egui::Slider::new(
                                        &mut self.scene.grid.height_squares,
                                        1.0..=crate::model::MAX_GRID_SQUARES,
                                    )
                                        .step_by(0.25)
                                        .max_decimals(2)
                                        .suffix(" sq"),
                                )
                                .changed()
                            {
                                self.grid_generation += 1;
                                self.dirty_mesh = true;
                            }

                            let cell_label = if self.scene.grid.is_hex() {
                                "Hex Size — Flat-to-Flat (default 1.00\" = 25.4 mm)"
                            } else {
                                "Square Size (default 1.00\" = 25.4 mm)"
                            };
                            ui.label(cell_label);
                            if ui
                                .add(
                                    egui::Slider::new(&mut self.scene.grid.square_size_in, 0.5..=2.0)
                                        .step_by(0.05)
                                        .suffix("\""),
                                )
                                .changed()
                            {
                                self.grid_generation += 1;
                                self.dirty_mesh = true;
                            }

                            ui.small(format!(
                                "Scene: {:.2}\" × {:.2}\" ({:.1} × {:.1} mm)",
                                self.scene.grid.width_in(),
                                self.scene.grid.height_in(),
                                self.scene.grid.width_mm(),
                                self.scene.grid.height_mm()
                            ));

                            ui.add_space(4.0);
                            ui.label("Grid Snap Increment");
                            ui.horizontal(|ui| {
                                for (val, lbl, tip) in [
                                    (
                                        0.25_f32,
                                        "0.25",
                                        "Quarter-cell snap (hex: corners, centers, edge midpoints, quarters, and half-spokes)",
                                    ),
                                    (
                                        0.50_f32,
                                        "0.50",
                                        "Half-cell snap (hex: corners, centers, and edge midpoints)",
                                    ),
                                    (
                                        1.00_f32,
                                        "1.00",
                                        "Full-cell snap (hex: corners and centers)",
                                    ),
                                    (0.0_f32, "Off", "Disable grid snapping"),
                                ] {
                                    let active = (self.scene.grid.snap_increment - val).abs() < 1e-4;
                                    let resp = ui.selectable_label(active, lbl);
                                    let resp = if self.scene.grid.is_hex() {
                                        resp.on_hover_text(tip)
                                    } else {
                                        resp
                                    };
                                    if resp.clicked() {
                                        self.scene.grid.snap_increment = val;
                                    }
                                }
                            });
                            ui.checkbox(
                                &mut self.scene.grid.midpoint_snap,
                                "Midpoint Snap (Doors & Windows)",
                            )
                            .on_hover_text(
                                "Snap doors and windows to the midpoint of straight wall segments with priority over grid snapping",
                            );
                        },
                    );

                    let active_f = self.scene.effective_active_floor();
                    let floors_badge_str = if self.scene.floors.enabled {
                        format!("F{} / {}", active_f + 1, self.scene.floors.count)
                    } else {
                        String::new()
                    };
                    let floors_badge = self
                        .scene
                        .floors
                        .enabled
                        .then_some((floors_badge_str.as_str(), on_badge_col));
                    submenu_card(
                        ui,
                        "global_floors_menu",
                        "Building Floors",
                        floors_badge,
                        true,
                        &left_pal,
                        |ui| {
                            let mut enabled = self.scene.floors.enabled;
                            if ui
                                .checkbox(&mut enabled, "Add Upper Floor (Multi-Story)")
                                .on_hover_text(
                                    "Stack additional floors at the default wall height with translucent lower-floor underlay",
                                )
                                .changed()
                            {
                                self.push_undo(self.scene.clone());
                                self.scene.floors.enabled = enabled;
                                if enabled {
                                    let creating_f2 = self.scene.floors.count < 2;
                                    self.scene.floors.count = self.scene.floors.count.max(2);
                                    self.scene.floors.active_floor = 1;
                                    self.scene.floors.set_floor_visible(1, true);
                                    if creating_f2 && self.duplicate_on_new_floor {
                                        let new_ids = self.scene.duplicate_floor_objects(0, 1);
                                        for &id in &new_ids {
                                            self.export_selected_ids.insert(id);
                                        }
                                        let count = new_ids.len();
                                        self.selected_ids = new_ids;
                                        self.status_message = format!(
                                            "Enabled Multi-Story Floors and duplicated {count} element(s) onto Floor 2 (Z = {:.1} mm).",
                                            self.scene.floor_base_z_mm(1)
                                        );
                                    } else {
                                        self.status_message = format!(
                                            "Enabled Multi-Story Floors (editing Floor 2 at Z = {:.1} mm).",
                                            self.scene.floor_base_z_mm(1)
                                        );
                                    }
                                } else {
                                    self.scene.floors.active_floor = 0;
                                    self.status_message =
                                        "Returned to single-floor mode (Floor 1).".into();
                                }
                                let af = self.scene.effective_active_floor();
                                self.selected_ids
                                    .retain(|id| self.scene.objects.iter().any(|o| o.id == *id && o.floor_level == af));
                                self.grid_generation += 1;
                                self.dirty_mesh = true;
                                self.camera.target.z =
                                    self.scene.floor_base_z_mm(af) + self.scene.wall.height_mm * 0.35;
                            }
                            ui.checkbox(
                                &mut self.duplicate_on_new_floor,
                                "Duplicate current floor when adding",
                            )
                            .on_hover_text(
                                "Copy all elements from the active floor onto the newly created floor for aligned multi-story geometry",
                            );

                            if self.scene.floors.enabled {
                                ui.add_space(4.0);
                                ui.label("Active Floor:");
                                ui.horizontal_wrapped(|ui| {
                                    let af = self.scene.effective_active_floor();
                                    for f in 0..self.scene.floors.count.max(1) {
                                        if ui
                                            .selectable_label(af == f, format!("Floor {}", f + 1))
                                            .clicked()
                                        {
                                            self.scene.floors.active_floor = f;
                                            if !self.scene.floors.is_floor_visible(f) {
                                                self.scene.floors.set_floor_visible(f, true);
                                                self.dirty_mesh = true;
                                            }
                                            self.grid_generation += 1;
                                            self.camera.target.z = self.scene.floor_base_z_mm(f)
                                                + self.scene.wall.height_mm * 0.35;
                                        }
                                    }
                                    if self.scene.floors.count < crate::model::MAX_FLOORS {
                                        if ui
                                            .small_button("+ Add")
                                            .on_hover_text(if self.duplicate_on_new_floor {
                                                "Add another story duplicating current floor elements"
                                            } else {
                                                "Add another empty story"
                                            })
                                            .clicked()
                                        {
                                            self.add_new_upper_floor(self.duplicate_on_new_floor);
                                        }
                                        if ui
                                            .small_button("+ Duplicate")
                                            .on_hover_text(
                                                "Add a new upper floor copying all elements from the active floor",
                                            )
                                            .clicked()
                                        {
                                            self.add_new_upper_floor(true);
                                        }
                                    }
                                    if self.scene.floors.count > 2
                                        && ui
                                            .small_button("- Remove")
                                            .on_hover_text("Remove top floor level")
                                            .clicked()
                                    {
                                        self.push_undo(self.scene.clone());
                                        self.scene.floors.count -= 1;
                                        let cnt = self.scene.floors.count;
                                        self.scene.floors.hidden_floors.retain(|&fl| fl < cnt);
                                        if self.scene.floors.active_floor >= self.scene.floors.count
                                        {
                                            self.scene.floors.active_floor =
                                                self.scene.floors.count - 1;
                                        }
                                        let af2 = self.scene.effective_active_floor();
                                        self.scene.floors.set_floor_visible(af2, true);
                                        self.grid_generation += 1;
                                        self.dirty_mesh = true;
                                        self.camera.target.z = self.scene.floor_base_z_mm(af2)
                                            + self.scene.wall.height_mm * 0.35;
                                    }
                                });

                                let cur_f = self.scene.effective_active_floor();
                                ui.small(format!(
                                    "Base elevation: {:.1} mm (step = {:.1} mm default wall height)",
                                    self.scene.floor_base_z_mm(cur_f),
                                    self.scene.wall.height_mm
                                ));

                                ui.add_space(4.0);
                                ui.label("Floor View Toggles (2D & 3D):");
                                ui.horizontal(|ui| {
                                    if ui
                                        .small_button("Active Only")
                                        .on_hover_text("Disable rendering of all other floors (including underlying floors) in 2D and 3D")
                                        .clicked()
                                    {
                                        self.scene.floors.show_only_floor(cur_f);
                                        self.dirty_mesh = true;
                                        self.grid_generation += 1;
                                        self.status_message = format!(
                                            "Showing only Floor {} in 2D & 3D views (exports still include all active floors).",
                                            cur_f + 1
                                        );
                                    }
                                    if ui
                                        .small_button("Show All")
                                        .on_hover_text("Re-enable rendering for all floors")
                                        .clicked()
                                    {
                                        self.scene.floors.show_all_floors();
                                        self.dirty_mesh = true;
                                        self.grid_generation += 1;
                                        self.status_message = "All floors visible in 2D & 3D views.".into();
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    for f in 0..self.scene.floors.count.max(1) {
                                        let mut vis = self.scene.floors.is_floor_visible(f);
                                        if ui
                                            .checkbox(&mut vis, format!("F{}", f + 1))
                                            .on_hover_text(format!(
                                                "Toggle Floor {} rendering in 2D Blueprint and 3D Viewport",
                                                f + 1
                                            ))
                                            .changed()
                                        {
                                            self.scene.floors.set_floor_visible(f, vis);
                                            self.dirty_mesh = true;
                                            self.grid_generation += 1;
                                        }
                                    }
                                });

                                ui.add_space(4.0);
                                ui.label("Lower Floor Opacity (Underlay)");
                                ui.add(
                                    egui::Slider::new(
                                        &mut self.scene.floors.lower_floor_opacity,
                                        0.05..=0.90,
                                    )
                                    .step_by(0.05),
                                )
                                .on_hover_text(
                                    "Controls translucency of floors below in both 2D Blueprint and 3D Viewport",
                                );
                            }
                        },
                    );

                    let dims_badge = (self.scene.global_overrides.thickness
                        || self.scene.global_overrides.height)
                        .then_some(lock_badge);
                    submenu_card(
                        ui,
                        "global_dims_menu",
                        "Wall Dimensions (Defaults)",
                        dims_badge,
                        true,
                        &left_pal,
                        |ui| {
                            ui.label(format!(
                                "Wall Thickness ({:.2}\" / {:.1} mm)",
                                self.scene.wall.thickness_mm / MM_PER_INCH,
                                self.scene.wall.thickness_mm
                            ));
                            if ui
                                .add(
                                    egui::Slider::new(&mut self.scene.wall.thickness_mm, 1.5..=25.0)
                                        .step_by(0.25)
                                        .suffix(" mm"),
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }
                            if ui
                                .checkbox(
                                    &mut self.scene.global_overrides.thickness,
                                    "Control thickness globally",
                                )
                                .on_hover_text(
                                    "Override individual piece thickness settings and apply this thickness to all objects",
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }

                            ui.add_space(4.0);
                            ui.label(format!(
                                "Wall Height ({:.2}\" / {:.1} mm)",
                                self.scene.wall.height_mm / MM_PER_INCH,
                                self.scene.wall.height_mm
                            ));
                            if ui
                                .add(
                                    egui::Slider::new(&mut self.scene.wall.height_mm, 5.0..=150.0)
                                        .step_by(0.5)
                                        .suffix(" mm"),
                                )
                                .changed()
                            {
                                if self.scene.floors.enabled && self.scene.effective_active_floor() > 0 {
                                    self.grid_generation += 1;
                                }
                                self.dirty_mesh = true;
                            }
                            if ui
                                .checkbox(
                                    &mut self.scene.global_overrides.height,
                                    "Control height globally",
                                )
                                .on_hover_text(
                                    "Override individual piece height settings and apply this height to all objects",
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }
                        },
                    );

                    let top_badge = self.scene.global_overrides.top_style.then_some(lock_badge);
                    submenu_card(
                        ui,
                        "global_top_menu",
                        "Top Style (Default)",
                        top_badge,
                        false,
                        &left_pal,
                        |ui| {
                            if ui
                                .checkbox(
                                    &mut self.scene.global_overrides.top_style,
                                    "Control top style globally",
                                )
                                .on_hover_text(
                                    "Force all objects to use the global top style and jagged/castellation/railing/domed parameters",
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }
                            ui.horizontal_wrapped(|ui| {
                                for ts in TopStyle::ALL {
                                    let tip = match ts {
                                        TopStyle::Flat => "Flat level wall tops",
                                        TopStyle::Jagged => {
                                            "Organic uneven heights along walls & tops"
                                        }
                                        TopStyle::Castellation => {
                                            "Square-wave toothed battlements along walls & perimeters like castle ramparts"
                                        }
                                        TopStyle::Railing => {
                                            "Vertical slats topped with a continuous handrail along walls & perimeters"
                                        }
                                        TopStyle::Domed => {
                                            "Rounded bubble/mound top (applies to Filled enclosed shapes)"
                                        }
                                    };
                                    if ui
                                        .selectable_value(&mut self.scene.wall.top_style, ts, ts.label())
                                        .on_hover_text(tip)
                                        .changed()
                                    {
                                        self.dirty_mesh = true;
                                    }
                                }
                            });

                            let any_jagged = self.scene.wall.top_style == TopStyle::Jagged
                                || self
                                    .scene
                                    .objects
                                    .iter()
                                    .any(|o| o.custom_top_style == Some(TopStyle::Jagged));
                            if any_jagged {
                                ui.label("Jagged Amplitude (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.jagged_amplitude_mm,
                                            1.0..=25.0,
                                        )
                                        .step_by(0.5)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                                ui.label("Jagged Frequency");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.jagged_frequency,
                                            0.25..=3.0,
                                        )
                                        .step_by(0.05),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                            }

                            let any_castellation =
                                self.scene.wall.top_style == TopStyle::Castellation
                                    || self
                                        .scene
                                        .objects
                                        .iter()
                                        .any(|o| o.custom_top_style == Some(TopStyle::Castellation));
                            if any_castellation {
                                ui.label("Merlon Height (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.castellation_height_mm,
                                            2.0..=25.0,
                                        )
                                        .step_by(0.5)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                                ui.label("Tooth Width (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.castellation_tooth_mm,
                                            3.0..=30.0,
                                        )
                                        .step_by(0.5)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                                ui.label("Gap Width (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.castellation_gap_mm,
                                            2.0..=25.0,
                                        )
                                        .step_by(0.5)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                            }

                            let any_railing = self.scene.wall.top_style == TopStyle::Railing
                                || self
                                    .scene
                                    .objects
                                    .iter()
                                    .any(|o| o.custom_top_style == Some(TopStyle::Railing));
                            if any_railing {
                                ui.label("Railing Material");
                                ui.horizontal_wrapped(|ui| {
                                    for rm in RailingMaterial::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.scene.wall.railing_material,
                                                rm,
                                                rm.label(),
                                            )
                                            .changed()
                                        {
                                            self.dirty_mesh = true;
                                        }
                                    }
                                });
                                ui.label("Railing Height (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.railing_height_mm,
                                            4.0..=30.0,
                                        )
                                        .step_by(0.5)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                                ui.label("Slat Width (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.railing_slat_width_mm,
                                            1.2..=10.0,
                                        )
                                        .step_by(0.2)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                                ui.label("Slat Gap (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.railing_slat_gap_mm,
                                            1.5..=20.0,
                                        )
                                        .step_by(0.5)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                                ui.label("Handrail Height (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.railing_rail_height_mm,
                                            1.2..=8.0,
                                        )
                                        .step_by(0.2)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                            }

                            let any_domed = self.scene.wall.top_style == TopStyle::Domed
                                || self
                                    .scene
                                    .objects
                                    .iter()
                                    .any(|o| o.custom_top_style == Some(TopStyle::Domed));
                            if any_domed {
                                ui.label("Dome Height (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.scene.wall.dome_height_mm, 2.0..=50.0)
                                            .step_by(0.5)
                                            .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                                ui.label("Dome Roundness")
                                    .on_hover_text("0.50 = spherical bubble, lower = fuller pillow, higher = peaked mound");
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.scene.wall.dome_roundness, 0.25..=1.2)
                                            .step_by(0.05),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                            }
                        },
                    );

                    let rel_badge = if self.scene.global_overrides.relief {
                        Some(lock_badge)
                    } else if self.scene.texture.preset != PresetTexture::None {
                        Some((self.scene.texture.preset.label(), on_badge_col))
                    } else {
                        None
                    };
                    submenu_card(
                        ui,
                        "global_relief_menu",
                        "Surface Relief Texture",
                        rel_badge,
                        true,
                        &left_pal,
                        |ui| {
                            if ui
                                .checkbox(
                                    &mut self.scene.global_overrides.relief,
                                    "Control texture globally",
                                )
                                .on_hover_text(
                                    "Override individual piece textures and apply this surface relief across all objects",
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }

                            let cur_label = match self.scene.texture.preset {
                                PresetTexture::Custom => self
                                    .scene
                                    .texture
                                    .custom_name
                                    .clone()
                                    .unwrap_or_else(|| "Custom Image".into()),
                                p => p.label().to_string(),
                            };
                            egui::ComboBox::from_label("Heightmap")
                                .selected_text(cur_label)
                                .show_ui(ui, |ui| {
                                    for p in PresetTexture::BUILTIN {
                                        if ui
                                            .selectable_value(
                                                &mut self.scene.texture.preset,
                                                p,
                                                p.label(),
                                            )
                                            .changed()
                                        {
                                            self.dirty_heightmap = true;
                                            self.dirty_mesh = true;
                                        }
                                    }
                                    if self.custom_heightmap.is_some() {
                                        let label = self
                                            .scene
                                            .texture
                                            .custom_name
                                            .as_deref()
                                            .unwrap_or("Custom Image");
                                        if ui
                                            .selectable_value(
                                                &mut self.scene.texture.preset,
                                                PresetTexture::Custom,
                                                label,
                                            )
                                            .changed()
                                        {
                                            self.dirty_heightmap = true;
                                            self.dirty_mesh = true;
                                        }
                                    }
                                });

                            ui.horizontal(|ui| {
                                if ui
                                    .button("Open Image…")
                                    .on_hover_text("Load a square repeating texture (PNG, JPG, BMP, WebP, TGA) as a raised 3D heightmap")
                                    .clicked()
                                {
                                    open_img_clicked = true;
                                }
                                if self.custom_heightmap.is_some() && ui.button("Clear Image").clicked() {
                                    self.custom_heightmap = None;
                                    self.scene.texture.custom_name = None;
                                    if self.scene.texture.preset == PresetTexture::Custom {
                                        self.scene.texture.preset = PresetTexture::StoneBrick;
                                    }
                                    self.dirty_heightmap = true;
                                    self.dirty_mesh = true;
                                }
                            });

                            if let Some(tex) = &self.heightmap_preview_tex {
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::Image::new(tex)
                                            .fit_to_exact_size(egui::vec2(96.0, 96.0))
                                            .rounding(4.0),
                                    );
                                    if let Some(hm) = &self.active_heightmap {
                                        ui.vertical(|ui| {
                                            ui.small(format!("{} × {} px", hm.width, hm.height));
                                            ui.small("White = raised");
                                            ui.small("Black = recessed");
                                            ui.small("Tiles seamlessly");
                                        });
                                    }
                                });
                            }

                            if self.scene.texture.preset != PresetTexture::None {
                                ui.add_space(4.0);
                                ui.label("Relief Depth (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.scene.texture.relief_depth_mm, 0.0..=4.0)
                                            .step_by(0.05)
                                            .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }

                                ui.label("Tile Repeat Size (inches)");
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.scene.texture.tile_size_in, 0.25..=4.0)
                                            .step_by(0.05)
                                            .suffix("\""),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }

                                ui.label("Heightmap Contrast");
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.scene.texture.contrast, 0.4..=2.5)
                                            .step_by(0.05),
                                    )
                                    .changed()
                                {
                                    self.dirty_heightmap = true;
                                    self.dirty_mesh = true;
                                }

                                ui.label("Smoothing (Blur Passes)");
                                if ui
                                    .add(egui::Slider::new(&mut self.scene.texture.blur_passes, 0..=3))
                                    .changed()
                                {
                                    self.dirty_heightmap = true;
                                    self.dirty_mesh = true;
                                }

                                ui.horizontal(|ui| {
                                    if ui
                                        .checkbox(&mut self.scene.texture.invert, "Invert")
                                        .changed()
                                    {
                                        self.dirty_heightmap = true;
                                        self.dirty_mesh = true;
                                    }
                                    if ui
                                        .checkbox(&mut self.scene.texture.texture_top, "Texture Top")
                                        .on_hover_text("Also apply relief and organic grime onto top surfaces")
                                        .changed()
                                    {
                                        self.dirty_mesh = true;
                                    }
                                });
                            }

                            ui.add_space(4.0);
                            ui.label("Mesh Detail Step (mm)");
                            if ui
                                .add(
                                    egui::Slider::new(&mut self.scene.texture.mesh_step_mm, 0.25..=3.0)
                                        .step_by(0.05)
                                        .suffix(" mm"),
                                )
                                .on_hover_text("Smaller step = finer relief & top detail (0.60 mm default)")
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }
                        },
                    );

                    let grime_badge = if self.scene.global_overrides.grime {
                        Some(lock_badge)
                    } else if self.scene.texture.grime_enabled {
                        Some(("Active", on_badge_col))
                    } else {
                        None
                    };
                    submenu_card(
                        ui,
                        "global_grime_menu",
                        "Grime & Weathering",
                        grime_badge,
                        false,
                        &left_pal,
                        |ui| {
                            if ui
                                .checkbox(
                                    &mut self.scene.global_overrides.grime,
                                    "Control grime globally",
                                )
                                .on_hover_text(
                                    "Force all objects to share global grime & weathering settings",
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }
                            if ui
                                .checkbox(
                                    &mut self.scene.texture.grime_enabled,
                                    "Organic Grime & Variation",
                                )
                                .on_hover_text(
                                    "Adds non-repeating 3D procedural weathering, grime buildup, and surface erosion",
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }

                            if self.scene.texture.grime_enabled {
                                ui.label("Grime Depth (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.texture.grime_depth_mm,
                                            0.0..=3.0,
                                        )
                                        .step_by(0.05)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }

                                ui.label("Feature Scale (mm)");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.texture.grime_scale_mm,
                                            4.0..=60.0,
                                        )
                                        .step_by(0.5)
                                        .suffix(" mm"),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }

                                ui.label("Roughness & Pitting");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.texture.grime_roughness,
                                            0.0..=1.0,
                                        )
                                        .step_by(0.05),
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }

                                ui.label("Base Pattern Wear");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.texture.grime_wear,
                                            0.0..=1.0,
                                        )
                                        .step_by(0.05),
                                    )
                                    .on_hover_text(
                                        "Unevenly erodes and subtly warps the repeating base pattern",
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }

                                ui.label("Base Grime Buildup");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.texture.grime_base_buildup,
                                            0.0..=1.0,
                                        )
                                        .step_by(0.05),
                                    )
                                    .on_hover_text(
                                        "Concentrates extra organic crust, moss, or rubble relief near the floor",
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }

                                ui.horizontal(|ui| {
                                    ui.label("Seed:");
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut self.scene.texture.grime_seed)
                                                .speed(1.0),
                                        )
                                        .changed()
                                    {
                                        self.dirty_mesh = true;
                                    }
                                    if ui.button("Randomize").clicked() {
                                        self.scene.texture.grime_seed = self
                                            .scene
                                            .texture
                                            .grime_seed
                                            .wrapping_mul(1_664_525)
                                            .wrapping_add(1_013_904_223)
                                            % 100_000;
                                        self.dirty_mesh = true;
                                    }
                                });

                                if self.scene.texture.preset == PresetTexture::None
                                    && ui
                                        .checkbox(
                                            &mut self.scene.texture.texture_top,
                                            "Texture Top",
                                        )
                                        .on_hover_text("Also apply organic grime onto top surfaces")
                                        .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                            }
                        },
                    );

                    let openings_badge = (self.scene.global_overrides.doors
                        || self.scene.global_overrides.windows)
                        .then_some(lock_badge);
                    submenu_card(
                        ui,
                        "global_openings_menu",
                        "Doors & Windows (Defaults)",
                        openings_badge,
                        false,
                        &left_pal,
                        |ui| {
                            if ui
                                .checkbox(
                                    &mut self.scene.global_overrides.doors,
                                    "Control all doors globally",
                                )
                                .on_hover_text(
                                    "Force every door across all objects to use the global doorway frame & lintel settings",
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }
                            ui.label("Doorway Frame (Default)");
                            egui::ComboBox::from_id_salt("wall_door_frame_combo")
                                .width(195.0)
                                .selected_text(self.scene.wall.door_frame_style.label())
                                .show_ui(ui, |ui| {
                                    for style in DoorFrameStyle::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.scene.wall.door_frame_style,
                                                style,
                                                style.label(),
                                            )
                                            .changed()
                                        {
                                            self.dirty_mesh = true;
                                        }
                                    }
                                });
                            if self.scene.wall.door_frame_style != DoorFrameStyle::None
                                && ui
                                    .checkbox(
                                        &mut self.scene.wall.door_frame_lintel,
                                        self.scene.wall.door_frame_style.lintel_label(),
                                    )
                                    .on_hover_text("Span the top of doorway pillars with a matching beam, stone arch, or lintel")
                                    .changed()
                            {
                                self.dirty_mesh = true;
                            }
                            ui.add_space(3.0);
                            ui.label("Door Frame Texture");
                            egui::ComboBox::from_id_salt("wall_door_frame_tex_combo")
                                .width(195.0)
                                .selected_text(self.scene.wall.door_frame_texture.label())
                                .show_ui(ui, |ui| {
                                    for mode in DetailTextureMode::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.scene.wall.door_frame_texture,
                                                mode,
                                                mode.label(),
                                            )
                                            .changed()
                                        {
                                            self.dirty_mesh = true;
                                        }
                                    }
                                });
                            ui.add_space(3.0);
                            ui.label("Column Texture (Default)");
                            egui::ComboBox::from_id_salt("wall_column_tex_combo")
                                .width(195.0)
                                .selected_text(self.scene.wall.column_texture.label())
                                .show_ui(ui, |ui| {
                                    for mode in DetailTextureMode::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.scene.wall.column_texture,
                                                mode,
                                                mode.label(),
                                            )
                                            .changed()
                                        {
                                            self.dirty_mesh = true;
                                        }
                                    }
                                });
                            if self.scene.wall.door_frame_texture != DetailTextureMode::None
                                || self.scene.wall.column_texture != DetailTextureMode::None
                            {
                                ui.label("Detail Relief Depth");
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene.wall.detail_relief_mm,
                                            0.1..=3.0,
                                        )
                                        .step_by(0.05)
                                        .suffix(" mm"),
                                    )
                                    .on_hover_text(
                                        "Surface relief depth for door frames and wall columns",
                                    )
                                    .changed()
                                {
                                    self.dirty_mesh = true;
                                }
                            }

                            ui.separator();
                            if ui
                                .checkbox(
                                    &mut self.scene.global_overrides.windows,
                                    "Control all windows globally",
                                )
                                .on_hover_text(
                                    "Force every window across all objects to use the global frame & opening shape",
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }
                            ui.label("Window Frame (Default)");
                            egui::ComboBox::from_id_salt("wall_window_frame_combo")
                                .width(195.0)
                                .selected_text(self.scene.wall.window_frame_style.label())
                                .show_ui(ui, |ui| {
                                    for style in WindowFrameStyle::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.scene.wall.window_frame_style,
                                                style,
                                                style.label(),
                                            )
                                            .changed()
                                        {
                                            self.dirty_mesh = true;
                                        }
                                    }
                                });

                            ui.add_space(4.0);
                            ui.label("Window Shape (Default)");
                            egui::ComboBox::from_id_salt("wall_window_shape_combo")
                                .width(195.0)
                                .selected_text(self.scene.wall.window_shape.label())
                                .show_ui(ui, |ui| {
                                    for shape in WindowShape::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.scene.wall.window_shape,
                                                shape,
                                                shape.label(),
                                            )
                                            .changed()
                                        {
                                            self.dirty_mesh = true;
                                        }
                                    }
                                });

                            ui.add_space(4.0);
                            ui.label("Window Texture Suppression");
                            if ui
                                .add(
                                    egui::Slider::new(
                                        &mut self.scene.wall.window_texture_suppression_pct,
                                        0.0..=100.0,
                                    )
                                    .step_by(1.0)
                                    .max_decimals(0)
                                    .suffix("%"),
                                )
                                .on_hover_text(
                                    "0% extends wall relief right up to window edges; 100% flattens texture behind window frames",
                                )
                                .changed()
                            {
                                self.dirty_mesh = true;
                            }
                        },
                    );

                    let ref_count = self.ref_images.len();
                    let ref_badge_str = if ref_count > 1 {
                        Some(format!("{ref_count} Floors"))
                    } else if ref_count == 1 {
                        let only_f = self.ref_images.keys().next().copied().unwrap_or(0);
                        Some(format!("Floor {}", only_f + 1))
                    } else {
                        None
                    };
                    let ref_badge = ref_badge_str.as_deref().map(|s| (s, on_badge_col));
                    submenu_card(
                        ui,
                        "global_ref_menu",
                        "Battlemap Reference",
                        ref_badge,
                        false,
                        &left_pal,
                        |ui| {
                            let active_f = self.scene.effective_active_floor();
                            let active_has_ref = self.ref_images.contains_key(&active_f);
                            let mut clear_floor_req: Option<u32> = None;
                            let mut clear_all_req = false;
                            let mut jump_to_floor_req: Option<u32> = None;

                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .button("Import Image(s)…")
                                    .on_hover_text(format!(
                                        "Import one image onto Floor {}, or select multiple images to assign sequentially to Floor {}, {}, … (sorted by filename)",
                                        active_f + 1,
                                        active_f + 1,
                                        (active_f + 2).min(MAX_FLOORS)
                                    ))
                                    .clicked()
                                {
                                    open_ref_clicked = true;
                                }
                                if active_has_ref
                                    && ui.button(format!("Clear F{}", active_f + 1)).clicked()
                                {
                                    clear_floor_req = Some(active_f);
                                }
                                if self.ref_images.len() > 1 && ui.button("Clear All").clicked() {
                                    clear_all_req = true;
                                }
                            });

                            if let Some((rw, rh)) =
                                self.ref_images.get(&active_f).map(|d| (d.width, d.height))
                            {
                                let f1_align = if active_f > 0 && self.ref_images.contains_key(&0) {
                                    Some((
                                        self.scene.reference_image.width_squares,
                                        self.scene.reference_image.offset_x,
                                        self.scene.reference_image.offset_y,
                                    ))
                                } else {
                                    None
                                };
                                let grid_snap = self.scene.grid.clone();
                                let cfg = self.scene.reference_image_for_floor_mut(active_f);
                                let rname = cfg.name.as_deref().unwrap_or("Battlemap").to_string();
                                ui.small(format!("Floor {}: {rname} ({rw}×{rh} px)", active_f + 1));

                                ui.horizontal(|ui| {
                                    ui.checkbox(&mut cfg.show_in_2d, "Show in 2D");
                                    ui.checkbox(&mut cfg.show_in_3d, "Show in 3D");
                                });

                                ui.label("Opacity");
                                ui.add(
                                    egui::Slider::new(&mut cfg.opacity, 0.05..=1.0).step_by(0.05),
                                );

                                let aspect = (rw.max(1) as f32) / (rh.max(1) as f32);
                                let h_sq = cfg.width_squares / aspect;
                                ui.label(format!(
                                    "Scale Width ({:.2} × {:.2} squares)",
                                    cfg.width_squares, h_sq
                                ));
                                ui.add(
                                    egui::Slider::new(&mut cfg.width_squares, 0.5..=96.0)
                                        .step_by(0.05)
                                        .suffix(" sq"),
                                );

                                ui.label("Offset X (squares)");
                                ui.add(
                                    egui::Slider::new(&mut cfg.offset_x, -30.0..=30.0)
                                        .step_by(0.05)
                                        .suffix(" sq"),
                                );
                                ui.label("Offset Y (squares)");
                                ui.add(
                                    egui::Slider::new(&mut cfg.offset_y, -30.0..=30.0)
                                        .step_by(0.05)
                                        .suffix(" sq"),
                                );

                                ui.horizontal_wrapped(|ui| {
                                    if ui.button("Center").clicked() {
                                        cfg.offset_x = 0.0;
                                        cfg.offset_y = 0.0;
                                    }
                                    if ui.button("Fit to Grid").clicked() {
                                        cfg.fit_to_grid(&grid_snap, rw, rh);
                                    }
                                    if let Some((w1, ox1, oy1)) = f1_align {
                                        if ui
                                            .button("Match Floor 1 Alignment")
                                            .on_hover_text(
                                                "Copy scale width and X/Y offset from Floor 1's reference image",
                                            )
                                            .clicked()
                                        {
                                            cfg.width_squares = w1;
                                            cfg.offset_x = ox1;
                                            cfg.offset_y = oy1;
                                        }
                                    }
                                });
                            } else {
                                ui.small(format!(
                                    "No battlemap on Floor {}. Import an image while on this floor to trace it.",
                                    active_f + 1
                                ));
                            }

                            if !self.ref_images.is_empty()
                                && (self.ref_images.len() > 1 || !active_has_ref)
                            {
                                ui.separator();
                                ui.small("Loaded Floor References:");
                                let mut floors_sorted: Vec<u32> =
                                    self.ref_images.keys().copied().collect();
                                floors_sorted.sort_unstable();
                                for f in floors_sorted {
                                    let name = self
                                        .scene
                                        .reference_image_for_floor(f)
                                        .and_then(|c| c.name.as_deref())
                                        .unwrap_or("Battlemap")
                                        .to_string();
                                    let is_cur = f == active_f;
                                    ui.horizontal(|ui| {
                                        if ui
                                            .selectable_label(
                                                is_cur,
                                                format!("F{}: {name}", f + 1),
                                            )
                                            .on_hover_text(format!(
                                                "Switch to Floor {} to edit or trace this image",
                                                f + 1
                                            ))
                                            .clicked()
                                        {
                                            jump_to_floor_req = Some(f);
                                        }
                                        if ui
                                            .small_button("✕")
                                            .on_hover_text(format!(
                                                "Clear Floor {} reference image",
                                                f + 1
                                            ))
                                            .clicked()
                                        {
                                            clear_floor_req = Some(f);
                                        }
                                    });
                                }
                            }

                            if clear_all_req {
                                self.ref_images.clear();
                                self.ref_image_texes.clear();
                                self.ref_image_generations.clear();
                                self.dirty_ref_floors.clear();
                                self.scene.clear_all_reference_images();
                                self.status_message =
                                    "Cleared all battlemap reference images.".into();
                            } else if let Some(fl) = clear_floor_req {
                                self.ref_images.remove(&fl);
                                self.ref_image_texes.remove(&fl);
                                self.ref_image_generations.remove(&fl);
                                self.dirty_ref_floors.remove(&fl);
                                self.scene.clear_reference_image_for_floor(fl);
                                self.status_message = format!(
                                    "Cleared Floor {} battlemap reference image.",
                                    fl + 1
                                );
                            }
                            if let Some(target_f) = jump_to_floor_req {
                                if target_f > 0 {
                                    self.scene.floors.enabled = true;
                                    if target_f >= self.scene.floors.count {
                                        self.scene.floors.count = (target_f + 1).min(MAX_FLOORS);
                                    }
                                    self.scene.floors.set_floor_visible(target_f, true);
                                } else if self.scene.floors.enabled {
                                    self.scene.floors.set_floor_visible(0, true);
                                }
                                self.scene.floors.active_floor = target_f;
                                self.dirty_mesh = true;
                                self.grid_generation += 1;
                            }
                        },
                    );

                    submenu_card(
                        ui,
                        "global_appearance_menu",
                        "Preview & Theme",
                        Some((self.ui_theme.label(), left_pal.swatch)),
                        false,
                        &left_pal,
                        |ui| {
                            ui.horizontal(|ui| {
                                ui.label("Wall Color:");
                                ui.color_edit_button_rgb(&mut self.scene.wall_color);
                            });
                            let cur_pal = self.ui_theme.palette();
                            let colors_customized = self.scene.wall_color != cur_pal.default_wall_color
                                || self.scene.top_color != cur_pal.default_top_color;
                            ui.horizontal(|ui| {
                                ui.label("Top Color:");
                                ui.color_edit_button_rgb(&mut self.scene.top_color);
                                if colors_customized
                                    && ui
                                        .small_button("Reset")
                                        .on_hover_text("Reset wall & top colors to match the active UI theme")
                                        .clicked()
                                {
                                    self.scene.wall_color = cur_pal.default_wall_color;
                                    self.scene.top_color = cur_pal.default_top_color;
                                }
                            });
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label("UI Theme:");
                                let (sw, _) =
                                    ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
                                ui.painter()
                                    .rect_filled(sw, 3.0, self.ui_theme.palette().swatch);
                                ui.painter().rect_stroke(
                                    sw,
                                    3.0,
                                    egui::Stroke::new(0.9_f32, egui::Color32::from_gray(165)),
                                );
                                egui::ComboBox::from_id_salt("ui_theme_combo")
                                    .selected_text(self.ui_theme.label())
                                    .width(136.0)
                                    .show_ui(ui, |ui| {
                                        for theme in UiTheme::ALL {
                                            let pal = theme.palette();
                                            ui.horizontal(|ui| {
                                                let (item_sw, _) = ui.allocate_exact_size(
                                                    egui::vec2(12.0, 12.0),
                                                    egui::Sense::hover(),
                                                );
                                                ui.painter().rect_filled(item_sw, 2.5, pal.swatch);
                                                ui.painter().rect_stroke(
                                                    item_sw,
                                                    2.5,
                                                    egui::Stroke::new(
                                                        0.8_f32,
                                                        egui::Color32::from_gray(160),
                                                    ),
                                                );
                                                if ui
                                                    .selectable_label(
                                                        self.ui_theme == theme,
                                                        theme.label(),
                                                    )
                                                    .clicked()
                                                {
                                                    self.ui_theme = theme;
                                                    self.scene.wall_color = pal.default_wall_color;
                                                    self.scene.top_color = pal.default_top_color;
                                                }
                                            });
                                        }
                                    });
                            });
                        },
                    );

                    if open_img_clicked {
                        self.trigger_open_image();
                    }
                    if open_ref_clicked {
                        self.trigger_open_reference_image();
                    }
                });
    }

    fn show_object_panel_contents(&mut self, ui: &mut egui::Ui) {
                ui.heading("Scene Objects");
                ui.separator();

                let list_pal = self.ui_theme.palette();
                let list_frame = egui::Frame::none()
                    .fill(list_pal.list_bg)
                    .stroke(egui::Stroke::new(1.0_f32, list_pal.list_stroke))
                    .rounding(egui::Rounding::same(4.0))
                    .inner_margin(egui::Margin::same(4.0));

                let mut toggle_vis_id: Option<u64> = None;
                let mut dup_id: Option<u64> = None;
                let mut del_id: Option<u64> = None;
                let shift_or_ctrl = self.touch_multi_select
                    || ui.ctx().input(|i| i.modifiers.shift || i.modifiers.command);

                list_frame.show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("object_list_scroll")
                        .max_height(220.0)
                        .show(ui, |ui| {
                            if self.scene.objects.is_empty() {
                                ui.small("No objects yet. Pick a tool in the top bar and draw on the 2D grid.");
                            }
                            let cur_active_floor = self.scene.effective_active_floor();
                            let multi_floor = self.scene.floors.enabled;
                            let mut switch_to_floor: Option<u32> = None;
                            for obj in &self.scene.objects {
                                if !self.scene.is_object_on_active_floors(obj) {
                                    continue;
                                }
                                let is_sel = self.selected_ids.contains(&obj.id);
                                ui.horizontal(|ui| {
                                    let mut vis = obj.visible;
                                    if ui
                                        .checkbox(&mut vis, "")
                                        .on_hover_text("Toggle visibility")
                                        .changed()
                                    {
                                        toggle_vis_id = Some(obj.id);
                                    }
                                    let badge = if obj.is_standalone_floor() {
                                        format!("[{}|Floor]", obj.kind.type_tag())
                                    } else if obj.is_spiral_stairs() {
                                        "[Spiral Stairs]".to_string()
                                    } else if obj.is_stairs() {
                                        "[Stairs 2x1]".to_string()
                                    } else if obj.is_ladder() {
                                        "[Ladder 1x1]".to_string()
                                    } else if obj.kind.is_enclosed() {
                                        format!("[{}|{}]", obj.kind.type_tag(), obj.fill_mode.badge())
                                    } else {
                                        format!("[{}]", obj.kind.type_tag())
                                    };
                                    let floor_hidden =
                                        multi_floor && !self.scene.floors.is_floor_visible(obj.floor_level);
                                    let label = if multi_floor {
                                        if floor_hidden {
                                            format!(
                                                "F{} (hidden) · {}  {}",
                                                obj.floor_level + 1,
                                                obj.name,
                                                badge
                                            )
                                        } else {
                                            format!("F{} · {}  {}", obj.floor_level + 1, obj.name, badge)
                                        }
                                    } else {
                                        format!("{}  {}", obj.name, badge)
                                    };
                                    let lbl_text = if !obj.visible {
                                        egui::RichText::new(label)
                                            .color(egui::Color32::from_gray(115))
                                            .strikethrough()
                                    } else if floor_hidden
                                        || (multi_floor && obj.floor_level != cur_active_floor)
                                    {
                                        egui::RichText::new(label)
                                            .color(egui::Color32::from_gray(145))
                                    } else {
                                        egui::RichText::new(label)
                                    };
                                    if ui.selectable_label(is_sel, lbl_text).clicked() {
                                        if shift_or_ctrl {
                                            if let Some(pos) =
                                                self.selected_ids.iter().position(|&x| x == obj.id)
                                            {
                                                self.selected_ids.remove(pos);
                                            } else {
                                                self.selected_ids.push(obj.id);
                                            }
                                        } else {
                                            self.selected_ids = vec![obj.id];
                                            if multi_floor && obj.floor_level != cur_active_floor {
                                                switch_to_floor = Some(obj.floor_level);
                                            }
                                        }
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("×").on_hover_text("Delete").clicked()
                                            {
                                                del_id = Some(obj.id);
                                            }
                                            if ui.small_button("+").on_hover_text("Duplicate").clicked()
                                            {
                                                dup_id = Some(obj.id);
                                            }
                                        },
                                    );
                                });
                            }
                            if let Some(nf) = switch_to_floor {
                                self.scene.floors.active_floor = nf;
                                if !self.scene.floors.is_floor_visible(nf) {
                                    self.scene.floors.set_floor_visible(nf, true);
                                    self.dirty_mesh = true;
                                }
                                self.grid_generation += 1;
                                self.camera.target.z =
                                    self.scene.floor_base_z_mm(nf) + self.scene.wall.height_mm * 0.35;
                            }
                        });
                });

                ui.small("Click in 2D or 3D to select; Shift/Ctrl+Click to multi-select; Ctrl+A select all; Ctrl+C/V to copy.");
                if self.selected_ids.len() >= 2 {
                    let merge_kind = self.selected_merge_kind();
                    match merge_kind {
                        Some(MergeKind::EnclosedShapes) => {
                            ui.horizontal(|ui| {
                                if ui
                                    .button("Union")
                                    .on_hover_text("Combine selected enclosed shapes into one profile")
                                    .clicked()
                                {
                                    self.perform_boolean_selected(BooleanOp::Union);
                                }
                                if ui
                                    .button("Subtract")
                                    .on_hover_text("Cut 2nd+ selected shapes out of the 1st selected base shape")
                                    .clicked()
                                {
                                    self.perform_boolean_selected(BooleanOp::Subtract);
                                }
                                if ui
                                    .button("Intersect")
                                    .on_hover_text("Keep only the overlap shared by all selected shapes")
                                    .clicked()
                                {
                                    self.perform_boolean_selected(BooleanOp::Intersect);
                                }
                            });
                            if let Some(base_name) = self
                                .selected_ids
                                .first()
                                .and_then(|id| self.scene.objects.iter().find(|o| o.id == *id))
                                .map(|o| o.name.as_str())
                            {
                                ui.horizontal(|ui| {
                                    ui.small(format!("Subtract base: {base_name}"));
                                    if ui
                                        .small_button("Swap Base")
                                        .on_hover_text("Cycle which selected shape is the Subtract base")
                                        .clicked()
                                    {
                                        self.selected_ids.rotate_left(1);
                                    }
                                });
                            }
                        }
                        Some(MergeKind::OpenLines) => {
                            if ui
                                .button(format!(
                                    "Merge Selected ({}) into Chain",
                                    self.selected_ids.len()
                                ))
                                .on_hover_text("Joins selected vector lines that share endpoints into a continuous chain")
                                .clicked()
                            {
                                self.perform_merge_selected();
                            }
                        }
                        None => {
                            ui.add_enabled(
                                false,
                                egui::Button::new(format!(
                                    "Boolean / Merge ({})",
                                    self.selected_ids.len()
                                )),
                            )
                            .on_hover_text("Select 2+ enclosed shapes on the same floor or 2+ endpoint-connected lines");
                        }
                    }
                }

                if let Some(id) = toggle_vis_id {
                    self.push_undo(self.scene.clone());
                    if let Some(o) = self.scene.objects.iter_mut().find(|o| o.id == id) {
                        o.visible = !o.visible;
                    }
                    self.dirty_mesh = true;
                }
                if let Some(id) = dup_id {
                    if let Some(orig) = self.scene.objects.iter().find(|o| o.id == id).cloned() {
                        self.push_undo(self.scene.clone());
                        let mut copy = orig;
                        copy.id = self.scene.alloc_id();
                        for d in &mut copy.doors {
                            d.id = self.scene.alloc_id();
                        }
                        for w in &mut copy.windows {
                            w.id = self.scene.alloc_id();
                        }
                        for c in &mut copy.columns {
                            c.id = self.scene.alloc_id();
                        }
                        for p in &mut copy.pin_holes {
                            p.id = self.scene.alloc_id();
                        }
                        copy.name = format!("{} Copy", copy.name);
                        let delta = glam::Vec2::splat(0.5);
                        crate::geometry_2d::translate_object(&mut copy, delta);
                        self.export_selected_ids.insert(copy.id);
                        self.selected_ids = vec![copy.id];
                        self.scene.objects.push(copy);
                        self.dirty_mesh = true;
                    }
                }
                if let Some(id) = del_id {
                    self.push_undo(self.scene.clone());
                    self.scene.objects.retain(|o| o.id != id);
                    self.selected_ids.retain(|x| *x != id);
                    self.dirty_mesh = true;
                }

                ui.add_space(8.0);
                ui.heading("Object Inspector");
                ui.separator();

                let Some(sel_id) = self.primary_selected_id() else {
                    ui.small("Select an object in 2D, 3D, or from the list above to edit dimensions, textures, grime, and openings.");
                    return;
                };
                if self.selected_ids.len() > 1 {
                    ui.small(format!(
                        "{} objects selected. Editing primary selection; click Merge Selected above to combine overlapping shapes or join connected lines.",
                        self.selected_ids.len()
                    ));
                    ui.add_space(4.0);
                }

                let Some(idx) = self.scene.objects.iter().position(|o| o.id == sel_id) else {
                    return;
                };

                let mut obj_changed = false;
                let global_ov = self.scene.global_overrides;
                let global_wall = self.scene.wall.clone();
                let global_tex = self.scene.texture.clone();
                let floors_enabled = self.scene.floors.enabled;
                let floor_count = self.scene.floors.count.max(1);
                let sq_in = self.scene.grid.square_size_in;
                let sq_mm = self.scene.grid.square_size_mm();
                let snap = self.scene.grid.snap_increment;
                let has_custom_hm = self.custom_heightmap.is_some();
                let connector_target_h = self
                    .scene
                    .connector_target_height_mm(&self.scene.objects[idx]);
                let pin_top_eligible = self.scene.objects[idx].pin_holes_top_eligible(&self.scene);
                let obj_eff_h = self.scene.objects[idx].effective_height_mm(&self.scene);
                let obj_is_roof = self.scene.objects[idx].is_roof();
                let win_eff_avail_h = if obj_is_roof {
                    let o = &self.scene.objects[idx];
                    (o.roof.eave_height_mm + o.roof.roof_height_mm * 0.7).max(4.0)
                } else {
                    (obj_eff_h - 3.0).max(2.0)
                };
                let active_sel_vertex = self
                    .canvas_2d
                    .selected_vertex
                    .filter(|&(oid, _)| oid == sel_id)
                    .map(|(_, vi)| vi);
                let mut delete_vertex_clicked = false;

                egui::ScrollArea::vertical()
                    .id_salt("inspector_scroll")
                    .show(ui, |ui| {
                        let obj = &mut self.scene.objects[idx];
                        let lock_col = egui::Color32::from_rgb(242, 186, 92);
                        let custom_col = list_pal.line_straight;
                        let muted_col = egui::Color32::from_gray(148);

                        ui.horizontal(|ui| {
                            ui.label("Name:");
                            if ui.text_edit_singleline(&mut obj.name).changed() {
                                obj_changed = true;
                            }
                        });
                        ui.small(format!("Type: {}", obj.kind.type_tag()));
                        if let Some(vi) = active_sel_vertex {
                            ui.horizontal(|ui| {
                                if ui
                                    .button(format!("Delete Vertex #{} (Del)", vi + 1))
                                    .on_hover_text(
                                        "Remove the selected vertex. On a closed/filled shape, this opens it into a vector wall that you can reshape and re-close later.",
                                    )
                                    .clicked()
                                {
                                    delete_vertex_clicked = true;
                                }
                            });
                        }
                        if floors_enabled {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Floor:");
                                for f in 0..floor_count {
                                    if ui
                                        .selectable_label(
                                            obj.floor_level == f,
                                            format!("F{}", f + 1),
                                        )
                                        .clicked()
                                    {
                                        obj.floor_level = f;
                                        obj_changed = true;
                                    }
                                }
                            });
                        }
                        ui.add_space(6.0);

                        if obj.is_spiral_stairs() {
                            let st_accent = egui::Color32::from_rgb(206, 186, 140);
                            let st_border = blend_rgb(list_pal.list_stroke, st_accent, 0.34);
                            let st_id = obj.id;
                            let target_h = connector_target_h;
                            egui::Frame::none()
                                .fill(list_pal.list_bg)
                                .stroke(egui::Stroke::new(1.0_f32, st_border))
                                .rounding(egui::Rounding::same(5.0))
                                .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.colored_label(st_accent, "🌀");
                                        ui.strong("Spiral Stairs");
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui.small_button("Rotate 90°").clicked() {
                                                    obj.stairs.spiral_start_angle_deg =
                                                        (obj.stairs.spiral_start_angle_deg + 90.0)
                                                            .rem_euclid(360.0);
                                                    obj_changed = true;
                                                }
                                            },
                                        );
                                    });
                                    ui.small(format!(
                                        "Connects Floor {} -> Floor {} (H: {:.1} mm)",
                                        obj.floor_level + 1,
                                        obj.floor_level + 2,
                                        target_h
                                    ));
                                    ui.horizontal(|ui| {
                                        ui.label("Material:");
                                        egui::ComboBox::from_id_salt(("spiral_stairs_mat", st_id))
                                            .width(96.0)
                                            .selected_text(obj.stairs.material.label())
                                            .show_ui(ui, |ui| {
                                                for mat in ConnectorMaterial::ALL {
                                                    if ui
                                                        .selectable_value(
                                                            &mut obj.stairs.material,
                                                            mat,
                                                            mat.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("Texture:");
                                        egui::ComboBox::from_id_salt(("spiral_stairs_tex", st_id))
                                            .width(110.0)
                                            .selected_text(obj.stairs.texture.label())
                                            .show_ui(ui, |ui| {
                                                for mode in DetailTextureMode::ALL {
                                                    if ui
                                                        .selectable_value(
                                                            &mut obj.stairs.texture,
                                                            mode,
                                                            mode.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                    });
                                    if obj.stairs.texture != DetailTextureMode::None {
                                        ui.label("Relief:");
                                        if ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut obj.stairs.relief_depth_mm,
                                                    0.1..=3.0,
                                                )
                                                .step_by(0.05)
                                                .suffix(" mm"),
                                            )
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                    }
                                    if let ShapeKind::Circle { radius, .. } = &mut obj.kind {
                                        ui.label("Circle Radius");
                                        if ui
                                            .add(
                                                egui::Slider::new(radius, 0.5..=8.0)
                                                    .step_by(0.05)
                                                    .suffix(" sq"),
                                            )
                                            .changed()
                                        {
                                            obj.stairs.spiral_width_squares =
                                                obj.stairs.spiral_width_squares.min(*radius);
                                            obj_changed = true;
                                        }
                                        let r_max = radius.abs().max(0.25);
                                        if obj.stairs.spiral_width_squares > r_max {
                                            obj.stairs.spiral_width_squares = r_max;
                                        }
                                        ui.label("Stair Width (<= Radius)");
                                        if ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut obj.stairs.spiral_width_squares,
                                                    0.25_f32.min(r_max)..=r_max,
                                                )
                                                .step_by(0.05)
                                                .suffix(" sq"),
                                            )
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                        let inner_r = (r_max - obj.stairs.spiral_width_squares).max(0.0);
                                        if inner_r < 0.07 {
                                            ui.small("Full-radius treads around central column");
                                        } else {
                                            ui.small(format!(
                                                "Open inner well radius: {:.2} sq ({:.2}\")",
                                                inner_r,
                                                inner_r * sq_in
                                            ));
                                        }
                                    }

                                    ui.add_space(4.0);
                                    ui.label("Revolution Sweep Dial (45°–360°):");
                                    ui.horizontal(|ui| {
                                        if draw_spiral_sweep_dial(
                                            ui,
                                            &mut obj.stairs.spiral_sweep_deg,
                                            obj.stairs.spiral_start_angle_deg,
                                            obj.stairs.spiral_clockwise,
                                            st_accent,
                                        ) {
                                            obj_changed = true;
                                        }
                                        ui.vertical(|ui| {
                                            if ui
                                                .add(
                                                    egui::DragValue::new(
                                                        &mut obj.stairs.spiral_sweep_deg,
                                                    )
                                                    .range(45.0..=360.0)
                                                    .speed(1.0)
                                                    .fixed_decimals(0)
                                                    .suffix("°"),
                                                )
                                                .changed()
                                            {
                                                obj_changed = true;
                                            }
                                            ui.horizontal(|ui| {
                                                for deg in [90.0_f32, 180.0, 270.0, 360.0] {
                                                    if ui
                                                        .small_button(format!("{deg:.0}°"))
                                                        .clicked()
                                                    {
                                                        obj.stairs.spiral_sweep_deg = deg;
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                        });
                                    });
                                    ui.label("Start Angle");
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut obj.stairs.spiral_start_angle_deg,
                                                0.0..=360.0,
                                            )
                                            .step_by(5.0)
                                            .suffix("°"),
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    if ui
                                        .checkbox(
                                            &mut obj.stairs.spiral_clockwise,
                                            "Turn Clockwise",
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    ui.label("Step Count");
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut obj.stairs.step_count, 3..=32)
                                                .suffix(" steps"),
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    if ui
                                        .checkbox(&mut obj.stairs.solid_base, "Solid Masonry Base")
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    if ui
                                        .checkbox(
                                            &mut obj.stairs.side_rails,
                                            "Outer Handrail / Curb",
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    if ui
                                        .checkbox(
                                            &mut obj.stairs.cut_upper_floor,
                                            "Cut opening in floor above",
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    let mut custom_h_on = obj.custom_height_mm.is_some();
                                    if ui
                                        .checkbox(&mut custom_h_on, "Custom Rise Height")
                                        .changed()
                                    {
                                        obj.custom_height_mm = if custom_h_on {
                                            Some(target_h)
                                        } else {
                                            None
                                        };
                                        obj_changed = true;
                                    }
                                    if let Some(ch) = &mut obj.custom_height_mm {
                                        if ui
                                            .add(
                                                egui::Slider::new(ch, 10.0..=140.0)
                                                    .step_by(0.5)
                                                    .suffix(" mm"),
                                            )
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                    }
                                });
                        } else if obj.is_stairs() {
                            let st_accent = egui::Color32::from_rgb(206, 186, 140);
                            let st_border = blend_rgb(list_pal.list_stroke, st_accent, 0.34);
                            let st_id = obj.id;
                            let target_h = connector_target_h;
                            egui::Frame::none()
                                .fill(list_pal.list_bg)
                                .stroke(egui::Stroke::new(1.0_f32, st_border))
                                .rounding(egui::Rounding::same(5.0))
                                .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                .show(ui, |ui| {
                                    let rect_dims = if let ShapeKind::Rectangle { min, max, .. } = obj.kind {
                                        Some((
                                            (max[0] - min[0]).abs().max(0.5),
                                            (max[1] - min[1]).abs().max(0.25),
                                        ))
                                    } else {
                                        None
                                    };
                                    ui.horizontal(|ui| {
                                        ui.colored_label(st_accent, "▤");
                                        if let Some((ls, ws)) = rect_dims {
                                            ui.strong(format!("Stairs ({:.2}×{:.2})", ls, ws));
                                        } else {
                                            ui.strong("Stairs");
                                        }
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui.small_button("Rotate 90°").clicked() {
                                                    if let ShapeKind::Rectangle {
                                                        rotation_rad, ..
                                                    } = &mut obj.kind
                                                    {
                                                        *rotation_rad += std::f32::consts::FRAC_PI_2;
                                                        obj_changed = true;
                                                    }
                                                }
                                            },
                                        );
                                    });
                                    ui.small(format!(
                                        "Connects Floor {} -> Floor {} (H: {:.1} mm)",
                                        obj.floor_level + 1,
                                        obj.floor_level + 2,
                                        target_h
                                    ));
                                    if let Some((mut len_sq, mut wid_sq)) = rect_dims {
                                        let mut dims_changed = false;
                                        ui.horizontal(|ui| {
                                            ui.label("Length:");
                                            if ui
                                                .add(
                                                    egui::DragValue::new(&mut len_sq)
                                                        .range(0.5..=20.0)
                                                        .speed(0.05)
                                                        .fixed_decimals(2)
                                                        .suffix(" sq"),
                                                )
                                                .changed()
                                            {
                                                dims_changed = true;
                                            }
                                            ui.label("Width:");
                                            if ui
                                                .add(
                                                    egui::DragValue::new(&mut wid_sq)
                                                        .range(0.25..=12.0)
                                                        .speed(0.05)
                                                        .fixed_decimals(2)
                                                        .suffix(" sq"),
                                                )
                                                .changed()
                                            {
                                                dims_changed = true;
                                            }
                                        });
                                        if dims_changed
                                            && crate::geometry_2d::set_rect_dimensions_centered(
                                                &mut obj.kind,
                                                len_sq,
                                                wid_sq,
                                            )
                                        {
                                            obj_changed = true;
                                        }
                                        let sq_in = self.scene.grid.square_size_in;
                                        let sq_mm = self.scene.grid.square_size_mm();
                                        ui.small(format!(
                                            "Footprint: {:.2}\" × {:.2}\" ({:.1} × {:.1} mm)",
                                            len_sq * sq_in,
                                            wid_sq * sq_in,
                                            len_sq * sq_mm,
                                            wid_sq * sq_mm
                                        ));
                                    }
                                    ui.horizontal(|ui| {
                                        ui.label("Material:");
                                        egui::ComboBox::from_id_salt(("stairs_mat", st_id))
                                            .width(96.0)
                                            .selected_text(obj.stairs.material.label())
                                            .show_ui(ui, |ui| {
                                                for mat in ConnectorMaterial::ALL {
                                                    if ui
                                                        .selectable_value(
                                                            &mut obj.stairs.material,
                                                            mat,
                                                            mat.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("Texture:");
                                        egui::ComboBox::from_id_salt(("stairs_tex", st_id))
                                            .width(110.0)
                                            .selected_text(obj.stairs.texture.label())
                                            .show_ui(ui, |ui| {
                                                for mode in DetailTextureMode::ALL {
                                                    if ui
                                                        .selectable_value(
                                                            &mut obj.stairs.texture,
                                                            mode,
                                                            mode.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                    });
                                    if obj.stairs.texture != DetailTextureMode::None {
                                        ui.label("Relief:");
                                        if ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut obj.stairs.relief_depth_mm,
                                                    0.1..=3.0,
                                                )
                                                .step_by(0.05)
                                                .suffix(" mm"),
                                            )
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                    }
                                    ui.label("Step Count");
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut obj.stairs.step_count, 3..=20)
                                                .suffix(" steps"),
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    if ui
                                        .checkbox(&mut obj.stairs.solid_base, "Solid Masonry Base")
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    if ui
                                        .checkbox(&mut obj.stairs.side_rails, "Side Curbs / Rails")
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    if ui
                                        .checkbox(
                                            &mut obj.stairs.cut_upper_floor,
                                            "Cut opening in floor above",
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    let mut custom_h_on = obj.custom_height_mm.is_some();
                                    if ui
                                        .checkbox(&mut custom_h_on, "Custom Rise Height")
                                        .changed()
                                    {
                                        obj.custom_height_mm = if custom_h_on {
                                            Some(target_h)
                                        } else {
                                            None
                                        };
                                        obj_changed = true;
                                    }
                                    if let Some(ch) = &mut obj.custom_height_mm {
                                        if ui
                                            .add(
                                                egui::Slider::new(ch, 10.0..=140.0)
                                                    .step_by(0.5)
                                                    .suffix(" mm"),
                                            )
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                    }
                                    if let ShapeKind::Rectangle { min, max, .. } = &mut obj.kind {
                                        if ui.small_button("Reset 2×1 Footprint").clicked() {
                                            let cx = 0.5 * (min[0] + max[0]);
                                            let cy = 0.5 * (min[1] + max[1]);
                                            *min = [cx - 1.0, cy - 0.5];
                                            *max = [cx + 1.0, cy + 0.5];
                                            obj_changed = true;
                                        }
                                    }
                                });
                        } else if obj.is_ladder() {
                            let ld_accent = egui::Color32::from_rgb(186, 152, 114);
                            let ld_border = blend_rgb(list_pal.list_stroke, ld_accent, 0.34);
                            let ld_id = obj.id;
                            let target_h = connector_target_h;
                            egui::Frame::none()
                                .fill(list_pal.list_bg)
                                .stroke(egui::Stroke::new(1.0_f32, ld_border))
                                .rounding(egui::Rounding::same(5.0))
                                .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.colored_label(ld_accent, "🪜");
                                        ui.strong("Ladder (1×1)");
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui.small_button("Rotate 90°").clicked() {
                                                    if let ShapeKind::Rectangle {
                                                        rotation_rad, ..
                                                    } = &mut obj.kind
                                                    {
                                                        *rotation_rad += std::f32::consts::FRAC_PI_2;
                                                        obj_changed = true;
                                                    }
                                                }
                                            },
                                        );
                                    });
                                    ui.small(format!(
                                        "Connects Floor {} -> Floor {} (H: {:.1} mm)",
                                        obj.floor_level + 1,
                                        obj.floor_level + 2,
                                        target_h
                                    ));
                                    ui.horizontal(|ui| {
                                        ui.label("Material:");
                                        egui::ComboBox::from_id_salt(("ladder_mat", ld_id))
                                            .width(96.0)
                                            .selected_text(obj.ladder.material.label())
                                            .show_ui(ui, |ui| {
                                                for mat in ConnectorMaterial::ALL {
                                                    if ui
                                                        .selectable_value(
                                                            &mut obj.ladder.material,
                                                            mat,
                                                            mat.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                    });
                                    ui.label("Rungs");
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut obj.ladder.rung_count, 3..=18)
                                                .suffix(" rungs"),
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    ui.label("Rail Thickness (mm)");
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut obj.ladder.rail_thickness_mm,
                                                1.8..=7.5,
                                            )
                                            .step_by(0.1)
                                            .suffix(" mm"),
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    ui.label("Lean Angle (°)");
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut obj.ladder.lean_angle_deg,
                                                0.0..=25.0,
                                            )
                                            .step_by(1.0)
                                            .suffix("°"),
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    if ui
                                        .checkbox(
                                            &mut obj.ladder.cut_upper_floor,
                                            "Cut opening in floor above",
                                        )
                                        .changed()
                                    {
                                        obj_changed = true;
                                    }
                                    let mut custom_h_on = obj.custom_height_mm.is_some();
                                    if ui
                                        .checkbox(&mut custom_h_on, "Custom Climb Height")
                                        .changed()
                                    {
                                        obj.custom_height_mm = if custom_h_on {
                                            Some(target_h)
                                        } else {
                                            None
                                        };
                                        obj_changed = true;
                                    }
                                    if let Some(ch) = &mut obj.custom_height_mm {
                                        if ui
                                            .add(
                                                egui::Slider::new(ch, 10.0..=140.0)
                                                    .step_by(0.5)
                                                    .suffix(" mm"),
                                            )
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                    }
                                    if let ShapeKind::Rectangle { min, max, .. } = &mut obj.kind {
                                        if ui.small_button("Reset 1×1 Footprint").clicked() {
                                            let cx = 0.5 * (min[0] + max[0]);
                                            let cy = 0.5 * (min[1] + max[1]);
                                            *min = [cx - 0.5, cy - 0.5];
                                            *max = [cx + 0.5, cy + 0.5];
                                            obj_changed = true;
                                        }
                                    }
                                });
                        } else if obj.kind.is_enclosed() {
                            ui.label("Enclosed Interior Mode:");
                            ui.horizontal_wrapped(|ui| {
                                let modes: &[FillMode] = if obj.supports_roof() {
                                    &[
                                        FillMode::Hollow,
                                        FillMode::Filled,
                                        FillMode::Floor,
                                        FillMode::Rocks,
                                        FillMode::Roof,
                                    ]
                                } else {
                                    &[
                                        FillMode::Hollow,
                                        FillMode::Filled,
                                        FillMode::Floor,
                                        FillMode::Rocks,
                                    ]
                                };
                                for &fm in modes {
                                    let tip = match fm {
                                        FillMode::Hollow => {
                                            "Perimeter walls only, leaving the center open"
                                        }
                                        FillMode::Filled => {
                                            "Solid 3D volume with walls facing outward"
                                        }
                                        FillMode::Floor => {
                                            "Standalone textured floor slab (resize, rotate, or Subtract shapes to cut floor holes)"
                                        }
                                        FillMode::Rocks => {
                                            "Fill interior with clustered 3D rocks/boulders (yields to intersecting walls)"
                                        }
                                        FillMode::Roof => {
                                            "Converge into a 3D rooftop with shingles/stone/wood texture and optional stone struts"
                                        }
                                        _ => "",
                                    };
                                    if ui
                                        .selectable_value(&mut obj.fill_mode, fm, fm.label())
                                        .on_hover_text(tip)
                                        .changed()
                                    {
                                        if fm == FillMode::Floor && obj.floor.is_none() {
                                            obj.floor = Some(FloorConfig::default());
                                        }
                                        obj_changed = true;
                                    }
                                }
                            });

                            ui.add_space(8.0);
                            if obj.fill_mode == FillMode::Rocks {
                                let rocks_accent = egui::Color32::from_rgb(178, 170, 156);
                                let rocks_border =
                                    blend_rgb(list_pal.list_stroke, rocks_accent, 0.32);
                                let rock_id = obj.id;
                                egui::Frame::none()
                                    .fill(list_pal.list_bg)
                                    .stroke(egui::Stroke::new(1.0_f32, rocks_border))
                                    .rounding(egui::Rounding::same(5.0))
                                    .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                    .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.colored_label(rocks_accent, "◆");
                                            ui.strong("Rock Cluster");
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui
                                                        .small_button("Randomize")
                                                        .on_hover_text(
                                                            "Generate a fresh rock pile layout",
                                                        )
                                                        .clicked()
                                                    {
                                                        obj.rocks.seed = obj
                                                            .rocks
                                                            .seed
                                                            .wrapping_mul(1_664_525)
                                                            .wrapping_add(1_013_904_223)
                                                            % 100_000;
                                                        obj_changed = true;
                                                    }
                                                },
                                            );
                                        });
                                        egui::Grid::new(("rocks_grid", rock_id))
                                            .num_columns(4)
                                            .spacing([5.0, 3.0])
                                            .show(ui, |ui| {
                                                ui.label("Density:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.rocks.density,
                                                        )
                                                        .range(0.20..=1.0)
                                                        .speed(0.02),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Max H:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.rocks.max_height_mm,
                                                        )
                                                        .range(4.0..=80.0)
                                                        .speed(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.end_row();
                                                ui.label("Min R:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.rocks.min_size_mm,
                                                        )
                                                        .range(2.0..=20.0)
                                                        .speed(0.25)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    if obj.rocks.max_size_mm
                                                        < obj.rocks.min_size_mm + 0.5
                                                    {
                                                        obj.rocks.max_size_mm =
                                                            obj.rocks.min_size_mm + 0.5;
                                                    }
                                                    obj_changed = true;
                                                }
                                                ui.label("Max R:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.rocks.max_size_mm,
                                                        )
                                                        .range(4.0..=45.0)
                                                        .speed(0.25)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    if obj.rocks.max_size_mm
                                                        < obj.rocks.min_size_mm + 0.5
                                                    {
                                                        obj.rocks.min_size_mm =
                                                            (obj.rocks.max_size_mm - 0.5).max(2.0);
                                                    }
                                                    obj_changed = true;
                                                }
                                                ui.end_row();
                                                ui.label("Jagged:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.rocks.jaggedness,
                                                        )
                                                        .range(0.10..=1.0)
                                                        .speed(0.02),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Seed:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(&mut obj.rocks.seed)
                                                            .speed(1.0),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                            });
                                        ui.small(
                                            "Overlapping walls take priority and clear nearby rocks automatically.",
                                        );
                                    });
                            } else if obj.is_roof() {
                                let roof_accent = egui::Color32::from_rgb(208, 138, 102);
                                let roof_border = blend_rgb(list_pal.list_stroke, roof_accent, 0.38);
                                let roof_id = obj.id;
                                egui::Frame::none()
                                    .fill(list_pal.list_bg)
                                    .stroke(egui::Stroke::new(1.0_f32, roof_border))
                                    .rounding(egui::Rounding::same(5.0))
                                    .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                    .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.colored_label(roof_accent, "▲");
                                            ui.strong("Roof Structure");
                                        });
                                        if matches!(obj.kind, ShapeKind::Rectangle { .. }) {
                                            ui.horizontal(|ui| {
                                                ui.label("Style:");
                                                egui::ComboBox::from_id_salt((
                                                    "rect_roof_style",
                                                    roof_id,
                                                ))
                                                .width(105.0)
                                                .selected_text(obj.roof.rect_style.label())
                                                .show_ui(ui, |ui| {
                                                    for st in RectRoofStyle::ALL {
                                                        if ui
                                                            .selectable_value(
                                                                &mut obj.roof.rect_style,
                                                                st,
                                                                st.label(),
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                    }
                                                });
                                                if obj.roof.rect_style != RectRoofStyle::Pyramidal {
                                                    if ui
                                                        .small_button(format!(
                                                            "↻ {}°",
                                                            (obj.roof.orientation % 4) as u16 * 90
                                                        ))
                                                        .on_hover_text(
                                                            "Rotate ridge / shed slope direction by 90°",
                                                        )
                                                        .clicked()
                                                    {
                                                        obj.roof.orientation =
                                                            (obj.roof.orientation + 1) % 4;
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                        } else {
                                            ui.horizontal(|ui| {
                                                ui.label("Style:");
                                                egui::ComboBox::from_id_salt((
                                                    "poly_roof_style",
                                                    roof_id,
                                                ))
                                                .width(126.0)
                                                .selected_text(obj.roof.poly_style.label())
                                                .show_ui(ui, |ui| {
                                                    for st in PolyRoofStyle::ALL {
                                                        if ui
                                                            .selectable_value(
                                                                &mut obj.roof.poly_style,
                                                                st,
                                                                st.label(),
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                    }
                                                });
                                            });
                                        }
                                        ui.horizontal(|ui| {
                                            ui.label("Roof Texture:");
                                            egui::ComboBox::from_id_salt((
                                                "roof_tex_combo",
                                                roof_id,
                                            ))
                                            .width(118.0)
                                            .selected_text(obj.roof.texture.label())
                                            .show_ui(ui, |ui| {
                                                for rt in RoofTexture::ALL {
                                                    if ui
                                                        .selectable_value(
                                                            &mut obj.roof.texture,
                                                            rt,
                                                            rt.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                        });
                                        egui::Grid::new(("roof_grid", roof_id))
                                            .num_columns(4)
                                            .spacing([5.0, 3.0])
                                            .show(ui, |ui| {
                                                ui.label("Roof H:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.roof.roof_height_mm,
                                                        )
                                                        .range(4.0..=crate::model::MAX_ROOF_HEIGHT_MM)
                                                        .speed(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Eave H:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.roof.eave_height_mm,
                                                        )
                                                        .range(0.8..=crate::model::MAX_ROOF_EAVE_HEIGHT_MM)
                                                        .speed(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.end_row();
                                                ui.label("Relief:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.roof.relief_depth_mm,
                                                        )
                                                        .range(0.0..=3.0)
                                                        .speed(0.05)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Tile:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.roof.tile_size_in,
                                                        )
                                                        .range(0.25..=4.0)
                                                        .speed(0.05)
                                                        .suffix("\""),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.end_row();
                                                ui.label("Wall T:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.roof.wall_thickness_mm,
                                                        )
                                                        .range(1.2..=12.0)
                                                        .speed(0.1)
                                                        .suffix(" mm"),
                                                    )
                                                    .on_hover_text(
                                                        "Inward wall & roof shell thickness (hollows out the roof to save 3D printing filament)",
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                            });
                                        if ui
                                            .checkbox(
                                                &mut obj.roof.stone_struts,
                                                "Stone Struts Along Roof Lines",
                                            )
                                            .on_hover_text(
                                                "Add carved stone coping blocks along hip, ridge, and gable strut lines",
                                            )
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                        if obj.roof.stone_struts {
                                            if ui
                                                .checkbox(
                                                    &mut obj.roof.dormer_stone_struts,
                                                    "Stone Accents on Dormer Edges",
                                                )
                                                .on_hover_text(
                                                    "Add matching carved stone accent blocks around dormer gable rakes, valleys, and corners",
                                                )
                                                .changed()
                                            {
                                                obj_changed = true;
                                            }
                                            ui.horizontal(|ui| {
                                                ui.label("Strut W:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(
                                                            &mut obj.roof.strut_width_mm,
                                                        )
                                                        .range(1.6..=10.0)
                                                        .speed(0.2)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                if matches!(
                                                    obj.kind,
                                                    ShapeKind::Circle { .. }
                                                        | ShapeKind::FreehandSquiggle { .. }
                                                ) {
                                                    ui.label("Ribs:");
                                                    if ui
                                                        .add(
                                                            egui::DragValue::new(
                                                                &mut obj.roof.circle_strut_count,
                                                            )
                                                            .range(4..=16)
                                                            .speed(0.25),
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                        }
                                    });
                            } else if obj.fill_mode == FillMode::Floor {
                                if obj.floor.is_none() {
                                    obj.floor = Some(FloorConfig::default());
                                }
                                let sq_in = self.scene.grid.square_size_in;
                                let floor_id = obj.id;
                                let floor_border = blend_rgb(
                                    list_pal.list_stroke,
                                    egui::Color32::from_rgb(175, 190, 210),
                                    0.25,
                                );
                                egui::Frame::none()
                                    .fill(list_pal.list_bg)
                                    .stroke(egui::Stroke::new(1.0_f32, floor_border))
                                    .rounding(egui::Rounding::same(5.0))
                                    .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                    .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                    .show(ui, |ui| {
                                        ui.strong("Floor Slab");
                                        if let Some(floor) = &mut obj.floor {
                                            if show_floor_config_controls(
                                                ui,
                                                floor,
                                                floor_id,
                                                sq_in,
                                                self.scene.grid.grid_type,
                                            ) {
                                                obj_changed = true;
                                            }
                                        }
                                        ui.small("Tip: Shift+select another shape and click Subtract to cut custom floor holes, or place Stairs/Ladder below.");
                                    });
                            }
                        } else {
                            let can_close = match &obj.kind {
                                ShapeKind::StraightPolyline { points, .. }
                                | ShapeKind::FreehandSquiggle { points, .. } => points.len() >= 3,
                                _ => false,
                            };
                            if can_close && ui.button("Close Shape (Enable Hollow/Filled)").clicked() {
                                match &mut obj.kind {
                                    ShapeKind::StraightPolyline { closed, .. }
                                    | ShapeKind::FreehandSquiggle { closed, .. } => {
                                        *closed = true;
                                        obj_changed = true;
                                    }
                                    _ => {}
                                }
                            } else {
                                ui.small("Open path — extrudes as a vertical wall.");
                            }
                        }

                        // Shape geometry parameters sub-menu when applicable
                        let has_shape_controls = match &obj.kind {
                            ShapeKind::Circle { .. }
                            | ShapeKind::Rectangle { .. }
                            | ShapeKind::Polygon { regular_info: Some(_), .. }
                            | ShapeKind::FreehandSquiggle { .. } => true,
                            ShapeKind::StraightPolyline { points, .. } => points.len() >= 3,
                            ShapeKind::Polygon { regular_info: None, .. } => false,
                        };
                        if has_shape_controls {
                            submenu_card(
                                ui,
                                ("obj_shape_geo", obj.id),
                                "Shape Geometry",
                                None,
                                false,
                                &list_pal,
                                |ui| match &mut obj.kind {
                                    ShapeKind::FreehandSquiggle {
                                        points,
                                        closed,
                                        smooth_passes,
                                        snap_points,
                                    } => {
                                        ui.label("Freehand Curve Smoothing");
                                        if ui
                                            .add(egui::Slider::new(smooth_passes, 0..=4).suffix(" passes"))
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                        if ui
                                            .checkbox(snap_points, "Snap control points to grid")
                                            .changed()
                                        {
                                            if *snap_points && snap > 0.0 {
                                                for p in points.iter_mut() {
                                                    *p = snap_point_for_grid(
                                                        glam::Vec2::from_array(*p),
                                                        &self.scene.grid,
                                                    )
                                                    .to_array();
                                                }
                                            }
                                            obj_changed = true;
                                        }
                                        if points.len() >= 3 && ui.checkbox(closed, "Closed Loop").changed() {
                                            obj_changed = true;
                                        }
                                    }
                                    ShapeKind::StraightPolyline { points, closed } => {
                                        if points.len() >= 3 && ui.checkbox(closed, "Closed Loop").changed() {
                                            obj_changed = true;
                                        }
                                    }
                                    ShapeKind::Rectangle { rotation_rad, .. } => {
                                        ui.label("Rotation (°)");
                                        let mut deg = rotation_rad.to_degrees();
                                        ui.horizontal(|ui| {
                                            if ui
                                                .add(
                                                    egui::Slider::new(&mut deg, -180.0..=180.0)
                                                        .step_by(1.0)
                                                        .suffix("°"),
                                                )
                                                .changed()
                                            {
                                                *rotation_rad = deg.to_radians();
                                                obj_changed = true;
                                            }
                                            if rotation_rad.abs() > 1e-4
                                                && ui.small_button("Reset").clicked()
                                            {
                                                *rotation_rad = 0.0;
                                                obj_changed = true;
                                            }
                                        });
                                    }
                                    ShapeKind::Circle {
                                        radius, segments, ..
                                    } => {
                                        ui.label("Circle Radius (squares)");
                                        if ui
                                            .add(egui::Slider::new(radius, 0.25..=12.0).step_by(0.25))
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                        ui.label("Circle Smoothness");
                                        if ui
                                            .add(egui::Slider::new(segments, 12..=64).suffix(" seg"))
                                            .changed()
                                        {
                                            obj_changed = true;
                                        }
                                    }
                                    ShapeKind::Polygon {
                                        points,
                                        regular_info: Some(info),
                                        ..
                                    } => {
                                        ui.label("Polygon Sides");
                                        let mut changed_poly = false;
                                        if ui
                                            .add(egui::Slider::new(&mut info.sides, 3..=12).suffix(" sides"))
                                            .changed()
                                        {
                                            changed_poly = true;
                                        }
                                        ui.label("Radius (squares)");
                                        if ui
                                            .add(egui::Slider::new(&mut info.radius, 0.25..=12.0).step_by(0.25))
                                            .changed()
                                        {
                                            changed_poly = true;
                                        }
                                        ui.label("Rotation (°)");
                                        let mut deg = info.rotation_rad.to_degrees();
                                        if ui
                                            .add(egui::Slider::new(&mut deg, -180.0..=180.0).step_by(1.0).suffix("°"))
                                            .changed()
                                        {
                                            info.rotation_rad = deg.to_radians();
                                            changed_poly = true;
                                        }
                                        if changed_poly {
                                            *points = info.compute_points();
                                            obj_changed = true;
                                        }
                                    }
                                    _ => {}
                                },
                            );
                        }

                        if !obj.is_rocks() && !obj.is_standalone_floor() && !obj.is_connector() {
                            if !obj.is_roof() {
                                // 1. Wall Dimensions Sub-Menu
                            let dims_badge = if global_ov.thickness && global_ov.height {
                                ("Locked Global", lock_col)
                            } else if (!global_ov.thickness && obj.custom_thickness_mm.is_some())
                                || (!global_ov.height && obj.custom_height_mm.is_some())
                            {
                                ("Custom", custom_col)
                            } else if global_ov.thickness || global_ov.height {
                                ("Partial Lock", lock_col)
                            } else {
                                ("Global", muted_col)
                            };
                            submenu_card(
                                ui,
                                ("obj_dims_menu", obj.id),
                                "Wall Dimensions",
                                Some(dims_badge),
                                true,
                                &list_pal,
                                |ui| {
                                    if global_ov.thickness {
                                        ui.small(format!(
                                            "Thickness: {:.2} mm (Controlled globally)",
                                            global_wall.thickness_mm
                                        ));
                                    } else {
                                        let mut use_global_t = obj.custom_thickness_mm.is_none();
                                        if ui.checkbox(&mut use_global_t, "Use Global Thickness").changed() {
                                            obj.custom_thickness_mm = if use_global_t {
                                                None
                                            } else {
                                                Some(global_wall.thickness_mm)
                                            };
                                            obj_changed = true;
                                        }
                                        if let Some(t) = &mut obj.custom_thickness_mm {
                                            if ui
                                                .add(
                                                    egui::Slider::new(t, 1.5..=25.0)
                                                        .step_by(0.25)
                                                        .suffix(" mm"),
                                                )
                                                .changed()
                                            {
                                                obj_changed = true;
                                            }
                                        }
                                    }

                                    ui.add_space(4.0);
                                    if global_ov.height {
                                        ui.small(format!(
                                            "Height: {:.1} mm (Controlled globally)",
                                            global_wall.height_mm
                                        ));
                                    } else {
                                        let mut use_global_h = obj.custom_height_mm.is_none();
                                        if ui.checkbox(&mut use_global_h, "Use Global Height").changed() {
                                            obj.custom_height_mm = if use_global_h {
                                                None
                                            } else {
                                                Some(global_wall.height_mm)
                                            };
                                            obj_changed = true;
                                        }
                                        if let Some(h) = &mut obj.custom_height_mm {
                                            if ui
                                                .add(
                                                    egui::Slider::new(h, 5.0..=150.0)
                                                        .step_by(0.5)
                                                        .suffix(" mm"),
                                                )
                                                .changed()
                                            {
                                                obj_changed = true;
                                            }
                                        }
                                    }
                                },
                            );

                            // 2. Top Style Sub-Menu
                            let top_badge = if global_ov.top_style {
                                ("Locked Global", lock_col)
                            } else if obj.custom_top_style.is_some()
                                || obj.overrides.top_params.is_some()
                            {
                                ("Custom", custom_col)
                            } else {
                                ("Global", muted_col)
                            };
                            submenu_card(
                                ui,
                                ("obj_top_menu", obj.id),
                                "Top Style",
                                Some(top_badge),
                                false,
                                &list_pal,
                                |ui| {
                                    if global_ov.top_style {
                                        ui.small(format!(
                                            "Top Style: {} (Controlled globally)",
                                            global_wall.top_style.label()
                                        ));
                                    } else {
                                        let mut use_global_top = obj.custom_top_style.is_none()
                                            && obj.overrides.top_params.is_none();
                                        if ui
                                            .checkbox(&mut use_global_top, "Use Global Top Style")
                                            .changed()
                                        {
                                            if use_global_top {
                                                obj.custom_top_style = None;
                                                obj.overrides.top_params = None;
                                            } else {
                                                obj.custom_top_style = Some(global_wall.top_style);
                                                obj.overrides.top_params =
                                                    Some(TopParamsOverride::from_wall(&global_wall));
                                            }
                                            obj_changed = true;
                                        }
                                        if !use_global_top {
                                            let allow_domed = obj.kind.is_enclosed()
                                                && obj.fill_mode == FillMode::Filled;
                                            let mut cur_ts = obj
                                                .custom_top_style
                                                .unwrap_or(global_wall.top_style);
                                            ui.horizontal_wrapped(|ui| {
                                                for ts in TopStyle::ALL {
                                                    if ts == TopStyle::Domed && !allow_domed {
                                                        continue;
                                                    }
                                                    if ui
                                                        .selectable_value(
                                                            &mut cur_ts,
                                                            ts,
                                                            ts.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        obj.custom_top_style = Some(cur_ts);
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                            let tp = obj
                                                .overrides
                                                .top_params
                                                .get_or_insert_with(|| {
                                                    TopParamsOverride::from_wall(&global_wall)
                                                });
                                            if cur_ts == TopStyle::Jagged {
                                                ui.label("Jagged Amplitude (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.jagged_amplitude_mm,
                                                            1.0..=25.0,
                                                        )
                                                        .step_by(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Jagged Frequency");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.jagged_frequency,
                                                            0.25..=3.0,
                                                        )
                                                        .step_by(0.05),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                            } else if cur_ts == TopStyle::Castellation {
                                                ui.label("Merlon Height (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.castellation_height_mm,
                                                            2.0..=25.0,
                                                        )
                                                        .step_by(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Tooth Width (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.castellation_tooth_mm,
                                                            3.0..=30.0,
                                                        )
                                                        .step_by(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Gap Width (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.castellation_gap_mm,
                                                            2.0..=25.0,
                                                        )
                                                        .step_by(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                            } else if cur_ts == TopStyle::Railing {
                                                ui.label("Railing Material");
                                                ui.horizontal_wrapped(|ui| {
                                                    for rm in RailingMaterial::ALL {
                                                        if ui
                                                            .selectable_value(
                                                                &mut tp.railing_material,
                                                                rm,
                                                                rm.label(),
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                    }
                                                });
                                                ui.label("Railing Height (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.railing_height_mm,
                                                            4.0..=30.0,
                                                        )
                                                        .step_by(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Slat Width (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.railing_slat_width_mm,
                                                            1.2..=10.0,
                                                        )
                                                        .step_by(0.2)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Slat Gap (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.railing_slat_gap_mm,
                                                            1.5..=20.0,
                                                        )
                                                        .step_by(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Handrail Height (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.railing_rail_height_mm,
                                                            1.2..=8.0,
                                                        )
                                                        .step_by(0.2)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                            } else if cur_ts == TopStyle::Domed && allow_domed {
                                                ui.label("Dome Height (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.dome_height_mm,
                                                            2.0..=50.0,
                                                        )
                                                        .step_by(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Dome Roundness");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut tp.dome_roundness,
                                                            0.25..=1.2,
                                                        )
                                                        .step_by(0.05),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                            }
                                        }
                                    }
                                },
                            );
                            }

                            // 3. Surface Relief Texture Sub-Menu
                            let rel_badge = if global_ov.relief {
                                ("Locked Global", lock_col)
                            } else if obj.overrides.relief.is_some() {
                                ("Custom", custom_col)
                            } else {
                                ("Global", muted_col)
                            };
                            let obj_id_rel = obj.id;
                            submenu_card(
                                ui,
                                ("obj_relief_menu", obj_id_rel),
                                "Surface Relief Texture",
                                Some(rel_badge),
                                false,
                                &list_pal,
                                |ui| {
                                    if global_ov.relief {
                                        ui.small(format!(
                                            "Surface Relief: {} (Controlled globally)",
                                            global_tex.preset.label()
                                        ));
                                    } else {
                                        let mut use_global_rel = obj.overrides.relief.is_none();
                                        if ui
                                            .checkbox(
                                                &mut use_global_rel,
                                                "Use Global Surface Relief",
                                            )
                                            .changed()
                                        {
                                            obj.overrides.relief = if use_global_rel {
                                                None
                                            } else {
                                                Some(SurfaceReliefOverride::from_texture(
                                                    &global_tex,
                                                ))
                                            };
                                            obj_changed = true;
                                        }
                                        if let Some(rel) = &mut obj.overrides.relief {
                                            let preset_lbl = match rel.preset {
                                                PresetTexture::Custom => global_tex
                                                    .custom_name
                                                    .clone()
                                                    .unwrap_or_else(|| "Custom Image".into()),
                                                p => p.label().to_string(),
                                            };
                                            egui::ComboBox::from_id_salt((
                                                "obj_relief_preset",
                                                obj_id_rel,
                                            ))
                                            .selected_text(preset_lbl)
                                            .show_ui(ui, |ui| {
                                                for p in PresetTexture::BUILTIN {
                                                    if ui
                                                        .selectable_value(
                                                            &mut rel.preset,
                                                            p,
                                                            p.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                }
                                                if has_custom_hm {
                                                    let clbl = global_tex
                                                        .custom_name
                                                        .as_deref()
                                                        .unwrap_or("Custom Image");
                                                    if ui
                                                        .selectable_value(
                                                            &mut rel.preset,
                                                            PresetTexture::Custom,
                                                            clbl,
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                }
                                            });
                                            if rel.preset != PresetTexture::None {
                                                ui.label("Relief Depth (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut rel.relief_depth_mm,
                                                            0.0..=4.0,
                                                        )
                                                        .step_by(0.05)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Tile Repeat Size (in)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut rel.tile_size_in,
                                                            0.25..=4.0,
                                                        )
                                                        .step_by(0.05)
                                                        .suffix("\""),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Contrast");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut rel.contrast,
                                                            0.4..=2.5,
                                                        )
                                                        .step_by(0.05),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Blur Passes");
                                                if ui
                                                    .add(egui::Slider::new(
                                                        &mut rel.blur_passes,
                                                        0..=3,
                                                    ))
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.horizontal(|ui| {
                                                    if ui
                                                        .checkbox(&mut rel.invert, "Invert")
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                    if ui
                                                        .checkbox(
                                                            &mut rel.texture_top,
                                                            "Texture Top",
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                });
                                            }
                                        }
                                    }
                                },
                            );

                            // 4. Grime & Weathering Sub-Menu
                            let grime_badge = if global_ov.grime {
                                ("Locked Global", lock_col)
                            } else if obj.overrides.grime.is_some() {
                                ("Custom", custom_col)
                            } else {
                                ("Global", muted_col)
                            };
                            submenu_card(
                                ui,
                                ("obj_grime_menu", obj.id),
                                "Grime & Weathering",
                                Some(grime_badge),
                                false,
                                &list_pal,
                                |ui| {
                                    if global_ov.grime {
                                        ui.small("Grime & Weathering: Controlled globally");
                                    } else {
                                        let mut use_global_grime = obj.overrides.grime.is_none();
                                        if ui
                                            .checkbox(&mut use_global_grime, "Use Global Grime")
                                            .changed()
                                        {
                                            obj.overrides.grime = if use_global_grime {
                                                None
                                            } else {
                                                Some(GrimeOverride::from_texture(&global_tex))
                                            };
                                            obj_changed = true;
                                        }
                                        if let Some(gr) = &mut obj.overrides.grime {
                                            if ui
                                                .checkbox(
                                                    &mut gr.enabled,
                                                    "Organic Grime & Variation",
                                                )
                                                .changed()
                                            {
                                                obj_changed = true;
                                            }
                                            if gr.enabled {
                                                ui.label("Grime Depth (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut gr.depth_mm,
                                                            0.0..=3.0,
                                                        )
                                                        .step_by(0.05)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Feature Scale (mm)");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut gr.scale_mm,
                                                            4.0..=60.0,
                                                        )
                                                        .step_by(0.5)
                                                        .suffix(" mm"),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Roughness & Pitting");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut gr.roughness,
                                                            0.0..=1.0,
                                                        )
                                                        .step_by(0.05),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Base Pattern Wear");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(&mut gr.wear, 0.0..=1.0)
                                                            .step_by(0.05),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.label("Base Grime Buildup");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut gr.base_buildup,
                                                            0.0..=1.0,
                                                        )
                                                        .step_by(0.05),
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                                ui.horizontal(|ui| {
                                                    ui.label("Seed:");
                                                    if ui
                                                        .add(
                                                            egui::DragValue::new(&mut gr.seed)
                                                                .speed(1.0),
                                                        )
                                                        .changed()
                                                    {
                                                        obj_changed = true;
                                                    }
                                                    if ui.button("Randomize").clicked() {
                                                        gr.seed = gr
                                                            .seed
                                                            .wrapping_mul(1_664_525)
                                                            .wrapping_add(1_013_904_223)
                                                            % 100_000;
                                                        obj_changed = true;
                                                    }
                                                });
                                            }
                                        }
                                    }
                                },
                            );
                        }

                        if obj.supports_doors() {
                            let door_accent = list_pal.door_marker_selected;
                            let door_border = blend_rgb(list_pal.list_stroke, door_accent, 0.35);
                            let doors_badge = if global_ov.doors {
                                Some(("Locked Global", lock_col))
                            } else if !obj.doors.is_empty() {
                                Some(("Openings", door_accent))
                            } else if obj.overrides.doors.is_some() {
                                Some(("Custom", custom_col))
                            } else {
                                None
                            };
                            let obj_id_doors = obj.id;
                            submenu_card(
                                ui,
                                ("obj_doors_menu", obj_id_doors),
                                &format!("Doors ({})", obj.doors.len()),
                                doors_badge,
                                !obj.doors.is_empty(),
                                &list_pal,
                                |ui| {
                                    if global_ov.doors {
                                        ui.small(format!(
                                            "Door Frame: {} (Controlled globally)",
                                            global_wall.door_frame_style.short_label()
                                        ));
                                    } else {
                                        let mut use_global_doors = obj.overrides.doors.is_none();
                                        if ui
                                            .checkbox(
                                                &mut use_global_doors,
                                                "Use Global Door Settings",
                                            )
                                            .changed()
                                        {
                                            obj.overrides.doors = if use_global_doors {
                                                None
                                            } else {
                                                Some(DoorSettingsOverride::from_wall(&global_wall))
                                            };
                                            obj_changed = true;
                                        }
                                        if let Some(d_ov) = &mut obj.overrides.doors {
                                            ui.horizontal_wrapped(|ui| {
                                                ui.label("Default Frame:");
                                                egui::ComboBox::from_id_salt((
                                                    "obj_door_frame_default",
                                                    obj_id_doors,
                                                ))
                                                .width(120.0)
                                                .selected_text(d_ov.frame_style.short_label())
                                                .show_ui(ui, |ui| {
                                                    for style in DoorFrameStyle::ALL {
                                                        if ui
                                                            .selectable_value(
                                                                &mut d_ov.frame_style,
                                                                style,
                                                                style.label(),
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                    }
                                                });
                                                if d_ov.frame_style != DoorFrameStyle::None
                                                    && ui
                                                        .checkbox(&mut d_ov.lintel, "Beam/Arch")
                                                        .on_hover_text(d_ov.frame_style.lintel_label())
                                                        .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                            });
                                        }
                                    }

                                    if obj.doors.is_empty() {
                                        ui.small(
                                            "Use the Door tool (D) and click a wall in 2D to add a doorway break.",
                                        );
                                    } else {
                                        let obj_default_frame = if global_ov.doors {
                                            global_wall.door_frame_style
                                        } else {
                                            obj.overrides
                                                .doors
                                                .map(|o| o.frame_style)
                                                .unwrap_or(global_wall.door_frame_style)
                                        };
                                        let obj_default_lintel = if global_ov.doors {
                                            global_wall.door_frame_lintel
                                        } else {
                                            obj.overrides
                                                .doors
                                                .map(|o| o.lintel)
                                                .unwrap_or(global_wall.door_frame_lintel)
                                        };
                                        let mut del_door_idx: Option<usize> = None;
                                        for (di, door) in obj.doors.iter_mut().enumerate() {
                                            egui::Frame::none()
                                                .fill(list_pal.list_bg)
                                                .stroke(egui::Stroke::new(1.0_f32, door_border))
                                                .rounding(egui::Rounding::same(5.0))
                                                .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                                .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.colored_label(
                                                            door_accent,
                                                            egui::RichText::new(format!(
                                                                "D{}",
                                                                di + 1
                                                            ))
                                                            .strong(),
                                                        );
                                                        ui.small(format!(
                                                            "{:.2}\" · {:.0}% ({:.1} mm)",
                                                            door.width_squares * sq_in,
                                                            door.height_pct,
                                                            crate::mesh_gen::door_opening_top_z(
                                                                door.height_pct,
                                                                obj_eff_h
                                                            ),
                                                        ));
                                                        let _ = sq_mm;
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                if ui
                                                                    .small_button("×")
                                                                    .on_hover_text("Remove doorway")
                                                                    .clicked()
                                                                {
                                                                    del_door_idx = Some(di);
                                                                }
                                                            },
                                                        );
                                                    });
                                                    egui::Grid::new(("door_grid", door.id))
                                                        .num_columns(4)
                                                        .spacing([5.0, 3.0])
                                                        .show(ui, |ui| {
                                                            ui.label("Width:");
                                                            if ui
                                                                .add(
                                                                    egui::DragValue::new(
                                                                        &mut door.width_squares,
                                                                    )
                                                                    .range(0.25..=4.0)
                                                                    .speed(0.05)
                                                                    .suffix(" sq"),
                                                                )
                                                                .changed()
                                                            {
                                                                obj_changed = true;
                                                            }
                                                            ui.label("Pos:");
                                                            let mut pos_pct = door.t * 100.0;
                                                            if ui
                                                                .add(
                                                                    egui::DragValue::new(
                                                                        &mut pos_pct,
                                                                    )
                                                                    .range(0.0..=100.0)
                                                                    .speed(0.5)
                                                                    .fixed_decimals(0)
                                                                    .suffix("%"),
                                                                )
                                                                .changed()
                                                            {
                                                                door.t = (pos_pct / 100.0)
                                                                    .clamp(0.0, 1.0);
                                                                obj_changed = true;
                                                            }
                                                        });
                                                    ui.horizontal(|ui| {
                                                        ui.label("Height:");
                                                        if ui
                                                            .add(
                                                                egui::Slider::new(
                                                                    &mut door.height_pct,
                                                                    20.0..=100.0,
                                                                )
                                                                .step_by(1.0)
                                                                .max_decimals(0)
                                                                .suffix("%"),
                                                            )
                                                            .on_hover_text(
                                                                "Door opening height (20–100% of wall height), locked to the floor",
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                    });
                                                    if !global_ov.doors {
                                                        let frame_lbl = match door.custom_frame {
                                                            None => format!(
                                                                "Default ({})",
                                                                obj_default_frame.short_label()
                                                            ),
                                                            Some(s) => s.short_label().to_string(),
                                                        };
                                                        ui.horizontal_wrapped(|ui| {
                                                            ui.label("Frame:");
                                                            egui::ComboBox::from_id_salt((
                                                                "door_frame_combo",
                                                                door.id,
                                                            ))
                                                            .width(112.0)
                                                            .selected_text(frame_lbl)
                                                            .show_ui(ui, |ui| {
                                                                if ui
                                                                    .selectable_value(
                                                                        &mut door.custom_frame,
                                                                        None,
                                                                        format!(
                                                                            "Default ({})",
                                                                            obj_default_frame
                                                                                .short_label()
                                                                        ),
                                                                    )
                                                                    .changed()
                                                                {
                                                                    door.custom_lintel = None;
                                                                    obj_changed = true;
                                                                }
                                                                for style in DoorFrameStyle::ALL {
                                                                    if ui
                                                                        .selectable_value(
                                                                            &mut door.custom_frame,
                                                                            Some(style),
                                                                            style.label(),
                                                                        )
                                                                        .changed()
                                                                    {
                                                                        obj_changed = true;
                                                                    }
                                                                }
                                                            });
                                                            let eff_frame = door
                                                                .custom_frame
                                                                .unwrap_or(obj_default_frame);
                                                            if eff_frame != DoorFrameStyle::None {
                                                                let mut lintel_val = door
                                                                    .custom_lintel
                                                                    .unwrap_or(obj_default_lintel);
                                                                if ui
                                                                    .checkbox(
                                                                        &mut lintel_val,
                                                                        "Beam/Arch",
                                                                    )
                                                                    .on_hover_text(
                                                                        eff_frame.lintel_label(),
                                                                    )
                                                                    .changed()
                                                                {
                                                                    door.custom_lintel =
                                                                        Some(lintel_val);
                                                                    obj_changed = true;
                                                                }
                                                            }
                                                        });
                                                        let eff_frame = door
                                                            .custom_frame
                                                            .unwrap_or(obj_default_frame);
                                                        if eff_frame != DoorFrameStyle::None {
                                                            ui.horizontal(|ui| {
                                                                let tex_lbl = match door.custom_texture {
                                                                    None => format!(
                                                                        "Default ({})",
                                                                        global_wall
                                                                            .door_frame_texture
                                                                            .short_label()
                                                                    ),
                                                                    Some(m) => {
                                                                        m.short_label().to_string()
                                                                    }
                                                                };
                                                                ui.label("Tex:");
                                                                egui::ComboBox::from_id_salt((
                                                                    "door_tex_combo",
                                                                    door.id,
                                                                ))
                                                                .width(120.0)
                                                                .selected_text(tex_lbl)
                                                                .show_ui(ui, |ui| {
                                                                    if ui
                                                                        .selectable_value(
                                                                            &mut door.custom_texture,
                                                                            None,
                                                                            format!(
                                                                                "Default ({})",
                                                                                global_wall
                                                                                    .door_frame_texture
                                                                                    .short_label()
                                                                            ),
                                                                        )
                                                                        .changed()
                                                                    {
                                                                        obj_changed = true;
                                                                    }
                                                                    for mode in
                                                                        DetailTextureMode::ALL
                                                                    {
                                                                        if ui
                                                                            .selectable_value(
                                                                                &mut door
                                                                                    .custom_texture,
                                                                                Some(mode),
                                                                                mode.label(),
                                                                            )
                                                                            .changed()
                                                                        {
                                                                            obj_changed = true;
                                                                        }
                                                                    }
                                                                });
                                                            });
                                                        }
                                                    }
                                                });
                                        }
                                        if let Some(di) = del_door_idx {
                                            obj.doors.remove(di);
                                            obj_changed = true;
                                        }
                                    }
                                },
                            );
                        } else if !obj.doors.is_empty() {
                            ui.add_space(6.0);
                            ui.small(
                                "Doors are disabled on Filled shapes; switch to Hollow to re-enable.",
                            );
                        }

                        if obj.supports_windows() {
                            let win_accent = egui::Color32::from_rgb(110, 212, 248);
                            let win_border = blend_rgb(list_pal.list_stroke, win_accent, 0.35);
                            let wins_badge = if global_ov.windows {
                                Some(("Locked Global", lock_col))
                            } else if !obj.windows.is_empty() {
                                Some(("Openings", win_accent))
                            } else if obj.overrides.windows.is_some() {
                                Some(("Custom", custom_col))
                            } else {
                                None
                            };
                            let obj_id_wins = obj.id;
                            submenu_card(
                                ui,
                                ("obj_windows_menu", obj_id_wins),
                                &format!("Windows ({})", obj.windows.len()),
                                wins_badge,
                                !obj.windows.is_empty(),
                                &list_pal,
                                |ui| {
                                    if global_ov.windows {
                                        ui.small(format!(
                                            "Window Style: {} · {} · Suppress {:.0}% (Controlled globally)",
                                            global_wall.window_frame_style.short_label(),
                                            global_wall.window_shape.short_label(),
                                            global_wall.window_texture_suppression_pct
                                        ));
                                    } else {
                                        let mut use_global_win = obj.overrides.windows.is_none();
                                        if ui
                                            .checkbox(
                                                &mut use_global_win,
                                                "Use Global Window Settings",
                                            )
                                            .changed()
                                        {
                                            obj.overrides.windows = if use_global_win {
                                                None
                                            } else {
                                                Some(WindowSettingsOverride::from_wall(
                                                    &global_wall,
                                                ))
                                            };
                                            obj_changed = true;
                                        }
                                        if let Some(w_ov) = &mut obj.overrides.windows {
                                            ui.horizontal(|ui| {
                                                ui.label("Default Frame:");
                                                egui::ComboBox::from_id_salt((
                                                    "obj_win_frame_default",
                                                    obj_id_wins,
                                                ))
                                                .width(114.0)
                                                .selected_text(w_ov.frame_style.short_label())
                                                .show_ui(ui, |ui| {
                                                    for style in WindowFrameStyle::ALL {
                                                        if ui
                                                            .selectable_value(
                                                                &mut w_ov.frame_style,
                                                                style,
                                                                style.label(),
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                    }
                                                });
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Default Shape:");
                                                egui::ComboBox::from_id_salt((
                                                    "obj_win_shape_default",
                                                    obj_id_wins,
                                                ))
                                                .width(114.0)
                                                .selected_text(w_ov.shape.short_label())
                                                .show_ui(ui, |ui| {
                                                    for sh in WindowShape::ALL {
                                                        if ui
                                                            .selectable_value(
                                                                &mut w_ov.shape,
                                                                sh,
                                                                sh.label(),
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                    }
                                                });
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Suppression:");
                                                if ui
                                                    .add(
                                                        egui::Slider::new(
                                                            &mut w_ov.texture_suppression_pct,
                                                            0.0..=100.0,
                                                        )
                                                        .step_by(1.0)
                                                        .max_decimals(0)
                                                        .suffix("%"),
                                                    )
                                                    .on_hover_text(
                                                        "0% lets texture extend right to window edges; 100% flattens behind frames",
                                                    )
                                                    .changed()
                                                {
                                                    obj_changed = true;
                                                }
                                            });
                                        }
                                    }

                                    if obj.is_roof() {
                                        ui.small(
                                            "Dormer windows align with the 2D perimeter and open into the hollow roof interior.",
                                        );
                                    }
                                    if obj.windows.is_empty() {
                                        ui.small(
                                            "Use the Window tool (W) and click a wall in 2D to add a window cutout.",
                                        );
                                    } else {
                                        let obj_default_win = if global_ov.windows {
                                            global_wall.window_frame_style
                                        } else {
                                            obj.overrides
                                                .windows
                                                .map(|o| o.frame_style)
                                                .unwrap_or(global_wall.window_frame_style)
                                        };
                                        let obj_default_shape = if global_ov.windows {
                                            global_wall.window_shape
                                        } else {
                                            obj.overrides
                                                .windows
                                                .map(|o| o.shape)
                                                .unwrap_or(global_wall.window_shape)
                                        };
                                        let mut del_win_idx: Option<usize> = None;
                                        for (wi, win) in obj.windows.iter_mut().enumerate() {
                                            egui::Frame::none()
                                                .fill(list_pal.list_bg)
                                                .stroke(egui::Stroke::new(1.0_f32, win_border))
                                                .rounding(egui::Rounding::same(5.0))
                                                .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                                .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.colored_label(
                                                            win_accent,
                                                            egui::RichText::new(format!(
                                                                "W{}",
                                                                wi + 1
                                                            ))
                                                            .strong(),
                                                        );
                                                        let disp_pct = win.height_pct.unwrap_or_else(|| {
                                                            (win.height_mm / win_eff_avail_h * 100.0)
                                                                .clamp(20.0, 100.0)
                                                        });
                                                        let (disp_sz, disp_hz) =
                                                            crate::mesh_gen::window_vertical_bounds_for_window(
                                                                win,
                                                                obj_eff_h,
                                                            );
                                                        let disp_h_mm = if obj_is_roof {
                                                            win_eff_avail_h * (disp_pct / 100.0)
                                                        } else {
                                                            (disp_hz - disp_sz).max(2.0)
                                                        };
                                                        ui.small(format!(
                                                            "{:.2}\" · {:.0}% ({:.1} mm)",
                                                            win.width_squares * sq_in,
                                                            disp_pct,
                                                            disp_h_mm
                                                        ));
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                if ui
                                                                    .small_button("×")
                                                                    .on_hover_text("Remove window")
                                                                    .clicked()
                                                                {
                                                                    del_win_idx = Some(wi);
                                                                }
                                                            },
                                                        );
                                                    });
                                                    egui::Grid::new(("win_grid", win.id))
                                                        .num_columns(4)
                                                        .spacing([5.0, 3.0])
                                                        .show(ui, |ui| {
                                                            ui.label("Width:");
                                                            if ui
                                                                .add(
                                                                    egui::DragValue::new(
                                                                        &mut win.width_squares,
                                                                    )
                                                                    .range(0.25..=4.0)
                                                                    .speed(0.05)
                                                                    .suffix(" sq"),
                                                                )
                                                                .changed()
                                                            {
                                                                obj_changed = true;
                                                            }
                                                            ui.label("Pos:");
                                                            let mut pos_pct = win.t * 100.0;
                                                            if ui
                                                                .add(
                                                                    egui::DragValue::new(
                                                                        &mut pos_pct,
                                                                    )
                                                                    .range(0.0..=100.0)
                                                                    .speed(0.5)
                                                                    .fixed_decimals(0)
                                                                    .suffix("%"),
                                                                )
                                                                .changed()
                                                            {
                                                                win.t = (pos_pct / 100.0)
                                                                    .clamp(0.0, 1.0);
                                                                obj_changed = true;
                                                            }
                                                        });
                                                    ui.horizontal(|ui| {
                                                        ui.label("Height:");
                                                        let mut h_pct = win.height_pct.unwrap_or_else(|| {
                                                            (win.height_mm / win_eff_avail_h * 100.0)
                                                                .clamp(20.0, 100.0)
                                                        });
                                                        if ui
                                                            .add(
                                                                egui::Slider::new(
                                                                    &mut h_pct,
                                                                    20.0..=100.0,
                                                                )
                                                                .step_by(1.0)
                                                                .max_decimals(0)
                                                                .suffix("%"),
                                                            )
                                                            .on_hover_text(
                                                                "Window height (20–100% of available vertical space), centered at face midpoint",
                                                            )
                                                            .changed()
                                                        {
                                                            win.height_pct = Some(h_pct.clamp(20.0, 100.0));
                                                            obj_changed = true;
                                                        }
                                                    });
                                                    if !global_ov.windows {
                                                        let wframe_lbl = match win.custom_frame {
                                                            None => format!(
                                                                "Default ({})",
                                                                obj_default_win.short_label()
                                                            ),
                                                            Some(s) => s.short_label().to_string(),
                                                        };
                                                        ui.horizontal(|ui| {
                                                            ui.label("Frame:");
                                                            egui::ComboBox::from_id_salt((
                                                                "window_frame_combo",
                                                                win.id,
                                                            ))
                                                            .width(126.0)
                                                            .selected_text(wframe_lbl)
                                                            .show_ui(ui, |ui| {
                                                                if ui
                                                                    .selectable_value(
                                                                        &mut win.custom_frame,
                                                                        None,
                                                                        format!(
                                                                            "Default ({})",
                                                                            obj_default_win
                                                                                .short_label()
                                                                        ),
                                                                    )
                                                                    .changed()
                                                                {
                                                                    obj_changed = true;
                                                                }
                                                                for style in WindowFrameStyle::ALL {
                                                                    if ui
                                                                        .selectable_value(
                                                                            &mut win.custom_frame,
                                                                            Some(style),
                                                                            style.label(),
                                                                        )
                                                                        .changed()
                                                                    {
                                                                        obj_changed = true;
                                                                    }
                                                                }
                                                            });
                                                        });
                                                        let wshape_lbl = match win.custom_shape {
                                                            None => format!(
                                                                "Default ({})",
                                                                obj_default_shape.short_label()
                                                            ),
                                                            Some(s) => s.short_label().to_string(),
                                                        };
                                                        ui.horizontal(|ui| {
                                                            ui.label("Shape:");
                                                            egui::ComboBox::from_id_salt((
                                                                "window_shape_combo",
                                                                win.id,
                                                            ))
                                                            .width(126.0)
                                                            .selected_text(wshape_lbl)
                                                            .show_ui(ui, |ui| {
                                                                if ui
                                                                    .selectable_value(
                                                                        &mut win.custom_shape,
                                                                        None,
                                                                        format!(
                                                                            "Default ({})",
                                                                            obj_default_shape
                                                                                .short_label()
                                                                        ),
                                                                    )
                                                                    .changed()
                                                                {
                                                                    obj_changed = true;
                                                                }
                                                                for sh in WindowShape::ALL {
                                                                    if ui
                                                                        .selectable_value(
                                                                            &mut win.custom_shape,
                                                                            Some(sh),
                                                                            sh.label(),
                                                                        )
                                                                        .changed()
                                                                    {
                                                                        obj_changed = true;
                                                                    }
                                                                }
                                                            });
                                                        });
                                                    }
                                                });
                                        }
                                        if let Some(wi) = del_win_idx {
                                            obj.windows.remove(wi);
                                            obj_changed = true;
                                        }
                                    }
                                },
                            );
                        } else if !obj.windows.is_empty() {
                            ui.add_space(6.0);
                            ui.small(
                                "Windows are disabled on Filled shapes; switch to Hollow or Roof to re-enable.",
                            );
                        }

                        if obj.supports_columns() {
                            let col_accent = egui::Color32::from_rgb(194, 190, 178);
                            let col_border = blend_rgb(list_pal.list_stroke, col_accent, 0.34);
                            let cols_badge = if !obj.columns.is_empty() {
                                Some(("Placed", col_accent))
                            } else {
                                None
                            };
                            let obj_id_cols = obj.id;
                            submenu_card(
                                ui,
                                ("obj_columns_menu", obj_id_cols),
                                &format!("Columns ({})", obj.columns.len()),
                                cols_badge,
                                !obj.columns.is_empty(),
                                &list_pal,
                                |ui| {
                                    if obj.columns.is_empty() {
                                        ui.small(
                                            "Use the Column tool (K) to click any wall vertex.",
                                        );
                                    } else {
                                        ui.horizontal(|ui| {
                                            ui.small("Right-click a column in 2D to remove it.");
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui.small_button("Clear All").clicked() {
                                                        obj.columns.clear();
                                                        obj_changed = true;
                                                    }
                                                },
                                            );
                                        });
                                        let mut del_col_idx: Option<usize> = None;
                                        for (ci, col) in obj.columns.iter_mut().enumerate() {
                                            egui::Frame::none()
                                                .fill(list_pal.list_bg)
                                                .stroke(egui::Stroke::new(1.0_f32, col_border))
                                                .rounding(egui::Rounding::same(5.0))
                                                .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                                .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.colored_label(col_accent, "▮");
                                                        ui.strong(format!(
                                                            "Col #{} (Vtx {})",
                                                            ci + 1,
                                                            col.vertex_idx + 1
                                                        ));
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                if ui
                                                                    .small_button("×")
                                                                    .on_hover_text("Remove column")
                                                                    .clicked()
                                                                {
                                                                    del_col_idx = Some(ci);
                                                                }
                                                            },
                                                        );
                                                    });
                                                    ui.horizontal(|ui| {
                                                        egui::ComboBox::from_id_salt((
                                                            "col_shape_combo",
                                                            col.id,
                                                        ))
                                                        .width(82.0)
                                                        .selected_text(col.shape.label())
                                                        .show_ui(ui, |ui| {
                                                            for sh in ColumnShape::ALL {
                                                                if ui
                                                                    .selectable_value(
                                                                        &mut col.shape,
                                                                        sh,
                                                                        sh.label(),
                                                                    )
                                                                    .changed()
                                                                {
                                                                    obj_changed = true;
                                                                }
                                                            }
                                                        });
                                                        egui::ComboBox::from_id_salt((
                                                            "col_mat_combo",
                                                            col.id,
                                                        ))
                                                        .width(70.0)
                                                        .selected_text(col.material.label())
                                                        .show_ui(ui, |ui| {
                                                            for mat in ColumnMaterial::ALL {
                                                                if ui
                                                                    .selectable_value(
                                                                        &mut col.material,
                                                                        mat,
                                                                        mat.label(),
                                                                    )
                                                                    .changed()
                                                                {
                                                                    obj_changed = true;
                                                                }
                                                            }
                                                        });
                                                    });
                                                    ui.horizontal(|ui| {
                                                        ui.label("Size:");
                                                        if ui
                                                            .add(
                                                                egui::DragValue::new(
                                                                    &mut col.size_mm,
                                                                )
                                                                .range(4.0..=35.0)
                                                                .speed(0.5)
                                                                .suffix(" mm"),
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                        let mut custom_h =
                                                            col.custom_height_mm.is_some();
                                                        if ui
                                                            .checkbox(&mut custom_h, "H:")
                                                            .changed()
                                                        {
                                                            col.custom_height_mm = if custom_h {
                                                                Some(global_wall.height_mm)
                                                            } else {
                                                                None
                                                            };
                                                            obj_changed = true;
                                                        }
                                                        if let Some(h) = &mut col.custom_height_mm {
                                                            if ui
                                                                .add(
                                                                    egui::DragValue::new(h)
                                                                        .range(4.0..=150.0)
                                                                        .speed(0.5)
                                                                        .suffix(" mm"),
                                                                )
                                                                .changed()
                                                            {
                                                                obj_changed = true;
                                                            }
                                                        }
                                                    });
                                                    ui.horizontal(|ui| {
                                                        let col_tex_lbl = match col.custom_texture {
                                                            None => format!(
                                                                "Default ({})",
                                                                global_wall
                                                                    .column_texture
                                                                    .short_label()
                                                            ),
                                                            Some(m) => m.short_label().to_string(),
                                                        };
                                                        ui.label("Texture:");
                                                        egui::ComboBox::from_id_salt((
                                                            "col_tex_combo",
                                                            col.id,
                                                        ))
                                                        .width(120.0)
                                                        .selected_text(col_tex_lbl)
                                                        .show_ui(ui, |ui| {
                                                            if ui
                                                                .selectable_value(
                                                                    &mut col.custom_texture,
                                                                    None,
                                                                    format!(
                                                                        "Default ({})",
                                                                        global_wall
                                                                            .column_texture
                                                                            .short_label()
                                                                    ),
                                                                )
                                                                .changed()
                                                            {
                                                                obj_changed = true;
                                                            }
                                                            for mode in DetailTextureMode::ALL {
                                                                if ui
                                                                    .selectable_value(
                                                                        &mut col.custom_texture,
                                                                        Some(mode),
                                                                        mode.label(),
                                                                    )
                                                                    .changed()
                                                                {
                                                                    obj_changed = true;
                                                                }
                                                            }
                                                        });
                                                    });
                                                });
                                        }
                                        if let Some(ci) = del_col_idx {
                                            obj.columns.remove(ci);
                                            obj_changed = true;
                                        }
                                    }
                                },
                            );
                        }

                        if obj.supports_pin_holes() {
                            let pin_accent = egui::Color32::from_rgb(72, 212, 224);
                            let pin_warn = egui::Color32::from_rgb(232, 168, 72);
                            let pin_border = blend_rgb(
                                list_pal.list_stroke,
                                if pin_top_eligible { pin_accent } else { pin_warn },
                                0.34,
                            );
                            let pins_badge = if !obj.pin_holes.is_empty() {
                                if pin_top_eligible {
                                    Some(("Active", pin_accent))
                                } else {
                                    Some(("Suppressed", pin_warn))
                                }
                            } else {
                                None
                            };
                            let obj_id_pins = obj.id;
                            submenu_card(
                                ui,
                                ("obj_pin_holes_menu", obj_id_pins),
                                &format!("Alignment Pins ({})", obj.pin_holes.len()),
                                pins_badge,
                                !obj.pin_holes.is_empty(),
                                &list_pal,
                                |ui| {
                                    if !pin_top_eligible {
                                        ui.colored_label(
                                            pin_warn,
                                            "Suppressed: requires Flat top style with Texture Top disabled.",
                                        );
                                    }
                                    if obj.pin_holes.is_empty() {
                                        ui.small(
                                            "Use the Pin Hole tool (H) to place 2.5mm × 3mm filament alignment holes along wall midlines.",
                                        );
                                    } else {
                                        ui.horizontal(|ui| {
                                            ui.small("Right-click a pin in 2D to remove it.");
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui.small_button("Clear All").clicked() {
                                                        obj.pin_holes.clear();
                                                        obj_changed = true;
                                                    }
                                                },
                                            );
                                        });
                                        let mut del_pin_idx: Option<usize> = None;
                                        for (pi, pin) in obj.pin_holes.iter_mut().enumerate() {
                                            egui::Frame::none()
                                                .fill(list_pal.list_bg)
                                                .stroke(egui::Stroke::new(1.0_f32, pin_border))
                                                .rounding(egui::Rounding::same(5.0))
                                                .inner_margin(egui::Margin::symmetric(7.0, 5.0))
                                                .outer_margin(egui::Margin::symmetric(0.0, 2.5))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.colored_label(
                                                            if pin_top_eligible {
                                                                pin_accent
                                                            } else {
                                                                pin_warn
                                                            },
                                                            "◎",
                                                        );
                                                        ui.strong(format!("Pin #{}", pi + 1));
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                if ui
                                                                    .small_button("×")
                                                                    .on_hover_text("Remove pin hole")
                                                                    .clicked()
                                                                {
                                                                    del_pin_idx = Some(pi);
                                                                }
                                                            },
                                                        );
                                                    });
                                                    ui.horizontal(|ui| {
                                                        ui.label("Dia:");
                                                        if ui
                                                            .add(
                                                                egui::DragValue::new(
                                                                    &mut pin.diameter_mm,
                                                                )
                                                                .range(0.8..=12.0)
                                                                .speed(0.1)
                                                                .fixed_decimals(1)
                                                                .suffix(" mm"),
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                        ui.label("Depth:");
                                                        if ui
                                                            .add(
                                                                egui::DragValue::new(
                                                                    &mut pin.depth_mm,
                                                                )
                                                                .range(0.5..=25.0)
                                                                .speed(0.2)
                                                                .fixed_decimals(1)
                                                                .suffix(" mm"),
                                                            )
                                                            .changed()
                                                        {
                                                            obj_changed = true;
                                                        }
                                                    });
                                                    ui.horizontal(|ui| {
                                                        let mut pct = pin.t * 100.0;
                                                        ui.label("Pos:");
                                                        if ui
                                                            .add(
                                                                egui::DragValue::new(&mut pct)
                                                                    .range(0.0..=100.0)
                                                                    .speed(0.5)
                                                                    .fixed_decimals(1)
                                                                    .suffix("%"),
                                                            )
                                                            .changed()
                                                        {
                                                            pin.t = (pct * 0.01).clamp(0.0, 1.0);
                                                            obj_changed = true;
                                                        }
                                                    });
                                                });
                                        }
                                        if let Some(pi) = del_pin_idx {
                                            obj.pin_holes.remove(pi);
                                            obj_changed = true;
                                        }
                                    }
                                },
                            );
                        }
                    });

                if delete_vertex_clicked {
                    self.delete_selected_vertex();
                } else if obj_changed {
                    self.dirty_mesh = true;
                }
    }
}

// ---------------------------------------------------------------------------
// Cross-platform File Open & Save Helpers (Native Desktop + WebAssembly)
// ---------------------------------------------------------------------------

fn submenu_card(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash,
    title: &str,
    badge: Option<(&str, egui::Color32)>,
    default_open: bool,
    pal: &ThemePalette,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    egui::Frame::none()
        .fill(pal.list_bg)
        .stroke(egui::Stroke::new(1.0_f32, pal.list_stroke))
        .rounding(egui::Rounding::same(6.0))
        .inner_margin(egui::Margin::symmetric(8.0, 5.0))
        .outer_margin(egui::Margin::symmetric(0.0, 2.5))
        .show(ui, |ui| {
            let id = ui.make_persistent_id(id_salt);
            egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                id,
                default_open,
            )
            .show_header(ui, |ui| {
                ui.label(egui::RichText::new(title).strong());
                if let Some((lbl, col)) = badge {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.colored_label(col, egui::RichText::new(lbl).small().strong());
                    });
                }
            })
            .body(|ui| {
                ui.add_space(3.0);
                add_contents(ui);
            });
        });
}

fn blend_rgb(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let [ar, ag, ab, aa] = a.to_srgba_unmultiplied();
    let [br, bg, bb, _] = b.to_srgba_unmultiplied();
    let u = t.clamp(0.0, 1.0);
    let lerp = |x: u8, y: u8| ((x as f32) * (1.0 - u) + (y as f32) * u).round() as u8;
    egui::Color32::from_rgba_unmultiplied(lerp(ar, br), lerp(ag, bg), lerp(ab, bb), aa)
}

fn show_floor_config_controls(
    ui: &mut egui::Ui,
    floor: &mut FloorConfig,
    floor_id: u64,
    sq_in: f32,
    grid_type: GridType,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label("Texture:");
        egui::ComboBox::from_id_salt(("floor_tex_combo", floor_id))
            .width(142.0)
            .selected_text(floor.texture.label())
            .show_ui(ui, |ui| {
                for ft in FloorTexture::ALL {
                    if ui
                        .selectable_value(&mut floor.texture, ft, ft.label())
                        .changed()
                    {
                        changed = true;
                    }
                }
            });
    });
    egui::Grid::new(("floor_grid", floor_id))
        .num_columns(4)
        .spacing([5.0, 3.0])
        .show(ui, |ui| {
            ui.label("Thick:");
            if ui
                .add(
                    egui::DragValue::new(&mut floor.thickness_mm)
                        .range(1.5..=12.0)
                        .speed(0.15)
                        .suffix(" mm"),
                )
                .changed()
            {
                changed = true;
            }
            if floor.texture != FloorTexture::None {
                ui.label("Relief:");
                if ui
                    .add(
                        egui::DragValue::new(&mut floor.relief_depth_mm)
                            .range(0.0..=2.5)
                            .speed(0.05)
                            .suffix(" mm"),
                    )
                    .changed()
                {
                    changed = true;
                }
            }
            ui.end_row();
            if floor.texture != FloorTexture::None {
                ui.label("Tile:");
                if ui
                    .add(
                        egui::DragValue::new(&mut floor.tile_size_in)
                            .range(0.25..=4.0)
                            .speed(0.05)
                            .suffix("\""),
                    )
                    .changed()
                {
                    changed = true;
                }
                ui.end_row();
            }
        });
    let grid_lbl = if grid_type.is_hex() {
        format!("{sq_in:.2}\" Hex Grid Lines")
    } else {
        format!("{sq_in:.2}\" Grid Lines")
    };
    let grid_tip = if grid_type.is_hex() {
        "Engrave world-aligned hex grid grooves into the top of the floor"
    } else {
        "Engrave world-aligned square grid grooves into the top of the floor"
    };
    if ui
        .checkbox(&mut floor.show_grid, grid_lbl)
        .on_hover_text(grid_tip)
        .changed()
    {
        changed = true;
    }
    if floor.show_grid {
        egui::Grid::new(("floor_grid_opt", floor_id))
            .num_columns(4)
            .spacing([5.0, 3.0])
            .show(ui, |ui| {
                ui.label("Depth:");
                if ui
                    .add(
                        egui::DragValue::new(&mut floor.grid_depth_mm)
                            .range(0.2..=1.8)
                            .speed(0.05)
                            .suffix(" mm"),
                    )
                    .changed()
                {
                    changed = true;
                }
                ui.label("Width:");
                if ui
                    .add(
                        egui::DragValue::new(&mut floor.grid_width_mm)
                            .range(0.6..=2.5)
                            .speed(0.05)
                            .suffix(" mm"),
                    )
                    .changed()
                {
                    changed = true;
                }
            });
    }
    changed
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_multi_file_pick<F>(title: &str, extensions: &[&str], on_loaded: F)
where
    F: FnOnce(Vec<(String, Vec<u8>)>) + Send + 'static,
{
    let title = title.to_string();
    let exts: Vec<String> = extensions.iter().map(|s| s.to_string()).collect();
    std::thread::spawn(move || {
        let ext_refs: Vec<&str> = exts.iter().map(|s| s.as_str()).collect();
        if let Some(paths) = rfd::FileDialog::new()
            .set_title(&title)
            .add_filter("Supported files", &ext_refs)
            .pick_files()
        {
            let mut files = Vec::new();
            for path in paths {
                if let Ok(bytes) = std::fs::read(&path) {
                    let name = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "file".into());
                    files.push((name, bytes));
                }
            }
            if !files.is_empty() {
                on_loaded(files);
            }
        }
    });
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_file_pick<F>(title: &str, extensions: &[&str], on_loaded: F)
where
    F: FnOnce(String, Vec<u8>) + Send + 'static,
{
    let title = title.to_string();
    let exts: Vec<String> = extensions.iter().map(|s| s.to_string()).collect();
    std::thread::spawn(move || {
        let ext_refs: Vec<&str> = exts.iter().map(|s| s.as_str()).collect();
        if let Some(path) = rfd::FileDialog::new()
            .set_title(&title)
            .add_filter("Supported files", &ext_refs)
            .pick_file()
        {
            if let Ok(bytes) = std::fs::read(&path) {
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "file".into());
                on_loaded(name, bytes);
            }
        }
    });
}

fn draw_spiral_sweep_dial(
    ui: &mut egui::Ui,
    sweep_deg: &mut f32,
    start_deg: f32,
    clockwise: bool,
    accent: egui::Color32,
) -> bool {
    let desired = egui::vec2(58.0, 58.0);
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click_and_drag());
    let mut changed = false;

    if (resp.clicked() || resp.dragged()) && rect.width() > 1.0 {
        if let Some(pos) = resp.interact_pointer_pos() {
            let c = rect.center();
            let raw_ang_deg = (-(pos.y - c.y)).atan2(pos.x - c.x).to_degrees();
            let dir_sign = if clockwise { -1.0_f32 } else { 1.0_f32 };
            let mut rel = ((raw_ang_deg - start_deg) * dir_sign).rem_euclid(360.0);
            if rel < 22.5 && *sweep_deg > 270.0 {
                rel = 360.0;
            }
            let snap_step = if ui.input(|i| i.modifiers.shift) {
                15.0
            } else {
                5.0
            };
            let snapped = (rel / snap_step).round() * snap_step;
            let new_sweep = snapped.clamp(45.0, 360.0);
            if (new_sweep - *sweep_deg).abs() > 1e-3 {
                *sweep_deg = new_sweep;
                changed = true;
            }
        }
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let c = rect.center();
        let r = 24.0_f32;
        painter.circle(
            c,
            r,
            egui::Color32::from_rgb(24, 28, 36),
            egui::Stroke::new(1.2_f32, egui::Color32::from_gray(85)),
        );
        for k in 0..8 {
            let ang = ((start_deg + (k as f32) * 45.0) as f32).to_radians();
            let d = egui::vec2(ang.cos(), -ang.sin());
            painter.line_segment(
                [c + d * (r - 3.5), c + d * r],
                egui::Stroke::new(1.0_f32, egui::Color32::from_gray(110)),
            );
        }

        let dir_sign = if clockwise { -1.0_f32 } else { 1.0_f32 };
        let sweep_c = sweep_deg.clamp(45.0, 360.0);
        let n_seg = ((sweep_c / 8.0).ceil() as usize).max(6);
        let arc_pts: Vec<egui::Pos2> = (0..=n_seg)
            .map(|k| {
                let a = (start_deg + dir_sign * sweep_c * (k as f32 / n_seg as f32)).to_radians();
                c + egui::vec2(a.cos(), -a.sin()) * (r - 5.0)
            })
            .collect();
        painter.add(egui::Shape::line(arc_pts, egui::Stroke::new(3.0_f32, accent)));

        let end_ang = (start_deg + dir_sign * sweep_c).to_radians();
        let knob = c + egui::vec2(end_ang.cos(), -end_ang.sin()) * (r - 5.0);
        painter.circle_filled(knob, 4.2, egui::Color32::from_rgb(245, 214, 112));
        painter.text(
            c,
            egui::Align2::CENTER_CENTER,
            format!("{:.0}°", *sweep_deg),
            egui::FontId::proportional(11.0),
            egui::Color32::WHITE,
        );
    }

    let resp = resp.on_hover_text("Drag dial to set revolution sweep (45°–360°; Shift snaps 15°)");
    let _ = resp;
    changed
}

#[cfg(target_arch = "wasm32")]
fn spawn_multi_file_pick<F>(title: &str, extensions: &[&str], on_loaded: F)
where
    F: FnOnce(Vec<(String, Vec<u8>)>) + 'static,
{
    let title = title.to_string();
    let exts: Vec<String> = extensions.iter().map(|s| s.to_string()).collect();
    wasm_bindgen_futures::spawn_local(async move {
        let ext_refs: Vec<&str> = exts.iter().map(|s| s.as_str()).collect();
        if let Some(handles) = rfd::AsyncFileDialog::new()
            .set_title(&title)
            .add_filter("Supported files", &ext_refs)
            .pick_files()
            .await
        {
            let mut files = Vec::new();
            for file in handles {
                let name = file.file_name();
                let bytes = file.read().await;
                files.push((name, bytes));
            }
            if !files.is_empty() {
                on_loaded(files);
            }
        }
    });
}

#[cfg(target_arch = "wasm32")]
fn spawn_file_pick<F>(title: &str, extensions: &[&str], on_loaded: F)
where
    F: FnOnce(String, Vec<u8>) + 'static,
{
    let title = title.to_string();
    let exts: Vec<String> = extensions.iter().map(|s| s.to_string()).collect();
    wasm_bindgen_futures::spawn_local(async move {
        let ext_refs: Vec<&str> = exts.iter().map(|s| s.as_str()).collect();
        if let Some(file) = rfd::AsyncFileDialog::new()
            .set_title(&title)
            .add_filter("Supported files", &ext_refs)
            .pick_file()
            .await
        {
            let name = file.file_name();
            let bytes = file.read().await;
            on_loaded(name, bytes);
        }
    });
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_file_save<F>(default_name: &str, extensions: &[&str], bytes: Vec<u8>, on_done: F)
where
    F: FnOnce(String) + Send + 'static,
{
    let default_name = default_name.to_string();
    let exts: Vec<String> = extensions.iter().map(|s| s.to_string()).collect();
    std::thread::spawn(move || {
        let ext_refs: Vec<&str> = exts.iter().map(|s| s.as_str()).collect();
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("Export file", &ext_refs)
            .save_file()
        {
            match std::fs::write(&path, &bytes) {
                Ok(()) => on_done(format!("Saved to {}", path.display())),
                Err(e) => on_done(format!("Save failed: {e}")),
            }
        }
    });
}

#[cfg(target_arch = "wasm32")]
fn spawn_file_save<F>(default_name: &str, _extensions: &[&str], bytes: Vec<u8>, on_done: F)
where
    F: FnOnce(String) + 'static,
{
    use wasm_bindgen::JsCast;
    let trigger = || -> Result<(), wasm_bindgen::JsValue> {
        let window = web_sys::window().ok_or("no window")?;
        let document = window.document().ok_or("no document")?;
        let array = js_sys::Uint8Array::from(bytes.as_slice());
        let parts = js_sys::Array::new();
        parts.push(&array.buffer());
        let opts = web_sys::BlobPropertyBag::new();
        opts.set_type("application/octet-stream");
        let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &opts)?;
        let url = web_sys::Url::create_object_url_with_blob(&blob)?;
        let a: web_sys::HtmlAnchorElement = document.create_element("a")?.dyn_into()?;
        a.set_href(&url);
        a.set_download(default_name);
        a.click();
        web_sys::Url::revoke_object_url(&url)?;
        Ok(())
    };
    match trigger() {
        Ok(()) => on_done(format!("Downloaded {default_name}")),
        Err(e) => on_done(format!("Browser download failed: {e:?}")),
    }
}

/// Reconstruct the Discord invite URL at click time so neither source nor compiled
/// binaries contain a contiguous invite literal for automated scrapers.
pub(crate) fn discord_invite_url() -> String {
    const PARTS_REV: [&str; 7] = ["sptth", "//:", "drocsid", "gg.", "/", "rrN8", "N6EKK"];
    let mut url = String::with_capacity(32);
    for part in PARTS_REV {
        for ch in part.chars().rev() {
            url.push(ch);
        }
    }
    url
}

#[cfg(target_arch = "wasm32")]
fn open_external_url_safe(ctx: &egui::Context, url: &str) {
    use wasm_bindgen::JsCast;
    let opened = (|| -> Result<(), wasm_bindgen::JsValue> {
        let window = web_sys::window().ok_or("no window")?;
        let document = window.document().ok_or("no document")?;
        let a: web_sys::HtmlAnchorElement = document.create_element("a")?.dyn_into()?;
        a.set_href(url);
        a.set_target("_blank");
        a.set_rel("noopener noreferrer nofollow");
        a.click();
        Ok(())
    })();
    if opened.is_err() {
        ctx.open_url(egui::OpenUrl::new_tab(url));
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn open_external_url_safe(ctx: &egui::Context, url: &str) {
    ctx.open_url(egui::OpenUrl::new_tab(url));
}
