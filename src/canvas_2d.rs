use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2 as EguiVec2};
use glam::Vec2;
use lyon_path::geom::euclid::Point2D;
use lyon_path::Path;
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers,
};

use crate::geometry_2d::{
    build_floor_footprints_for_scene_mm, build_hex_grid_centers, build_hex_grid_segments,
    build_shape_footprints_with_thickness, collect_wall_priority_footprints,
    compute_polygon_apex_2d, compute_rock_placements, ensure_ccw, hit_test_object,
    object_bounds_grid, object_column_vertices_grid, point_in_polygon,
    project_point_onto_centerline, project_point_onto_centerline_with_midpoint, rdp_simplify,
    rect_corners_grid, rect_roof_frame_mm, rotate_shape_from_snapshot, sample_centerline_at_t,
    sample_closed_loop_evenly, shape_centerline_points_grid, shape_holes_grid, shape_holes_mm,
    snap_delta_for_grid, snap_point, snap_point_for_grid, snap_polygon_angle, snap_scalar,
    spiral_stairs_projection_loops_grid, split_centerline_by_openings, translate_object,
};
use crate::model::{
    ColumnMaterial, ColumnShape, ConnectorMaterial, DoorFrameStyle, DrawTool, FillMode,
    FloorConfig, FloorTexture, GridConfig, GridType, PolyRoofStyle, PolygonToolMode,
    PresetTexture, RectRoofStyle, RegularPolyInfo, RoofTexture, SceneConfig, ShapeKind,
    VectorObject, WallColumn, WallDoor, WallPinHole, WallWindow, WindowFrameStyle, WindowShape,
};
use crate::theme::UiTheme;

#[derive(Debug, Clone, Copy, Default)]
pub struct CanvasTouchOptions {
    pub touch_friendly: bool,
    pub multi_select: bool,
    pub erase_mode: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct WindowToolParams {
    pub width_squares: f32,
    pub height_pct: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ColumnToolParams {
    pub shape: ColumnShape,
    pub material: ColumnMaterial,
    pub size_mm: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct PinHoleToolParams {
    pub diameter_mm: f32,
    pub depth_mm: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ConnectorToolParams {
    pub facing_quadrant: u8,
    pub stairs_material: ConnectorMaterial,
    pub ladder_material: ConnectorMaterial,
    pub stairs_spiral: bool,
    pub spiral_radius: f32,
    pub spiral_width: f32,
    pub spiral_sweep_deg: f32,
    pub spiral_clockwise: bool,
    pub stairs_length: f32,
    pub stairs_width: f32,
}

#[derive(Debug, Clone)]
pub enum Canvas2DAction {
    None,
    SelectionChanged,
    RotateConnectorFacing,
    Status(String),
    SceneModified { status: Option<String> },
}

#[derive(Debug, Clone)]
enum DragOperation {
    MoveObjects {
        obj_ids: Vec<u64>,
        start_world: Vec2,
        last_applied_delta: Vec2,
        undo_pushed: bool,
    },
    MoveVertex {
        obj_id: u64,
        vertex_idx: usize,
        undo_pushed: bool,
    },
    MoveDoor {
        obj_id: u64,
        door_id: u64,
        undo_pushed: bool,
    },
    MoveWindow {
        obj_id: u64,
        window_id: u64,
        undo_pushed: bool,
    },
    MovePinHole {
        obj_id: u64,
        pin_id: u64,
        undo_pushed: bool,
    },
    ResizeRectCorner {
        obj_id: u64,
        corner_idx: usize,
        opp_corner: Vec2,
        undo_pushed: bool,
    },
    ResizeCircleRadius {
        obj_id: u64,
        undo_pushed: bool,
    },
    RotateObject {
        obj_id: u64,
        pivot: Vec2,
        start_pointer_angle: f32,
        start_shape: ShapeKind,
        start_spiral_deg: f32,
        current_delta_rad: f32,
        undo_pushed: bool,
    },
    MarqueeSelect {
        start_world: Vec2,
        current_world: Vec2,
        additive: bool,
    },
}

#[derive(Debug, Clone)]
enum ActiveDraft {
    None,
    Polyline { points: Vec<Vec2>, is_polygon: bool },
    Freehand { points: Vec<Vec2> },
    Rectangle { start: Vec2, current: Vec2, is_floor: bool },
    Circle { center: Vec2, radius: f32 },
    RegularPolygon { center: Vec2, radius: f32, rotation_rad: f32, sides: u32 },
}

pub struct Canvas2DState {
    /// Center of the 2D view in grid squares
    pub center_grid: Vec2,
    /// Pixels per grid square
    pub px_per_sq: f32,
    pub initialized_fit: bool,
    /// Currently selected 2D vertex handle `(object_id, vertex_idx)` for targeted editing/deletion.
    pub selected_vertex: Option<(u64, usize)>,
    draft: ActiveDraft,
    drag_op: Option<DragOperation>,
    multi_touch_cooldown: u8,
}

impl Default for Canvas2DState {
    fn default() -> Self {
        Self {
            center_grid: Vec2::new(4.0, 4.0),
            px_per_sq: 64.0,
            initialized_fit: false,
            selected_vertex: None,
            draft: ActiveDraft::None,
            drag_op: None,
            multi_touch_cooldown: 0,
        }
    }
}

impl Canvas2DState {
    pub fn zoom_by(&mut self, factor: f32) {
        self.px_per_sq = (self.px_per_sq * factor).clamp(6.0, 260.0);
    }

    pub fn active_polyline_point_count(&self) -> Option<(usize, bool)> {
        if let ActiveDraft::Polyline { points, is_polygon } = &self.draft {
            Some((points.len(), *is_polygon))
        } else {
            None
        }
    }

    pub fn finish_polyline_draft(
        &mut self,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Option<Canvas2DAction> {
        self.commit_polyline_draft(scene, selected_ids, undo_snapshot_cb)
    }

    pub fn close_polyline_draft(
        &mut self,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Option<Canvas2DAction> {
        let can_close = matches!(
            &self.draft,
            ActiveDraft::Polyline { points, .. } if points.len() >= 3
        );
        if !can_close {
            return None;
        }
        let draft = std::mem::replace(&mut self.draft, ActiveDraft::None);
        if let ActiveDraft::Polyline { points, is_polygon } = draft {
            undo_snapshot_cb(scene);
            let pts: Vec<[f32; 2]> = points.iter().map(|p| p.to_array()).collect();
            let n = scene.objects.len() + 1;
            let id = if is_polygon {
                scene.add_object(
                    format!("Polygon {n}"),
                    ShapeKind::Polygon {
                        points: pts,
                        holes: Vec::new(),
                        regular_info: None,
                    },
                    crate::model::FillMode::Hollow,
                )
            } else {
                scene.add_object(
                    format!("Wall Loop {n}"),
                    ShapeKind::StraightPolyline {
                        points: pts,
                        closed: true,
                    },
                    crate::model::FillMode::Hollow,
                )
            };
            *selected_ids = vec![id];
            return Some(Canvas2DAction::SceneModified {
                status: Some("Created enclosed shape.".into()),
            });
        }
        None
    }
    pub fn fit_grid(&mut self, scene: &SceneConfig, rect: Rect) {
        let gw = scene.grid.width_squares.max(1.0);
        let gh = scene.grid.height_squares.max(1.0);
        self.center_grid = Vec2::new(gw * 0.5, gh * 0.5);
        let pad = 72.0_f32;
        let zx = (rect.width() - pad).max(120.0) / gw;
        let zy = (rect.height() - pad).max(120.0) / gh;
        self.px_per_sq = zx.min(zy).clamp(6.0, 220.0);
        self.initialized_fit = true;
    }

    pub fn cancel_draft(&mut self) {
        self.draft = ActiveDraft::None;
        self.drag_op = None;
    }

    pub fn clear_selected_vertex(&mut self) {
        self.selected_vertex = None;
    }

    pub fn has_active_draft(&self) -> bool {
        !matches!(self.draft, ActiveDraft::None) || self.drag_op.is_some()
    }

    fn grid_to_screen(&self, p: Vec2, rect: Rect) -> Pos2 {
        let c = rect.center();
        Pos2::new(
            c.x + (p.x - self.center_grid.x) * self.px_per_sq,
            c.y - (p.y - self.center_grid.y) * self.px_per_sq,
        )
    }

    fn screen_to_grid(&self, pos: Pos2, rect: Rect) -> Vec2 {
        let c = rect.center();
        Vec2::new(
            self.center_grid.x + (pos.x - c.x) / self.px_per_sq,
            self.center_grid.y - (pos.y - c.y) / self.px_per_sq,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        scene: &mut SceneConfig,
        tool: DrawTool,
        polygon_mode: PolygonToolMode,
        door_width_squares: f32,
        door_height_pct: f32,
        window_params: WindowToolParams,
        column_params: ColumnToolParams,
        pin_hole_params: PinHoleToolParams,
        connector_params: ConnectorToolParams,
        touch: CanvasTouchOptions,
        ui_theme: UiTheme,
        selected_ids: &mut Vec<u64>,
        ref_tex: Option<(&egui::TextureHandle, u32, u32)>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        let (rect, response) =
            ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());

        if !self.initialized_fit && rect.width() > 20.0 && rect.height() > 20.0 {
            self.fit_grid(scene, rect);
        }

        let mut action = Canvas2DAction::None;
        if selected_ids.len() != 1
            || self
                .selected_vertex
                .is_some_and(|(oid, _)| oid != selected_ids[0])
        {
            self.selected_vertex = None;
        }

        // Zoom around mouse cursor
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                let hover_pos = ui.input(|i| i.pointer.hover_pos()).unwrap_or(rect.center());
                let before_grid = self.screen_to_grid(hover_pos, rect);
                let factor = (1.0 + scroll * 0.0022).clamp(0.75, 1.35);
                self.px_per_sq = (self.px_per_sq * factor).clamp(6.0, 260.0);
                let after_grid = self.screen_to_grid(hover_pos, rect);
                self.center_grid += before_grid - after_grid;
            }
        }

        // Pan with Middle-drag, or Right-drag when not placing multi-click polyline/polygon points
        let is_multi_click_draft = matches!(self.draft, ActiveDraft::Polyline { .. });
        if response.dragged_by(egui::PointerButton::Middle)
            || (!is_multi_click_draft && response.dragged_by(egui::PointerButton::Secondary))
        {
            let delta = response.drag_delta();
            self.center_grid.x -= delta.x / self.px_per_sq;
            self.center_grid.y += delta.y / self.px_per_sq;
        }

        // Multi-touch 2-finger pan & pinch zoom
        let mt = ui.input(|i| i.multi_touch());
        if let Some(mt) = mt {
            if response.hovered() || response.dragged() || rect.contains(mt.start_pos) {
                self.center_grid.x -= mt.translation_delta.x / self.px_per_sq;
                self.center_grid.y += mt.translation_delta.y / self.px_per_sq;
                if (mt.zoom_delta - 1.0).abs() > 1e-4 {
                    let anchor = ui
                        .input(|i| i.pointer.latest_pos())
                        .filter(|p| rect.contains(*p))
                        .unwrap_or(rect.center());
                    let before_grid = self.screen_to_grid(anchor, rect);
                    self.px_per_sq = (self.px_per_sq * mt.zoom_delta).clamp(6.0, 260.0);
                    let after_grid = self.screen_to_grid(anchor, rect);
                    self.center_grid += before_grid - after_grid;
                }
                self.drag_op = None;
                self.multi_touch_cooldown = 4;
            }
        } else if self.multi_touch_cooldown > 0 {
            self.multi_touch_cooldown -= 1;
        }

        // Keyboard shortcuts during active draft
        if !ui.ctx().wants_keyboard_input() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            if let Some(a) = self.commit_polyline_draft(scene, selected_ids, undo_snapshot_cb) {
                action = a;
            }
        }

        let pointer_pos = response
            .interact_pointer_pos()
            .or_else(|| ui.input(|i| i.pointer.hover_pos()));
        let world_raw = pointer_pos.map(|p| self.screen_to_grid(p, rect));
        let world_snapped = world_raw.map(|w| snap_point_for_grid(w, &scene.grid));

        // Handle tool interactions (suppressed during/right after multi-touch gestures)
        if mt.is_none() && self.multi_touch_cooldown == 0 {
        if let (Some(p_screen), Some(w_raw), Some(w_snap)) =
            (pointer_pos, world_raw, world_snapped)
        {
            match tool {
                DrawTool::Select => {
                    let a = self.handle_select_tool(
                        ui,
                        &response,
                        rect,
                        p_screen,
                        w_raw,
                        w_snap,
                        touch,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::StraightLine => {
                    let a = self.handle_polyline_tool(
                        &response,
                        w_snap,
                        false,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::Polygon => match polygon_mode {
                    PolygonToolMode::FreeClick => {
                        let a = self.handle_polyline_tool(
                            &response,
                            w_snap,
                            true,
                            scene,
                            selected_ids,
                            undo_snapshot_cb,
                        );
                        if !matches!(a, Canvas2DAction::None) {
                            action = a;
                        }
                    }
                    PolygonToolMode::Regular { sides } => {
                        let a = self.handle_regular_poly_tool(
                            &response,
                            w_raw,
                            w_snap,
                            sides,
                            scene,
                            selected_ids,
                            undo_snapshot_cb,
                        );
                        if !matches!(a, Canvas2DAction::None) {
                            action = a;
                        }
                    }
                },
                DrawTool::Freehand => {
                    let a = self.handle_freehand_tool(
                        &response,
                        w_raw,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::Rectangle => {
                    let a = self.handle_rectangle_tool(
                        &response,
                        w_snap,
                        false,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::Floor => {
                    let a = self.handle_rectangle_tool(
                        &response,
                        w_snap,
                        true,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::Circle => {
                    let a = self.handle_circle_tool(
                        &response,
                        w_raw,
                        w_snap,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::Door => {
                    let a = self.handle_door_tool(
                        &response,
                        rect,
                        p_screen,
                        w_raw,
                        door_width_squares,
                        door_height_pct,
                        touch,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::Window => {
                    let a = self.handle_window_tool(
                        &response,
                        rect,
                        p_screen,
                        w_raw,
                        window_params,
                        touch,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::Column => {
                    let a = self.handle_column_tool(
                        &response,
                        rect,
                        p_screen,
                        column_params,
                        touch,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::PinHole => {
                    let a = self.handle_pin_hole_tool(
                        &response,
                        rect,
                        p_screen,
                        w_raw,
                        pin_hole_params,
                        touch,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
                DrawTool::Stairs | DrawTool::Ladder => {
                    let a = self.handle_connector_tool(
                        &response,
                        w_raw,
                        tool == DrawTool::Stairs,
                        connector_params,
                        scene,
                        selected_ids,
                        undo_snapshot_cb,
                    );
                    if !matches!(a, Canvas2DAction::None) {
                        action = a;
                    }
                }
            }
        }
        }

        // Draw everything
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, ui_theme.palette().canvas_backdrop);
        self.draw_grid(&painter, rect, scene, ref_tex, ui_theme);
        self.draw_objects(&painter, rect, scene, tool, selected_ids, ui_theme);
        self.draw_draft_and_cursor(
            &painter,
            rect,
            scene,
            tool,
            door_width_squares,
            window_params.width_squares,
            column_params,
            pin_hole_params,
            connector_params,
            pointer_pos,
            world_snapped,
            world_raw,
            ui_theme,
        );

        action
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_select_tool(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        rect: Rect,
        p_screen: Pos2,
        w_raw: Vec2,
        _w_snap: Vec2,
        touch: CanvasTouchOptions,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        let mut action = Canvas2DAction::None;
        if selected_ids.len() != 1
            || self
                .selected_vertex
                .is_some_and(|(oid, _)| oid != selected_ids[0])
        {
            self.selected_vertex = None;
        }
        let shift_or_ctrl =
            touch.multi_select || ui.input(|i| i.modifiers.shift || i.modifiers.command);

        if response.drag_started_by(egui::PointerButton::Primary) || response.clicked() {
            let press_pos = ui
                .input(|i| i.pointer.press_origin())
                .unwrap_or(p_screen);
            let press_world = self.screen_to_grid(press_pos, rect);

            // First check handles when a single object on the active floor is selected
            let active_floor = scene.effective_active_floor();
            let mut started_handle = false;
            if selected_ids.len() == 1 && !shift_or_ctrl {
                let sel_id = selected_ids[0];
                if let Some(obj) = scene.objects.iter().find(|o| {
                    o.id == sel_id
                        && scene.is_object_active_in_scene(o)
                        && scene.is_floor_view_visible(o.floor_level)
                        && o.floor_level == active_floor
                }) {
                    if let Some(op) = self.find_handle_hit(obj, press_pos, press_world, rect, touch)
                    {
                        self.selected_vertex = match &op {
                            DragOperation::MoveVertex {
                                obj_id,
                                vertex_idx,
                                ..
                            } => Some((*obj_id, *vertex_idx)),
                            DragOperation::ResizeRectCorner {
                                obj_id,
                                corner_idx,
                                ..
                            } => Some((*obj_id, *corner_idx)),
                            _ => None,
                        };
                        if response.drag_started_by(egui::PointerButton::Primary) {
                            self.drag_op = Some(op);
                        } else if let Some((_, vi)) = self.selected_vertex {
                            action = Canvas2DAction::Status(format!(
                                "Selected vertex #{} — drag to move, or press Delete/Backspace to remove it.",
                                vi + 1
                            ));
                        }
                        started_handle = true;
                    }
                }
            }

            if !started_handle {
                self.selected_vertex = None;
                let tol = if touch.touch_friendly {
                    (24.0 / self.px_per_sq).max(0.24)
                } else {
                    (12.0 / self.px_per_sq).max(0.18)
                };
                let hit_id = scene
                    .objects
                    .iter()
                    .rev()
                    .find(|o| {
                        scene.is_object_active_in_scene(o)
                            && scene.is_floor_view_visible(o.floor_level)
                            && o.floor_level == active_floor
                            && hit_test_object(press_world, o, tol)
                    })
                    .map(|o| o.id);

                if response.clicked() {
                    match hit_id {
                        Some(id) => {
                            if shift_or_ctrl {
                                if let Some(pos) = selected_ids.iter().position(|&x| x == id) {
                                    selected_ids.remove(pos);
                                } else {
                                    selected_ids.push(id);
                                }
                            } else {
                                *selected_ids = vec![id];
                            }
                        }
                        None => {
                            if !shift_or_ctrl {
                                selected_ids.clear();
                            }
                        }
                    }
                    action = Canvas2DAction::SelectionChanged;
                } else if response.drag_started_by(egui::PointerButton::Primary) {
                    if let Some(id) = hit_id {
                        if !selected_ids.contains(&id) {
                            if shift_or_ctrl {
                                selected_ids.push(id);
                            } else {
                                *selected_ids = vec![id];
                            }
                            action = Canvas2DAction::SelectionChanged;
                        }
                        self.drag_op = Some(DragOperation::MoveObjects {
                            obj_ids: selected_ids.clone(),
                            start_world: press_world,
                            last_applied_delta: Vec2::ZERO,
                            undo_pushed: false,
                        });
                    } else {
                        self.drag_op = Some(DragOperation::MarqueeSelect {
                            start_world: press_world,
                            current_world: press_world,
                            additive: shift_or_ctrl,
                        });
                    }
                }
            }
        }

        if response.dragged_by(egui::PointerButton::Primary) {
            let snap = scene.grid.snap_increment;
            let snapped_w = snap_point_for_grid(w_raw, &scene.grid);
            if let Some(op) = &mut self.drag_op {
                match op {
                    DragOperation::MoveObjects {
                        obj_ids,
                        start_world,
                        last_applied_delta,
                        undo_pushed,
                    } => {
                        let total_delta = snap_delta_for_grid(w_raw - *start_world, &scene.grid);
                        let step = total_delta - *last_applied_delta;
                        if step.length_squared() > 1e-6 {
                            if !*undo_pushed {
                                undo_snapshot_cb(scene);
                                *undo_pushed = true;
                            }
                            for obj in scene.objects.iter_mut() {
                                if obj_ids.contains(&obj.id) {
                                    translate_object(obj, step);
                                }
                            }
                            *last_applied_delta = total_delta;
                            action = Canvas2DAction::SceneModified { status: None };
                        }
                    }
                    DragOperation::MoveVertex {
                        obj_id,
                        vertex_idx,
                        undo_pushed,
                    } => {
                        if !*undo_pushed {
                            undo_snapshot_cb(scene);
                            *undo_pushed = true;
                        }
                        if let Some(obj) = scene.objects.iter_mut().find(|o| o.id == *obj_id) {
                            match &mut obj.kind {
                                ShapeKind::StraightPolyline { points, .. }
                                | ShapeKind::FreehandSquiggle { points, .. } => {
                                    if let Some(pt) = points.get_mut(*vertex_idx) {
                                        *pt = snapped_w.to_array();
                                    }
                                }
                                ShapeKind::Polygon {
                                    points,
                                    regular_info,
                                    ..
                                } => {
                                    *regular_info = None;
                                    if let Some(pt) = points.get_mut(*vertex_idx) {
                                        *pt = snapped_w.to_array();
                                    }
                                }
                                _ => {}
                            }
                            action = Canvas2DAction::SceneModified {
                                status: None,
                            };
                        }
                    }
                    DragOperation::MoveDoor {
                        obj_id,
                        door_id,
                        undo_pushed,
                    } => {
                        let snap_inc = scene.grid.snap_increment;
                        let mid_snap = scene.grid.midpoint_snap;
                        let mid_tol = if mid_snap {
                            (14.0 / self.px_per_sq).clamp(0.18, 0.45)
                        } else {
                            0.0
                        };
                        let update = scene
                            .objects
                            .iter()
                            .find(|o| o.id == *obj_id)
                            .and_then(|obj| {
                                let cur_t = obj.doors.iter().find(|d| d.id == *door_id)?.t;
                                let (new_t, _, _, _, _) =
                                    project_point_onto_centerline_with_midpoint(
                                        w_raw, &obj.kind, snap_inc, mid_snap, mid_tol,
                                    )?;
                                ((cur_t - new_t).abs() > 1e-5).then_some(new_t)
                            });
                        if let Some(new_t) = update {
                            if !*undo_pushed {
                                undo_snapshot_cb(scene);
                                *undo_pushed = true;
                            }
                            if let Some(obj) = scene.objects.iter_mut().find(|o| o.id == *obj_id) {
                                if let Some(d) = obj.doors.iter_mut().find(|d| d.id == *door_id) {
                                    d.t = new_t;
                                }
                            }
                            action = Canvas2DAction::SceneModified { status: None };
                        }
                    }
                    DragOperation::MoveWindow {
                        obj_id,
                        window_id,
                        undo_pushed,
                    } => {
                        let snap_inc = scene.grid.snap_increment;
                        let mid_snap = scene.grid.midpoint_snap;
                        let mid_tol = if mid_snap {
                            (14.0 / self.px_per_sq).clamp(0.18, 0.45)
                        } else {
                            0.0
                        };
                        let update = scene
                            .objects
                            .iter()
                            .find(|o| o.id == *obj_id)
                            .and_then(|obj| {
                                let cur_t = obj.windows.iter().find(|w| w.id == *window_id)?.t;
                                let (new_t, _, _, _, _) =
                                    project_point_onto_centerline_with_midpoint(
                                        w_raw, &obj.kind, snap_inc, mid_snap, mid_tol,
                                    )?;
                                ((cur_t - new_t).abs() > 1e-5).then_some(new_t)
                            });
                        if let Some(new_t) = update {
                            if !*undo_pushed {
                                undo_snapshot_cb(scene);
                                *undo_pushed = true;
                            }
                            if let Some(obj) = scene.objects.iter_mut().find(|o| o.id == *obj_id) {
                                if let Some(w) =
                                    obj.windows.iter_mut().find(|w| w.id == *window_id)
                                {
                                    w.t = new_t;
                                }
                            }
                            action = Canvas2DAction::SceneModified { status: None };
                        }
                    }
                    DragOperation::MovePinHole {
                        obj_id,
                        pin_id,
                        undo_pushed,
                    } => {
                        let snap_inc = scene.grid.snap_increment;
                        let update = scene
                            .objects
                            .iter()
                            .find(|o| o.id == *obj_id)
                            .and_then(|obj| {
                                let cur_t = obj.pin_holes.iter().find(|p| p.id == *pin_id)?.t;
                                let (new_t, _, _, _) =
                                    project_point_onto_centerline(w_raw, &obj.kind, snap_inc)?;
                                ((cur_t - new_t).abs() > 1e-5).then_some(new_t)
                            });
                        if let Some(new_t) = update {
                            if !*undo_pushed {
                                undo_snapshot_cb(scene);
                                *undo_pushed = true;
                            }
                            if let Some(obj) = scene.objects.iter_mut().find(|o| o.id == *obj_id) {
                                if let Some(p) =
                                    obj.pin_holes.iter_mut().find(|p| p.id == *pin_id)
                                {
                                    p.t = new_t;
                                }
                            }
                            action = Canvas2DAction::SceneModified { status: None };
                        }
                    }
                    DragOperation::ResizeRectCorner {
                        obj_id,
                        opp_corner,
                        undo_pushed,
                        ..
                    } => {
                        let new_bounds = scene
                            .objects
                            .iter()
                            .find(|o| o.id == *obj_id)
                            .and_then(|obj| {
                                if let ShapeKind::Rectangle { rotation_rad, .. } = obj.kind {
                                    let (s, cs) = rotation_rad.sin_cos();
                                    let ux = Vec2::new(cs, s);
                                    let uy = Vec2::new(-s, cs);
                                    let drag_world = if rotation_rad.abs() < 1e-4 {
                                        snapped_w
                                    } else {
                                        w_raw
                                    };
                                    let d = drag_world - *opp_corner;
                                    let raw_w = d.dot(ux);
                                    let raw_h = d.dot(uy);
                                    let w_mag = if snap > 0.0 && rotation_rad.abs() >= 1e-4 {
                                        snap_scalar(raw_w.abs(), snap)
                                    } else {
                                        raw_w.abs()
                                    };
                                    let h_mag = if snap > 0.0 && rotation_rad.abs() >= 1e-4 {
                                        snap_scalar(raw_h.abs(), snap)
                                    } else {
                                        raw_h.abs()
                                    };
                                    if w_mag >= 0.2 && h_mag >= 0.2 {
                                        let w_signed = if raw_w >= 0.0 { w_mag } else { -w_mag };
                                        let h_signed = if raw_h >= 0.0 { h_mag } else { -h_mag };
                                        let new_c = *opp_corner
                                            + ux * (0.5 * w_signed)
                                            + uy * (0.5 * h_signed);
                                        return Some((
                                            [new_c.x - 0.5 * w_mag, new_c.y - 0.5 * h_mag],
                                            [new_c.x + 0.5 * w_mag, new_c.y + 0.5 * h_mag],
                                        ));
                                    }
                                }
                                None
                            });
                        if let Some((new_min, new_max)) = new_bounds {
                            if !*undo_pushed {
                                undo_snapshot_cb(scene);
                                *undo_pushed = true;
                            }
                            if let Some(obj) = scene.objects.iter_mut().find(|o| o.id == *obj_id) {
                                if let ShapeKind::Rectangle { min, max, .. } = &mut obj.kind {
                                    *min = new_min;
                                    *max = new_max;
                                }
                            }
                            action = Canvas2DAction::SceneModified { status: None };
                        }
                    }
                    DragOperation::ResizeCircleRadius {
                        obj_id,
                        undo_pushed,
                    } => {
                        if !*undo_pushed {
                            undo_snapshot_cb(scene);
                            *undo_pushed = true;
                        }
                        if let Some(obj) = scene.objects.iter_mut().find(|o| o.id == *obj_id) {
                            let is_spiral = obj.is_spiral_stairs();
                            let new_r = if let ShapeKind::Circle { center, radius, .. } = &mut obj.kind {
                                let c = Vec2::from_array(*center);
                                let inc = if snap > 0.0 { snap } else { 0.05 };
                                let r_min = if is_spiral { 0.5 } else { 0.25 };
                                *radius = snap_scalar(c.distance(w_raw), inc).max(r_min);
                                Some(*radius)
                            } else {
                                None
                            };
                            if let Some(nr) = new_r {
                                if is_spiral {
                                    obj.stairs.spiral_width_squares =
                                        obj.stairs.spiral_width_squares.min(nr);
                                }
                            }
                            action = Canvas2DAction::SceneModified {
                                status: None,
                            };
                        }
                    }
                    DragOperation::RotateObject {
                        obj_id,
                        pivot,
                        start_pointer_angle,
                        start_shape,
                        start_spiral_deg,
                        current_delta_rad,
                        undo_pushed,
                    } => {
                        let d = w_raw - *pivot;
                        if d.length_squared() > 1e-4 {
                            let cur_angle = d.y.atan2(d.x);
                            let mut delta = cur_angle - *start_pointer_angle;
                            while delta > std::f32::consts::PI {
                                delta -= std::f32::consts::TAU;
                            }
                            while delta < -std::f32::consts::PI {
                                delta += std::f32::consts::TAU;
                            }
                            let snap_angles = (snap > 0.0 && !ui.input(|i| i.modifiers.alt))
                                || ui.input(|i| i.modifiers.shift);
                            let applied_delta = if snap_angles {
                                match start_shape {
                                    ShapeKind::Circle { .. } => {
                                        let step = std::f32::consts::PI / 12.0;
                                        let start_rad = start_spiral_deg.to_radians();
                                        let snapped = ((start_rad + delta) / step).round() * step;
                                        snapped - start_rad
                                    }
                                    ShapeKind::Rectangle {
                                        rotation_rad: r0, ..
                                    } => {
                                        let step = std::f32::consts::PI / 12.0;
                                        let snapped = ((*r0 + delta) / step).round() * step;
                                        snapped - *r0
                                    }
                                    ShapeKind::Polygon {
                                        regular_info: Some(info),
                                        ..
                                    } => {
                                        let snapped =
                                            snap_polygon_angle(info.rotation_rad + delta, info.sides);
                                        snapped - info.rotation_rad
                                    }
                                    _ => {
                                        let step = std::f32::consts::PI / 12.0;
                                        (delta / step).round() * step
                                    }
                                }
                            } else {
                                delta
                            };
                            if (applied_delta - *current_delta_rad).abs() > 1e-4 {
                                if !*undo_pushed {
                                    undo_snapshot_cb(scene);
                                    *undo_pushed = true;
                                }
                                if let Some(obj) = scene.objects.iter_mut().find(|o| o.id == *obj_id)
                                {
                                    if obj.is_spiral_stairs() {
                                        obj.stairs.spiral_start_angle_deg =
                                            (*start_spiral_deg + applied_delta.to_degrees())
                                                .rem_euclid(360.0);
                                    } else {
                                        rotate_shape_from_snapshot(
                                            start_shape,
                                            &mut obj.kind,
                                            *pivot,
                                            applied_delta,
                                        );
                                    }
                                }
                                *current_delta_rad = applied_delta;
                                action = Canvas2DAction::SceneModified { status: None };
                            }
                        }
                    }
                    DragOperation::MarqueeSelect { current_world, .. } => {
                        *current_world = w_raw;
                    }
                }
            }
        }

        if response.drag_stopped() {
            if let Some(DragOperation::MarqueeSelect {
                start_world,
                current_world,
                additive,
            }) = self.drag_op.take()
            {
                let box_min = start_world.min(current_world);
                let box_max = start_world.max(current_world);
                if !additive {
                    selected_ids.clear();
                }
                let active_floor = scene.effective_active_floor();
                for obj in &scene.objects {
                    if !scene.is_object_active_in_scene(obj)
                        || !scene.is_floor_view_visible(obj.floor_level)
                        || obj.floor_level != active_floor
                    {
                        continue;
                    }
                    if let Some((bmin, bmax)) = object_bounds_grid(obj) {
                        let overlaps = bmax.x >= box_min.x
                            && bmin.x <= box_max.x
                            && bmax.y >= box_min.y
                            && bmin.y <= box_max.y;
                        if overlaps && !selected_ids.contains(&obj.id) {
                            selected_ids.push(obj.id);
                        }
                    }
                }
                action = Canvas2DAction::SelectionChanged;
            } else {
                self.drag_op = None;
            }
        }

        action
    }

    fn rotation_handle_geometry(&self, obj: &VectorObject, rect: Rect) -> Option<(Vec2, Pos2, Pos2)> {
        let active_delta = match &self.drag_op {
            Some(DragOperation::RotateObject {
                obj_id,
                current_delta_rad,
                ..
            }) if *obj_id == obj.id => *current_delta_rad,
            _ => 0.0,
        };
        let stem_px = 24.0_f32;
        match &obj.kind {
            ShapeKind::Circle { center, radius, .. } if obj.is_spiral_stairs() => {
                let pivot = Vec2::from_array(*center);
                let ang = obj.stairs.spiral_start_angle_deg.to_radians();
                let uy = Vec2::new(ang.cos(), ang.sin());
                let anchor_g = pivot + uy * radius.abs().max(0.2);
                let anchor_scr = self.grid_to_screen(anchor_g, rect);
                let knob_scr = anchor_scr + EguiVec2::new(uy.x, -uy.y) * stem_px;
                Some((pivot, anchor_scr, knob_scr))
            }
            ShapeKind::Rectangle {
                min,
                max,
                rotation_rad,
            } => {
                let x0 = min[0].min(max[0]);
                let x1 = min[0].max(max[0]);
                let y0 = min[1].min(max[1]);
                let y1 = min[1].max(max[1]);
                let pivot = Vec2::new(0.5 * (x0 + x1), 0.5 * (y0 + y1));
                let (s, cs) = rotation_rad.sin_cos();
                let uy = Vec2::new(-s, cs);
                let anchor_g = pivot + uy * (0.5 * (y1 - y0));
                let anchor_scr = self.grid_to_screen(anchor_g, rect);
                let knob_scr = anchor_scr + EguiVec2::new(uy.x, -uy.y) * stem_px;
                Some((pivot, anchor_scr, knob_scr))
            }
            ShapeKind::Polygon {
                regular_info: Some(info),
                ..
            } => {
                let pivot = Vec2::from_array(info.center);
                let ang = info.rotation_rad + std::f32::consts::FRAC_PI_2;
                let uy = Vec2::new(ang.cos(), ang.sin());
                let anchor_g = pivot + uy * info.radius.abs().max(0.1);
                let anchor_scr = self.grid_to_screen(anchor_g, rect);
                let knob_scr = anchor_scr + EguiVec2::new(uy.x, -uy.y) * stem_px;
                Some((pivot, anchor_scr, knob_scr))
            }
            ShapeKind::Polygon { points, .. } | ShapeKind::FreehandSquiggle { points, .. } => {
                let min_pts = if matches!(obj.kind, ShapeKind::Polygon { .. }) {
                    3
                } else {
                    2
                };
                if points.len() < min_pts {
                    return None;
                }
                let mut bmin = Vec2::splat(f32::MAX);
                let mut bmax = Vec2::splat(f32::MIN);
                for &p in points {
                    let v = Vec2::from_array(p);
                    bmin = bmin.min(v);
                    bmax = bmax.max(v);
                }
                let pivot = bmin.lerp(bmax, 0.5);
                let (s, cs) = active_delta.sin_cos();
                let uy = Vec2::new(-s, cs);
                let max_proj = points
                    .iter()
                    .map(|p| (Vec2::from_array(*p) - pivot).dot(uy))
                    .fold(0.0_f32, f32::max)
                    .max(0.15);
                let anchor_g = pivot + uy * max_proj;
                let anchor_scr = self.grid_to_screen(anchor_g, rect);
                let knob_scr = anchor_scr + EguiVec2::new(uy.x, -uy.y) * stem_px;
                Some((pivot, anchor_scr, knob_scr))
            }
            _ => None,
        }
    }

    fn find_handle_hit(
        &self,
        obj: &VectorObject,
        p_screen: Pos2,
        w_raw: Vec2,
        rect: Rect,
        touch: CanvasTouchOptions,
    ) -> Option<DragOperation> {
        let hit_r = if touch.touch_friendly { 20.0_f32 } else { 9.0_f32 };
        let rot_hit_r = if touch.touch_friendly { 22.0_f32 } else { 10.5_f32 };
        if let Some((pivot, _, knob_scr)) = self.rotation_handle_geometry(obj, rect) {
            if knob_scr.distance(p_screen) <= rot_hit_r {
                let d = w_raw - pivot;
                let start_ang = if d.length_squared() > 1e-6 {
                    d.y.atan2(d.x)
                } else {
                    std::f32::consts::FRAC_PI_2
                };
                return Some(DragOperation::RotateObject {
                    obj_id: obj.id,
                    pivot,
                    start_pointer_angle: start_ang,
                    start_shape: obj.kind.clone(),
                    start_spiral_deg: obj.stairs.spiral_start_angle_deg,
                    current_delta_rad: 0.0,
                    undo_pushed: false,
                });
            }
        }
        if obj.supports_doors() && !obj.doors.is_empty() {
            let (pts, closed, _) = shape_centerline_points_grid(&obj.kind);
            for d in &obj.doors {
                if let Some((pos, _)) = sample_centerline_at_t(&pts, closed, d.t) {
                    if self.grid_to_screen(pos, rect).distance(p_screen) <= hit_r {
                        return Some(DragOperation::MoveDoor {
                            obj_id: obj.id,
                            door_id: d.id,
                            undo_pushed: false,
                        });
                    }
                }
            }
        }
        if obj.supports_windows() && !obj.windows.is_empty() {
            let (pts, closed, _) = shape_centerline_points_grid(&obj.kind);
            for w in &obj.windows {
                if let Some((pos, _)) = sample_centerline_at_t(&pts, closed, w.t) {
                    if self.grid_to_screen(pos, rect).distance(p_screen) <= hit_r {
                        return Some(DragOperation::MoveWindow {
                            obj_id: obj.id,
                            window_id: w.id,
                            undo_pushed: false,
                        });
                    }
                }
            }
        }
        if obj.supports_pin_holes() && !obj.pin_holes.is_empty() {
            let (pts, closed, _) = shape_centerline_points_grid(&obj.kind);
            for pin in &obj.pin_holes {
                if let Some((pos, _)) = sample_centerline_at_t(&pts, closed, pin.t) {
                    if self.grid_to_screen(pos, rect).distance(p_screen) <= hit_r {
                        return Some(DragOperation::MovePinHole {
                            obj_id: obj.id,
                            pin_id: pin.id,
                            undo_pushed: false,
                        });
                    }
                }
            }
        }
        match &obj.kind {
            ShapeKind::StraightPolyline { points, .. }
            | ShapeKind::FreehandSquiggle { points, .. }
            | ShapeKind::Polygon { points, .. } => {
                for (i, &p) in points.iter().enumerate() {
                    let sp = self.grid_to_screen(Vec2::from_array(p), rect);
                    if sp.distance(p_screen) <= hit_r {
                        return Some(DragOperation::MoveVertex {
                            obj_id: obj.id,
                            vertex_idx: i,
                            undo_pushed: false,
                        });
                    }
                }
            }
            ShapeKind::Rectangle {
                min,
                max,
                rotation_rad,
            } => {
                let corners = rect_corners_grid(*min, *max, *rotation_rad);
                for (i, &c) in corners.iter().enumerate() {
                    if self.grid_to_screen(c, rect).distance(p_screen) <= hit_r {
                        return Some(DragOperation::ResizeRectCorner {
                            obj_id: obj.id,
                            corner_idx: i,
                            opp_corner: corners[(i + 2) % 4],
                            undo_pushed: false,
                        });
                    }
                }
            }
            ShapeKind::Circle { center, radius, .. } => {
                let c = Vec2::from_array(*center);
                let handles = [
                    c + Vec2::new(*radius, 0.0),
                    c + Vec2::new(-*radius, 0.0),
                    c + Vec2::new(0.0, *radius),
                    c + Vec2::new(0.0, -*radius),
                ];
                for h in handles {
                    if self.grid_to_screen(h, rect).distance(p_screen) <= hit_r {
                        return Some(DragOperation::ResizeCircleRadius {
                            obj_id: obj.id,
                            undo_pushed: false,
                        });
                    }
                }
            }
        }
        None
    }

    fn handle_polyline_tool(
        &mut self,
        response: &egui::Response,
        w_snap: Vec2,
        is_polygon: bool,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        if response.double_clicked() || response.secondary_clicked() {
            if let Some(a) = self.commit_polyline_draft(scene, selected_ids, undo_snapshot_cb) {
                return a;
            }
            return Canvas2DAction::None;
        }

        if response.clicked_by(egui::PointerButton::Primary) {
            match &mut self.draft {
                ActiveDraft::Polyline { points, is_polygon: poly_flag }
                    if *poly_flag == is_polygon =>
                {
                    if points.len() >= 3 && w_snap.distance(points[0]) < 0.25 {
                        // Close shape!
                        let pts: Vec<[f32; 2]> = points.iter().map(|p| p.to_array()).collect();
                        self.draft = ActiveDraft::None;
                        undo_snapshot_cb(scene);
                        let id = if is_polygon {
                            let n = scene.objects.len() + 1;
                            scene.add_object(
                                format!("Polygon {n}"),
                                ShapeKind::Polygon {
                                    points: pts,
                                    holes: Vec::new(),
                                    regular_info: None,
                                },
                                crate::model::FillMode::Hollow,
                            )
                        } else {
                            let n = scene.objects.len() + 1;
                            scene.add_object(
                                format!("Wall Loop {n}"),
                                ShapeKind::StraightPolyline {
                                    points: pts,
                                    closed: true,
                                },
                                crate::model::FillMode::Hollow,
                            )
                        };
                        *selected_ids = vec![id];
                        return Canvas2DAction::SceneModified {
                            status: Some("Created enclosed shape.".into()),
                        };
                    }
                    if points.last().map_or(true, |last| last.distance(w_snap) > 0.02) {
                        points.push(w_snap);
                    }
                }
                _ => {
                    self.draft = ActiveDraft::Polyline {
                        points: vec![w_snap],
                        is_polygon,
                    };
                }
            }
        }
        Canvas2DAction::None
    }

    fn commit_polyline_draft(
        &mut self,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Option<Canvas2DAction> {
        let draft = std::mem::replace(&mut self.draft, ActiveDraft::None);
        if let ActiveDraft::Polyline { points, is_polygon } = draft {
            if is_polygon {
                if points.len() >= 3 {
                    undo_snapshot_cb(scene);
                    let pts: Vec<[f32; 2]> = points.iter().map(|p| p.to_array()).collect();
                    let n = scene.objects.len() + 1;
                    let id = scene.add_object(
                        format!("Polygon {n}"),
                        ShapeKind::Polygon {
                            points: pts,
                            holes: Vec::new(),
                            regular_info: None,
                        },
                        crate::model::FillMode::Hollow,
                    );
                    *selected_ids = vec![id];
                    return Some(Canvas2DAction::SceneModified {
                        status: Some("Added Polygon.".into()),
                    });
                }
            } else if points.len() >= 2 {
                undo_snapshot_cb(scene);
                let pts: Vec<[f32; 2]> = points.iter().map(|p| p.to_array()).collect();
                let n = scene.objects.len() + 1;
                let id = scene.add_object(
                    format!("Wall Line {n}"),
                    ShapeKind::StraightPolyline {
                        points: pts,
                        closed: false,
                    },
                    crate::model::FillMode::Hollow,
                );
                *selected_ids = vec![id];
                return Some(Canvas2DAction::SceneModified {
                    status: Some("Added Straight Wall Line.".into()),
                });
            }
        } else {
            self.draft = draft;
        }
        None
    }

    fn handle_freehand_tool(
        &mut self,
        response: &egui::Response,
        w_raw: Vec2,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        if response.drag_started_by(egui::PointerButton::Primary) {
            let start = snap_point_for_grid(w_raw, &scene.grid);
            self.draft = ActiveDraft::Freehand {
                points: vec![start],
            };
        } else if response.dragged_by(egui::PointerButton::Primary) {
            if let ActiveDraft::Freehand { points } = &mut self.draft {
                if points.last().map_or(true, |last| last.distance(w_raw) >= 0.08) {
                    points.push(w_raw);
                }
            }
        } else if response.drag_stopped() {
            let draft = std::mem::replace(&mut self.draft, ActiveDraft::None);
            if let ActiveDraft::Freehand { points } = draft {
                if points.len() >= 2 {
                    let mut simp = rdp_simplify(&points, 0.045);
                    if simp.len() >= 2 {
                        let start = simp[0];
                        let end = *simp.last().unwrap();
                        let closed = simp.len() >= 4 && start.distance(end) <= 0.45;
                        if closed {
                            if start.distance(end) < 0.25 {
                                simp.pop();
                            }
                        } else {
                            simp[0] = snap_point_for_grid(simp[0], &scene.grid);
                            let last = simp.len() - 1;
                            simp[last] = snap_point_for_grid(simp[last], &scene.grid);
                        }
                        if (closed && simp.len() >= 3) || (!closed && simp.len() >= 2) {
                            undo_snapshot_cb(scene);
                            let pts: Vec<[f32; 2]> = simp.iter().map(|p| p.to_array()).collect();
                            let n = scene.objects.len() + 1;
                            let id = scene.add_object(
                                format!("Freehand Wall {n}"),
                                ShapeKind::FreehandSquiggle {
                                    points: pts,
                                    closed,
                                    smooth_passes: 2,
                                    snap_points: false,
                                },
                                crate::model::FillMode::Hollow,
                            );
                            *selected_ids = vec![id];
                            return Canvas2DAction::SceneModified {
                                status: Some(if closed {
                                    "Added closed Freehand curve.".into()
                                } else {
                                    "Added Freehand squiggle wall.".into()
                                }),
                            };
                        }
                    }
                }
            }
        }
        Canvas2DAction::None
    }

    fn handle_rectangle_tool(
        &mut self,
        response: &egui::Response,
        w_snap: Vec2,
        is_floor: bool,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        if response.drag_started_by(egui::PointerButton::Primary) {
            self.draft = ActiveDraft::Rectangle {
                start: w_snap,
                current: w_snap,
                is_floor,
            };
        } else if response.dragged_by(egui::PointerButton::Primary) {
            if let ActiveDraft::Rectangle { current, .. } = &mut self.draft {
                *current = w_snap;
            }
        } else if response.drag_stopped() {
            let draft = std::mem::replace(&mut self.draft, ActiveDraft::None);
            if let ActiveDraft::Rectangle {
                start,
                current,
                is_floor: floor_flag,
            } = draft
            {
                let min = [start.x.min(current.x), start.y.min(current.y)];
                let max = [start.x.max(current.x), start.y.max(current.y)];
                if (max[0] - min[0]) >= 0.2 && (max[1] - min[1]) >= 0.2 {
                    undo_snapshot_cb(scene);
                    let n = scene.objects.len() + 1;
                    let (name, fill_mode) = if floor_flag {
                        (format!("Floor {n}"), FillMode::Floor)
                    } else {
                        (format!("Room {n}"), FillMode::Hollow)
                    };
                    let id = scene.add_object(
                        name,
                        ShapeKind::Rectangle {
                            min,
                            max,
                            rotation_rad: 0.0,
                        },
                        fill_mode,
                    );
                    if floor_flag {
                        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == id) {
                            o.floor = Some(FloorConfig::default());
                        }
                    }
                    *selected_ids = vec![id];
                    return Canvas2DAction::SceneModified {
                        status: Some(if floor_flag {
                            "Added standalone Floor element.".into()
                        } else {
                            "Added Rectangle.".into()
                        }),
                    };
                }
            }
        }
        Canvas2DAction::None
    }

    fn connector_placement_rect(
        w_raw: Vec2,
        is_stairs: bool,
        facing_quadrant: u8,
        grid: &GridConfig,
        stairs_length: f32,
        stairs_width: f32,
    ) -> ([f32; 2], [f32; 2], f32) {
        let q = facing_quadrant % 4;
        let rot = (q as f32) * std::f32::consts::FRAC_PI_2;
        let (uw, uh) = if is_stairs {
            (stairs_length.clamp(0.5, 20.0), stairs_width.clamp(0.25, 12.0))
        } else {
            (1.0_f32, 1.0_f32)
        };
        let eff_half = if q % 2 == 0 {
            Vec2::new(uw * 0.5, uh * 0.5)
        } else {
            Vec2::new(uh * 0.5, uw * 0.5)
        };
        let center = if grid.is_hex() {
            snap_point_for_grid(w_raw, grid)
        } else {
            let corner = snap_point(w_raw - eff_half, grid.snap_increment);
            corner + eff_half
        };
        (
            [center.x - uw * 0.5, center.y - uh * 0.5],
            [center.x + uw * 0.5, center.y + uh * 0.5],
            rot,
        )
    }

    fn handle_connector_tool(
        &mut self,
        response: &egui::Response,
        w_raw: Vec2,
        is_stairs: bool,
        params: ConnectorToolParams,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        if response.clicked_by(egui::PointerButton::Secondary) {
            return Canvas2DAction::RotateConnectorFacing;
        }
        if response.clicked_by(egui::PointerButton::Primary) {
            undo_snapshot_cb(scene);
            let n = scene.objects.len() + 1;
            if is_stairs && params.stairs_spiral {
                let center = snap_point_for_grid(w_raw, &scene.grid);
                let r = params.spiral_radius.clamp(0.5, 8.0);
                let id = scene.add_object(
                    format!("Spiral Stairs {n}"),
                    ShapeKind::Circle {
                        center: [center.x, center.y],
                        radius: r,
                        segments: 32,
                    },
                    FillMode::Stairs,
                );
                if let Some(o) = scene.objects.iter_mut().find(|o| o.id == id) {
                    o.stairs.material = params.stairs_material;
                    o.stairs.step_count = 12;
                    o.stairs.spiral_width_squares =
                        params.spiral_width.clamp(0.25_f32.min(r), r);
                    o.stairs.spiral_sweep_deg = params.spiral_sweep_deg.clamp(45.0, 360.0);
                    o.stairs.spiral_start_angle_deg =
                        ((params.facing_quadrant % 4) as f32 * 90.0) % 360.0;
                    o.stairs.spiral_clockwise = params.spiral_clockwise;
                }
                *selected_ids = vec![id];
                return Canvas2DAction::SceneModified {
                    status: Some("Placed Spiral Stairs connecting up to next floor.".into()),
                };
            }
            let (min, max, rotation_rad) = Self::connector_placement_rect(
                w_raw,
                is_stairs,
                params.facing_quadrant,
                &scene.grid,
                params.stairs_length,
                params.stairs_width,
            );
            let (name, fill_mode) = if is_stairs {
                (format!("Stairs {n}"), FillMode::Stairs)
            } else {
                (format!("Ladder {n}"), FillMode::Ladder)
            };
            let id = scene.add_object(
                name,
                ShapeKind::Rectangle {
                    min,
                    max,
                    rotation_rad,
                },
                fill_mode,
            );
            if let Some(o) = scene.objects.iter_mut().find(|o| o.id == id) {
                if is_stairs {
                    o.stairs.material = params.stairs_material;
                } else {
                    o.ladder.material = params.ladder_material;
                }
            }
            *selected_ids = vec![id];
            return Canvas2DAction::SceneModified {
                status: Some(if is_stairs {
                    "Placed 2x1 Stairs connecting up to next floor.".into()
                } else {
                    "Placed 1x1 Ladder connecting up to next floor.".into()
                }),
            };
        }
        Canvas2DAction::None
    }

    fn handle_circle_tool(
        &mut self,
        response: &egui::Response,
        w_raw: Vec2,
        w_snap: Vec2,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        let inc = if scene.grid.snap_increment > 0.0 {
            scene.grid.snap_increment
        } else {
            0.05
        };
        if response.drag_started_by(egui::PointerButton::Primary) {
            self.draft = ActiveDraft::Circle {
                center: w_snap,
                radius: inc,
            };
        } else if response.dragged_by(egui::PointerButton::Primary) {
            if let ActiveDraft::Circle { center, radius } = &mut self.draft {
                *radius = snap_scalar(center.distance(w_raw), inc).max(inc);
            }
        } else if response.drag_stopped() {
            let draft = std::mem::replace(&mut self.draft, ActiveDraft::None);
            if let ActiveDraft::Circle { center, radius } = draft {
                if radius >= 0.2 {
                    undo_snapshot_cb(scene);
                    let n = scene.objects.len() + 1;
                    let id = scene.add_object(
                        format!("Circle {n}"),
                        ShapeKind::Circle {
                            center: center.to_array(),
                            radius,
                            segments: 32,
                        },
                        crate::model::FillMode::Hollow,
                    );
                    *selected_ids = vec![id];
                    return Canvas2DAction::SceneModified {
                        status: Some("Added Circle.".into()),
                    };
                }
            }
        }
        Canvas2DAction::None
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_regular_poly_tool(
        &mut self,
        response: &egui::Response,
        w_raw: Vec2,
        w_snap: Vec2,
        sides: u32,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        let inc = if scene.grid.snap_increment > 0.0 {
            scene.grid.snap_increment
        } else {
            0.05
        };
        if response.drag_started_by(egui::PointerButton::Primary) {
            self.draft = ActiveDraft::RegularPolygon {
                center: w_snap,
                radius: inc,
                rotation_rad: 0.0,
                sides: sides.clamp(3, 12),
            };
        } else if response.dragged_by(egui::PointerButton::Primary) {
            if let ActiveDraft::RegularPolygon {
                center,
                radius,
                rotation_rad,
                sides,
            } = &mut self.draft
            {
                let d = w_raw - *center;
                if scene.grid.is_hex() && *sides == 6 && scene.grid.snap_increment > 0.0 {
                    let d_snap = w_snap - *center;
                    if d_snap.length() >= 0.15 {
                        *radius = d_snap.length();
                        *rotation_rad = snap_polygon_angle(d_snap.y.atan2(d_snap.x), *sides);
                    } else {
                        *radius = snap_scalar(d.length(), inc).max(inc);
                        if d.length_squared() > 1e-4 {
                            *rotation_rad = snap_polygon_angle(d.y.atan2(d.x), *sides);
                        }
                    }
                } else {
                    *radius = snap_scalar(d.length(), inc).max(inc);
                    if d.length_squared() > 1e-4 {
                        let raw_ang = d.y.atan2(d.x);
                        *rotation_rad = if scene.grid.snap_increment > 0.0 {
                            snap_polygon_angle(raw_ang, *sides)
                        } else {
                            raw_ang
                        };
                    }
                }
            }
        } else if response.drag_stopped() {
            let draft = std::mem::replace(&mut self.draft, ActiveDraft::None);
            if let ActiveDraft::RegularPolygon {
                center,
                radius,
                rotation_rad,
                sides,
            } = draft
            {
                if radius >= 0.2 {
                    undo_snapshot_cb(scene);
                    let info = RegularPolyInfo {
                        center: center.to_array(),
                        radius,
                        sides,
                        rotation_rad,
                    };
                    let points = info.compute_points();
                    let n = scene.objects.len() + 1;
                    let id = scene.add_object(
                        format!("{sides}-Gon {n}"),
                        ShapeKind::Polygon {
                            points,
                            holes: Vec::new(),
                            regular_info: Some(info),
                        },
                        crate::model::FillMode::Hollow,
                    );
                    *selected_ids = vec![id];
                    return Canvas2DAction::SceneModified {
                        status: Some(format!("Added {sides}-sided Polygon.")),
                    };
                }
            }
        }
        Canvas2DAction::None
    }

    fn find_nearest_opening_wall_hit(
        &self,
        w_raw: Vec2,
        scene: &SceneConfig,
        for_windows: bool,
    ) -> Option<(usize, f32, Vec2, Vec2, bool)> {
        let active_floor = scene.effective_active_floor();
        let tol = (18.0 / self.px_per_sq).max(0.32);
        let mid_snap = scene.grid.midpoint_snap;
        let mid_tol = if mid_snap {
            (14.0 / self.px_per_sq).clamp(0.18, 0.45)
        } else {
            0.0
        };
        let mut best: Option<(usize, f32, Vec2, Vec2, f32, bool)> = None;
        for (idx, obj) in scene.objects.iter().enumerate().rev() {
            let supported = if for_windows {
                obj.supports_windows()
            } else {
                obj.supports_doors()
            };
            if !scene.is_object_active_in_scene(obj)
                || !scene.is_floor_view_visible(obj.floor_level)
                || obj.floor_level != active_floor
                || !supported
            {
                continue;
            }
            if let Some((t, pos, tan, raw_dist, snapped_mid)) =
                project_point_onto_centerline_with_midpoint(
                    w_raw,
                    &obj.kind,
                    scene.grid.snap_increment,
                    mid_snap,
                    mid_tol,
                )
            {
                if raw_dist <= tol && best.as_ref().map_or(true, |b| raw_dist < b.4) {
                    best = Some((idx, t, pos, tan, raw_dist, snapped_mid));
                }
            }
        }
        best.map(|(idx, t, pos, tan, _, snapped_mid)| (idx, t, pos, tan, snapped_mid))
    }

    fn find_nearest_door_wall_hit(
        &self,
        w_raw: Vec2,
        scene: &SceneConfig,
    ) -> Option<(usize, f32, Vec2, Vec2, bool)> {
        self.find_nearest_opening_wall_hit(w_raw, scene, false)
    }

    fn find_nearest_window_wall_hit(
        &self,
        w_raw: Vec2,
        scene: &SceneConfig,
    ) -> Option<(usize, f32, Vec2, Vec2, bool)> {
        self.find_nearest_opening_wall_hit(w_raw, scene, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_door_tool(
        &mut self,
        response: &egui::Response,
        rect: Rect,
        p_screen: Pos2,
        w_raw: Vec2,
        door_width_squares: f32,
        door_height_pct: f32,
        touch: CanvasTouchOptions,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        let active_floor = scene.effective_active_floor();
        let remove_clicked = response.secondary_clicked()
            || (touch.erase_mode && response.clicked_by(egui::PointerButton::Primary));
        if remove_clicked {
            let mut hit_door: Option<(usize, usize)> = None;
            let mut best_px = f32::MAX;
            let min_px = if touch.touch_friendly { 24.0 } else { 12.0 };
            for (oi, obj) in scene.objects.iter().enumerate().rev() {
                if !scene.is_object_active_in_scene(obj)
                    || !scene.is_floor_view_visible(obj.floor_level)
                    || obj.floor_level != active_floor
                    || !obj.supports_doors()
                    || obj.doors.is_empty()
                {
                    continue;
                }
                let (pts, closed, _) = shape_centerline_points_grid(&obj.kind);
                for (di, d) in obj.doors.iter().enumerate() {
                    if let Some((pos, _)) = sample_centerline_at_t(&pts, closed, d.t) {
                        let d_px = self.grid_to_screen(pos, rect).distance(p_screen);
                        let max_px = (d.width_squares * 0.5 * self.px_per_sq).max(min_px);
                        if d_px <= max_px && d_px < best_px {
                            best_px = d_px;
                            hit_door = Some((oi, di));
                        }
                    }
                }
            }
            if let Some((oi, di)) = hit_door {
                undo_snapshot_cb(scene);
                scene.objects[oi].doors.remove(di);
                return Canvas2DAction::SceneModified {
                    status: Some("Removed door.".into()),
                };
            }
            if touch.erase_mode {
                return Canvas2DAction::None;
            }
        }

        if response.clicked_by(egui::PointerButton::Primary) {
            if let Some((idx, t, _, _, _)) = self.find_nearest_door_wall_hit(w_raw, scene) {
                undo_snapshot_cb(scene);
                let door_id = scene.alloc_id();
                let obj_id = scene.objects[idx].id;
                let obj_name = scene.objects[idx].name.clone();
                scene.objects[idx].doors.push(WallDoor::new_with_height_pct(
                    door_id,
                    t,
                    door_width_squares.clamp(0.25, 4.0),
                    door_height_pct.clamp(20.0, 100.0),
                ));
                *selected_ids = vec![obj_id];
                return Canvas2DAction::SceneModified {
                    status: Some(format!(
                        "Added {:.2}\" doorway to '{}'.",
                        door_width_squares * scene.grid.square_size_in,
                        obj_name
                    )),
                };
            } else {
                let tol_hit = (12.0 / self.px_per_sq).max(0.18);
                if scene.objects.iter().any(|o| {
                    scene.is_object_active_in_scene(o)
                        && scene.is_floor_view_visible(o.floor_level)
                        && o.floor_level == active_floor
                        && !o.supports_doors()
                        && hit_test_object(w_raw, o, tol_hit)
                }) {
                    return Canvas2DAction::Status(
                        "Doors only apply to non-filled (open or Hollow) walls.".into(),
                    );
                }
            }
        }

        Canvas2DAction::None
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_window_tool(
        &mut self,
        response: &egui::Response,
        rect: Rect,
        p_screen: Pos2,
        w_raw: Vec2,
        params: WindowToolParams,
        touch: CanvasTouchOptions,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        let active_floor = scene.effective_active_floor();
        let remove_clicked = response.secondary_clicked()
            || (touch.erase_mode && response.clicked_by(egui::PointerButton::Primary));
        if remove_clicked {
            let mut hit_win: Option<(usize, usize)> = None;
            let mut best_px = f32::MAX;
            let min_px = if touch.touch_friendly { 24.0 } else { 12.0 };
            for (oi, obj) in scene.objects.iter().enumerate().rev() {
                if !scene.is_object_active_in_scene(obj)
                    || !scene.is_floor_view_visible(obj.floor_level)
                    || obj.floor_level != active_floor
                    || !obj.supports_windows()
                    || obj.windows.is_empty()
                {
                    continue;
                }
                let (pts, closed, _) = shape_centerline_points_grid(&obj.kind);
                for (wi, w) in obj.windows.iter().enumerate() {
                    if let Some((pos, _)) = sample_centerline_at_t(&pts, closed, w.t) {
                        let d_px = self.grid_to_screen(pos, rect).distance(p_screen);
                        let max_px = (w.width_squares * 0.5 * self.px_per_sq).max(min_px);
                        if d_px <= max_px && d_px < best_px {
                            best_px = d_px;
                            hit_win = Some((oi, wi));
                        }
                    }
                }
            }
            if let Some((oi, wi)) = hit_win {
                undo_snapshot_cb(scene);
                scene.objects[oi].windows.remove(wi);
                return Canvas2DAction::SceneModified {
                    status: Some("Removed window.".into()),
                };
            }
            if touch.erase_mode {
                return Canvas2DAction::None;
            }
        }

        if response.clicked_by(egui::PointerButton::Primary) {
            if let Some((idx, t, _, _, _)) = self.find_nearest_window_wall_hit(w_raw, scene) {
                undo_snapshot_cb(scene);
                let win_id = scene.alloc_id();
                let obj_id = scene.objects[idx].id;
                let obj_name = scene.objects[idx].name.clone();
                let is_roof = scene.objects[idx].is_roof();
                scene.objects[idx].windows.push(WallWindow::new_with_height_pct(
                    win_id,
                    t,
                    params.width_squares.clamp(0.25, 4.0),
                    params.height_pct.clamp(20.0, 100.0),
                ));
                *selected_ids = vec![obj_id];
                let kind_word = if is_roof { "dormer window" } else { "window" };
                return Canvas2DAction::SceneModified {
                    status: Some(format!(
                        "Added {:.2}\" {} ({:.0}% height) to '{}'.",
                        params.width_squares * scene.grid.square_size_in,
                        kind_word,
                        params.height_pct.clamp(20.0, 100.0),
                        obj_name
                    )),
                };
            } else {
                let tol_hit = (12.0 / self.px_per_sq).max(0.18);
                if scene.objects.iter().any(|o| {
                    scene.is_object_active_in_scene(o)
                        && scene.is_floor_view_visible(o.floor_level)
                        && o.floor_level == active_floor
                        && !o.supports_windows()
                        && hit_test_object(w_raw, o, tol_hit)
                }) {
                    return Canvas2DAction::Status(
                        "Windows only apply to open walls, Hollow shapes, and Roofs.".into(),
                    );
                }
            }
        }

        Canvas2DAction::None
    }

    fn find_nearest_column_vertex_hit(
        &self,
        p_screen: Pos2,
        rect: Rect,
        scene: &SceneConfig,
    ) -> Option<(usize, usize, Vec2, Vec2)> {
        let active_floor = scene.effective_active_floor();
        let max_px = 16.0_f32;
        let mut best: Option<(f32, usize, usize, Vec2, Vec2)> = None;
        for (oi, obj) in scene.objects.iter().enumerate().rev() {
            if !scene.is_object_active_in_scene(obj)
                || !scene.is_floor_view_visible(obj.floor_level)
                || obj.floor_level != active_floor
                || !obj.supports_columns()
            {
                continue;
            }
            for (vi, (pos_g, along)) in object_column_vertices_grid(&obj.kind).into_iter().enumerate() {
                let sp = self.grid_to_screen(pos_g, rect);
                let d_px = sp.distance(p_screen);
                if d_px <= max_px && best.map_or(true, |(bd, ..)| d_px < bd) {
                    best = Some((d_px, oi, vi, pos_g, along));
                }
            }
        }
        best.map(|(_, oi, vi, pos, along)| (oi, vi, pos, along))
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_column_tool(
        &mut self,
        response: &egui::Response,
        rect: Rect,
        p_screen: Pos2,
        params: ColumnToolParams,
        touch: CanvasTouchOptions,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        let active_floor = scene.effective_active_floor();
        let remove_clicked = response.secondary_clicked()
            || (touch.erase_mode && response.clicked_by(egui::PointerButton::Primary));
        if remove_clicked {
            let mut hit_col: Option<(usize, usize)> = None;
            let mut best_px = f32::MAX;
            let max_px = if touch.touch_friendly { 26.0 } else { 16.0 };
            for (oi, obj) in scene.objects.iter().enumerate().rev() {
                if !scene.is_object_active_in_scene(obj)
                    || !scene.is_floor_view_visible(obj.floor_level)
                    || obj.floor_level != active_floor
                    || obj.columns.is_empty()
                {
                    continue;
                }
                let verts = object_column_vertices_grid(&obj.kind);
                for (ci, col) in obj.columns.iter().enumerate() {
                    if let Some(&(pos_g, _)) = verts.get(col.vertex_idx) {
                        let d_px = self.grid_to_screen(pos_g, rect).distance(p_screen);
                        if d_px <= max_px && d_px < best_px {
                            best_px = d_px;
                            hit_col = Some((oi, ci));
                        }
                    }
                }
            }
            if let Some((oi, ci)) = hit_col {
                undo_snapshot_cb(scene);
                scene.objects[oi].columns.remove(ci);
                return Canvas2DAction::SceneModified {
                    status: Some("Removed column.".into()),
                };
            }
            if touch.erase_mode {
                return Canvas2DAction::None;
            }
        }

        if response.clicked_by(egui::PointerButton::Primary) {
            if let Some((oi, vi, _, _)) = self.find_nearest_column_vertex_hit(p_screen, rect, scene) {
                undo_snapshot_cb(scene);
                let obj_id = scene.objects[oi].id;
                let obj_name = scene.objects[oi].name.clone();
                if let Some(existing) = scene.objects[oi]
                    .columns
                    .iter_mut()
                    .find(|c| c.vertex_idx == vi)
                {
                    existing.shape = params.shape;
                    existing.material = params.material;
                    existing.size_mm = params.size_mm.clamp(4.0, 40.0);
                    *selected_ids = vec![obj_id];
                    return Canvas2DAction::SceneModified {
                        status: Some(format!(
                            "Updated {} {} column on '{}' vertex #{}.",
                            params.material.label(),
                            params.shape.label(),
                            obj_name,
                            vi + 1
                        )),
                    };
                } else {
                    let col_id = scene.alloc_id();
                    scene.objects[oi].columns.push(WallColumn::new(
                        col_id,
                        vi,
                        params.shape,
                        params.material,
                        params.size_mm.clamp(4.0, 40.0),
                    ));
                    *selected_ids = vec![obj_id];
                    return Canvas2DAction::SceneModified {
                        status: Some(format!(
                            "Added {} {} column to '{}' vertex #{}.",
                            params.material.label(),
                            params.shape.label(),
                            obj_name,
                            vi + 1
                        )),
                    };
                }
            }
        }

        Canvas2DAction::None
    }

    fn find_nearest_pin_hole_wall_hit(
        &self,
        p_screen: Pos2,
        w_raw: Vec2,
        rect: Rect,
        scene: &SceneConfig,
    ) -> Option<(usize, f32, Vec2, bool)> {
        let active_floor = scene.effective_active_floor();
        let tol = (18.0 / self.px_per_sq).max(0.32);
        let mut best: Option<(usize, f32, Vec2, bool, f32)> = None;
        for (idx, obj) in scene.objects.iter().enumerate().rev() {
            if !scene.is_object_active_in_scene(obj)
                || !scene.is_floor_view_visible(obj.floor_level)
                || obj.floor_level != active_floor
                || !obj.supports_pin_holes()
            {
                continue;
            }
            let mut probe = w_raw;
            if scene.grid.snap_increment > 0.0 {
                let mut snapped_vtx = false;
                for (vpos, _) in object_column_vertices_grid(&obj.kind) {
                    if self.grid_to_screen(vpos, rect).distance(p_screen) <= 10.0 {
                        probe = vpos;
                        snapped_vtx = true;
                        break;
                    }
                }
                if !snapped_vtx {
                    probe = snap_point_for_grid(w_raw, &scene.grid);
                }
            }
            if let Some((t, pos, _, proj_dist)) =
                project_point_onto_centerline(probe, &obj.kind, scene.grid.snap_increment)
            {
                let pointer_dist = w_raw.distance(pos);
                if (proj_dist <= tol || pointer_dist <= tol * 1.4)
                    && best.as_ref().map_or(true, |b| pointer_dist < b.4)
                {
                    let eligible = obj.pin_holes_top_eligible(scene);
                    best = Some((idx, t, pos, eligible, pointer_dist));
                }
            }
        }
        best.map(|(idx, t, pos, eligible, _)| (idx, t, pos, eligible))
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_pin_hole_tool(
        &mut self,
        response: &egui::Response,
        rect: Rect,
        p_screen: Pos2,
        w_raw: Vec2,
        params: PinHoleToolParams,
        touch: CanvasTouchOptions,
        scene: &mut SceneConfig,
        selected_ids: &mut Vec<u64>,
        undo_snapshot_cb: &mut dyn FnMut(&SceneConfig),
    ) -> Canvas2DAction {
        let active_floor = scene.effective_active_floor();
        let remove_clicked = response.secondary_clicked()
            || (touch.erase_mode && response.clicked_by(egui::PointerButton::Primary));
        if remove_clicked {
            let mut hit_pin: Option<(usize, usize)> = None;
            let mut best_px = f32::MAX;
            let max_px = if touch.touch_friendly { 24.0 } else { 14.0 };
            for (oi, obj) in scene.objects.iter().enumerate().rev() {
                if !scene.is_object_active_in_scene(obj)
                    || !scene.is_floor_view_visible(obj.floor_level)
                    || obj.floor_level != active_floor
                    || !obj.supports_pin_holes()
                    || obj.pin_holes.is_empty()
                {
                    continue;
                }
                let (pts, closed, _) = shape_centerline_points_grid(&obj.kind);
                for (pi, pin) in obj.pin_holes.iter().enumerate() {
                    if let Some((pos, _)) = sample_centerline_at_t(&pts, closed, pin.t) {
                        let d_px = self.grid_to_screen(pos, rect).distance(p_screen);
                        if d_px <= max_px && d_px < best_px {
                            best_px = d_px;
                            hit_pin = Some((oi, pi));
                        }
                    }
                }
            }
            if let Some((oi, pi)) = hit_pin {
                undo_snapshot_cb(scene);
                scene.objects[oi].pin_holes.remove(pi);
                return Canvas2DAction::SceneModified {
                    status: Some("Removed alignment pin hole.".into()),
                };
            }
            if touch.erase_mode {
                return Canvas2DAction::None;
            }
        }

        if response.clicked_by(egui::PointerButton::Primary) {
            if let Some((idx, t, pos_g, eligible)) =
                self.find_nearest_pin_hole_wall_hit(p_screen, w_raw, rect, scene)
            {
                let sq_mm = scene.grid.square_size_mm().max(1.0);
                let dia = params.diameter_mm.clamp(0.8, 12.0);
                let depth = params.depth_mm.clamp(0.5, 25.0);
                let min_sep_mm = dia + 0.5;
                let (pts, closed, _) = shape_centerline_points_grid(&scene.objects[idx].kind);
                let existing_idx = scene.objects[idx].pin_holes.iter().position(|pin| {
                    sample_centerline_at_t(&pts, closed, pin.t)
                        .is_some_and(|(ep, _)| ep.distance(pos_g) * sq_mm < min_sep_mm)
                });
                undo_snapshot_cb(scene);
                let obj_id = scene.objects[idx].id;
                let obj_name = scene.objects[idx].name.clone();
                if let Some(ei) = existing_idx {
                    let pin = &mut scene.objects[idx].pin_holes[ei];
                    pin.t = t;
                    pin.diameter_mm = dia;
                    pin.depth_mm = depth;
                    *selected_ids = vec![obj_id];
                    let note = if eligible {
                        ""
                    } else {
                        " (currently suppressed: requires Flat untextured top)"
                    };
                    return Canvas2DAction::SceneModified {
                        status: Some(format!(
                            "Updated alignment pin on '{}' to Ø{:.1} × {:.1} mm{note}.",
                            obj_name, dia, depth
                        )),
                    };
                } else {
                    let pin_id = scene.alloc_id();
                    scene.objects[idx]
                        .pin_holes
                        .push(WallPinHole::new(pin_id, t, dia, depth));
                    *selected_ids = vec![obj_id];
                    let note = if eligible {
                        ""
                    } else {
                        " (currently suppressed: requires Flat untextured top)"
                    };
                    return Canvas2DAction::SceneModified {
                        status: Some(format!(
                            "Added Ø{:.1} × {:.1} mm alignment pin to '{}'{note}.",
                            dia, depth, obj_name
                        )),
                    };
                }
            } else {
                let tol_hit = (12.0 / self.px_per_sq).max(0.18);
                if scene.objects.iter().any(|o| {
                    scene.is_object_active_in_scene(o)
                        && scene.is_floor_view_visible(o.floor_level)
                        && o.floor_level == active_floor
                        && !o.supports_pin_holes()
                        && hit_test_object(w_raw, o, tol_hit)
                }) {
                    return Canvas2DAction::Status(
                        "Alignment pin holes apply to open walls and Hollow shapes.".into(),
                    );
                }
            }
        }

        Canvas2DAction::None
    }

    fn draw_grid(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        scene: &SceneConfig,
        ref_tex: Option<(&egui::TextureHandle, u32, u32)>,
        ui_theme: UiTheme,
    ) {
        let pal = ui_theme.palette();
        let gw = scene.grid.width_squares.max(0.25);
        let gh = scene.grid.height_squares.max(0.25);

        let p_bl = self.grid_to_screen(Vec2::new(0.0, 0.0), rect);
        let p_tr = self.grid_to_screen(Vec2::new(gw, gh), rect);
        let board_rect = Rect::from_two_pos(
            Pos2::new(p_bl.x, p_tr.y),
            Pos2::new(p_tr.x, p_bl.y),
        );
        painter.rect_filled(board_rect, 0.0, pal.board_fill);

        // Optional 2D Battlemap Reference Image beneath grid lines & walls (active floor)
        let active_f = scene.effective_active_floor();
        if scene.is_floor_view_visible(active_f) {
            if let Some(ref_cfg) = scene.reference_image_for_floor(active_f) {
                if ref_cfg.visible && ref_cfg.show_in_2d {
                    if let Some((tex, iw, ih)) = ref_tex {
                        let (gmin, gmax) = ref_cfg.world_bounds_grid(&scene.grid, iw, ih);
                        let p_min = self.grid_to_screen(Vec2::from_array(gmin), rect);
                        let p_max = self.grid_to_screen(Vec2::from_array(gmax), rect);
                        let img_rect = Rect::from_two_pos(
                            Pos2::new(p_min.x, p_max.y),
                            Pos2::new(p_max.x, p_min.y),
                        );
                        let alpha = (ref_cfg.opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
                        painter.image(
                            tex.id(),
                            img_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::from_rgba_unmultiplied(255, 255, 255, alpha),
                        );
                    }
                }
            }
        }

        let minor_stroke = Stroke::new(1.0_f32, pal.grid_minor);
        let major_stroke = Stroke::new(1.0_f32, pal.grid_major);
        let border_stroke = Stroke::new(1.8_f32, pal.grid_border);

        match scene.grid.grid_type {
            GridType::Square => {
                if self.px_per_sq >= 28.0 {
                    let sub_x_max = (gw * 4.0 - 1e-3).floor().max(0.0) as i32;
                    for ix in 1..=sub_x_max {
                        if ix % 4 == 0 {
                            continue;
                        }
                        let x = ix as f32 * 0.25;
                        let a = self.grid_to_screen(Vec2::new(x, 0.0), rect);
                        let b = self.grid_to_screen(Vec2::new(x, gh), rect);
                        painter.line_segment([a, b], minor_stroke);
                    }
                    let sub_y_max = (gh * 4.0 - 1e-3).floor().max(0.0) as i32;
                    for iy in 1..=sub_y_max {
                        if iy % 4 == 0 {
                            continue;
                        }
                        let y = iy as f32 * 0.25;
                        let a = self.grid_to_screen(Vec2::new(0.0, y), rect);
                        let b = self.grid_to_screen(Vec2::new(gw, y), rect);
                        painter.line_segment([a, b], minor_stroke);
                    }
                }

                let maj_x_max = (gw - 1e-3).floor().max(0.0) as i32;
                for ix in 1..=maj_x_max {
                    let x = ix as f32;
                    let a = self.grid_to_screen(Vec2::new(x, 0.0), rect);
                    let b = self.grid_to_screen(Vec2::new(x, gh), rect);
                    painter.line_segment([a, b], major_stroke);
                }
                let maj_y_max = (gh - 1e-3).floor().max(0.0) as i32;
                for iy in 1..=maj_y_max {
                    let y = iy as f32;
                    let a = self.grid_to_screen(Vec2::new(0.0, y), rect);
                    let b = self.grid_to_screen(Vec2::new(gw, y), rect);
                    painter.line_segment([a, b], major_stroke);
                }
            }
            GridType::HexPointyTop | GridType::HexFlatTop => {
                let vis_bl = self.screen_to_grid(Pos2::new(rect.left(), rect.bottom()), rect);
                let vis_tr = self.screen_to_grid(Pos2::new(rect.right(), rect.top()), rect);
                let cmin_x = vis_bl.x.max(0.0);
                let cmin_y = vis_bl.y.max(0.0);
                let cmax_x = vis_tr.x.min(gw);
                let cmax_y = vis_tr.y.min(gh);
                if cmax_x > cmin_x && cmax_y > cmin_y {
                    if self.px_per_sq >= 28.0 {
                        for c in build_hex_grid_centers(
                            cmin_x,
                            cmin_y,
                            cmax_x,
                            cmax_y,
                            1.0,
                            scene.grid.grid_type,
                        ) {
                            let sc = self.grid_to_screen(c, rect);
                            painter.line_segment(
                                [sc + EguiVec2::new(-3.0, 0.0), sc + EguiVec2::new(3.0, 0.0)],
                                minor_stroke,
                            );
                            painter.line_segment(
                                [sc + EguiVec2::new(0.0, -3.0), sc + EguiVec2::new(0.0, 3.0)],
                                minor_stroke,
                            );
                        }
                    }
                    for (a, b) in build_hex_grid_segments(
                        cmin_x,
                        cmin_y,
                        cmax_x,
                        cmax_y,
                        1.0,
                        scene.grid.grid_type,
                    ) {
                        let sa = self.grid_to_screen(a, rect);
                        let sb = self.grid_to_screen(b, rect);
                        painter.line_segment([sa, sb], major_stroke);
                    }
                }
            }
        }

        painter.rect_stroke(board_rect, 0.0, border_stroke);

        // Axis labels (inches)
        let label_col = pal.axis_label;
        let sq_in = scene.grid.square_size_in;
        let label_step: i32 = if self.px_per_sq < 11.0 {
            5
        } else if self.px_per_sq < 22.0 {
            2
        } else {
            1
        };
        for ix in 0..=(gw.floor().max(0.0) as i32) {
            if ix % label_step != 0 {
                continue;
            }
            let p = self.grid_to_screen(Vec2::new(ix as f32, 0.0), rect);
            painter.text(
                p + EguiVec2::new(0.0, 6.0),
                Align2::CENTER_TOP,
                format!("{:.0}\"", ix as f32 * sq_in),
                FontId::proportional(11.0),
                label_col,
            );
        }
        for iy in 0..=(gh.floor().max(0.0) as i32) {
            if iy % label_step != 0 {
                continue;
            }
            let p = self.grid_to_screen(Vec2::new(0.0, iy as f32), rect);
            painter.text(
                p + EguiVec2::new(-6.0, 0.0),
                Align2::RIGHT_CENTER,
                format!("{:.0}\"", iy as f32 * sq_in),
                FontId::proportional(11.0),
                label_col,
            );
        }
    }

    fn draw_objects(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        scene: &SceneConfig,
        tool: DrawTool,
        selected_ids: &[u64],
        ui_theme: UiTheme,
    ) {
        let pal = ui_theme.palette();
        let sq_mm = scene.grid.square_size_mm().max(1.0);
        let show_handles = selected_ids.len() == 1;
        let active_floor = scene.effective_active_floor();

        // Pass 1: Translucent underlay for floor(s) below the active floor
        if active_floor > 0 {
            for obj in &scene.objects {
                if !scene.is_object_active_in_scene(obj)
                    || !scene.is_floor_view_visible(obj.floor_level)
                    || obj.floor_level >= active_floor
                {
                    continue;
                }
                let mut alpha = scene.floors.lower_floor_opacity.clamp(0.05, 0.90);
                if obj.floor_level + 1 < active_floor {
                    alpha *= 0.55;
                }
                let reaches_up = scene.object_reaches_floor(obj, active_floor);

                for floor_fp in build_floor_footprints_for_scene_mm(obj, scene) {
                    let floor_col = match obj.effective_floor_config().map(|f| f.texture) {
                        Some(FloorTexture::WoodPlanks) => {
                            scale_alpha(Color32::from_rgba_unmultiplied(150, 108, 66, 96), alpha)
                        }
                        _ => scale_alpha(Color32::from_rgba_unmultiplied(155, 165, 180, 84), alpha),
                    };
                    self.paint_footprint_fill(
                        painter,
                        rect,
                        &floor_fp.outer_ccw,
                        &floor_fp.holes_cw,
                        sq_mm,
                        floor_col,
                    );
                    if obj.is_standalone_floor() {
                        let fl_stroke = Stroke::new(
                            1.1_f32,
                            scale_alpha(Color32::from_rgb(170, 182, 198), alpha),
                        );
                        let outer_s: Vec<Pos2> = floor_fp
                            .outer_ccw
                            .iter()
                            .map(|p| self.grid_to_screen(*p / sq_mm, rect))
                            .collect();
                        painter.add(egui::Shape::closed_line(outer_s, fl_stroke));
                        for h in &floor_fp.holes_cw {
                            let hole_s: Vec<Pos2> = h
                                .iter()
                                .map(|p| self.grid_to_screen(*p / sq_mm, rect))
                                .collect();
                            painter.add(egui::Shape::closed_line(hole_s, fl_stroke));
                        }
                    }
                }

                if obj.is_spiral_stairs() {
                    if let ShapeKind::Circle { center, radius, .. } = obj.kind {
                        self.draw_spiral_stairs_2d(
                            painter,
                            rect,
                            center,
                            radius,
                            obj.stairs.spiral_width_squares,
                            obj.stairs.spiral_start_angle_deg,
                            obj.stairs.spiral_sweep_deg,
                            obj.stairs.spiral_clockwise,
                            obj.stairs.step_count,
                            obj.stairs.material,
                            sq_mm,
                            false,
                            alpha,
                        );
                    }
                } else if obj.is_connector() {
                    self.draw_connector_2d_kind(
                        painter,
                        rect,
                        &obj.kind,
                        obj.is_stairs(),
                        if obj.is_stairs() {
                            obj.stairs.step_count
                        } else {
                            obj.ladder.rung_count
                        },
                        if obj.is_stairs() {
                            obj.stairs.material
                        } else {
                            obj.ladder.material
                        },
                        false,
                        alpha,
                    );
                }

                if obj.is_rocks() {
                    let blockers = collect_wall_priority_footprints(scene, obj.id);
                    let rocks = compute_rock_placements(obj, &scene.grid, &blockers, 0.45);
                    let rock_fill =
                        scale_alpha(Color32::from_rgba_unmultiplied(132, 128, 120, 200), alpha);
                    let rock_stroke =
                        Stroke::new(0.8_f32, scale_alpha(Color32::from_rgb(76, 74, 70), alpha));
                    for rk in rocks {
                        let ux = Vec2::new(rk.rot_rad.cos(), rk.rot_rad.sin());
                        let uy = Vec2::new(-ux.y, ux.x);
                        let pts_scr: Vec<Pos2> = (0..6)
                            .map(|k| {
                                let ang = (k as f32) * (std::f32::consts::TAU / 6.0);
                                let p_mm = rk.center
                                    + ux * (ang.cos() * rk.rx * 0.9)
                                    + uy * (ang.sin() * rk.ry * 0.9);
                                self.grid_to_screen(p_mm / sq_mm, rect)
                            })
                            .collect();
                        painter.add(egui::Shape::convex_polygon(pts_scr, rock_fill, rock_stroke));
                    }
                }

                // 0c. Draw 2D Roof plan when FillMode::Roof
                if obj.is_roof() {
                    self.draw_roof_2d_overlay(painter, rect, obj, sq_mm, false, alpha);
                }

                let eff_thick_mm = obj.effective_thickness_mm(scene);
                let footprints =
                    build_shape_footprints_with_thickness(obj, &scene.grid, eff_thick_mm);
                let fill_col = scale_alpha(
                    Color32::from_rgba_unmultiplied(
                        pal.wall_fill.r(),
                        pal.wall_fill.g(),
                        pal.wall_fill.b(),
                        if reaches_up { 190 } else { 145 },
                    ),
                    alpha,
                );
                let outline_col = if reaches_up {
                    scale_alpha(pal.wall_outline_selected, (alpha + 0.35).min(0.85))
                } else {
                    scale_alpha(pal.wall_outline, alpha)
                };
                let wall_stroke =
                    Stroke::new(if reaches_up { 1.6_f32 } else { 0.9_f32 }, outline_col);
                for fp in footprints {
                    self.paint_footprint_fill(
                        painter,
                        rect,
                        &fp.outer_ccw,
                        &fp.holes_cw,
                        sq_mm,
                        fill_col,
                    );
                    let outer_screen: Vec<Pos2> = fp
                        .outer_ccw
                        .iter()
                        .map(|p| self.grid_to_screen(*p / sq_mm, rect))
                        .collect();
                    painter.add(egui::Shape::closed_line(outer_screen, wall_stroke));
                    for hole in &fp.holes_cw {
                        let hole_screen: Vec<Pos2> = hole
                            .iter()
                            .map(|p| self.grid_to_screen(*p / sq_mm, rect))
                            .collect();
                        painter.add(egui::Shape::closed_line(hole_screen, wall_stroke));
                    }
                }

                let (pts, closed, is_freehand) = shape_centerline_points_grid(&obj.kind);
                let line_col = scale_alpha(
                    if is_freehand {
                        pal.line_freehand
                    } else {
                        pal.line_straight
                    },
                    alpha,
                );
                if pts.len() >= 2 {
                    let screen_pts: Vec<Pos2> =
                        pts.iter().map(|&p| self.grid_to_screen(p, rect)).collect();
                    if closed {
                        painter.add(egui::Shape::closed_line(
                            screen_pts,
                            Stroke::new(1.3_f32, line_col),
                        ));
                    } else {
                        painter.add(egui::Shape::line(
                            screen_pts,
                            Stroke::new(1.3_f32, line_col),
                        ));
                    }
                }
                for hole in shape_holes_grid(&obj.kind) {
                    if hole.len() >= 3 {
                        let hole_scr: Vec<Pos2> =
                            hole.iter().map(|&p| self.grid_to_screen(p, rect)).collect();
                        painter.add(egui::Shape::closed_line(
                            hole_scr,
                            Stroke::new(1.1_f32, line_col),
                        ));
                    }
                }

                if reaches_up && !pts.is_empty() {
                    let centroid =
                        pts.iter().copied().fold(Vec2::ZERO, |a, b| a + b) / pts.len() as f32;
                    let c_pos = self.grid_to_screen(centroid, rect);
                    painter.text(
                        c_pos,
                        Align2::CENTER_CENTER,
                        format!("↑F{}", obj.floor_level + 1),
                        FontId::proportional(10.5),
                        scale_alpha(pal.wall_outline_selected, (alpha + 0.40).min(0.90)),
                    );
                }

                if obj.supports_columns() && !obj.columns.is_empty() {
                    self.draw_object_columns_2d(painter, rect, obj, sq_mm, false, alpha);
                }
                if obj.pin_holes_top_eligible(scene) && !obj.pin_holes.is_empty() {
                    self.draw_object_pin_holes_2d(
                        painter,
                        rect,
                        obj,
                        sq_mm,
                        true,
                        false,
                        (alpha + 0.35).min(0.85),
                    );
                }
            }
        }

        // Pass 2: Active floor objects
        for obj in &scene.objects {
            if !scene.is_object_active_in_scene(obj)
                || !scene.is_floor_view_visible(obj.floor_level)
                || obj.floor_level != active_floor
            {
                continue;
            }
            let is_sel = selected_ids.contains(&obj.id);

            // 0. Draw subtle floor fill under standalone Floor shapes
            for floor_fp in build_floor_footprints_for_scene_mm(obj, scene) {
                let floor_col = match obj.effective_floor_config().map(|f| f.texture) {
                    Some(FloorTexture::WoodPlanks) => Color32::from_rgba_unmultiplied(
                        150,
                        108,
                        66,
                        if obj.is_standalone_floor() { 78 } else { 52 },
                    ),
                    _ => Color32::from_rgba_unmultiplied(
                        155,
                        165,
                        180,
                        if obj.is_standalone_floor() { 68 } else { 44 },
                    ),
                };
                self.paint_footprint_fill(
                    painter,
                    rect,
                    &floor_fp.outer_ccw,
                    &floor_fp.holes_cw,
                    sq_mm,
                    floor_col,
                );
                if obj.is_standalone_floor() || !floor_fp.holes_cw.is_empty() {
                    let fl_col = if is_sel {
                        pal.wall_outline_selected
                    } else {
                        Color32::from_rgb(168, 184, 206)
                    };
                    let fl_stroke = Stroke::new(1.3_f32, fl_col);
                    if obj.is_standalone_floor() {
                        let outer_s: Vec<Pos2> = floor_fp
                            .outer_ccw
                            .iter()
                            .map(|p| self.grid_to_screen(*p / sq_mm, rect))
                            .collect();
                        painter.add(egui::Shape::closed_line(outer_s, fl_stroke));
                    }
                    for h in &floor_fp.holes_cw {
                        let hole_s: Vec<Pos2> = h
                            .iter()
                            .map(|p| self.grid_to_screen(*p / sq_mm, rect))
                            .collect();
                        painter.add(egui::Shape::closed_line(
                            hole_s,
                            Stroke::new(1.5_f32, Color32::from_rgb(235, 168, 92)),
                        ));
                    }
                }
            }

            if obj.is_spiral_stairs() {
                if let ShapeKind::Circle { center, radius, .. } = obj.kind {
                    self.draw_spiral_stairs_2d(
                        painter,
                        rect,
                        center,
                        radius,
                        obj.stairs.spiral_width_squares,
                        obj.stairs.spiral_start_angle_deg,
                        obj.stairs.spiral_sweep_deg,
                        obj.stairs.spiral_clockwise,
                        obj.stairs.step_count,
                        obj.stairs.material,
                        sq_mm,
                        is_sel,
                        1.0,
                    );
                }
            } else if obj.is_connector() {
                self.draw_connector_2d_kind(
                    painter,
                    rect,
                    &obj.kind,
                    obj.is_stairs(),
                    if obj.is_stairs() {
                        obj.stairs.step_count
                    } else {
                        obj.ladder.rung_count
                    },
                    if obj.is_stairs() {
                        obj.stairs.material
                    } else {
                        obj.ladder.material
                    },
                    is_sel,
                    1.0,
                );
            }

            // 0b. Draw 2D rock-cluster preview when FillMode::Rocks
            if obj.is_rocks() {
                let (pts_grid, closed_r, _) = shape_centerline_points_grid(&obj.kind);
                if closed_r && pts_grid.len() >= 3 {
                    let mut outer_mm: Vec<Vec2> = pts_grid.iter().map(|&p| p * sq_mm).collect();
                    ensure_ccw(&mut outer_mm);
                    let holes_cw_mm: Vec<Vec<Vec2>> = shape_holes_mm(&obj.kind, sq_mm)
                        .into_iter()
                        .filter_map(|mut h| {
                            if h.len() >= 3 {
                                ensure_ccw(&mut h);
                                h.reverse();
                                Some(h)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let rock_region_fill = Color32::from_rgba_unmultiplied(125, 132, 142, 38);
                    self.paint_footprint_fill(
                        painter,
                        rect,
                        &outer_mm,
                        &holes_cw_mm,
                        sq_mm,
                        rock_region_fill,
                    );
                }

                let wall_margin_mm = 0.45
                    + if scene.texture.preset != PresetTexture::None {
                        scene.texture.relief_depth_mm.max(0.0) * 0.65
                    } else {
                        0.0
                    };
                let blockers = collect_wall_priority_footprints(scene, obj.id);
                let rocks = compute_rock_placements(obj, &scene.grid, &blockers, wall_margin_mm);
                let rock_fill = if is_sel {
                    Color32::from_rgba_unmultiplied(166, 158, 145, 200)
                } else {
                    Color32::from_rgba_unmultiplied(132, 128, 120, 175)
                };
                let rock_stroke = Stroke::new(
                    1.0_f32,
                    if is_sel {
                        Color32::from_rgb(235, 224, 198)
                    } else {
                        Color32::from_rgb(66, 64, 60)
                    },
                );
                for rk in rocks {
                    let ux = Vec2::new(rk.rot_rad.cos(), rk.rot_rad.sin());
                    let uy = Vec2::new(-ux.y, ux.x);
                    let sides = 6 + (rk.seed as usize % 2);
                    let step = std::f32::consts::TAU / sides as f32;
                    let hash_u = |s: u32| -> f32 {
                        let mut h = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        h ^= h >> 16;
                        (h & 0x00FF_FFFF) as f32 / 16_777_215.0
                    };
                    let tone = hash_u(rk.seed ^ 0x4B21);
                    let tint_r = if tone < 0.35 { -10 } else if tone > 0.72 { 14 } else { 0 };
                    let tint_g = if tone < 0.35 { -2 } else if tone > 0.72 { 4 } else { 0 };
                    let tint_b = if tone < 0.35 { 8 } else if tone > 0.72 { -10 } else { 0 };
                    let fill_c = Color32::from_rgba_unmultiplied(
                        (rock_fill.r() as i16 + tint_r).clamp(40, 240) as u8,
                        (rock_fill.g() as i16 + tint_g).clamp(40, 240) as u8,
                        (rock_fill.b() as i16 + tint_b).clamp(40, 240) as u8,
                        rock_fill.a(),
                    );
                    let pts_scr: Vec<Pos2> = (0..sides)
                        .map(|k| {
                            let a_jit = (hash_u(rk.seed.wrapping_add(k as u32 * 97)) - 0.5) * 0.30 * step;
                            let ang = (k as f32) * step + a_jit;
                            let r_jit = 0.82 + 0.22 * hash_u(rk.seed.wrapping_add(k as u32 * 251 + 17));
                            let p_mm = rk.center
                                + ux * (ang.cos() * rk.rx * r_jit)
                                + uy * (ang.sin() * rk.ry * r_jit);
                            self.grid_to_screen(p_mm / sq_mm, rect)
                        })
                        .collect();
                    painter.add(egui::Shape::convex_polygon(pts_scr, fill_c, rock_stroke));
                }
            }

            // 0c. Draw 2D Roof plan when FillMode::Roof
            if obj.is_roof() {
                self.draw_roof_2d_overlay(painter, rect, obj, sq_mm, is_sel, 1.0);
            }

            // 1. Draw exact wall footprint fill & outline (including any doorway breaks)
            let eff_thick_mm = obj.effective_thickness_mm(scene);
            let footprints = build_shape_footprints_with_thickness(obj, &scene.grid, eff_thick_mm);
            for fp in footprints {
                let fill_col = if is_sel {
                    pal.wall_fill_selected
                } else {
                    pal.wall_fill
                };
                self.paint_footprint_fill(painter, rect, &fp.outer_ccw, &fp.holes_cw, sq_mm, fill_col);

                let wall_outline_col = if is_sel {
                    pal.wall_outline_selected
                } else {
                    pal.wall_outline
                };
                let wall_stroke = Stroke::new(1.1_f32, wall_outline_col);
                let outer_screen: Vec<Pos2> = fp
                    .outer_ccw
                    .iter()
                    .map(|p| self.grid_to_screen(*p / sq_mm, rect))
                    .collect();
                painter.add(egui::Shape::closed_line(outer_screen, wall_stroke));
                for hole in &fp.holes_cw {
                    let hole_screen: Vec<Pos2> = hole
                        .iter()
                        .map(|p| self.grid_to_screen(*p / sq_mm, rect))
                        .collect();
                    painter.add(egui::Shape::closed_line(hole_screen, wall_stroke));
                }
            }

            // 2. Draw vector centerline (distinguishing Straight/Shapes vs Freehand)
            let (pts, closed, is_freehand) = shape_centerline_points_grid(&obj.kind);
            if !obj.is_spiral_stairs() && pts.len() >= 2 {
                let line_col = if is_sel {
                    Color32::WHITE
                } else if is_freehand {
                    pal.line_freehand
                } else {
                    pal.line_straight
                };
                let width = if is_sel { 2.4_f32 } else { 1.8_f32 };
                let has_doors = obj.supports_doors() && !obj.doors.is_empty();
                let has_wins = obj.supports_windows() && !obj.windows.is_empty();
                if has_doors || has_wins {
                    let mut openings: Vec<(f32, f32)> = Vec::new();
                    if has_doors {
                        openings.extend(obj.doors.iter().map(|d| (d.t, d.width_squares)));
                    }
                    if has_wins {
                        openings.extend(obj.windows.iter().map(|w| (w.t, w.width_squares)));
                    }
                    let split = split_centerline_by_openings(&pts, closed, &openings, 1.0);
                    for seg in split {
                        if seg.len() >= 2 {
                            let screen_pts: Vec<Pos2> =
                                seg.iter().map(|&p| self.grid_to_screen(p, rect)).collect();
                            painter.add(egui::Shape::line(screen_pts, Stroke::new(width, line_col)));
                        }
                    }
                } else {
                    let screen_pts: Vec<Pos2> =
                        pts.iter().map(|&p| self.grid_to_screen(p, rect)).collect();
                    if closed {
                        painter.add(egui::Shape::closed_line(screen_pts, Stroke::new(width, line_col)));
                    } else {
                        painter.add(egui::Shape::line(screen_pts, Stroke::new(width, line_col)));
                    }
                }
                for hole in shape_holes_grid(&obj.kind) {
                    if hole.len() >= 3 {
                        let hole_scr: Vec<Pos2> =
                            hole.iter().map(|&p| self.grid_to_screen(p, rect)).collect();
                        painter.add(egui::Shape::closed_line(
                            hole_scr,
                            Stroke::new((width * 0.85).max(1.2), line_col),
                        ));
                    }
                }
            }

            // 2b. Draw placed doorways (threshold + jamb ticks + center handle)
            if obj.supports_doors() && !obj.doors.is_empty() && pts.len() >= 2 {
                let thickness_grid = eff_thick_mm / sq_mm;
                let tick_half_px = (thickness_grid * 0.5 * self.px_per_sq + 3.0).max(6.0);
                let door_col = if is_sel {
                    pal.door_marker_selected
                } else {
                    pal.door_marker
                };
                let show_door_handle = (is_sel && show_handles) || tool == DrawTool::Door;
                let show_door_tag = is_sel && (show_handles || tool == DrawTool::Door);
                for (di, d) in obj.doors.iter().enumerate() {
                    if let Some((pos, tan)) = sample_centerline_at_t(&pts, closed, d.t) {
                        let tag_str = show_door_tag.then(|| format!("D{}", di + 1));
                        self.draw_door_marker(
                            painter,
                            rect,
                            pos,
                            tan,
                            d.width_squares,
                            tick_half_px,
                            door_col,
                            show_door_handle,
                            obj.effective_door_frame(d, scene),
                            obj.effective_door_lintel(d, scene),
                            tag_str.as_deref(),
                        );
                    }
                }
            }

            // 2c. Draw placed windows (glass double-line + frame ticks + center handle)
            if obj.supports_windows() && !obj.windows.is_empty() && pts.len() >= 2 {
                let win_thick_mm = if obj.is_roof() {
                    obj.roof.wall_thickness_mm.max(1.2)
                } else {
                    eff_thick_mm
                };
                let thickness_grid = win_thick_mm / sq_mm;
                let tick_half_px = (thickness_grid * 0.5 * self.px_per_sq + 3.0).max(6.0);
                let win_col = if is_sel {
                    Color32::from_rgb(130, 232, 255)
                } else {
                    Color32::from_rgb(95, 196, 235)
                };
                let show_win_handle = (is_sel && show_handles) || tool == DrawTool::Window;
                let show_win_tag = is_sel && (show_handles || tool == DrawTool::Window);
                for (wi, w) in obj.windows.iter().enumerate() {
                    if let Some((pos, tan)) = sample_centerline_at_t(&pts, closed, w.t) {
                        if obj.is_roof() {
                            let perp_l = Vec2::new(-tan.y, tan.x);
                            let inward = if point_in_polygon(pos + perp_l * 0.05, &pts) {
                                perp_l
                            } else {
                                -perp_l
                            };
                            let half_w = w.width_squares * 0.5;
                            let depth_sq = (w.width_squares * 0.65).clamp(0.35, 1.1);
                            let a_g = pos - tan * half_w;
                            let b_g = pos + tan * half_w;
                            let a_in = a_g + inward * depth_sq;
                            let b_in = b_g + inward * depth_sq;
                            let c_in = pos + inward * depth_sq;
                            let dormer_stroke = Stroke::new(
                                1.3_f32,
                                Color32::from_rgba_unmultiplied(
                                    win_col.r(),
                                    win_col.g(),
                                    win_col.b(),
                                    170,
                                ),
                            );
                            painter.line_segment(
                                [self.grid_to_screen(a_g, rect), self.grid_to_screen(a_in, rect)],
                                dormer_stroke,
                            );
                            painter.line_segment(
                                [self.grid_to_screen(b_g, rect), self.grid_to_screen(b_in, rect)],
                                dormer_stroke,
                            );
                            painter.line_segment(
                                [self.grid_to_screen(a_in, rect), self.grid_to_screen(b_in, rect)],
                                dormer_stroke,
                            );
                            painter.line_segment(
                                [self.grid_to_screen(pos, rect), self.grid_to_screen(c_in, rect)],
                                dormer_stroke,
                            );
                        }
                        let tag_str = show_win_tag.then(|| format!("W{}", wi + 1));
                        self.draw_window_marker(
                            painter,
                            rect,
                            pos,
                            tan,
                            w.width_squares,
                            tick_half_px,
                            win_col,
                            show_win_handle,
                            obj.effective_window_frame(w, scene),
                            obj.effective_window_shape(w, scene),
                            tag_str.as_deref(),
                        );
                    }
                }
            }

            // 2d. Draw placed wall vertex columns
            if obj.supports_columns() && !obj.columns.is_empty() {
                self.draw_object_columns_2d(painter, rect, obj, sq_mm, is_sel, 1.0);
            }

            // 2d2. Draw alignment pin holes along wall midlines
            if obj.supports_pin_holes() && !obj.pin_holes.is_empty() {
                let top_eligible = obj.pin_holes_top_eligible(scene);
                self.draw_object_pin_holes_2d(
                    painter,
                    rect,
                    obj,
                    sq_mm,
                    top_eligible,
                    is_sel,
                    1.0,
                );
            }

            // 2e. Highlight clickable column vertex targets when Column tool is active
            if tool == DrawTool::Column && obj.supports_columns() {
                for (pos_g, _) in object_column_vertices_grid(&obj.kind) {
                    let sp = self.grid_to_screen(pos_g, rect);
                    painter.circle_stroke(
                        sp,
                        5.5,
                        Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(150, 225, 255, 165)),
                    );
                }
            }

            // 3. Draw Hollow / Filled / Rocks / Roof badge on enclosed objects
            if obj.kind.is_enclosed() && !pts.is_empty() {
                let centroid = pts.iter().copied().fold(Vec2::ZERO, |a, b| a + b) / pts.len() as f32;
                let c_pos = self.grid_to_screen(centroid, rect);
                let badge = if obj.fill_mode == FillMode::Rocks {
                    "ROCKS"
                } else if obj.is_roof() {
                    if !matches!(obj.kind, ShapeKind::Rectangle { .. })
                        && obj.roof.poly_style == PolyRoofStyle::Dome
                    {
                        "DOME"
                    } else {
                        "ROOF"
                    }
                } else if obj.is_standalone_floor() {
                    "FLOOR"
                } else if obj.is_spiral_stairs() {
                    ""
                } else if obj.is_stairs() {
                    ""
                } else if obj.is_ladder() {
                    ""
                } else {
                    obj.fill_mode.badge()
                };
                if !badge.is_empty() {
                    painter.text(
                        c_pos,
                        Align2::CENTER_CENTER,
                        badge,
                        FontId::proportional(11.0),
                        if is_sel {
                            Color32::from_rgb(245, 214, 112)
                        } else {
                            pal.badge_unselected
                        },
                    );
                }
            }

            // 4. Draw draggable handles on single selected object
            if is_sel && show_handles {
                let handle_fill = Color32::from_rgb(245, 214, 112);
                let handle_stroke = Stroke::new(1.3_f32, Color32::from_rgb(20, 24, 32));
                let sel_v_fill = Color32::from_rgb(255, 108, 86);
                let sel_v_halo = Stroke::new(2.0_f32, Color32::WHITE);
                let sel_v = self
                    .selected_vertex
                    .filter(|&(oid, _)| oid == obj.id)
                    .map(|(_, vi)| vi);
                match &obj.kind {
                    ShapeKind::StraightPolyline { points, .. }
                    | ShapeKind::Polygon { points, .. } => {
                        for (vi, &p) in points.iter().enumerate() {
                            let sp = self.grid_to_screen(Vec2::from_array(p), rect);
                            if sel_v == Some(vi) {
                                let r = Rect::from_center_size(sp, EguiVec2::splat(11.0));
                                painter.rect(r, 1.5, sel_v_fill, sel_v_halo);
                            } else {
                                let r = Rect::from_center_size(sp, EguiVec2::splat(8.0));
                                painter.rect(r, 1.0, handle_fill, handle_stroke);
                            }
                        }
                    }
                    ShapeKind::FreehandSquiggle { points, .. } => {
                        for (vi, &p) in points.iter().enumerate() {
                            let sp = self.grid_to_screen(Vec2::from_array(p), rect);
                            if sel_v == Some(vi) {
                                painter.circle(sp, 5.8, sel_v_fill, sel_v_halo);
                            } else {
                                painter.circle(sp, 4.0, handle_fill, handle_stroke);
                            }
                        }
                    }
                    ShapeKind::Rectangle {
                        min,
                        max,
                        rotation_rad,
                    } => {
                        let corners = rect_corners_grid(*min, *max, *rotation_rad);
                        for (ci, c) in corners.into_iter().enumerate() {
                            let sp = self.grid_to_screen(c, rect);
                            if sel_v == Some(ci) {
                                let r = Rect::from_center_size(sp, EguiVec2::splat(11.5));
                                painter.rect(r, 1.5, sel_v_fill, sel_v_halo);
                            } else {
                                let r = Rect::from_center_size(sp, EguiVec2::splat(8.5));
                                painter.rect(r, 1.0, handle_fill, handle_stroke);
                            }
                        }
                    }
                    ShapeKind::Circle { center, radius, .. } => {
                        let c = Vec2::from_array(*center);
                        let handles = [
                            c + Vec2::new(*radius, 0.0),
                            c + Vec2::new(-*radius, 0.0),
                            c + Vec2::new(0.0, *radius),
                            c + Vec2::new(0.0, -*radius),
                        ];
                        for h in handles {
                            let sp = self.grid_to_screen(h, rect);
                            painter.circle(sp, 4.5, handle_fill, handle_stroke);
                        }
                    }
                }

                // Draw rotation handle for Polygon, Rectangle, and Freehand shapes
                if let Some((pivot, anchor_scr, knob_scr)) =
                    self.rotation_handle_geometry(obj, rect)
                {
                    let rot_col = Color32::from_rgb(110, 218, 255);
                    painter.line_segment(
                        [anchor_scr, knob_scr],
                        Stroke::new(1.5_f32, rot_col),
                    );
                    painter.circle(knob_scr, 5.5, rot_col, handle_stroke);
                    if let Some(DragOperation::RotateObject {
                        obj_id,
                        current_delta_rad,
                        ..
                    }) = &self.drag_op
                    {
                        if *obj_id == obj.id {
                            let piv_scr = self.grid_to_screen(pivot, rect);
                            painter.circle(piv_scr, 3.5, rot_col, handle_stroke);
                            let label = match &obj.kind {
                                ShapeKind::Circle { .. } if obj.is_spiral_stairs() => {
                                    format!("{:.0}°", obj.stairs.spiral_start_angle_deg)
                                }
                                ShapeKind::Rectangle { rotation_rad, .. } => {
                                    format!("{:.0}°", rotation_rad.to_degrees())
                                }
                                ShapeKind::Polygon {
                                    regular_info: Some(info),
                                    ..
                                } => format!("{:.0}°", info.rotation_rad.to_degrees()),
                                _ => format!("{:+.0}°", current_delta_rad.to_degrees()),
                            };
                            painter.text(
                                knob_scr + EguiVec2::new(9.0, -9.0),
                                Align2::LEFT_BOTTOM,
                                label,
                                FontId::proportional(11.5),
                                rot_col,
                            );
                        }
                    }
                }
            }
        }

        if scene.floors.enabled {
            let badge_txt = format!(
                "Floor {}  ·  Z = {:.1} mm",
                active_floor + 1,
                scene.floor_base_z_mm(active_floor)
            );
            let pill_pos = rect.left_top() + EguiVec2::new(10.0, 10.0);
            let galley = painter.layout_no_wrap(
                badge_txt,
                FontId::proportional(11.5),
                pal.wall_outline_selected,
            );
            let pad = EguiVec2::new(8.0, 4.0);
            let pill_rect = Rect::from_min_size(pill_pos, galley.size() + pad * 2.0);
            painter.rect(
                pill_rect,
                4.0,
                scale_alpha(pal.list_bg, 0.88),
                Stroke::new(1.0_f32, pal.grid_border),
            );
            painter.galley(pill_pos + pad, galley, pal.wall_outline_selected);
        }
    }

    fn paint_footprint_fill(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        outer: &[Vec2],
        holes: &[Vec<Vec2>],
        sq_mm: f32,
        color: Color32,
    ) {
        if outer.len() < 3 {
            return;
        }
        let mut builder = Path::builder();
        builder.begin(Point2D::new(outer[0].x, outer[0].y));
        for p in &outer[1..] {
            builder.line_to(Point2D::new(p.x, p.y));
        }
        builder.end(true);
        for hole in holes {
            if hole.len() >= 3 {
                builder.begin(Point2D::new(hole[0].x, hole[0].y));
                for p in &hole[1..] {
                    builder.line_to(Point2D::new(p.x, p.y));
                }
                builder.end(true);
            }
        }
        let path = builder.build();
        let mut geom: VertexBuffers<Vec2, u32> = VertexBuffers::new();
        let mut tess = FillTessellator::new();
        let opts = FillOptions::default()
            .with_fill_rule(FillRule::EvenOdd)
            .with_tolerance(0.05);
        if tess
            .tessellate_path(
                &path,
                &opts,
                &mut BuffersBuilder::new(&mut geom, |v: FillVertex| {
                    let p = v.position();
                    Vec2::new(p.x, p.y)
                }),
            )
            .is_err()
        {
            return;
        }
        if geom.indices.is_empty() {
            return;
        }
        let mut mesh = egui::Mesh::default();
        for p in &geom.vertices {
            mesh.colored_vertex(self.grid_to_screen(*p / sq_mm, rect), color);
        }
        mesh.indices.extend_from_slice(&geom.indices);
        painter.add(egui::Shape::mesh(mesh));
    }

    fn draw_opening_tag(&self, painter: &egui::Painter, center: Pos2, text: &str, color: Color32) {
        let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(10.0), color);
        let pill = Rect::from_center_size(
            center,
            galley.size() + EguiVec2::new(6.0, 2.0),
        );
        painter.rect(
            pill,
            3.0,
            Color32::from_rgba_unmultiplied(18, 22, 30, 220),
            Stroke::new(1.0_f32, color),
        );
        painter.galley(pill.min + EguiVec2::new(3.0, 1.0), galley, color);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_door_marker(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        pos: Vec2,
        tan: Vec2,
        width_squares: f32,
        tick_half_px: f32,
        color: Color32,
        draw_handle: bool,
        frame_style: DoorFrameStyle,
        include_lintel: bool,
        tag: Option<&str>,
    ) {
        let half_w = width_squares * 0.5;
        let a_grid = pos - tan * half_w;
        let b_grid = pos + tan * half_w;
        let a_scr = self.grid_to_screen(a_grid, rect);
        let b_scr = self.grid_to_screen(b_grid, rect);
        let dir_scr = (b_scr - a_scr).normalized();
        let perp_scr = EguiVec2::new(-dir_scr.y, dir_scr.x) * tick_half_px;

        let door_stroke = Stroke::new(2.2_f32, color);
        painter.line_segment([a_scr, b_scr], door_stroke);
        painter.line_segment([a_scr - perp_scr, a_scr + perp_scr], door_stroke);
        painter.line_segment([b_scr - perp_scr, b_scr + perp_scr], door_stroke);

        if frame_style != DoorFrameStyle::None {
            if include_lintel {
                let lintel_off = EguiVec2::new(-dir_scr.y, dir_scr.x) * (tick_half_px * 0.65);
                let lintel_stroke = Stroke::new(1.2_f32, color);
                painter.line_segment([a_scr + lintel_off, b_scr + lintel_off], lintel_stroke);
                painter.line_segment([a_scr - lintel_off, b_scr - lintel_off], lintel_stroke);
            }
            let r_px = (tick_half_px * 0.55).clamp(3.0, 6.5);
            let jamb_fill = match frame_style {
                DoorFrameStyle::WoodenPillars => Color32::from_rgb(176, 122, 74),
                DoorFrameStyle::StoneColumns
                | DoorFrameStyle::StonePilasters
                | DoorFrameStyle::CavePillars => Color32::from_rgb(196, 202, 212),
                DoorFrameStyle::None => color,
            };
            let jamb_outline = Stroke::new(1.2_f32, Color32::from_rgb(20, 24, 32));
            let nrm = EguiVec2::new(-dir_scr.y, dir_scr.x);
            for c in [a_scr, b_scr] {
                match frame_style {
                    DoorFrameStyle::StoneColumns => {
                        painter.circle(c, r_px, jamb_fill, jamb_outline);
                    }
                    DoorFrameStyle::WoodenPillars | DoorFrameStyle::StonePilasters => {
                        let pts = vec![
                            c - dir_scr * r_px - nrm * r_px,
                            c + dir_scr * r_px - nrm * r_px,
                            c + dir_scr * r_px + nrm * r_px,
                            c - dir_scr * r_px + nrm * r_px,
                        ];
                        painter.add(egui::Shape::convex_polygon(pts, jamb_fill, jamb_outline));
                    }
                    DoorFrameStyle::CavePillars => {
                        let dr = r_px * 1.15;
                        let pts = vec![
                            c - dir_scr * dr,
                            c - nrm * dr,
                            c + dir_scr * dr,
                            c + nrm * dr,
                        ];
                        painter.add(egui::Shape::convex_polygon(pts, jamb_fill, jamb_outline));
                    }
                    DoorFrameStyle::None => {}
                }
            }
        }

        if draw_handle {
            let c_scr = self.grid_to_screen(pos, rect);
            painter.circle(
                c_scr,
                4.5,
                Color32::from_rgb(255, 220, 120),
                Stroke::new(1.3_f32, Color32::from_rgb(20, 24, 32)),
            );
        }
        if let Some(lbl) = tag {
            let nrm_scr = EguiVec2::new(-dir_scr.y, dir_scr.x);
            let c_scr = self.grid_to_screen(pos, rect) + nrm_scr * (tick_half_px + 9.0);
            self.draw_opening_tag(painter, c_scr, lbl, color);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_window_marker(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        pos: Vec2,
        tan: Vec2,
        width_squares: f32,
        tick_half_px: f32,
        color: Color32,
        draw_handle: bool,
        frame_style: WindowFrameStyle,
        shape: WindowShape,
        tag: Option<&str>,
    ) {
        let half_w = width_squares * 0.5;
        let a_grid = pos - tan * half_w;
        let b_grid = pos + tan * half_w;
        let a_scr = self.grid_to_screen(a_grid, rect);
        let b_scr = self.grid_to_screen(b_grid, rect);
        let c_scr = self.grid_to_screen(pos, rect);
        let dir_scr = (b_scr - a_scr).normalized();
        let nrm_scr = EguiVec2::new(-dir_scr.y, dir_scr.x);
        let perp_scr = nrm_scr * tick_half_px;
        let glass_off = nrm_scr * (tick_half_px * 0.35).max(2.0);

        let jamb_stroke = Stroke::new(2.0_f32, color);
        let glass_stroke = Stroke::new(1.6_f32, color);
        painter.line_segment([a_scr - perp_scr, a_scr + perp_scr], jamb_stroke);
        painter.line_segment([b_scr - perp_scr, b_scr + perp_scr], jamb_stroke);
        painter.line_segment([a_scr + glass_off, b_scr + glass_off], glass_stroke);
        painter.line_segment([a_scr - glass_off, b_scr - glass_off], glass_stroke);

        match frame_style {
            WindowFrameStyle::WoodenMullions => {
                painter.line_segment([c_scr - glass_off, c_scr + glass_off], glass_stroke);
            }
            WindowFrameStyle::DungeonBars => {
                for f in [0.30_f32, 0.50, 0.70] {
                    let p_scr = a_scr.lerp(b_scr, f);
                    painter.line_segment([p_scr - glass_off, p_scr + glass_off], glass_stroke);
                }
            }
            WindowFrameStyle::None
            | WindowFrameStyle::WoodenFrame
            | WindowFrameStyle::StoneFrame => {}
        }

        let shape_stroke = Stroke::new(1.3_f32, color);
        let apex_off = nrm_scr * (tick_half_px * 0.95).max(glass_off.length() + 3.0);
        match shape {
            WindowShape::Square => {}
            WindowShape::PointedArch => {
                let p_l = a_scr.lerp(b_scr, 0.22) + glass_off;
                let p_r = a_scr.lerp(b_scr, 0.78) + glass_off;
                let sh_off = glass_off + (apex_off - glass_off) * 0.62;
                let mid_l = a_scr.lerp(b_scr, 0.34) + sh_off;
                let mid_r = a_scr.lerp(b_scr, 0.66) + sh_off;
                let apex = c_scr + apex_off;
                painter.line_segment([p_l, mid_l], shape_stroke);
                painter.line_segment([mid_l, apex], shape_stroke);
                painter.line_segment([p_r, mid_r], shape_stroke);
                painter.line_segment([mid_r, apex], shape_stroke);
            }
            WindowShape::RoundArch => {
                let base_off = glass_off;
                let peak_off = nrm_scr * (tick_half_px * 0.85).max(glass_off.length() + 2.5);
                let arch_pts: Vec<Pos2> = (0..=4)
                    .map(|k| {
                        let u = (k as f32 / 2.0) - 1.0;
                        let f = 0.20 + 0.60 * (k as f32 / 4.0);
                        let h = (1.0 - u * u).max(0.0).sqrt();
                        a_scr.lerp(b_scr, f) + (base_off + (peak_off - base_off) * h)
                    })
                    .collect();
                for pair in arch_pts.windows(2) {
                    painter.line_segment([pair[0], pair[1]], shape_stroke);
                }
            }
            WindowShape::Triangular => {
                let apex = c_scr + apex_off;
                painter.line_segment([a_scr + glass_off, apex], shape_stroke);
                painter.line_segment([b_scr + glass_off, apex], shape_stroke);
            }
        }

        if draw_handle {
            painter.circle(
                c_scr,
                4.2,
                Color32::from_rgb(130, 232, 255),
                Stroke::new(1.3_f32, Color32::from_rgb(20, 24, 32)),
            );
        }
        if let Some(lbl) = tag {
            let tag_c = c_scr + nrm_scr * (tick_half_px + 9.0);
            self.draw_opening_tag(painter, tag_c, lbl, color);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_draft_and_cursor(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        scene: &SceneConfig,
        tool: DrawTool,
        door_width_squares: f32,
        window_width_squares: f32,
        column_params: ColumnToolParams,
        pin_hole_params: PinHoleToolParams,
        connector_params: ConnectorToolParams,
        pointer_pos: Option<Pos2>,
        world_snapped: Option<Vec2>,
        world_raw: Option<Vec2>,
        ui_theme: UiTheme,
    ) {
        let pal = ui_theme.palette();
        let draft_stroke = Stroke::new(2.0_f32, pal.draft_stroke);
        let sq_in = scene.grid.square_size_in;
        let mut measure_label: Option<String> = None;

        match &self.draft {
            ActiveDraft::None => {}
            ActiveDraft::Polyline { points, is_polygon: _ } => {
                let mut screen_pts: Vec<Pos2> =
                    points.iter().map(|&p| self.grid_to_screen(p, rect)).collect();
                if let Some(ws) = world_snapped {
                    if let Some(&last) = points.last() {
                        let len = last.distance(ws);
                        measure_label = Some(format!("{:.2}\"", len * sq_in));
                    }
                    screen_pts.push(self.grid_to_screen(ws, rect));
                }
                if screen_pts.len() >= 2 {
                    painter.add(egui::Shape::line(screen_pts, draft_stroke));
                }
                for &p in points {
                    painter.circle_filled(
                        self.grid_to_screen(p, rect),
                        4.0,
                        Color32::from_rgb(245, 214, 112),
                    );
                }
                if points.len() >= 3 {
                    painter.circle_stroke(
                        self.grid_to_screen(points[0], rect),
                        8.0,
                        Stroke::new(1.5_f32, Color32::from_rgb(120, 240, 160)),
                    );
                }
            }
            ActiveDraft::Freehand { points } => {
                let screen_pts: Vec<Pos2> =
                    points.iter().map(|&p| self.grid_to_screen(p, rect)).collect();
                if screen_pts.len() >= 2 {
                    painter.add(egui::Shape::line(
                        screen_pts,
                        Stroke::new(2.2_f32, Color32::from_rgb(242, 193, 90)),
                    ));
                }
            }
            ActiveDraft::Rectangle {
                start,
                current,
                is_floor,
            } => {
                let a = self.grid_to_screen(*start, rect);
                let b = self.grid_to_screen(*current, rect);
                let r = Rect::from_two_pos(a, b);
                let fill = if *is_floor {
                    Color32::from_rgba_unmultiplied(165, 175, 195, 72)
                } else {
                    pal.draft_fill
                };
                painter.rect(r, 0.0, fill, draft_stroke);
                let w = (current.x - start.x).abs() * sq_in;
                let h = (current.y - start.y).abs() * sq_in;
                measure_label = Some(if *is_floor {
                    format!("Floor {w:.2}\" × {h:.2}\"")
                } else {
                    format!("{w:.2}\" × {h:.2}\"")
                });
            }
            ActiveDraft::Circle { center, radius } => {
                let c = self.grid_to_screen(*center, rect);
                let r_px = *radius * self.px_per_sq;
                painter.circle(c, r_px, pal.draft_fill, draft_stroke);
                measure_label = Some(format!("R {:.2}\"", *radius * sq_in));
            }
            ActiveDraft::RegularPolygon {
                center,
                radius,
                rotation_rad,
                sides,
            } => {
                let info = RegularPolyInfo {
                    center: center.to_array(),
                    radius: *radius,
                    sides: *sides,
                    rotation_rad: *rotation_rad,
                };
                let pts: Vec<Pos2> = info
                    .compute_points()
                    .into_iter()
                    .map(|p| self.grid_to_screen(Vec2::from_array(p), rect))
                    .collect();
                painter.add(egui::Shape::closed_line(pts, draft_stroke));
                measure_label = Some(format!(
                    "{sides}-gon R {:.2}\" ({:.1}°)",
                    *radius * sq_in,
                    rotation_rad.to_degrees()
                ));
            }
        }

        if let Some(DragOperation::MarqueeSelect {
            start_world,
            current_world,
            ..
        }) = &self.drag_op
        {
            let a = self.grid_to_screen(*start_world, rect);
            let b = self.grid_to_screen(*current_world, rect);
            let r = Rect::from_two_pos(a, b);
            painter.rect(
                r,
                0.0,
                pal.marquee_fill,
                Stroke::new(1.4_f32, pal.marquee_stroke),
            );
        }

        // Live doorway preview when hovering a non-filled wall in Door mode
        let mut cursor_snapped = world_snapped;
        if tool == DrawTool::Door {
            if let Some(w_raw) = world_raw {
                if let Some((_, _, pos, tan, snapped_mid)) =
                    self.find_nearest_door_wall_hit(w_raw, scene)
                {
                    let sq_mm = scene.grid.square_size_mm().max(1.0);
                    let tick_half_px =
                        ((scene.wall.thickness_mm / sq_mm) * 0.5 * self.px_per_sq + 3.0).max(6.0);
                    self.draw_door_marker(
                        painter,
                        rect,
                        pos,
                        tan,
                        door_width_squares,
                        tick_half_px,
                        Color32::from_rgb(255, 210, 110),
                        true,
                        scene.wall.door_frame_style,
                        scene.wall.door_frame_lintel,
                        None,
                    );
                    if snapped_mid {
                        let sp = self.grid_to_screen(pos, rect);
                        let r = 8.5_f32;
                        let diamond = vec![
                            Pos2::new(sp.x, sp.y - r),
                            Pos2::new(sp.x + r, sp.y),
                            Pos2::new(sp.x, sp.y + r),
                            Pos2::new(sp.x - r, sp.y),
                        ];
                        painter.add(egui::Shape::closed_line(
                            diamond,
                            Stroke::new(2.0_f32, Color32::from_rgb(255, 232, 130)),
                        ));
                    }
                    cursor_snapped = Some(pos);
                    let mid_tag = if snapped_mid { " · Midpoint" } else { "" };
                    measure_label = Some(format!(
                        "Door {:.2}\" ({:.1} mm){}",
                        door_width_squares * sq_in,
                        door_width_squares * sq_mm,
                        mid_tag
                    ));
                }
            }
        } else if tool == DrawTool::Window {
            if let Some(w_raw) = world_raw {
                if let Some((idx, _, pos, tan, snapped_mid)) =
                    self.find_nearest_window_wall_hit(w_raw, scene)
                {
                    let sq_mm = scene.grid.square_size_mm().max(1.0);
                    let preview_t = if scene.objects[idx].is_roof() {
                        scene.objects[idx].roof.wall_thickness_mm.max(1.2)
                    } else {
                        scene.objects[idx].effective_thickness_mm(scene)
                    };
                    let tick_half_px =
                        ((preview_t / sq_mm) * 0.5 * self.px_per_sq + 3.0).max(6.0);
                    self.draw_window_marker(
                        painter,
                        rect,
                        pos,
                        tan,
                        window_width_squares,
                        tick_half_px,
                        Color32::from_rgb(130, 232, 255),
                        true,
                        scene.wall.window_frame_style,
                        scene.wall.window_shape,
                        None,
                    );
                    if snapped_mid {
                        let sp = self.grid_to_screen(pos, rect);
                        let r = 8.5_f32;
                        let diamond = vec![
                            Pos2::new(sp.x, sp.y - r),
                            Pos2::new(sp.x + r, sp.y),
                            Pos2::new(sp.x, sp.y + r),
                            Pos2::new(sp.x - r, sp.y),
                        ];
                        painter.add(egui::Shape::closed_line(
                            diamond,
                            Stroke::new(2.0_f32, Color32::from_rgb(150, 240, 255)),
                        ));
                    }
                    cursor_snapped = Some(pos);
                    let noun = if scene.objects[idx].is_roof() {
                        "Dormer Window"
                    } else {
                        "Window"
                    };
                    let mid_tag = if snapped_mid { " · Midpoint" } else { "" };
                    measure_label = Some(format!(
                        "{} {:.2}\" ({:.1} mm){}",
                        noun,
                        window_width_squares * sq_in,
                        window_width_squares * sq_mm,
                        mid_tag
                    ));
                }
            }
        } else if tool == DrawTool::Column {
            if let Some(p_screen) = pointer_pos {
                if let Some((_, _, pos, along)) =
                    self.find_nearest_column_vertex_hit(p_screen, rect, scene)
                {
                    let sq_mm = scene.grid.square_size_mm().max(1.0);
                    self.draw_single_column_2d(
                        painter,
                        rect,
                        pos,
                        along,
                        column_params.shape,
                        column_params.material,
                        column_params.size_mm,
                        sq_mm,
                        true,
                        0.85,
                    );
                    cursor_snapped = Some(pos);
                    measure_label = Some(format!(
                        "Column: {} {} ({:.1} mm)",
                        column_params.material.label(),
                        column_params.shape.label(),
                        column_params.size_mm
                    ));
                }
            }
        } else if tool == DrawTool::PinHole {
            if let (Some(p_screen), Some(w_raw)) = (pointer_pos, world_raw) {
                if let Some((_, _, pos, eligible)) =
                    self.find_nearest_pin_hole_wall_hit(p_screen, w_raw, rect, scene)
                {
                    let sq_mm = scene.grid.square_size_mm().max(1.0);
                    self.draw_single_pin_hole_2d(
                        painter,
                        rect,
                        pos,
                        pin_hole_params.diameter_mm,
                        sq_mm,
                        eligible,
                        true,
                        0.9,
                        None,
                    );
                    cursor_snapped = Some(pos);
                    measure_label = Some(if eligible {
                        format!(
                            "Pin Hole: Ø{:.1} × {:.1} mm",
                            pin_hole_params.diameter_mm, pin_hole_params.depth_mm
                        )
                    } else {
                        "Pin Hole suppressed (Flat untextured top required)".into()
                    });
                }
            }
        } else if tool == DrawTool::Stairs || tool == DrawTool::Ladder {
            if let Some(w_raw) = world_raw {
                let is_stairs = tool == DrawTool::Stairs;
                if is_stairs && connector_params.stairs_spiral {
                    let c = snap_point_for_grid(w_raw, &scene.grid);
                    let r = connector_params.spiral_radius.clamp(0.5, 8.0);
                    let start_deg = ((connector_params.facing_quadrant % 4) as f32 * 90.0) % 360.0;
                    self.draw_spiral_stairs_2d(
                        painter,
                        rect,
                        [c.x, c.y],
                        r,
                        connector_params.spiral_width.min(r),
                        start_deg,
                        connector_params.spiral_sweep_deg.clamp(45.0, 360.0),
                        connector_params.spiral_clockwise,
                        12,
                        connector_params.stairs_material,
                        scene.grid.square_size_mm().max(1.0),
                        true,
                        0.75,
                    );
                    cursor_snapped = Some(c);
                    measure_label = Some(format!(
                        "Spiral R={:.2}\" {:.0}° ({}) — R-click rotate",
                        r * sq_in,
                        connector_params.spiral_sweep_deg.clamp(45.0, 360.0),
                        connector_params.stairs_material.label()
                    ));
                } else {
                    let (min, max, rotation_rad) = Self::connector_placement_rect(
                        w_raw,
                        is_stairs,
                        connector_params.facing_quadrant,
                        &scene.grid,
                        connector_params.stairs_length,
                        connector_params.stairs_width,
                    );
                    let ghost_kind = ShapeKind::Rectangle {
                        min,
                        max,
                        rotation_rad,
                    };
                    let (count, mat) = if is_stairs {
                        (8, connector_params.stairs_material)
                    } else {
                        (7, connector_params.ladder_material)
                    };
                    self.draw_connector_2d_kind(
                        painter,
                        rect,
                        &ghost_kind,
                        is_stairs,
                        count,
                        mat,
                        true,
                        0.75,
                    );
                    let center = Vec2::new(0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]));
                    cursor_snapped = Some(center);
                    measure_label = Some(if is_stairs {
                        format!("Stairs 2x1 ({}) — R-click rotate", mat.label())
                    } else {
                        format!("Ladder 1x1 ({}) — R-click rotate", mat.label())
                    });
                }
            }
        }

        // Snap crosshair reticle
        if tool != DrawTool::Select && tool != DrawTool::Freehand {
            if let Some(ws) = cursor_snapped {
                let sp = self.grid_to_screen(ws, rect);
                if rect.contains(sp) {
                    let cross_stroke = Stroke::new(1.2_f32, Color32::from_rgb(245, 214, 112));
                    painter.line_segment(
                        [sp - EguiVec2::new(7.0, 0.0), sp + EguiVec2::new(7.0, 0.0)],
                        cross_stroke,
                    );
                    painter.line_segment(
                        [sp - EguiVec2::new(0.0, 7.0), sp + EguiVec2::new(0.0, 7.0)],
                        cross_stroke,
                    );
                    let coord = measure_label.unwrap_or_else(|| {
                        format!("({:.2}\", {:.2}\")", ws.x * sq_in, ws.y * sq_in)
                    });
                    painter.text(
                        sp + EguiVec2::new(10.0, -10.0),
                        Align2::LEFT_BOTTOM,
                        coord,
                        FontId::proportional(11.5),
                        Color32::from_rgb(245, 214, 112),
                    );
                }
            }
        } else if let (Some(raw), Some(label)) = (world_raw, measure_label) {
            let sp = self.grid_to_screen(raw, rect);
            painter.text(
                sp + EguiVec2::new(10.0, -10.0),
                Align2::LEFT_BOTTOM,
                label,
                FontId::proportional(11.5),
                Color32::from_rgb(245, 214, 112),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_connector_2d_kind(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        kind: &ShapeKind,
        is_stairs: bool,
        count: u32,
        material: ConnectorMaterial,
        is_sel: bool,
        alpha: f32,
    ) {
        let ShapeKind::Rectangle {
            min,
            max,
            rotation_rad,
        } = kind
        else {
            return;
        };
        let (origin, e_u, e_v, width_u, depth_v) =
            rect_roof_frame_mm(*min, *max, *rotation_rad, 0, 1.0);
        let corners_scr: Vec<Pos2> = [
            origin,
            origin + e_u * width_u,
            origin + e_u * width_u + e_v * depth_v,
            origin + e_v * depth_v,
        ]
        .into_iter()
        .map(|p| self.grid_to_screen(p, rect))
        .collect();

        let (base_fill, line_rgb) = match material {
            ConnectorMaterial::Wood => (
                Color32::from_rgba_unmultiplied(156, 108, 68, 128),
                Color32::from_rgb(232, 192, 140),
            ),
            ConnectorMaterial::Iron => (
                Color32::from_rgba_unmultiplied(64, 72, 84, 148),
                Color32::from_rgb(178, 194, 214),
            ),
            ConnectorMaterial::Stone => (
                Color32::from_rgba_unmultiplied(136, 140, 146, 132),
                Color32::from_rgb(220, 224, 232),
            ),
        };
        let stroke_col = if is_sel {
            scale_alpha(Color32::from_rgb(245, 214, 112), alpha)
        } else {
            scale_alpha(line_rgb, alpha)
        };
        painter.add(egui::Shape::convex_polygon(
            corners_scr,
            scale_alpha(base_fill, alpha),
            Stroke::new(if is_sel { 1.8_f32 } else { 1.3_f32 }, stroke_col),
        ));

        let g2s = |u: f32, v: f32| self.grid_to_screen(origin + e_u * u + e_v * v, rect);
        if is_stairs {
            let steps = count.clamp(3, 24) as usize;
            let tread_stroke = Stroke::new(1.1_f32, scale_alpha(line_rgb, alpha * 0.85));
            for k in 1..steps {
                let u = width_u * (k as f32 / steps as f32);
                painter.line_segment([g2s(u, 0.0), g2s(u, depth_v)], tread_stroke);
            }
            // Directional "UP" arrow pointing toward upper landing (+e_u)
            let vm = depth_v * 0.5;
            let tail = g2s(width_u * 0.18, vm);
            let tip = g2s(width_u * 0.84, vm);
            let arm_w = (depth_v * 0.24).clamp(0.12, 0.35);
            let head_u = width_u * 0.64;
            let arrow_stroke = Stroke::new(1.8_f32, stroke_col);
            painter.line_segment([tail, tip], arrow_stroke);
            painter.line_segment([g2s(head_u, vm - arm_w), tip], arrow_stroke);
            painter.line_segment([g2s(head_u, vm + arm_w), tip], arrow_stroke);
        } else {
            let rungs = count.clamp(2, 20) as usize;
            let rail_col = Stroke::new(2.0_f32, stroke_col);
            let v_l = depth_v * 0.24;
            let v_r = depth_v * 0.76;
            let u0 = width_u * 0.14;
            let u1 = width_u * 0.86;
            painter.line_segment([g2s(u0, v_l), g2s(u1, v_l)], rail_col);
            painter.line_segment([g2s(u0, v_r), g2s(u1, v_r)], rail_col);
            let rung_stroke = Stroke::new(1.4_f32, scale_alpha(line_rgb, alpha * 0.9));
            for k in 1..=rungs {
                let u = u0 + (u1 - u0) * (k as f32 / (rungs + 1) as f32);
                painter.line_segment([g2s(u, v_l), g2s(u, v_r)], rung_stroke);
            }
            let tip = g2s(u1 + 0.08, depth_v * 0.5);
            let base = g2s(u1 - 0.10, depth_v * 0.5);
            painter.line_segment([base, tip], Stroke::new(1.6_f32, stroke_col));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_spiral_stairs_2d(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        center: [f32; 2],
        radius: f32,
        width_squares: f32,
        start_angle_deg: f32,
        sweep_deg: f32,
        clockwise: bool,
        step_count: u32,
        material: ConnectorMaterial,
        sq_mm: f32,
        is_sel: bool,
        alpha: f32,
    ) {
        let c = Vec2::from_array(center);
        let r_out = radius.abs().max(0.2);
        let w = width_squares.clamp(0.15_f32.min(r_out), r_out);
        let r_in_raw = (r_out - w).max(0.0);
        let r_in = if r_in_raw >= 0.07 { r_in_raw } else { 0.0 };
        let sweep = sweep_deg.clamp(45.0, 360.0);
        let steps = step_count.clamp(3, 32) as usize;

        let (base_fill, line_rgb) = match material {
            ConnectorMaterial::Wood => (
                Color32::from_rgba_unmultiplied(156, 108, 68, 128),
                Color32::from_rgb(232, 192, 140),
            ),
            ConnectorMaterial::Iron => (
                Color32::from_rgba_unmultiplied(64, 72, 84, 148),
                Color32::from_rgb(178, 194, 214),
            ),
            ConnectorMaterial::Stone => (
                Color32::from_rgba_unmultiplied(136, 140, 146, 132),
                Color32::from_rgb(220, 224, 232),
            ),
        };
        let stroke_col = if is_sel {
            scale_alpha(Color32::from_rgb(245, 214, 112), alpha)
        } else {
            scale_alpha(line_rgb, alpha)
        };
        let border_stroke = Stroke::new(if is_sel { 1.8_f32 } else { 1.3_f32 }, stroke_col);

        let c_scr = self.grid_to_screen(c, rect);
        let r_px = (self.grid_to_screen(c + Vec2::X * r_out, rect).x - c_scr.x).abs();
        if sweep < 359.5 {
            painter.circle_stroke(
                c_scr,
                r_px,
                Stroke::new(0.9_f32, scale_alpha(line_rgb, alpha * 0.28)),
            );
        }

        let (outer_grid, opt_hole_grid) = spiral_stairs_projection_loops_grid(
            center,
            radius,
            width_squares,
            start_angle_deg,
            sweep,
            clockwise,
        );
        let outer_mm: Vec<Vec2> = outer_grid.iter().map(|&p| p * sq_mm).collect();
        let holes_mm: Vec<Vec<Vec2>> = opt_hole_grid
            .iter()
            .map(|h| h.iter().map(|&p| p * sq_mm).collect())
            .collect();
        self.paint_footprint_fill(
            painter,
            rect,
            &outer_mm,
            &holes_mm,
            sq_mm,
            scale_alpha(base_fill, alpha),
        );

        let outer_scr: Vec<Pos2> = outer_grid
            .iter()
            .map(|&p| self.grid_to_screen(p, rect))
            .collect();
        painter.add(egui::Shape::closed_line(outer_scr, border_stroke));
        if let Some(h) = &opt_hole_grid {
            let h_scr: Vec<Pos2> = h.iter().map(|&p| self.grid_to_screen(p, rect)).collect();
            painter.add(egui::Shape::closed_line(h_scr, border_stroke));
        }

        let start_rad = start_angle_deg.to_radians();
        let dir_sign = if clockwise { -1.0_f32 } else { 1.0_f32 };
        let sweep_rad = sweep.to_radians();
        let tread_stroke = Stroke::new(1.05_f32, scale_alpha(line_rgb, alpha * 0.85));
        for k in 0..=steps {
            let ang = start_rad + dir_sign * sweep_rad * (k as f32 / steps as f32);
            let dir = Vec2::new(ang.cos(), ang.sin());
            let p_in = c + dir * r_in;
            let p_out = c + dir * r_out;
            painter.line_segment(
                [self.grid_to_screen(p_in, rect), self.grid_to_screen(p_out, rect)],
                tread_stroke,
            );
        }

        // Curved "UP" direction arc + arrowhead toward top step
        let r_mid = (0.5 * (r_in + r_out)).max(0.18 * r_out);
        let arc_segs = 18usize;
        let a0 = start_rad + dir_sign * sweep_rad * 0.12;
        let a1 = start_rad + dir_sign * sweep_rad * 0.88;
        let arrow_pts: Vec<Pos2> = (0..=arc_segs)
            .map(|i| {
                let ang = a0 + (a1 - a0) * (i as f32 / arc_segs as f32);
                let p = c + Vec2::new(ang.cos(), ang.sin()) * r_mid;
                self.grid_to_screen(p, rect)
            })
            .collect();
        let arrow_stroke = Stroke::new(1.7_f32, stroke_col);
        painter.add(egui::Shape::line(arrow_pts, arrow_stroke));
        let tip_g = c + Vec2::new(a1.cos(), a1.sin()) * r_mid;
        let tan_g = Vec2::new(-a1.sin(), a1.cos()) * dir_sign;
        let rad_g = Vec2::new(a1.cos(), a1.sin());
        let arm_l = (0.20 * (r_out - r_in)).clamp(0.08, 0.25);
        let tip_scr = self.grid_to_screen(tip_g, rect);
        let w_a = self.grid_to_screen(tip_g - tan_g * arm_l * 1.4 + rad_g * arm_l, rect);
        let w_b = self.grid_to_screen(tip_g - tan_g * arm_l * 1.4 - rad_g * arm_l, rect);
        painter.line_segment([tip_scr, w_a], arrow_stroke);
        painter.line_segment([tip_scr, w_b], arrow_stroke);
    }

    fn draw_roof_2d_overlay(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        obj: &VectorObject,
        sq_mm: f32,
        is_sel: bool,
        alpha: f32,
    ) {
        let (pts_grid, closed_r, _) = shape_centerline_points_grid(&obj.kind);
        if !closed_r || pts_grid.len() < 3 {
            return;
        }
        let mut outer_mm: Vec<Vec2> = pts_grid.iter().map(|&p| p * sq_mm).collect();
        ensure_ccw(&mut outer_mm);

        let base_fill = match obj.roof.texture {
            RoofTexture::Shingles => Color32::from_rgba_unmultiplied(156, 98, 76, 74),
            RoofTexture::Stone => Color32::from_rgba_unmultiplied(152, 152, 146, 68),
            RoofTexture::Wood => Color32::from_rgba_unmultiplied(158, 112, 70, 74),
        };
        self.paint_footprint_fill(
            painter,
            rect,
            &outer_mm,
            &[],
            sq_mm,
            scale_alpha(base_fill, alpha),
        );

        let line_col = if obj.roof.stone_struts {
            scale_alpha(Color32::from_rgb(208, 204, 194), alpha)
        } else if is_sel {
            scale_alpha(Color32::from_rgb(245, 214, 112), alpha * 0.9)
        } else {
            scale_alpha(Color32::from_rgb(205, 175, 138), alpha * 0.78)
        };
        let strut_w = if obj.roof.stone_struts { 2.4_f32 } else { 1.4_f32 };
        let line_stroke = Stroke::new(strut_w, line_col);

        let draw_seg = |a_g: Vec2, b_g: Vec2| {
            painter.line_segment(
                [self.grid_to_screen(a_g, rect), self.grid_to_screen(b_g, rect)],
                line_stroke,
            );
        };

        let contour_stroke = Stroke::new(1.1_f32, scale_alpha(line_col, 0.58));

        match &obj.kind {
            ShapeKind::Circle { center, radius, .. } => {
                let c_g = Vec2::from_array(*center);
                let r_g = radius.abs().max(0.05);
                let n = if obj.roof.stone_struts {
                    obj.roof.circle_strut_count.clamp(4, 16)
                } else {
                    4
                };
                for k in 0..n {
                    let ang = (k as f32) * (std::f32::consts::TAU / n as f32);
                    draw_seg(c_g, c_g + Vec2::new(ang.cos(), ang.sin()) * r_g);
                }
                if obj.roof.poly_style == PolyRoofStyle::Dome {
                    let c_scr = self.grid_to_screen(c_g, rect);
                    let r_px = (self.grid_to_screen(c_g + Vec2::X * r_g, rect).x - c_scr.x).abs();
                    painter.circle_stroke(c_scr, r_px * 0.55, contour_stroke);
                    painter.circle_stroke(c_scr, r_px * 0.82, contour_stroke);
                }
                painter.circle_filled(self.grid_to_screen(c_g, rect), 3.2, line_col);
            }
            ShapeKind::Polygon {
                points,
                regular_info,
                ..
            } => {
                let corners: Vec<Vec2> = if let Some(info) = regular_info {
                    info.compute_points()
                        .into_iter()
                        .map(Vec2::from_array)
                        .collect()
                } else {
                    points.iter().copied().map(Vec2::from_array).collect()
                };
                if corners.len() >= 3 {
                    let apex_g = if let Some(info) = regular_info {
                        Vec2::from_array(info.center)
                    } else {
                        compute_polygon_apex_2d(&corners)
                    };
                    for &p in &corners {
                        draw_seg(p, apex_g);
                    }
                    if obj.roof.poly_style == PolyRoofStyle::Dome {
                        let m = corners.len();
                        for i in 0..m {
                            let a = apex_g.lerp(corners[i], 0.62);
                            let b = apex_g.lerp(corners[(i + 1) % m], 0.62);
                            painter.line_segment(
                                [self.grid_to_screen(a, rect), self.grid_to_screen(b, rect)],
                                contour_stroke,
                            );
                        }
                    }
                    painter.circle_filled(self.grid_to_screen(apex_g, rect), 3.2, line_col);
                }
            }
            ShapeKind::Rectangle {
                min,
                max,
                rotation_rad,
            } => {
                let (c0, e_u, e_v, w_mm, d_mm) =
                    rect_roof_frame_mm(*min, *max, *rotation_rad, obj.roof.orientation, sq_mm);
                let c0_g = c0 / sq_mm;
                let c1_g = (c0 + e_u * w_mm) / sq_mm;
                let c2_g = (c0 + e_u * w_mm + e_v * d_mm) / sq_mm;
                let c3_g = (c0 + e_v * d_mm) / sq_mm;
                let center_g = (c0 + e_u * (0.5 * w_mm) + e_v * (0.5 * d_mm)) / sq_mm;
                let u_vec_g = (e_u * w_mm) / sq_mm;
                let v_vec_g = (e_v * d_mm) / sq_mm;

                match obj.roof.rect_style {
                    RectRoofStyle::Pyramidal => {
                        for p in [c0_g, c1_g, c2_g, c3_g] {
                            draw_seg(p, center_g);
                        }
                        painter.circle_filled(self.grid_to_screen(center_g, rect), 3.2, line_col);
                    }
                    RectRoofStyle::Gable => {
                        let rw = c0_g + v_vec_g * 0.5;
                        let re = c1_g + v_vec_g * 0.5;
                        draw_seg(rw, re);
                        if obj.roof.stone_struts {
                            for p in [c0_g, c3_g] {
                                draw_seg(p, rw);
                            }
                            for p in [c1_g, c2_g] {
                                draw_seg(p, re);
                            }
                        }
                    }
                    RectRoofStyle::Gambrel => {
                        let rw = c0_g + v_vec_g * 0.5;
                        let re = c1_g + v_vec_g * 0.5;
                        let ks0 = c0_g + v_vec_g * 0.22;
                        let ks1 = c1_g + v_vec_g * 0.22;
                        let kn0 = c0_g + v_vec_g * 0.78;
                        let kn1 = c1_g + v_vec_g * 0.78;
                        draw_seg(rw, re);
                        draw_seg(ks0, ks1);
                        draw_seg(kn0, kn1);
                        if obj.roof.stone_struts {
                            for p in [c0_g, c3_g] {
                                draw_seg(p, rw);
                            }
                            for p in [c1_g, c2_g] {
                                draw_seg(p, re);
                            }
                        }
                    }
                    RectRoofStyle::Shed => {
                        draw_seg(c3_g, c2_g);
                        let p_low = c0_g + u_vec_g * 0.5 + v_vec_g * 0.25;
                        let p_hi = c0_g + u_vec_g * 0.5 + v_vec_g * 0.78;
                        draw_seg(p_low, p_hi);
                        let tip = self.grid_to_screen(p_hi, rect);
                        let wing_a = self.grid_to_screen(p_hi - v_vec_g * 0.14 - u_vec_g * 0.08, rect);
                        let wing_b = self.grid_to_screen(p_hi - v_vec_g * 0.14 + u_vec_g * 0.08, rect);
                        painter.line_segment([tip, wing_a], line_stroke);
                        painter.line_segment([tip, wing_b], line_stroke);
                    }
                }
            }
            ShapeKind::FreehandSquiggle { closed: true, .. } => {
                let apex_g = compute_polygon_apex_2d(&pts_grid);
                let n = if obj.roof.stone_struts {
                    obj.roof.circle_strut_count.clamp(4, 16) as usize
                } else {
                    6
                };
                for p in sample_closed_loop_evenly(&pts_grid, n) {
                    draw_seg(p, apex_g);
                }
                if obj.roof.poly_style == PolyRoofStyle::Dome && pts_grid.len() >= 3 {
                    let m = pts_grid.len();
                    for i in 0..m {
                        let a = apex_g.lerp(pts_grid[i], 0.62);
                        let b = apex_g.lerp(pts_grid[(i + 1) % m], 0.62);
                        painter.line_segment(
                            [self.grid_to_screen(a, rect), self.grid_to_screen(b, rect)],
                            contour_stroke,
                        );
                    }
                }
                painter.circle_filled(self.grid_to_screen(apex_g, rect), 3.2, line_col);
            }
            ShapeKind::StraightPolyline {
                points,
                closed: true,
            } => {
                let corners: Vec<Vec2> = points.iter().copied().map(Vec2::from_array).collect();
                if corners.len() >= 3 {
                    let apex_g = compute_polygon_apex_2d(&corners);
                    for &p in &corners {
                        draw_seg(p, apex_g);
                    }
                    if obj.roof.poly_style == PolyRoofStyle::Dome {
                        let m = corners.len();
                        for i in 0..m {
                            let a = apex_g.lerp(corners[i], 0.62);
                            let b = apex_g.lerp(corners[(i + 1) % m], 0.62);
                            painter.line_segment(
                                [self.grid_to_screen(a, rect), self.grid_to_screen(b, rect)],
                                contour_stroke,
                            );
                        }
                    }
                    painter.circle_filled(self.grid_to_screen(apex_g, rect), 3.2, line_col);
                }
            }
            _ => {}
        }
    }

    fn draw_object_columns_2d(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        obj: &VectorObject,
        sq_mm: f32,
        is_sel: bool,
        alpha: f32,
    ) {
        let verts = object_column_vertices_grid(&obj.kind);
        for col in &obj.columns {
            if let Some(&(pos_g, along)) = verts.get(col.vertex_idx) {
                self.draw_single_column_2d(
                    painter,
                    rect,
                    pos_g,
                    along,
                    col.shape,
                    col.material,
                    col.size_mm,
                    sq_mm,
                    is_sel,
                    alpha,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_single_column_2d(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        pos_g: Vec2,
        along: Vec2,
        shape: ColumnShape,
        material: ColumnMaterial,
        size_mm: f32,
        sq_mm: f32,
        highlighted: bool,
        alpha: f32,
    ) {
        let center_scr = self.grid_to_screen(pos_g, rect);
        let r_px = ((size_mm * 0.5 / sq_mm) * self.px_per_sq).clamp(4.0, 42.0);
        let fill = match material {
            ColumnMaterial::Stone => scale_alpha(Color32::from_rgb(196, 194, 186), alpha),
            ColumnMaterial::Wood => scale_alpha(Color32::from_rgb(168, 118, 72), alpha),
        };
        let stroke_col = if highlighted {
            scale_alpha(Color32::from_rgb(245, 214, 112), alpha)
        } else {
            scale_alpha(Color32::from_rgb(44, 48, 56), alpha)
        };
        let stroke = Stroke::new(if highlighted { 1.8_f32 } else { 1.2_f32 }, stroke_col);

        match shape {
            ColumnShape::Cylinder => {
                painter.circle(center_scr, r_px, fill, stroke);
                painter.circle_stroke(
                    center_scr,
                    r_px * 0.55,
                    Stroke::new(0.9_f32, scale_alpha(Color32::from_rgba_unmultiplied(30, 34, 42, 135), alpha)),
                );
            }
            ColumnShape::Square => {
                let perp = Vec2::new(-along.y, along.x);
                let r_g = (size_mm * 0.5 / sq_mm).max(4.0 / self.px_per_sq);
                let corners = [
                    self.grid_to_screen(pos_g - along * r_g - perp * r_g, rect),
                    self.grid_to_screen(pos_g + along * r_g - perp * r_g, rect),
                    self.grid_to_screen(pos_g + along * r_g + perp * r_g, rect),
                    self.grid_to_screen(pos_g - along * r_g + perp * r_g, rect),
                ];
                painter.add(egui::Shape::convex_polygon(corners.to_vec(), fill, stroke));
                let inner_g = r_g * 0.58;
                let inner = [
                    self.grid_to_screen(pos_g - along * inner_g - perp * inner_g, rect),
                    self.grid_to_screen(pos_g + along * inner_g - perp * inner_g, rect),
                    self.grid_to_screen(pos_g + along * inner_g + perp * inner_g, rect),
                    self.grid_to_screen(pos_g - along * inner_g + perp * inner_g, rect),
                ];
                painter.add(egui::Shape::closed_line(
                    inner.to_vec(),
                    Stroke::new(0.9_f32, scale_alpha(Color32::from_rgba_unmultiplied(30, 34, 42, 135), alpha)),
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_object_pin_holes_2d(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        obj: &VectorObject,
        sq_mm: f32,
        eligible: bool,
        is_sel: bool,
        alpha: f32,
    ) {
        let (pts, closed, _) = shape_centerline_points_grid(&obj.kind);
        for (pi, pin) in obj.pin_holes.iter().enumerate() {
            if let Some((pos, _)) = sample_centerline_at_t(&pts, closed, pin.t) {
                let tag = is_sel.then(|| format!("P{}", pi + 1));
                self.draw_single_pin_hole_2d(
                    painter,
                    rect,
                    pos,
                    pin.diameter_mm,
                    sq_mm,
                    eligible,
                    is_sel,
                    alpha,
                    tag.as_deref(),
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_single_pin_hole_2d(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        pos_g: Vec2,
        diameter_mm: f32,
        sq_mm: f32,
        eligible: bool,
        highlighted: bool,
        alpha: f32,
        tag: Option<&str>,
    ) {
        let center_scr = self.grid_to_screen(pos_g, rect);
        let r_px = ((diameter_mm * 0.5 / sq_mm) * self.px_per_sq).clamp(3.8, 18.0);
        let (fill, ring_col) = if eligible {
            (
                scale_alpha(Color32::from_rgba_unmultiplied(16, 26, 36, 210), alpha),
                if highlighted {
                    scale_alpha(Color32::from_rgb(120, 245, 255), alpha)
                } else {
                    scale_alpha(Color32::from_rgb(64, 210, 232), alpha)
                },
            )
        } else {
            (
                scale_alpha(Color32::from_rgba_unmultiplied(46, 34, 20, 175), alpha),
                scale_alpha(Color32::from_rgb(232, 168, 72), alpha),
            )
        };
        painter.circle(
            center_scr,
            r_px,
            fill,
            Stroke::new(if highlighted { 1.8_f32 } else { 1.4_f32 }, ring_col),
        );
        if eligible {
            let cross = (r_px * 0.55).max(2.0);
            painter.line_segment(
                [
                    Pos2::new(center_scr.x - cross, center_scr.y),
                    Pos2::new(center_scr.x + cross, center_scr.y),
                ],
                Stroke::new(1.0_f32, ring_col),
            );
            painter.line_segment(
                [
                    Pos2::new(center_scr.x, center_scr.y - cross),
                    Pos2::new(center_scr.x, center_scr.y + cross),
                ],
                Stroke::new(1.0_f32, ring_col),
            );
        } else {
            let d = (r_px * 0.7).max(2.5);
            painter.line_segment(
                [
                    Pos2::new(center_scr.x - d, center_scr.y - d),
                    Pos2::new(center_scr.x + d, center_scr.y + d),
                ],
                Stroke::new(1.2_f32, ring_col),
            );
        }
        if let Some(t) = tag {
            painter.text(
                Pos2::new(center_scr.x, center_scr.y - r_px - 3.0),
                Align2::CENTER_BOTTOM,
                t,
                FontId::proportional(10.0),
                ring_col,
            );
        }
    }
}

fn scale_alpha(c: Color32, factor: f32) -> Color32 {
    let a = ((c.a() as f32) * factor.clamp(0.0, 1.0)).round() as u8;
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}
