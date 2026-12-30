use std::collections::{HashMap, HashSet};

use glam::{Vec2, Vec3};
use lyon_path::geom::euclid::Point2D;
use lyon_path::Path;
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers,
};

use crate::geometry_2d::{
    build_castellation_footprints_mm, build_door_spans_with_thickness,
    build_floor_footprints_for_scene_mm, build_railing_footprints_mm,
    build_shape_footprints_with_thickness, build_window_spans_with_thickness, clean_consecutive_dups,
    collect_wall_priority_footprints, compute_door_jambs_mm, compute_polygon_apex_2d,
    compute_rock_placements, dist_point_to_segment, ensure_ccw, grid_edge_distance_mm,
    loop_self_intersects, min_dist_to_loop, object_column_vertices_mm, offset_closed_loop,
    point_in_polygon, rect_roof_frame_mm, sample_centerline_at_t, sample_closed_loop_evenly,
    segments_properly_intersect, shape_centerline_points_mm, signed_area,
    untangle_self_intersections, Footprint2D, RockPlacement,
};
use crate::heightmap::{roof_texture_courses_per_tile, sample_roof_texture_course, Heightmap};
use crate::model::{
    ColumnMaterial, ColumnShape, DetailTextureMode, DoorFrameStyle, FillMode, FloorTexture,
    GridType, PolyRoofStyle, PresetTexture, RailingMaterial, RectRoofStyle, RoofTexture,
    SceneConfig, ShapeKind, TextureConfig, TopStyle, VectorObject, WallWindow, WindowFrameStyle,
    WindowShape, MAX_OPENING_HEIGHT_PCT, MIN_OPENING_HEIGHT_PCT,
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// 0.0 = wall side, 1.0 = top/bottom cap
    pub material_id: f32,
    /// Object ID attribute
    pub object_id: f32,
}

pub const DEFAULT_PREVIEW_VERTEX_BUDGET: usize = 1_500_000;
pub const MOBILE_PREVIEW_VERTEX_BUDGET: usize = 450_000;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreviewLodInfo {
    pub base_step_mm: f32,
    pub effective_step_mm: f32,
    pub scale_factor: f32,
    pub estimated_full_verts: usize,
    pub vertex_budget: usize,
}

#[derive(Debug, Clone, Default)]
pub struct WallMesh {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub warnings: Vec<String>,
    pub preview_lod: Option<PreviewLodInfo>,
}

impl WallMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

fn resolve_object_heightmap<'a>(
    eff_tex: &TextureConfig,
    global_tex: &TextureConfig,
    global_hm: Option<&'a Heightmap>,
    cache: &'a mut HashMap<(PresetTexture, i32, bool, u32), Heightmap>,
) -> Option<&'a Heightmap> {
    if eff_tex.preset == PresetTexture::None || eff_tex.relief_depth_mm <= 0.01 {
        return None;
    }
    if eff_tex.preset == PresetTexture::Custom {
        return global_hm;
    }
    if eff_tex.preset == global_tex.preset
        && (eff_tex.contrast - global_tex.contrast).abs() < 1e-3
        && eff_tex.invert == global_tex.invert
        && eff_tex.blur_passes == global_tex.blur_passes
    {
        if let Some(hm) = global_hm {
            return Some(hm);
        }
    }
    let key = (
        eff_tex.preset,
        (eff_tex.contrast * 100.0).round() as i32,
        eff_tex.invert,
        eff_tex.blur_passes,
    );
    let hm_ref = cache.entry(key).or_insert_with(|| {
        let mut hm = Heightmap::from_preset(eff_tex.preset)
            .expect("non-None built-in preset must build heightmap");
        hm.apply_processing(eff_tex.contrast, eff_tex.invert, eff_tex.blur_passes);
        hm
    });
    Some(hm_ref)
}

fn resolve_detail_heightmap<'a>(
    mode: DetailTextureMode,
    eff_tex: &TextureConfig,
    global_tex: &TextureConfig,
    global_hm: Option<&'a Heightmap>,
    cache: &'a mut HashMap<(PresetTexture, i32, bool, u32), Heightmap>,
) -> Option<&'a Heightmap> {
    match mode {
        DetailTextureMode::None => None,
        DetailTextureMode::MatchWall => {
            resolve_object_heightmap(eff_tex, global_tex, global_hm, cache)
        }
        other => {
            let preset = other.to_preset()?;
            let key = (preset, 100, false, 0);
            let hm_ref = cache.entry(key).or_insert_with(|| {
                let mut hm = Heightmap::from_preset(preset)
                    .expect("explicit DetailTextureMode preset must build heightmap");
                hm.apply_processing(1.0, false, 0);
                hm
            });
            Some(hm_ref)
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MeshBuildOptions {
    pub geometry_only: bool,
    pub respect_floor_visibility: bool,
    pub preview_vertex_budget: Option<usize>,
}

pub fn build_scene_mesh(scene: &SceneConfig, heightmap: Option<&Heightmap>) -> WallMesh {
    build_filtered_scene_mesh_with_options(
        scene,
        heightmap,
        None,
        false,
        MeshBuildOptions::default(),
    )
}

pub fn build_scene_mesh_with_options(
    scene: &SceneConfig,
    heightmap: Option<&Heightmap>,
    options: MeshBuildOptions,
) -> WallMesh {
    build_filtered_scene_mesh_with_options(scene, heightmap, None, false, options)
}

/// Builds a combined watertight mesh for a single floor level (`floor_level`, 0-based).
///
/// Scene-wide active objects still contribute door exclusion zones, rock-wall clearance margins,
/// and lower-floor stairwell/ladder cutouts so the exported floor matches the stacked scene.
/// When `ground_to_zero` is true, vertices on Floor 2+ are shifted down by `floor_base_z_mm` so
/// the floor sits flat at `Z = 0` for 3D printing.
pub fn build_floor_mesh(
    scene: &SceneConfig,
    floor_level: u32,
    heightmap: Option<&Heightmap>,
    ground_to_zero: bool,
) -> WallMesh {
    build_filtered_scene_mesh_with_options(
        scene,
        heightmap,
        Some(floor_level),
        ground_to_zero,
        MeshBuildOptions::default(),
    )
}

const PIN_HOLE_SEGMENTS: usize = 16;

#[derive(Debug, Clone, Copy)]
struct ResolvedPinHole {
    center_mm: Vec2,
    radius_mm: f32,
    depth_mm: f32,
}

fn is_top_flat_untextured(
    top_style: TopStyle,
    eff_tex: &TextureConfig,
    eff_hm: Option<&Heightmap>,
) -> bool {
    if top_style != TopStyle::Flat {
        return false;
    }
    let has_base_hm = eff_hm.is_some() && eff_tex.relief_depth_mm > 0.01;
    let apply_tex =
        eff_tex.texture_top && (has_base_hm || eff_tex.has_grime_effect(has_base_hm));
    !apply_tex
}

fn pin_circle_cw(center: Vec2, radius: f32) -> Vec<Vec2> {
    (0..PIN_HOLE_SEGMENTS)
        .map(|i| {
            let ang = -(i as f32) * (std::f32::consts::TAU / PIN_HOLE_SEGMENTS as f32);
            center + Vec2::new(ang.cos() * radius, ang.sin() * radius)
        })
        .collect()
}

fn filter_cap_pin_holes(
    pins: &[ResolvedPinHole],
    fp: &Footprint2D,
    max_depth_mm: f32,
    clearance_mm: f32,
) -> Vec<ResolvedPinHole> {
    if pins.is_empty() || max_depth_mm < 0.5 {
        return Vec::new();
    }
    let mut accepted: Vec<ResolvedPinHole> = Vec::new();
    for &pin in pins {
        if pin.depth_mm > max_depth_mm || pin.depth_mm < 0.5 || pin.radius_mm < 0.35 {
            continue;
        }
        if !point_in_footprint(pin.center_mm, fp)
            || min_dist_to_fp(pin.center_mm, fp) < pin.radius_mm + clearance_mm
        {
            continue;
        }
        if accepted.iter().any(|prev| {
            pin.center_mm.distance(prev.center_mm) < pin.radius_mm + prev.radius_mm + 0.50
        }) {
            continue;
        }
        accepted.push(pin);
    }
    accepted
}

fn resolve_object_top_pin_holes(
    obj: &VectorObject,
    scene: &SceneConfig,
    eff_hm: Option<&Heightmap>,
) -> Vec<ResolvedPinHole> {
    if !obj.supports_pin_holes() || obj.pin_holes.is_empty() {
        return Vec::new();
    }
    let top_style = obj.effective_top_config(scene).0;
    let eff_tex = obj.effective_texture_config(scene);
    if !is_top_flat_untextured(top_style, &eff_tex, eff_hm) {
        return Vec::new();
    }
    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let (pts, closed, _) = shape_centerline_points_mm(&obj.kind, sq_mm);
    if pts.len() < 2 {
        return Vec::new();
    }
    obj.pin_holes
        .iter()
        .filter_map(|ph| {
            let (center_mm, _) = sample_centerline_at_t(&pts, closed, ph.t)?;
            Some(ResolvedPinHole {
                center_mm,
                radius_mm: ph.diameter_mm.clamp(0.8, 12.0) * 0.5,
                depth_mm: ph.depth_mm.clamp(0.5, 25.0),
            })
        })
        .collect()
}

fn collect_scene_underside_pin_holes(
    scene: &SceneConfig,
    global_hm: Option<&Heightmap>,
    wall_hm_cache: &mut HashMap<(PresetTexture, i32, bool, u32), Heightmap>,
) -> Vec<(u32, f32, ResolvedPinHole)> {
    let mut out = Vec::new();
    for obj in &scene.objects {
        if !scene.is_object_active_in_scene(obj)
            || !obj.supports_pin_holes()
            || obj.pin_holes.is_empty()
        {
            continue;
        }
        let eff_tex = obj.effective_texture_config(scene);
        let eff_hm = resolve_object_heightmap(&eff_tex, &scene.texture, global_hm, wall_hm_cache);
        let candidates = resolve_object_top_pin_holes(obj, scene, eff_hm);
        if candidates.is_empty() {
            continue;
        }
        let wall_full_h = obj.effective_height_mm(scene).max(1.0);
        let wall_t = obj.effective_thickness_mm(scene).max(0.5);
        let top_base_z = scene.floor_base_z_mm(obj.floor_level) + wall_full_h;

        let mut accepted_for_obj: Vec<ResolvedPinHole> = Vec::new();
        let footprints = build_shape_footprints_with_thickness(obj, &scene.grid, wall_t);
        for fp in &footprints {
            for pin in filter_cap_pin_holes(&candidates, fp, wall_full_h - 0.8, 0.30) {
                if !accepted_for_obj.iter().any(|p| {
                    p.center_mm.distance(pin.center_mm) < p.radius_mm + pin.radius_mm + 0.50
                }) {
                    accepted_for_obj.push(pin);
                }
            }
        }
        let win_spans = build_window_spans_with_thickness(obj, &scene.grid, wall_t);
        for ws in &win_spans {
            let win = &obj.windows[ws.window_idx];
            let (_sill_z, head_z) = window_vertical_bounds_for_window(win, wall_full_h);
            if wall_full_h - head_z >= 1.2 {
                let z_top_header = (wall_full_h - 0.03).max(head_z + 0.8);
                let header_max_depth = z_top_header - head_z - 0.8;
                for pin in filter_cap_pin_holes(&candidates, &ws.footprint, header_max_depth, 0.30) {
                    if !accepted_for_obj.iter().any(|p| {
                        p.center_mm.distance(pin.center_mm) < p.radius_mm + pin.radius_mm + 0.50
                    }) {
                        accepted_for_obj.push(pin);
                    }
                }
            }
        }
        let door_spans = build_door_spans_with_thickness(obj, &scene.grid, wall_t);
        for ds in &door_spans {
            let door = &obj.doors[ds.door_idx];
            let door_top_z = door_opening_top_z(door.height_pct, wall_full_h);
            if wall_full_h - door_top_z >= 1.2 {
                let z_top_header = (wall_full_h - 0.03).max(door_top_z + 0.8);
                let header_max_depth = z_top_header - door_top_z - 0.8;
                for pin in filter_cap_pin_holes(&candidates, &ds.footprint, header_max_depth, 0.30) {
                    if !accepted_for_obj.iter().any(|p| {
                        p.center_mm.distance(pin.center_mm) < p.radius_mm + pin.radius_mm + 0.50
                    }) {
                        accepted_for_obj.push(pin);
                    }
                }
            }
        }
        for pin in accepted_for_obj {
            out.push((obj.floor_level, top_base_z, pin));
        }
    }
    out
}

fn tessellate_cap_with_pins(
    fp: &Footprint2D,
    cap_verts: &[Vec2],
    loop_ranges: &[(usize, usize)],
    sub_loops: &[SubdividedLoop],
    pins: &[ResolvedPinHole],
) -> (Vec<Vec2>, Vec<[usize; 3]>, Vec<(ResolvedPinHole, Vec<Vec2>)>) {
    if pins.is_empty() {
        let (verts, tris) = tessellate_footprint_coarse(fp, cap_verts, loop_ranges, sub_loops);
        return (verts, tris, Vec::new());
    }
    let mut mod_fp = fp.clone();
    let mut mod_cap_verts = cap_verts.to_vec();
    let mut mod_loop_ranges = loop_ranges.to_vec();
    let mut mod_sub_loops: Vec<SubdividedLoop> = Vec::with_capacity(sub_loops.len() + pins.len());
    for sl in sub_loops {
        mod_sub_loops.push(SubdividedLoop {
            pts: sl.pts.clone(),
            arc_s: sl.arc_s.clone(),
            disp_n: sl.disp_n.clone(),
            subdiv_chains: sl.subdiv_chains.clone(),
        });
    }
    let mut circles = Vec::with_capacity(pins.len());
    for &pin in pins {
        let circle = pin_circle_cw(pin.center_mm, pin.radius_mm);
        let start = mod_cap_verts.len();
        mod_cap_verts.extend_from_slice(&circle);
        mod_loop_ranges.push((start, circle.len()));
        mod_fp.holes_cw.push(circle.clone());
        mod_sub_loops.push(subdivide_loop(&circle, false, 1.0));
        circles.push((pin, circle));
    }
    let (verts, tris) =
        tessellate_footprint_coarse(&mod_fp, &mod_cap_verts, &mod_loop_ranges, &mod_sub_loops);
    (verts, tris, circles)
}

fn emit_blind_pin_cavity(
    out: &mut WallMesh,
    pin: ResolvedPinHole,
    circle_cw: &[Vec2],
    z_surface: f32,
    is_top_cap: bool,
    obj_id: f32,
) {
    let m = circle_cw.len();
    if m < 3 {
        return;
    }
    let z_plug = if is_top_cap {
        z_surface - pin.depth_mm
    } else {
        z_surface + pin.depth_mm
    };

    for i in 0..m {
        let p0 = circle_cw[i];
        let p1 = circle_cw[(i + 1) % m];
        let mid = (p0 + p1) * 0.5;
        let inward = (pin.center_mm - mid).normalize_or_zero();
        let n3 = [inward.x, inward.y, 0.0];
        let base_idx = out.vertices.len() as u32;
        if is_top_cap {
            // Top cap hole rim goes p0 -> p1; shaft top edge goes p1 -> p0
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, z_surface],
                normal: n3,
                material_id: 1.0,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, z_surface],
                normal: n3,
                material_id: 1.0,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, z_plug],
                normal: n3,
                material_id: 1.0,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, z_plug],
                normal: n3,
                material_id: 1.0,
                object_id: obj_id,
            });
        } else {
            // Bottom cap (-Z) hole rim goes p1 -> p0; shaft bottom edge goes p0 -> p1
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, z_surface],
                normal: n3,
                material_id: 1.0,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, z_surface],
                normal: n3,
                material_id: 1.0,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, z_plug],
                normal: n3,
                material_id: 1.0,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, z_plug],
                normal: n3,
                material_id: 1.0,
                object_id: obj_id,
            });
        }
        out.indices.extend_from_slice(&[
            base_idx,
            base_idx + 1,
            base_idx + 2,
            base_idx,
            base_idx + 2,
            base_idx + 3,
        ]);
    }

    let plug_n = if is_top_cap {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 0.0, -1.0]
    };
    let c_idx = out.vertices.len() as u32;
    out.vertices.push(MeshVertex {
        position: [pin.center_mm.x, pin.center_mm.y, z_plug],
        normal: plug_n,
        material_id: 1.0,
        object_id: obj_id,
    });
    for &p in circle_cw {
        out.vertices.push(MeshVertex {
            position: [p.x, p.y, z_plug],
            normal: plug_n,
            material_id: 1.0,
            object_id: obj_id,
        });
    }
    for i in 0..m {
        let v0 = c_idx + 1 + i as u32;
        let v1 = c_idx + 1 + ((i + 1) % m) as u32;
        if is_top_cap {
            out.indices.extend_from_slice(&[c_idx, v1, v0]);
        } else {
            out.indices.extend_from_slice(&[c_idx, v0, v1]);
        }
    }
}

fn strip_textures_for_geometry_preview(scene: &SceneConfig) -> SceneConfig {
    let mut s = scene.clone();
    s.texture.preset = PresetTexture::None;
    s.texture.relief_depth_mm = 0.0;
    s.texture.texture_top = false;
    s.texture.grime_enabled = false;
    s.texture.grime_depth_mm = 0.0;
    s.texture.mesh_step_mm = s.texture.mesh_step_mm.max(4.0);
    s.wall.door_frame_texture = DetailTextureMode::None;
    s.wall.column_texture = DetailTextureMode::None;
    s.wall.detail_relief_mm = 0.0;
    for obj in &mut s.objects {
        if let Some(sr) = &mut obj.overrides.relief {
            sr.preset = PresetTexture::None;
            sr.relief_depth_mm = 0.0;
            sr.texture_top = false;
        }
        if let Some(gr) = &mut obj.overrides.grime {
            gr.enabled = false;
            gr.depth_mm = 0.0;
        }
        if let Some(fl) = &mut obj.floor {
            fl.relief_depth_mm = 0.0;
            fl.show_grid = false;
        }
        obj.roof.relief_depth_mm = 0.0;
        obj.stairs.texture = DetailTextureMode::None;
        obj.stairs.relief_depth_mm = 0.0;
        for d in &mut obj.doors {
            d.custom_texture = Some(DetailTextureMode::None);
        }
        for c in &mut obj.columns {
            c.custom_texture = Some(DetailTextureMode::None);
        }
    }
    s
}

fn approx_loop_perimeter_and_area(pts: &[[f32; 2]], closed: bool, sq_mm: f32) -> (f32, f32) {
    if pts.len() < 2 {
        return (0.0, 0.0);
    }
    let mut perim = 0.0_f32;
    for i in 0..(pts.len() - 1) {
        perim += Vec2::from_array(pts[i]).distance(Vec2::from_array(pts[i + 1]));
    }
    if closed {
        perim += Vec2::from_array(*pts.last().unwrap()).distance(Vec2::from_array(pts[0]));
    }
    let area = if closed && pts.len() >= 3 {
        let v: Vec<Vec2> = pts.iter().map(|&p| Vec2::from_array(p)).collect();
        signed_area(&v).abs() * sq_mm * sq_mm
    } else {
        0.0
    };
    (perim * sq_mm, area)
}

fn approx_shape_perimeter_and_area_mm(kind: &ShapeKind, sq_mm: f32) -> (f32, f32) {
    match kind {
        ShapeKind::StraightPolyline { points, closed }
        | ShapeKind::FreehandSquiggle { points, closed, .. } => {
            approx_loop_perimeter_and_area(points, *closed, sq_mm)
        }
        ShapeKind::Rectangle { min, max, .. } => {
            let w = (max[0] - min[0]).abs() * sq_mm;
            let h = (max[1] - min[1]).abs() * sq_mm;
            (2.0 * (w + h), w * h)
        }
        ShapeKind::Circle { radius, .. } => {
            let r = radius.abs() * sq_mm;
            (std::f32::consts::TAU * r, std::f32::consts::PI * r * r)
        }
        ShapeKind::Polygon {
            points,
            holes,
            regular_info,
        } => {
            let outer_pts = match regular_info {
                Some(info) => info.compute_points(),
                None => points.clone(),
            };
            let (mut perim, mut area) = approx_loop_perimeter_and_area(&outer_pts, true, sq_mm);
            for hole in holes {
                let (hp, ha) = approx_loop_perimeter_and_area(hole, true, sq_mm);
                perim += hp;
                area -= ha;
            }
            (perim, area.max(0.0))
        }
    }
}

fn estimate_scene_preview_verts(
    scene: &SceneConfig,
    floor_filter: Option<u32>,
    respect_floor_visibility: bool,
) -> (f64, f64) {
    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let base_step = scene.texture.mesh_step_mm.clamp(0.2, 4.0);
    let mut scalable_verts = 0.0_f64;
    let mut fixed_verts = 0.0_f64;

    for obj in &scene.objects {
        if !scene.is_object_active_in_scene(obj)
            || floor_filter.is_some_and(|lvl| obj.floor_level != lvl)
            || (respect_floor_visibility && !scene.is_floor_view_visible(obj.floor_level))
        {
            continue;
        }
        let (perim, area) = approx_shape_perimeter_and_area_mm(&obj.kind, sq_mm);

        if obj.is_rocks() {
            let est_rocks = ((area / 120.0) * obj.rocks.density).clamp(1.0, 200.0) as f64;
            scalable_verts += est_rocks * 220.0;
            fixed_verts += est_rocks * 40.0;
            continue;
        }

        if obj.is_standalone_floor() {
            if let Some(floor) = obj.effective_floor_config() {
                if (floor.texture != FloorTexture::None && floor.relief_depth_mm > 0.01)
                    || floor.show_grid
                {
                    let fl_step = base_step.clamp(0.45, 2.5);
                    scalable_verts += ((area / (fl_step * fl_step)).min(95_000.0) * 1.15) as f64;
                } else {
                    fixed_verts += 64.0;
                }
            }
            continue;
        }

        if obj.is_stairs() {
            if obj.stairs.texture != DetailTextureMode::None && obj.stairs.relief_depth_mm > 0.01 {
                let st_step = base_step.clamp(0.9, 2.5);
                scalable_verts += (35_000.0 / (st_step * st_step)).min(30_000.0) as f64;
            } else {
                fixed_verts += 400.0;
            }
            continue;
        }

        if obj.is_ladder() {
            fixed_verts += 400.0;
            continue;
        }

        if obj.is_roof() {
            let r_step = base_step.clamp(0.3, 4.0);
            let roof_h = obj
                .roof
                .roof_height_mm
                .clamp(2.0, crate::model::MAX_ROOF_HEIGHT_MM);
            let eave_h = obj.roof.eave_height_mm.max(0.8);
            let outer_area = (area * 1.25).max(1.0) + perim * (roof_h * 0.55 + eave_h);
            let mult = if obj.roof.stone_struts || !obj.windows.is_empty() {
                1.80
            } else {
                1.45
            };
            scalable_verts +=
                ((outer_area / (r_step * r_step)).min(MAX_ROOF_OUTER_VERTS) * mult) as f64;
            continue;
        }

        // Walls (Hollow / Filled)
        let eff_tex = obj.effective_texture_config(scene);
        let h_mm = obj.effective_height_mm(scene).max(1.0);
        let wall_t = obj.effective_thickness_mm(scene).max(0.5);
        let has_base_hm = eff_tex.preset != PresetTexture::None && eff_tex.relief_depth_mm > 0.01;
        let has_relief = has_base_hm || eff_tex.has_grime_effect(has_base_hm);
        let side_perim = if obj.fill_mode == FillMode::Hollow {
            perim * 2.0
        } else {
            perim
        };
        if has_relief {
            let mut wall_area = side_perim * h_mm;
            if eff_tex.texture_top {
                wall_area += if obj.fill_mode == FillMode::Hollow {
                    perim * wall_t
                } else {
                    area
                };
            }
            if obj.effective_top_config(scene).0 == TopStyle::Castellation {
                let (cast_h, _, _) = obj.effective_castellation_params(scene);
                wall_area += side_perim * cast_h * 0.65;
            }
            scalable_verts += ((wall_area / (base_step * base_step)) * 1.15) as f64;
        } else {
            fixed_verts += (side_perim / 12.0).max(32.0) as f64;
        }

        for door in &obj.doors {
            if obj.effective_door_frame(door, scene) != DoorFrameStyle::None
                && obj.effective_door_texture(door, scene) != DetailTextureMode::None
                && scene.wall.detail_relief_mm > 0.01
            {
                let d_step = base_step.clamp(0.85, 2.5);
                scalable_verts += (48.0 * h_mm / (d_step * d_step) * 1.1) as f64;
            }
        }
        for col in &obj.columns {
            if obj.effective_column_texture(col, scene) != DetailTextureMode::None
                && scene.wall.detail_relief_mm > 0.01
            {
                let c_step = base_step.clamp(0.85, 2.5);
                let col_h = col.custom_height_mm.unwrap_or(h_mm).max(2.5);
                scalable_verts +=
                    (std::f32::consts::TAU * (col.size_mm * 0.5) * col_h / (c_step * c_step) * 1.1)
                        as f64;
            }
        }
    }

    (scalable_verts, fixed_verts)
}

fn build_filtered_scene_mesh_with_options(
    scene: &SceneConfig,
    heightmap: Option<&Heightmap>,
    floor_filter: Option<u32>,
    ground_to_zero: bool,
    options: MeshBuildOptions,
) -> WallMesh {
    let mut lod_scale = 1.0_f32;
    let mut preview_lod: Option<PreviewLodInfo> = None;
    let mut override_scene: Option<SceneConfig> = None;

    if options.geometry_only {
        override_scene = Some(strip_textures_for_geometry_preview(scene));
    } else if let Some(budget) = options.preview_vertex_budget.filter(|&b| b > 0) {
        let (scalable_verts, fixed_verts) =
            estimate_scene_preview_verts(scene, floor_filter, options.respect_floor_visibility);
        let est_total = (scalable_verts + fixed_verts).round() as usize;
        if est_total > budget && scalable_verts > 1.0 {
            let target_scalable = (budget as f64 - fixed_verts).max(budget as f64 * 0.35);
            let raw_scale = (scalable_verts / target_scalable).sqrt() as f32;
            if raw_scale > 1.04 {
                let mut lod_scene = scene.clone();
                let base_step = scene.texture.mesh_step_mm.clamp(0.2, 4.0);
                let eff_step = (base_step * raw_scale.clamp(1.0, 12.0)).clamp(base_step, 12.0);
                lod_scene.texture.mesh_step_mm = eff_step;
                lod_scale = eff_step / base_step;
                preview_lod = Some(PreviewLodInfo {
                    base_step_mm: base_step,
                    effective_step_mm: eff_step,
                    scale_factor: lod_scale,
                    estimated_full_verts: est_total,
                    vertex_budget: budget,
                });
                override_scene = Some(lod_scene);
            }
        }
    }
    let effective_scene = override_scene.as_ref().unwrap_or(scene);
    let effective_hm = if options.geometry_only { None } else { heightmap };

    let mut out = WallMesh::default();

    let mut door_zones: Vec<DoorExclusionZone> = Vec::new();
    let mut max_relief_mm = 0.0_f32;
    for obj in &effective_scene.objects {
        if effective_scene.is_object_active_in_scene(obj) {
            collect_object_door_zones(&mut door_zones, obj, effective_scene);
            if !obj.is_rocks() {
                let eff_tex = obj.effective_texture_config(effective_scene);
                if eff_tex.preset != PresetTexture::None {
                    max_relief_mm = max_relief_mm.max(eff_tex.relief_depth_mm.max(0.0));
                }
            }
        }
    }

    let mut wall_hm_cache: HashMap<(PresetTexture, i32, bool, u32), Heightmap> = HashMap::new();
    let mut floor_hm_cache: HashMap<PresetTexture, Heightmap> = HashMap::new();
    let mut roof_hm_cache: HashMap<RoofTexture, Heightmap> = HashMap::new();
    let scene_underside_pins =
        collect_scene_underside_pin_holes(effective_scene, effective_hm, &mut wall_hm_cache);
    let wall_margin_mm = 0.45 + max_relief_mm * 0.65;
    for obj in &effective_scene.objects {
        if !effective_scene.is_object_active_in_scene(obj)
            || floor_filter.is_some_and(|lvl| obj.floor_level != lvl)
            || (options.respect_floor_visibility
                && !effective_scene.is_floor_view_visible(obj.floor_level))
        {
            continue;
        }
        append_object_mesh(
            &mut out,
            obj,
            effective_scene,
            effective_hm,
            &mut wall_hm_cache,
            &door_zones,
            &scene_underside_pins,
            &mut floor_hm_cache,
            &mut roof_hm_cache,
            wall_margin_mm,
            options.geometry_only,
            lod_scale,
        );
    }

    if ground_to_zero {
        if let Some(lvl) = floor_filter {
            let z_offset = effective_scene.floor_base_z_mm(lvl);
            if z_offset > 0.0 {
                for v in &mut out.vertices {
                    v.position[2] -= z_offset;
                }
            }
        }
    }

    out.preview_lod = preview_lod;
    out
}

pub fn build_single_object_mesh(
    scene: &SceneConfig,
    obj: &VectorObject,
    heightmap: Option<&Heightmap>,
) -> WallMesh {
    let mut out = WallMesh::default();
    let mut door_zones: Vec<DoorExclusionZone> = Vec::new();
    collect_object_door_zones(&mut door_zones, obj, scene);
    let mut wall_hm_cache: HashMap<(PresetTexture, i32, bool, u32), Heightmap> = HashMap::new();
    let mut floor_hm_cache: HashMap<PresetTexture, Heightmap> = HashMap::new();
    let mut roof_hm_cache: HashMap<RoofTexture, Heightmap> = HashMap::new();
    let scene_underside_pins =
        collect_scene_underside_pin_holes(scene, heightmap, &mut wall_hm_cache);
    let eff_tex = obj.effective_texture_config(scene);
    let wall_margin_mm = 0.45
        + if eff_tex.preset != PresetTexture::None {
            eff_tex.relief_depth_mm.max(0.0) * 0.65
        } else {
            0.0
        };
    append_object_mesh(
        &mut out,
        obj,
        scene,
        heightmap,
        &mut wall_hm_cache,
        &door_zones,
        &scene_underside_pins,
        &mut floor_hm_cache,
        &mut roof_hm_cache,
        wall_margin_mm,
        false,
        1.0,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn append_object_mesh(
    out: &mut WallMesh,
    obj: &VectorObject,
    scene: &SceneConfig,
    global_hm: Option<&Heightmap>,
    wall_hm_cache: &mut HashMap<(PresetTexture, i32, bool, u32), Heightmap>,
    door_zones: &[DoorExclusionZone],
    scene_underside_pins: &[(u32, f32, ResolvedPinHole)],
    floor_hm_cache: &mut HashMap<PresetTexture, Heightmap>,
    roof_hm_cache: &mut HashMap<RoofTexture, Heightmap>,
    wall_margin_mm: f32,
    geometry_only: bool,
    lod_scale: f32,
) {
    let z_floor_offset = scene.floor_base_z_mm(obj.floor_level);
    let start_vert = out.vertices.len();

    if obj.is_rocks() {
        append_rock_cluster_mesh(out, obj, scene, wall_margin_mm, geometry_only, lod_scale);
        if z_floor_offset > 0.0 {
            for v in &mut out.vertices[start_vert..] {
                v.position[2] += z_floor_offset;
            }
        }
        return;
    }

    if obj.is_standalone_floor() {
        append_floor_mesh(out, obj, scene, floor_hm_cache);
        if z_floor_offset > 0.0 {
            for v in &mut out.vertices[start_vert..] {
                v.position[2] += z_floor_offset;
            }
        }
        return;
    }

    if obj.is_stairs() {
        let start_i = out.indices.len();
        append_stairs_mesh(out, obj, scene);
        if !geometry_only && obj.stairs.texture != DetailTextureMode::None {
            let eff_tex = obj.effective_texture_config(scene);
            let detail_hm = resolve_detail_heightmap(
                obj.stairs.texture,
                &eff_tex,
                &scene.texture,
                global_hm,
                wall_hm_cache,
            );
            let apply_grime = obj.stairs.texture == DetailTextureMode::MatchWall
                && eff_tex.grime_enabled
                && eff_tex.grime_depth_mm > 0.01;
            let relief_mm = obj.stairs.relief_depth_mm.clamp(0.0, 3.0);
            let step_mm = eff_tex.mesh_step_mm.clamp(0.9, 8.0);
            apply_surface_texture_to_submesh(
                out,
                start_vert,
                start_i,
                detail_hm,
                &eff_tex,
                apply_grime,
                relief_mm,
                step_mm,
                z_floor_offset,
            );
        }
        if z_floor_offset > 0.0 {
            for v in &mut out.vertices[start_vert..] {
                v.position[2] += z_floor_offset;
            }
        }
        return;
    }

    if obj.is_ladder() {
        append_ladder_mesh(out, obj, scene);
        if z_floor_offset > 0.0 {
            for v in &mut out.vertices[start_vert..] {
                v.position[2] += z_floor_offset;
            }
        }
        return;
    }

    let obj_bottom_pins: Vec<ResolvedPinHole> = if obj.floor_level > 0 {
        scene_underside_pins
            .iter()
            .filter_map(|&(src_floor, pin_top_z, pin)| {
                if src_floor < obj.floor_level && (pin_top_z - z_floor_offset).abs() <= 1.5 {
                    Some(pin)
                } else {
                    None
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let wall_full_h = obj.effective_height_mm(scene).max(1.0);
    let wall_t = obj.effective_thickness_mm(scene).max(0.5);
    let top_cfg = obj.effective_top_config(scene);
    let eff_tex = obj.effective_texture_config(scene);
    let eff_hm = resolve_object_heightmap(&eff_tex, &scene.texture, global_hm, wall_hm_cache);

    if obj.is_roof() {
        append_roof_mesh(
            out,
            obj,
            scene,
            eff_hm,
            &eff_tex,
            door_zones,
            &obj_bottom_pins,
            roof_hm_cache,
            z_floor_offset,
            geometry_only,
        );
        append_wall_columns(
            out,
            obj,
            scene,
            global_hm,
            wall_hm_cache,
            &eff_tex,
            z_floor_offset,
        );
        if z_floor_offset > 0.0 {
            for v in &mut out.vertices[start_vert..] {
                v.position[2] += z_floor_offset;
            }
        }
        return;
    }

    let obj_top_pins = resolve_object_top_pin_holes(obj, scene, eff_hm);

    let wall_body_top_cfg = if matches!(top_cfg.0, TopStyle::Castellation | TopStyle::Railing) {
        (TopStyle::Flat, top_cfg.1, top_cfg.2, top_cfg.3, top_cfg.4)
    } else {
        top_cfg
    };

    let footprints = build_shape_footprints_with_thickness(obj, &scene.grid, wall_t);
    for fp in &footprints {
        append_footprint_mesh(
            out,
            fp,
            obj,
            wall_t,
            wall_body_top_cfg,
            &eff_tex,
            eff_hm,
            door_zones,
            &obj_top_pins,
            &obj_bottom_pins,
            0.0,
            wall_full_h,
            wall_full_h,
            wall_body_top_cfg.0,
            eff_tex.texture_top,
            z_floor_offset,
        );
    }

    append_door_headers(
        out,
        obj,
        scene,
        eff_hm,
        &eff_tex,
        top_cfg,
        wall_body_top_cfg,
        door_zones,
        &obj_top_pins,
        z_floor_offset,
    );
    append_window_sections_and_frames(
        out,
        obj,
        scene,
        eff_hm,
        &eff_tex,
        top_cfg,
        wall_body_top_cfg,
        door_zones,
        &obj_top_pins,
        &obj_bottom_pins,
        z_floor_offset,
    );
    if top_cfg.0 == TopStyle::Castellation {
        let (cast_h, cast_tooth, cast_gap) = obj.effective_castellation_params(scene);
        let merlon_fps =
            build_castellation_footprints_mm(obj, &scene.grid, wall_t, cast_tooth, cast_gap);
        let z_merlon_base = (wall_full_h - 0.35).max(0.4);
        let z_merlon_top = wall_full_h + cast_h.clamp(1.0, 40.0);
        for mfp in &merlon_fps {
            append_footprint_mesh(
                out,
                mfp,
                obj,
                wall_t,
                (TopStyle::Flat, 0.0, 1.0, 0.0, 0.5),
                &eff_tex,
                eff_hm,
                door_zones,
                &[],
                &[],
                z_merlon_base,
                z_merlon_top,
                z_merlon_top,
                TopStyle::Flat,
                eff_tex.texture_top,
                z_floor_offset,
            );
        }
    } else if top_cfg.0 == TopStyle::Railing {
        let (rail_total_h, slat_w, slat_gap, rail_h, rail_mat) =
            obj.effective_railing_params(scene);
        let total_h = rail_total_h.clamp(3.0, 40.0);
        let top_bar_h = rail_h.clamp(1.0, (total_h * 0.65).max(1.0));
        let (side_mat, top_mat) = match rail_mat {
            RailingMaterial::Wall => (0.0, 1.0),
            RailingMaterial::Wood => (2.0, 2.0),
            RailingMaterial::Stone => (3.0, 3.0),
            RailingMaterial::Iron => (4.0, 4.0),
        };
        let rf = build_railing_footprints_mm(obj, &scene.grid, wall_t, slat_w, slat_gap);
        let z_rail_top = wall_full_h + total_h;
        let z_rail_bot = (z_rail_top - top_bar_h).max(wall_full_h + 0.5);
        let z_slat_base = (wall_full_h - 0.35).max(0.4);
        let z_slat_top = (z_rail_bot + 0.35).min(z_rail_top - 0.1);
        for sfp in &rf.slats {
            emit_flat_prism_footprint(
                out,
                sfp,
                z_slat_base,
                z_slat_top,
                side_mat,
                top_mat,
                obj.id as f32,
            );
        }
        for rfp in &rf.rails {
            emit_flat_prism_footprint(
                out,
                rfp,
                z_rail_bot,
                z_rail_top,
                side_mat,
                top_mat,
                obj.id as f32,
            );
        }
    }
    append_door_frames(
        out,
        obj,
        scene,
        global_hm,
        wall_hm_cache,
        &eff_tex,
        z_floor_offset,
    );
    append_wall_columns(
        out,
        obj,
        scene,
        global_hm,
        wall_hm_cache,
        &eff_tex,
        z_floor_offset,
    );

    if z_floor_offset > 0.0 {
        for v in &mut out.vertices[start_vert..] {
            v.position[2] += z_floor_offset;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_footprint_mesh(
    out: &mut WallMesh,
    fp: &Footprint2D,
    obj: &VectorObject,
    wall_thickness_mm: f32,
    top_cfg: (TopStyle, f32, f32, f32, f32),
    texture: &TextureConfig,
    heightmap: Option<&Heightmap>,
    door_zones: &[DoorExclusionZone],
    top_pin_holes: &[ResolvedPinHole],
    bottom_pin_holes: &[ResolvedPinHole],
    z_base: f32,
    z_top_base: f32,
    wall_full_height_mm: f32,
    top_style: TopStyle,
    allow_texture_top: bool,
    z_floor_offset: f32,
) {
    if let Some(w) = &fp.warning {
        out.warnings.push(w.clone());
    }

    let wall_thickness_mm = wall_thickness_mm.max(1.0);
    let step_mm = texture.mesh_step_mm.clamp(0.2, 12.0);
    let tile_mm = (texture.tile_size_in * 25.4).max(2.0);
    let relief_mm = texture.relief_depth_mm.max(0.0);
    let has_base_hm = heightmap.is_some() && relief_mm > 0.01;
    let has_surface_relief = has_base_hm || texture.has_grime_effect(has_base_hm);
    let needs_perimeter_subdiv = has_surface_relief || top_style != TopStyle::Flat;
    let obj_id_attr = obj.id as f32;
    let seed = (obj.id as u32).wrapping_mul(2_654_435_761);
    let (_ts, jagged_amp_mm, jagged_freq, dome_height_mm, dome_roundness) = top_cfg;

    let mut sub_loops: Vec<SubdividedLoop> = Vec::with_capacity(1 + fp.holes_cw.len());
    sub_loops.push(subdivide_loop(&fp.outer_ccw, needs_perimeter_subdiv, step_mm));
    for hole in &fp.holes_cw {
        sub_loops.push(subdivide_loop(hole, needs_perimeter_subdiv, step_mm));
    }

    // Build side walls for outer loop and all hole loops
    for sl in &sub_loops {
        emit_wall_strip(
            out,
            sl,
            z_base,
            z_top_base,
            wall_full_height_mm,
            wall_thickness_mm,
            top_style,
            jagged_amp_mm,
            jagged_freq,
            seed,
            step_mm,
            heightmap,
            texture,
            tile_mm,
            relief_mm,
            door_zones,
            obj_id_attr,
            z_floor_offset,
        );
    }

    // Build watertight top and bottom caps
    emit_caps(
        out,
        fp,
        &sub_loops,
        z_base,
        z_top_base,
        top_style,
        jagged_amp_mm,
        jagged_freq,
        dome_height_mm,
        dome_roundness,
        seed,
        step_mm,
        heightmap,
        texture,
        tile_mm,
        relief_mm,
        allow_texture_top,
        door_zones,
        top_pin_holes,
        bottom_pin_holes,
        obj_id_attr,
        z_floor_offset,
    );
}

struct SubdividedLoop {
    pts: Vec<Vec2>,
    arc_s: Vec<f32>,
    disp_n: Vec<Vec2>,
    subdiv_chains: Vec<(usize, usize, Vec<usize>)>,
}

fn subdivide_loop(loop_pts: &[Vec2], subdivide: bool, step_mm: f32) -> SubdividedLoop {
    let n = loop_pts.len();
    let mut pts = Vec::with_capacity(if subdivide { n * 4 } else { n });
    let mut subdiv_chains = Vec::new();

    for i in 0..n {
        let a = loop_pts[i];
        let b = loop_pts[(i + 1) % n];
        let start_idx = pts.len();
        pts.push(a);
        if subdivide {
            let len = a.distance(b);
            if len > step_mm {
                let segs = (len / step_mm).ceil() as usize;
                if segs > 1 {
                    let mut mids = Vec::with_capacity(segs - 1);
                    for k in 1..segs {
                        let t = k as f32 / segs as f32;
                        mids.push(pts.len());
                        pts.push(a.lerp(b, t));
                    }
                    let end_idx = if i + 1 == n { 0 } else { pts.len() };
                    subdiv_chains.push((start_idx, end_idx, mids));
                }
            }
        }
    }

    let m = pts.len();
    let mut arc_s = Vec::with_capacity(m);
    let mut cur_s = 0.0_f32;
    for i in 0..m {
        arc_s.push(cur_s);
        cur_s += pts[i].distance(pts[(i + 1) % m]);
    }

    let mut edge_n = Vec::with_capacity(m);
    for i in 0..m {
        let d = (pts[(i + 1) % m] - pts[i]).normalize_or_zero();
        // Right-hand normal points outward for CCW outer loops AND into holes for CW inner loops
        edge_n.push(Vec2::new(d.y, -d.x));
    }

    let mut disp_n = Vec::with_capacity(m);
    for i in 0..m {
        let n0 = edge_n[(i + m - 1) % m];
        let n1 = edge_n[i];
        let bis = (n0 + n1).normalize_or_zero();
        disp_n.push(if bis.length_squared() > 0.1 { bis } else { n1 });
    }

    SubdividedLoop {
        pts,
        arc_s,
        disp_n,
        subdiv_chains,
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash_2d_unbounded(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn value_noise_2d(x: f32, y: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);

    let v00 = hash_2d_unbounded(ix, iy, seed);
    let v10 = hash_2d_unbounded(ix + 1, iy, seed);
    let v01 = hash_2d_unbounded(ix, iy + 1, seed);
    let v11 = hash_2d_unbounded(ix + 1, iy + 1, seed);

    let a = v00 + (v10 - v00) * sx;
    let b = v01 + (v11 - v01) * sx;
    a + (b - a) * sy
}

fn hash_3d_unbounded(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add((iz as u32).wrapping_mul(2_147_483_647))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn value_noise_3d(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let fz = z - z.floor();
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let sz = fz * fz * (3.0 - 2.0 * fz);

    let v000 = hash_3d_unbounded(ix, iy, iz, seed);
    let v100 = hash_3d_unbounded(ix + 1, iy, iz, seed);
    let v010 = hash_3d_unbounded(ix, iy + 1, iz, seed);
    let v110 = hash_3d_unbounded(ix + 1, iy + 1, iz, seed);
    let v001 = hash_3d_unbounded(ix, iy, iz + 1, seed);
    let v101 = hash_3d_unbounded(ix + 1, iy, iz + 1, seed);
    let v011 = hash_3d_unbounded(ix, iy + 1, iz + 1, seed);
    let v111 = hash_3d_unbounded(ix + 1, iy + 1, iz + 1, seed);

    let x00 = v000 + (v100 - v000) * sx;
    let x10 = v010 + (v110 - v010) * sx;
    let x01 = v001 + (v101 - v001) * sx;
    let x11 = v011 + (v111 - v011) * sx;

    let y0 = x00 + (x10 - x00) * sy;
    let y1 = x01 + (x11 - x01) * sy;
    y0 + (y1 - y0) * sz
}

struct GrimeSample {
    offset_mm: f32,
    base_scale: f32,
    uv_warp: Vec2,
}

fn sample_grime_layer(pos_mm: Vec3, z_frac: f32, tex: &TextureConfig) -> GrimeSample {
    if !tex.grime_enabled {
        return GrimeSample {
            offset_mm: 0.0,
            base_scale: 1.0,
            uv_warp: Vec2::ZERO,
        };
    }

    let scale = tex.grime_scale_mm.clamp(2.0, 120.0);
    let rough = tex.grime_roughness.clamp(0.0, 1.0);
    let wear = tex.grime_wear.clamp(0.0, 1.0);
    let base_buildup = tex.grime_base_buildup.clamp(0.0, 1.0);
    let seed = tex.grime_seed;

    let p = pos_mm / scale;
    let n_macro = value_noise_3d(p.x * 0.45, p.y * 0.45, p.z * 0.45, seed);
    let n_mid = value_noise_3d(
        p.x * 1.1 + 13.7,
        p.y * 1.1 - 7.3,
        p.z * 1.1 + 5.1,
        seed.wrapping_add(101),
    );
    let n_fine = value_noise_3d(
        p.x * 2.6 - 19.4,
        p.y * 2.6 + 11.2,
        p.z * 2.6 - 3.8,
        seed.wrapping_add(277),
    );
    let pit_raw = (1.0 - (2.0 * n_fine - 1.0).abs()).powi(2);

    let broad = (n_macro - 0.5) * 2.0 * (1.0 - 0.35 * rough);
    let mid = (n_mid - 0.5) * 2.0 * (0.45 + 0.35 * rough);
    let fine = ((n_fine - 0.5) * 1.4 - 0.45 * pit_raw) * rough;
    let var_norm = 0.50 * broad + 0.32 * mid + 0.30 * fine;

    let base_zone = (1.0 - smoothstep(0.0, 0.45, z_frac)) * base_buildup;
    let clump = smoothstep(0.32, 0.82, 0.65 * n_mid + 0.35 * n_fine);
    let buildup_norm = base_zone * clump * 0.95;

    let offset_mm = (var_norm + buildup_norm) * tex.grime_depth_mm.max(0.0);

    let (base_scale, uv_warp) = if wear > 0.001 {
        let n_wear = value_noise_3d(
            p.x * 0.65 - 23.1,
            p.y * 0.65 + 17.9,
            p.z * 0.65 + 9.4,
            seed.wrapping_add(419),
        );
        let wear_patch = smoothstep(0.35, 0.85, n_wear);
        let base_scale = (1.0 - wear * 0.65 * wear_patch).clamp(0.25, 1.0);
        let uv_warp_amp = wear * 0.07;
        let uv_warp = Vec2::new(
            (n_macro - 0.5) * 2.0 * uv_warp_amp,
            (n_wear - 0.5) * 2.0 * uv_warp_amp,
        );
        (base_scale, uv_warp)
    } else {
        (1.0, Vec2::ZERO)
    };

    GrimeSample {
        offset_mm,
        base_scale,
        uv_warp,
    }
}

fn jagged_height_offset(x_mm: f32, y_mm: f32, amp_mm: f32, freq: f32, seed: u32) -> f32 {
    let f = freq.max(0.1);
    let n1 = value_noise_2d(x_mm * f / 28.0, y_mm * f / 28.0, seed);
    let n2 = value_noise_2d(x_mm * f / 13.0 + 7.3, y_mm * f / 13.0 - 4.1, seed.wrapping_add(37));
    let n3 = value_noise_2d(x_mm * f / 6.0 - 11.7, y_mm * f / 6.0 + 9.2, seed.wrapping_add(91));
    let ridge = 1.0 - (2.0 * n2 - 1.0).abs();
    let combined = 0.50 * n1 + 0.35 * ridge + 0.15 * n3;
    (combined - 0.5) * amp_mm
}

fn effective_rim_height(
    p: Vec2,
    base_height_mm: f32,
    top_style: TopStyle,
    jagged_amp_mm: f32,
    jagged_freq: f32,
    seed: u32,
) -> f32 {
    match top_style {
        TopStyle::Jagged => {
            (base_height_mm + jagged_height_offset(p.x, p.y, jagged_amp_mm, jagged_freq, seed))
                .max(2.0)
        }
        TopStyle::Flat | TopStyle::Domed | TopStyle::Castellation | TopStyle::Railing => {
            base_height_mm
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_wall_strip(
    out: &mut WallMesh,
    sl: &SubdividedLoop,
    z_base: f32,
    z_top_base: f32,
    wall_full_height_mm: f32,
    wall_thickness_mm: f32,
    top_style: TopStyle,
    jagged_amp_mm: f32,
    jagged_freq: f32,
    seed: u32,
    step_mm: f32,
    heightmap: Option<&Heightmap>,
    texture: &TextureConfig,
    tile_mm: f32,
    relief_mm: f32,
    door_zones: &[DoorExclusionZone],
    obj_id: f32,
    z_floor_offset: f32,
) {
    let m = sl.pts.len();
    if m < 3 {
        return;
    }

    let local_heights: Vec<f32> = sl
        .pts
        .iter()
        .map(|&p| {
            let z_top = effective_rim_height(
                p,
                z_top_base,
                top_style,
                jagged_amp_mm,
                jagged_freq,
                seed,
            )
            .max(z_base + 0.8);
            z_top - z_base
        })
        .collect();
    emit_wall_strip_with_heights(
        out,
        sl,
        z_base,
        &local_heights,
        z_top_base,
        wall_full_height_mm,
        wall_thickness_mm,
        step_mm,
        heightmap,
        texture,
        tile_mm,
        relief_mm,
        door_zones,
        obj_id,
        z_floor_offset,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_wall_strip_with_heights(
    out: &mut WallMesh,
    sl: &SubdividedLoop,
    z_base: f32,
    local_heights: &[f32],
    z_top_nominal: f32,
    wall_full_height_mm: f32,
    wall_thickness_mm: f32,
    step_mm: f32,
    heightmap: Option<&Heightmap>,
    texture: &TextureConfig,
    tile_mm: f32,
    relief_mm: f32,
    door_zones: &[DoorExclusionZone],
    obj_id: f32,
    z_floor_offset: f32,
) {
    let m = sl.pts.len();
    if m < 3 || local_heights.len() != m {
        return;
    }

    let min_h = local_heights.iter().copied().fold(f32::MAX, f32::min);
    let max_h = local_heights.iter().copied().fold(0.8_f32, f32::max);

    let has_base_hm = heightmap.is_some() && relief_mm > 0.01;
    let has_surface_relief = has_base_hm || texture.has_grime_effect(has_base_hm);

    if !has_surface_relief {
        // Sharp planar quads per side edge
        for i in 0..m {
            let i_next = (i + 1) % m;
            let p0 = sl.pts[i];
            let p1 = sl.pts[i_next];
            let h0 = local_heights[i];
            let h1 = local_heights[i_next];
            let d = (p1 - p0).normalize_or_zero();
            let n3 = [d.y, -d.x, 0.0];

            let base_idx = out.vertices.len() as u32;
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, z_base],
                normal: n3,
                material_id: 0.0,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, z_base],
                normal: n3,
                material_id: 0.0,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, z_base + h1],
                normal: n3,
                material_id: 0.0,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, z_base + h0],
                normal: n3,
                material_id: 0.0,
                object_id: obj_id,
            });

            out.indices.extend_from_slice(&[
                base_idx,
                base_idx + 1,
                base_idx + 2,
                base_idx,
                base_idx + 2,
                base_idx + 3,
            ]);
        }
        return;
    }

    let base_h = (z_top_nominal - z_base).max(0.8);
    let nz_base = ((base_h / step_mm).ceil() as usize).clamp(4, 300);
    let dz = (base_h / nz_base as f32).max(max_h / 400.0);
    let min_rim_gap = (0.25 * dz).max(0.05);
    let bot_border = 1.2_f32.min(min_h * 0.15);
    let max_inward = (wall_thickness_mm * 0.22).min(1.25);

    let mut positions: Vec<Vec3> = Vec::with_capacity(m * (nz_base + 2));
    let mut col_start: Vec<usize> = Vec::with_capacity(m);
    let mut col_len: Vec<usize> = Vec::with_capacity(m);

    for i in 0..m {
        let h_i = local_heights[i];
        let k_max = ((h_i - min_rim_gap) / dz).floor().max(0.0) as usize;
        let count = k_max + 2;
        col_start.push(positions.len());
        col_len.push(count);
        let top_border = 1.2_f32.min(h_i * 0.15);

        for row in 0..count {
            let is_bottom = row == 0;
            let is_rim = row == count - 1;
            let z_rel = if is_rim { h_i } else { row as f32 * dz };
            let z_world = z_base + z_rel;
            let taper = if is_bottom || is_rim {
                0.0
            } else {
                smoothstep(0.0, bot_border, z_rel) * smoothstep(0.0, top_border, h_i - z_rel)
            };
            let door_mask = door_suppression_mask(door_zones, sl.pts[i], z_world + z_floor_offset);
            let combined_taper = taper * door_mask;
            let u_coord = sl.arc_s[i] / tile_mm;
            let v_coord = 1.0 - (z_world / tile_mm);
            let disp = if combined_taper > 0.0 {
                let world_pos = Vec3::new(sl.pts[i].x, sl.pts[i].y, z_world + z_floor_offset);
                let frac_world = (z_world / wall_full_height_mm.max(1.0)).clamp(0.0, 1.0);
                let grime = sample_grime_layer(world_pos, frac_world, texture);
                let base_disp = match heightmap {
                    Some(hm) if has_base_hm => {
                        hm.sample_tiled(u_coord + grime.uv_warp.x, v_coord + grime.uv_warp.y)
                            * relief_mm
                            * grime.base_scale
                    }
                    _ => 0.0,
                };
                (base_disp + grime.offset_mm).max(-max_inward) * combined_taper
            } else {
                0.0
            };
            let xy = sl.pts[i] + sl.disp_n[i] * disp;
            positions.push(Vec3::new(xy.x, xy.y, z_world));
        }
    }

    let mut accum_normals = vec![Vec3::ZERO; positions.len()];
    let base_v = out.vertices.len() as u32;
    let mut emit_tri = |a: usize, b: usize, c: usize| {
        let n = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        accum_normals[a] += n;
        accum_normals[b] += n;
        accum_normals[c] += n;
        out.indices
            .extend_from_slice(&[base_v + a as u32, base_v + b as u32, base_v + c as u32]);
    };

    for i in 0..m {
        let i_next = (i + 1) % m;
        let ls = col_start[i];
        let ll = col_len[i];
        let rs = col_start[i_next];
        let rl = col_len[i_next];

        let k_common = (ll - 2).min(rl - 2);
        for k in 0..k_common {
            emit_tri(ls + k, rs + k, rs + k + 1);
            emit_tri(ls + k, rs + k + 1, ls + k + 1);
        }

        let l0_off = ls + k_common;
        let r0_off = rs + k_common;
        let l_rem = ll - k_common;
        let r_rem = rl - k_common;

        if l_rem == 2 && r_rem == 2 {
            emit_tri(l0_off, r0_off, r0_off + 1);
            emit_tri(l0_off, r0_off + 1, l0_off + 1);
        } else if l_rem == 2 {
            let l0 = l0_off;
            let l1 = l0_off + 1;
            let mut s = 0usize;
            let mut best_dz = f32::MAX;
            for cand in 0..=(r_rem - 2) {
                let d = (positions[r0_off + cand].z - positions[l1].z).abs();
                if d < best_dz {
                    best_dz = d;
                    s = cand;
                }
            }
            for q in 0..s {
                emit_tri(l0, r0_off + q, r0_off + q + 1);
            }
            emit_tri(l0, r0_off + s, l1);
            for t in s..(r_rem - 1) {
                emit_tri(l1, r0_off + t, r0_off + t + 1);
            }
        } else {
            let r0 = r0_off;
            let r1 = r0_off + 1;
            let mut s = 0usize;
            let mut best_dz = f32::MAX;
            for cand in 0..=(l_rem - 2) {
                let d = (positions[l0_off + cand].z - positions[r1].z).abs();
                if d < best_dz {
                    best_dz = d;
                    s = cand;
                }
            }
            for q in 0..s {
                emit_tri(l0_off + q, r0, l0_off + q + 1);
            }
            emit_tri(l0_off + s, r0, r1);
            for t in s..(l_rem - 1) {
                emit_tri(l0_off + t, r1, l0_off + t + 1);
            }
        }
    }

    for idx in 0..positions.len() {
        let p = positions[idx];
        let n = accum_normals[idx].normalize_or_zero();
        out.vertices.push(MeshVertex {
            position: p.to_array(),
            normal: n.to_array(),
            material_id: 0.0,
            object_id: obj_id,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_caps(
    out: &mut WallMesh,
    fp: &Footprint2D,
    sub_loops: &[SubdividedLoop],
    z_base: f32,
    z_top_base: f32,
    top_style: TopStyle,
    jagged_amp_mm: f32,
    jagged_freq: f32,
    dome_height_mm: f32,
    dome_roundness: f32,
    seed: u32,
    step_mm: f32,
    heightmap: Option<&Heightmap>,
    texture: &TextureConfig,
    tile_mm: f32,
    relief_mm: f32,
    allow_texture_top: bool,
    door_zones: &[DoorExclusionZone],
    top_pin_holes: &[ResolvedPinHole],
    bottom_pin_holes: &[ResolvedPinHole],
    obj_id: f32,
    z_floor_offset: f32,
) {
    // Canonical 2D vertex pool starting with all subdivided boundary vertices in exact order.
    let mut cap_verts: Vec<Vec2> = Vec::new();
    let mut loop_ranges: Vec<(usize, usize)> = Vec::with_capacity(sub_loops.len());
    for sl in sub_loops {
        let start = cap_verts.len();
        cap_verts.extend_from_slice(&sl.pts);
        loop_ranges.push((start, sl.pts.len()));
    }
    let boundary_count = cap_verts.len();

    let z_top_clamped = z_top_base.max(z_base + 0.8);
    let span_z = (z_top_clamped - z_base).max(0.8);
    let max_pin_depth = span_z - 0.8;

    // 1. Bottom Cap (always flat on z_base; optionally punched with matching alignment pin recesses)
    let bot_pins = filter_cap_pin_holes(bottom_pin_holes, fp, max_pin_depth, 0.30);
    let (bot_verts, bot_tris, bot_circles) =
        tessellate_cap_with_pins(fp, &cap_verts, &loop_ranges, sub_loops, &bot_pins);
    let bot_base = out.vertices.len() as u32;
    for &p in &bot_verts {
        out.vertices.push(MeshVertex {
            position: [p.x, p.y, z_base],
            normal: [0.0, 0.0, -1.0],
            material_id: 1.0,
            object_id: obj_id,
        });
    }
    for &[a, b, c] in &bot_tris {
        out.indices
            .extend_from_slice(&[bot_base + a as u32, bot_base + c as u32, bot_base + b as u32]);
    }
    for (pin, circle) in &bot_circles {
        emit_blind_pin_cavity(out, *pin, circle, z_base, false, obj_id);
    }

    // 2. Top Cap
    let has_base_hm = heightmap.is_some() && relief_mm > 0.01;
    let apply_tex =
        allow_texture_top && texture.texture_top && (has_base_hm || texture.has_grime_effect(has_base_hm));
    let needs_top_grid = apply_tex || top_style != TopStyle::Flat;

    if !needs_top_grid {
        let mut top_pins = filter_cap_pin_holes(top_pin_holes, fp, max_pin_depth, 0.30);
        if !bot_pins.is_empty() && !top_pins.is_empty() {
            top_pins.retain(|tp| {
                !bot_pins.iter().any(|bp| {
                    tp.center_mm.distance(bp.center_mm) < tp.radius_mm + bp.radius_mm + 0.50
                        && tp.depth_mm + bp.depth_mm > max_pin_depth
                })
            });
        }
        if top_pins.is_empty() && bot_pins.is_empty() {
            let top_base = out.vertices.len() as u32;
            for &p in &bot_verts {
                out.vertices.push(MeshVertex {
                    position: [p.x, p.y, z_top_clamped],
                    normal: [0.0, 0.0, 1.0],
                    material_id: 1.0,
                    object_id: obj_id,
                });
            }
            for &[a, b, c] in &bot_tris {
                out.indices
                    .extend_from_slice(&[top_base + a as u32, top_base + b as u32, top_base + c as u32]);
            }
        } else {
            let (top_verts_p, top_tris_p, top_circles) =
                tessellate_cap_with_pins(fp, &cap_verts, &loop_ranges, sub_loops, &top_pins);
            let top_base = out.vertices.len() as u32;
            for &p in &top_verts_p {
                out.vertices.push(MeshVertex {
                    position: [p.x, p.y, z_top_clamped],
                    normal: [0.0, 0.0, 1.0],
                    material_id: 1.0,
                    object_id: obj_id,
                });
            }
            for &[a, b, c] in &top_tris_p {
                out.indices.extend_from_slice(&[
                    top_base + a as u32,
                    top_base + b as u32,
                    top_base + c as u32,
                ]);
            }
            for (pin, circle) in &top_circles {
                emit_blind_pin_cavity(out, *pin, circle, z_top_clamped, true, obj_id);
            }
        }
        return;
    }

    // Build uniform interior grid + CDT-flipped collar for top surface
    let (top_verts, top_tris) =
        build_uniform_top_triangulation(fp, &cap_verts, &loop_ranges, sub_loops, step_mm, None);
    if top_tris.is_empty() {
        return;
    }

    // Compute base top Z elevation per vertex according to TopStyle
    let mut z_shape = vec![z_top_clamped; top_verts.len()];
    match top_style {
        TopStyle::Flat | TopStyle::Castellation | TopStyle::Railing => {}
        TopStyle::Jagged => {
            for (vi, &p) in top_verts.iter().enumerate() {
                z_shape[vi] = effective_rim_height(
                    p,
                    z_top_base,
                    TopStyle::Jagged,
                    jagged_amp_mm,
                    jagged_freq,
                    seed,
                )
                .max(z_base + 0.8);
            }
        }
        TopStyle::Domed => {
            let mut dists = vec![0.0_f32; top_verts.len()];
            let mut d_max = 1e-3_f32;
            for vi in boundary_count..top_verts.len() {
                let d = min_dist_to_fp(top_verts[vi], fp);
                dists[vi] = d;
                if d > d_max {
                    d_max = d;
                }
            }
            let mut phi = vec![0.0_f32; top_verts.len()];
            for vi in boundary_count..top_verts.len() {
                let t = (dists[vi] / d_max).clamp(0.0, 1.0);
                phi[vi] = 1.0 - (1.0 - t) * (1.0 - t);
            }

            // Build vertex adjacency for Jacobi dome smoothing (boundary pinned at 0.0)
            let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); top_verts.len()];
            for &[a, b, c] in &top_tris {
                neighbors[a].push(b);
                neighbors[a].push(c);
                neighbors[b].push(a);
                neighbors[b].push(c);
                neighbors[c].push(a);
                neighbors[c].push(b);
            }
            for nbrs in &mut neighbors {
                nbrs.sort_unstable();
                nbrs.dedup();
            }

            let mut next_phi = phi.clone();
            for _pass in 0..12 {
                for vi in boundary_count..top_verts.len() {
                    let nbrs = &neighbors[vi];
                    if !nbrs.is_empty() {
                        let sum: f32 = nbrs.iter().map(|&ni| phi[ni]).sum();
                        next_phi[vi] = 0.25 * phi[vi] + 0.75 * (sum / nbrs.len() as f32);
                    }
                }
                std::mem::swap(&mut phi, &mut next_phi);
            }

            let phi_max = phi[boundary_count..]
                .iter()
                .copied()
                .fold(1e-4_f32, f32::max);
            let exp = dome_roundness.clamp(0.2, 2.0);
            for vi in boundary_count..top_verts.len() {
                let u = (phi[vi] / phi_max).clamp(0.0, 1.0);
                z_shape[vi] = z_top_clamped + dome_height_mm.max(0.0) * u.powf(exp);
            }
        }
    }

    // Compute smooth shape positions and base surface normals
    let mut pos3: Vec<Vec3> = top_verts
        .iter()
        .enumerate()
        .map(|(vi, &p)| Vec3::new(p.x, p.y, z_shape[vi]))
        .collect();

    if apply_tex {
        let mut base_norm = vec![Vec3::ZERO; top_verts.len()];
        for &[a, b, c] in &top_tris {
            let pa = pos3[a];
            let pb = pos3[b];
            let pc = pos3[c];
            let fn_vec = (pb - pa).cross(pc - pa);
            base_norm[a] += fn_vec;
            base_norm[b] += fn_vec;
            base_norm[c] += fn_vec;
        }
        let max_inward = ((z_top_clamped - z_base).max(1.0) * 0.20).min(1.25);
        for vi in boundary_count..top_verts.len() {
            let p = top_verts[vi];
            let min_d = min_dist_to_fp(p, fp);
            let taper = smoothstep(0.0, 1.5, min_d);
            let door_mask = door_suppression_mask(door_zones, p, pos3[vi].z + z_floor_offset);
            let combined_taper = taper * door_mask;
            if combined_taper > 0.0 {
                let wp = Vec3::new(pos3[vi].x, pos3[vi].y, pos3[vi].z + z_floor_offset);
                let grime = sample_grime_layer(wp, 1.0, texture);
                let base_disp = match heightmap {
                    Some(hm) if has_base_hm => {
                        hm.sample_tiled(
                            p.x / tile_mm + grime.uv_warp.x,
                            p.y / tile_mm + grime.uv_warp.y,
                        ) * relief_mm
                            * grime.base_scale
                    }
                    _ => 0.0,
                };
                let disp = (base_disp + grime.offset_mm).max(-max_inward) * combined_taper;
                let n = base_norm[vi].normalize_or_zero();
                let dir = if n.length_squared() > 0.1 { n } else { Vec3::Z };
                pos3[vi] += dir * disp;
            }
        }
    }

    // Final smooth area-weighted normals across top surface
    let mut final_norm = vec![Vec3::ZERO; top_verts.len()];
    let top_base = out.vertices.len() as u32;
    for &[a, b, c] in &top_tris {
        let pa = pos3[a];
        let pb = pos3[b];
        let pc = pos3[c];
        let fn_vec = (pb - pa).cross(pc - pa);
        final_norm[a] += fn_vec;
        final_norm[b] += fn_vec;
        final_norm[c] += fn_vec;
        out.indices
            .extend_from_slice(&[top_base + a as u32, top_base + b as u32, top_base + c as u32]);
    }

    for vi in 0..top_verts.len() {
        let n = final_norm[vi].normalize_or_zero();
        out.vertices.push(MeshVertex {
            position: pos3[vi].to_array(),
            normal: if n.length_squared() > 0.1 {
                n.to_array()
            } else {
                [0.0, 0.0, 1.0]
            },
            material_id: 1.0,
            object_id: obj_id,
        });
    }
}

fn merge_collinear_chains_for_tessellation(
    verts: &[Vec2],
    fp: &Footprint2D,
    loop_ranges: &[(usize, usize)],
    sub_loops: &[SubdividedLoop],
) -> (Vec<Vec<Vec2>>, Vec<(usize, usize, Vec<usize>)>) {
    let mut contours = Vec::with_capacity(sub_loops.len());
    let mut merged_chains = Vec::new();

    for (li, (&(base, _), sl)) in loop_ranges.iter().zip(sub_loops.iter()).enumerate() {
        let raw_fp_loop = if li == 0 {
            &fp.outer_ccw
        } else {
            &fp.holes_cw[li - 1]
        };
        let mut ring: Vec<(usize, usize, Vec<usize>)> = sl
            .subdiv_chains
            .iter()
            .map(|(a, b, mids)| (base + *a, base + *b, mids.iter().map(|m| base + *m).collect()))
            .collect();
        let is_complete_ring = ring.len() >= 3
            && ring.windows(2).all(|w| w[0].1 == w[1].0)
            && ring.last().unwrap().1 == ring[0].0;
        if !is_complete_ring {
            contours.push(raw_fp_loop.clone());
            merged_chains.extend(ring);
            continue;
        }
        while ring.len() > 3 {
            let mut merged_any = false;
            for i in 0..ring.len() {
                let next = (i + 1) % ring.len();
                let pa = verts[ring[i].0];
                let pm = verts[ring[i].1];
                let pb = verts[ring[next].1];
                let ab = pb - pa;
                let len = ab.length();
                if len > 1e-4 {
                    let cross = (pm - pa).perp_dot(ab).abs();
                    let d1 = (pm - pa).dot(ab);
                    let d2 = (pb - pm).dot(ab);
                    if cross <= 1e-3 * len && d1 > 0.0 && d2 > 0.0 {
                        let mid_corner = ring[i].1;
                        let mut combined_mids = std::mem::take(&mut ring[i].2);
                        combined_mids.push(mid_corner);
                        combined_mids.extend(ring[next].2.iter().copied());
                        ring[i].1 = ring[next].1;
                        ring[i].2 = combined_mids;
                        ring.remove(next);
                        merged_any = true;
                        break;
                    }
                }
            }
            if !merged_any || ring.len() <= 3 {
                break;
            }
        }
        let contour: Vec<Vec2> = ring.iter().map(|c| verts[c.0]).collect();
        contours.push(contour);
        merged_chains.extend(ring);
    }

    (contours, merged_chains)
}

fn emit_flat_prism_footprint(
    out: &mut WallMesh,
    fp: &Footprint2D,
    z_bot: f32,
    z_top: f32,
    side_mat_id: f32,
    top_mat_id: f32,
    obj_id: f32,
) {
    if z_top - z_bot < 0.05 || fp.outer_ccw.len() < 3 {
        return;
    }
    let mut sub_loops = Vec::with_capacity(1 + fp.holes_cw.len());
    sub_loops.push(subdivide_loop(&fp.outer_ccw, false, 100.0));
    for h in &fp.holes_cw {
        sub_loops.push(subdivide_loop(h, false, 100.0));
    }
    let mut cap_verts = Vec::new();
    let mut loop_ranges = Vec::with_capacity(sub_loops.len());
    for sl in &sub_loops {
        let start = cap_verts.len();
        cap_verts.extend(sl.pts.iter().copied());
        loop_ranges.push((start, sl.pts.len()));
    }
    let (verts, tris) = tessellate_footprint_coarse(fp, &cap_verts, &loop_ranges, &sub_loops);
    if tris.is_empty() {
        return;
    }

    let bot_base = out.vertices.len() as u32;
    for &p in &verts {
        out.vertices.push(MeshVertex {
            position: [p.x, p.y, z_bot],
            normal: [0.0, 0.0, -1.0],
            material_id: side_mat_id,
            object_id: obj_id,
        });
    }
    for &[a, b, c] in &tris {
        out.indices
            .extend_from_slice(&[bot_base + a as u32, bot_base + c as u32, bot_base + b as u32]);
    }

    let top_base = out.vertices.len() as u32;
    for &p in &verts {
        out.vertices.push(MeshVertex {
            position: [p.x, p.y, z_top],
            normal: [0.0, 0.0, 1.0],
            material_id: top_mat_id,
            object_id: obj_id,
        });
    }
    for &[a, b, c] in &tris {
        out.indices
            .extend_from_slice(&[top_base + a as u32, top_base + b as u32, top_base + c as u32]);
    }

    for sl in &sub_loops {
        let m = sl.pts.len();
        for i in 0..m {
            let p0 = sl.pts[i];
            let p1 = sl.pts[(i + 1) % m];
            let d = (p1 - p0).normalize_or_zero();
            let n3 = [d.y, -d.x, 0.0];
            let base_idx = out.vertices.len() as u32;
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, z_bot],
                normal: n3,
                material_id: side_mat_id,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, z_bot],
                normal: n3,
                material_id: side_mat_id,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, z_top],
                normal: n3,
                material_id: side_mat_id,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, z_top],
                normal: n3,
                material_id: side_mat_id,
                object_id: obj_id,
            });
            out.indices.extend_from_slice(&[
                base_idx,
                base_idx + 1,
                base_idx + 2,
                base_idx,
                base_idx + 2,
                base_idx + 3,
            ]);
        }
    }
}

fn tessellate_footprint_coarse(
    fp: &Footprint2D,
    boundary_verts: &[Vec2],
    loop_ranges: &[(usize, usize)],
    sub_loops: &[SubdividedLoop],
) -> (Vec<Vec2>, Vec<[usize; 3]>) {
    let mut verts = boundary_verts.to_vec();
    let use_merged = !sub_loops.is_empty()
        && loop_ranges.len() == sub_loops.len()
        && sub_loops.len() == 1 + fp.holes_cw.len();
    let (merged_contours, mut chains) = if use_merged {
        merge_collinear_chains_for_tessellation(&verts, fp, loop_ranges, sub_loops)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut path_builder = Path::builder();
    if use_merged && !merged_contours.is_empty() {
        for c in &merged_contours {
            add_contour_to_path(&mut path_builder, c);
        }
    } else {
        add_contour_to_path(&mut path_builder, &fp.outer_ccw);
        for hole in &fp.holes_cw {
            add_contour_to_path(&mut path_builder, hole);
        }
    }
    let path = path_builder.build();

    let mut geom: VertexBuffers<Vec2, u32> = VertexBuffers::new();
    let mut tessellator = FillTessellator::new();
    let options = FillOptions::default()
        .with_fill_rule(FillRule::EvenOdd)
        .with_tolerance(0.005);

    if tessellator
        .tessellate_path(
            &path,
            &options,
            &mut BuffersBuilder::new(&mut geom, |v: FillVertex| {
                let p = v.position();
                Vec2::new(p.x, p.y)
            }),
        )
        .is_err()
    {
        return (verts, Vec::new());
    }

    let snap_eps_sq = 0.01_f32 * 0.01_f32;
    let mut remap: Vec<usize> = Vec::with_capacity(geom.vertices.len());
    for &v in &geom.vertices {
        let mut best_idx = None;
        let mut best_d2 = snap_eps_sq;
        for (bi, &bp) in verts.iter().enumerate() {
            let d2 = v.distance_squared(bp);
            if d2 <= best_d2 {
                best_d2 = d2;
                best_idx = Some(bi);
            }
        }
        if let Some(idx) = best_idx {
            remap.push(idx);
        } else {
            let idx = verts.len();
            verts.push(v);
            remap.push(idx);
        }
    }

    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(geom.indices.len() / 3);
    let mut signed_area_sum = 0.0f64;
    for tri in geom.indices.chunks_exact(3) {
        let a = remap[tri[0] as usize];
        let b = remap[tri[1] as usize];
        let c = remap[tri[2] as usize];
        if a == b || b == c || c == a {
            continue;
        }
        signed_area_sum += orient2d_f64(verts[a], verts[b], verts[c]);
        tris.push([a, b, c]);
    }
    if signed_area_sum < 0.0 {
        for tri in &mut tris {
            tri.swap(1, 2);
        }
    }

    if !use_merged {
        for (&(base, _), sl) in loop_ranges.iter().zip(sub_loops.iter()) {
            for (a, b, mids) in &sl.subdiv_chains {
                let fwd: Vec<usize> = mids.iter().map(|m| base + *m).collect();
                chains.push((base + *a, base + *b, fwd));
            }
        }
    }
    restore_subdivided_edges(&chains, &mut tris);
    let mut locked_edges: HashSet<(usize, usize)> = HashSet::new();
    for &(start, len) in loop_ranges {
        for i in 0..len {
            let u = start + i;
            let v = start + ((i + 1) % len);
            locked_edges.insert(if u < v { (u, v) } else { (v, u) });
        }
    }
    eliminate_collinear_slivers(&verts, &mut tris, &locked_edges);
    (verts, tris)
}

fn floor_grid_step(bbox_w: f32, bbox_h: f32, step_mm: f32, square_mm: f32) -> f32 {
    let raw_step = step_mm.max(((bbox_w * bbox_h) / 90_000.0).sqrt());
    let min_divs = if step_mm > 4.2 { 4.0 } else { 6.0 };
    let divs = (square_mm / raw_step).round().max(min_divs);
    square_mm / divs
}

fn build_uniform_top_triangulation(
    fp: &Footprint2D,
    boundary_verts: &[Vec2],
    loop_ranges: &[(usize, usize)],
    sub_loops: &[SubdividedLoop],
    step_mm: f32,
    align_grid_mm: Option<f32>,
) -> (Vec<Vec2>, Vec<[usize; 3]>) {
    let mut bmin = Vec2::splat(f32::MAX);
    let mut bmax = Vec2::splat(f32::MIN);
    for &p in &fp.outer_ccw {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let bbox_w = (bmax.x - bmin.x).max(0.1);
    let bbox_h = (bmax.y - bmin.y).max(0.1);
    let (grid_step, ox, oy, nx, ny) = if let Some(square_mm) = align_grid_mm {
        let gs = floor_grid_step(bbox_w, bbox_h, step_mm, square_mm.max(2.0));
        let ix0 = (bmin.x / gs).ceil() as i32;
        let ix1 = (bmax.x / gs).floor() as i32;
        let iy0 = (bmin.y / gs).ceil() as i32;
        let iy1 = (bmax.y / gs).floor() as i32;
        (
            gs,
            ix0 as f32 * gs,
            iy0 as f32 * gs,
            (ix1 - ix0).max(0) as usize,
            (iy1 - iy0).max(0) as usize,
        )
    } else {
        let gs = step_mm.max(((bbox_w * bbox_h) / 120_000.0).sqrt());
        let nx = (bbox_w / gs).floor() as usize;
        let ny = (bbox_h / gs).floor() as usize;
        let ox = bmin.x + 0.5 * (bbox_w - nx as f32 * gs);
        let oy = bmin.y + 0.5 * (bbox_h - ny as f32 * gs);
        (gs, ox, oy, nx, ny)
    };

    let mut verts = boundary_verts.to_vec();
    let mut interior_tris: Vec<[usize; 3]> = Vec::new();
    let mut grid_corner_loops: Vec<Vec<Vec2>> = Vec::new();
    let mut grid_loop_idx_lists: Vec<Vec<usize>> = Vec::new();
    let mut extra_chains: Vec<(usize, usize, Vec<usize>)> = Vec::new();

    if nx >= 2 && ny >= 2 {
        let min_clear = grid_step * 0.55;
        let gpos = |vx: usize, vy: usize| Vec2::new(ox + vx as f32 * grid_step, oy + vy as f32 * grid_step);

        // Evaluate whether each grid vertex is safely inside the footprint
        let vnx = nx + 1;
        let vny = ny + 1;
        let mut v_safe = vec![false; vnx * vny];
        for vy in 0..vny {
            for vx in 0..vnx {
                let p = gpos(vx, vy);
                if point_in_footprint(p, fp) && min_dist_to_fp(p, fp) >= min_clear {
                    v_safe[vy * vnx + vx] = true;
                }
            }
        }

        let mut cells = vec![false; nx * ny];
        for iy in 0..ny {
            for ix in 0..nx {
                let p00 = gpos(ix, iy);
                let p10 = gpos(ix + 1, iy);
                let p11 = gpos(ix + 1, iy + 1);
                let p01 = gpos(ix, iy + 1);
                let all_corners = v_safe[iy * vnx + ix]
                    && v_safe[iy * vnx + (ix + 1)]
                    && v_safe[(iy + 1) * vnx + ix]
                    && v_safe[(iy + 1) * vnx + (ix + 1)];
                if all_corners {
                    let center = p00 + Vec2::splat(grid_step * 0.5);
                    let no_edge_cross = !segment_intersects_fp(p00, p10, fp)
                        && !segment_intersects_fp(p10, p11, fp)
                        && !segment_intersects_fp(p11, p01, fp)
                        && !segment_intersects_fp(p01, p00, fp);
                    if no_edge_cross
                        && point_in_footprint(center, fp)
                        && min_dist_to_fp(center, fp) >= min_clear
                    {
                        cells[iy * nx + ix] = true;
                    }
                }
            }
        }

        // Remove diagonal checkerboard pinch corners so every grid boundary vertex has exact degree 2
        for _pass in 0..(nx * ny).max(1) {
            let mut changed = false;
            for vy in 1..ny {
                for vx in 1..nx {
                    let c00 = cells[(vy - 1) * nx + (vx - 1)];
                    let c10 = cells[(vy - 1) * nx + vx];
                    let c01 = cells[vy * nx + (vx - 1)];
                    let c11 = cells[vy * nx + vx];
                    if c00 && c11 && !c10 && !c01 {
                        cells[(vy - 1) * nx + (vx - 1)] = false;
                        changed = true;
                    } else if c10 && c01 && !c00 && !c11 {
                        cells[(vy - 1) * nx + vx] = false;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let active_cells = cells.iter().filter(|&&c| c).count();
        if active_cells > 0 {
            let mut grid_vert_map = vec![usize::MAX; vnx * vny];
            let mut get_grid_v = |vx: usize, vy: usize, verts: &mut Vec<Vec2>| -> usize {
                let key = vy * vnx + vx;
                if grid_vert_map[key] != usize::MAX {
                    grid_vert_map[key]
                } else {
                    let idx = verts.len();
                    verts.push(gpos(vx, vy));
                    grid_vert_map[key] = idx;
                    idx
                }
            };

            let mut boundary_dir_edges: HashMap<(usize, usize), usize> = HashMap::new();
            for iy in 0..ny {
                for ix in 0..nx {
                    if !cells[iy * nx + ix] {
                        continue;
                    }
                    let v00 = get_grid_v(ix, iy, &mut verts);
                    let v10 = get_grid_v(ix + 1, iy, &mut verts);
                    let v11 = get_grid_v(ix + 1, iy + 1, &mut verts);
                    let v01 = get_grid_v(ix, iy + 1, &mut verts);

                    interior_tris.push([v00, v10, v11]);
                    interior_tris.push([v00, v11, v01]);

                    if iy == 0 || !cells[(iy - 1) * nx + ix] {
                        boundary_dir_edges.insert((v10, v00), v00);
                    }
                    if ix + 1 == nx || !cells[iy * nx + (ix + 1)] {
                        boundary_dir_edges.insert((v11, v10), v10);
                    }
                    if iy + 1 == ny || !cells[(iy + 1) * nx + ix] {
                        boundary_dir_edges.insert((v01, v11), v11);
                    }
                    if ix == 0 || !cells[iy * nx + (ix - 1)] {
                        boundary_dir_edges.insert((v00, v01), v01);
                    }
                }
            }

            // Trace closed loops around the interior grid block(s)
            let mut next_map: HashMap<usize, usize> = HashMap::with_capacity(boundary_dir_edges.len());
            for (&(u, v), _) in &boundary_dir_edges {
                next_map.insert(u, v);
            }
            let mut visited: HashSet<usize> = HashSet::new();
            let mut keys: Vec<usize> = next_map.keys().copied().collect();
            keys.sort_unstable();

            for start in keys {
                if visited.contains(&start) {
                    continue;
                }
                let mut loop_idx = Vec::new();
                let mut cur = start;
                while !visited.contains(&cur) {
                    visited.insert(cur);
                    loop_idx.push(cur);
                    if let Some(&nxt) = next_map.get(&cur) {
                        cur = nxt;
                    } else {
                        break;
                    }
                }
                if cur == start && loop_idx.len() >= 4 {
                    // Rotate so index 0 is a 90-degree corner
                    let l = loop_idx.len();
                    let corner_pos = (0..l).find(|&k| {
                        let p0 = verts[loop_idx[(k + l - 1) % l]];
                        let p1 = verts[loop_idx[k]];
                        let p2 = verts[loop_idx[(k + 1) % l]];
                        let d1 = p1 - p0;
                        let d2 = p2 - p1;
                        (d1.x * d2.y - d1.y * d2.x).abs() > 1e-4
                    });
                    if let Some(rot) = corner_pos {
                        loop_idx.rotate_left(rot);
                    }

                    // Extract corners + collinear grid edge chains for lyon + restore_subdivided_edges
                    let mut corners_idx: Vec<usize> = Vec::new();
                    let mut corners_pos: Vec<Vec2> = Vec::new();
                    for k in 0..l {
                        let p0 = verts[loop_idx[(k + l - 1) % l]];
                        let p1 = verts[loop_idx[k]];
                        let p2 = verts[loop_idx[(k + 1) % l]];
                        let d1 = p1 - p0;
                        let d2 = p2 - p1;
                        if (d1.x * d2.y - d1.y * d2.x).abs() > 1e-4 {
                            corners_idx.push(k);
                            corners_pos.push(p1);
                        }
                    }

                    for ci in 0..corners_idx.len() {
                        let k_start = corners_idx[ci];
                        let k_end = corners_idx[(ci + 1) % corners_idx.len()];
                        let mut mids = Vec::new();
                        let mut k = (k_start + 1) % l;
                        while k != k_end {
                            mids.push(loop_idx[k]);
                            k = (k + 1) % l;
                        }
                        if !mids.is_empty() {
                            extra_chains.push((loop_idx[k_start], loop_idx[k_end], mids));
                        }
                    }

                    grid_corner_loops.push(corners_pos);
                    grid_loop_idx_lists.push(loop_idx);
                }
            }
        }
    }

    // If the shape is too narrow for an interior grid, fall back to CDT-flipped footprint tessellation
    if grid_corner_loops.is_empty() {
        let (verts_out, mut tris_out) =
            tessellate_footprint_coarse(fp, boundary_verts, loop_ranges, sub_loops);
        let mut locked: HashSet<(usize, usize)> = HashSet::new();
        for &(start, len) in loop_ranges {
            for i in 0..len {
                let u = start + i;
                let v = start + ((i + 1) % len);
                locked.insert(if u < v { (u, v) } else { (v, u) });
            }
        }
        lawson_flip_collar(&verts_out, &mut tris_out, &locked);
        return (verts_out, tris_out);
    }

    // Tessellate the collar (footprint minus interior grid holes) with lyon_tessellation
    let mut path_builder = Path::builder();
    add_contour_to_path(&mut path_builder, &fp.outer_ccw);
    for hole in &fp.holes_cw {
        add_contour_to_path(&mut path_builder, hole);
    }
    for gloop in &grid_corner_loops {
        add_contour_to_path(&mut path_builder, gloop);
    }
    let path = path_builder.build();

    let mut geom: VertexBuffers<Vec2, u32> = VertexBuffers::new();
    let mut tessellator = FillTessellator::new();
    let options = FillOptions::default()
        .with_fill_rule(FillRule::EvenOdd)
        .with_tolerance(0.005);

    if tessellator
        .tessellate_path(
            &path,
            &options,
            &mut BuffersBuilder::new(&mut geom, |v: FillVertex| {
                let p = v.position();
                Vec2::new(p.x, p.y)
            }),
        )
        .is_err()
    {
        return (verts, interior_tris);
    }

    let snap_eps_sq = 0.01_f32 * 0.01_f32;
    let mut remap: Vec<usize> = Vec::with_capacity(geom.vertices.len());
    for &v in &geom.vertices {
        let mut best_idx = None;
        let mut best_d2 = snap_eps_sq;
        for (vi, &vp) in verts.iter().enumerate() {
            let d2 = v.distance_squared(vp);
            if d2 <= best_d2 {
                best_d2 = d2;
                best_idx = Some(vi);
            }
        }
        if let Some(idx) = best_idx {
            remap.push(idx);
        } else {
            let idx = verts.len();
            verts.push(v);
            remap.push(idx);
        }
    }

    let mut collar_tris: Vec<[usize; 3]> = Vec::with_capacity(geom.indices.len() / 3);
    let mut signed_area_sum = 0.0f64;
    for tri in geom.indices.chunks_exact(3) {
        let a = remap[tri[0] as usize];
        let b = remap[tri[1] as usize];
        let c = remap[tri[2] as usize];
        if a == b || b == c || c == a {
            continue;
        }
        signed_area_sum += orient2d_f64(verts[a], verts[b], verts[c]);
        collar_tris.push([a, b, c]);
    }
    if signed_area_sum < 0.0 {
        for tri in &mut collar_tris {
            tri.swap(1, 2);
        }
    }

    // Restore subdivided edges for both perimeter loops AND grid corner runs
    let mut all_chains = extra_chains;
    for (&(base, _), sl) in loop_ranges.iter().zip(sub_loops.iter()) {
        for (a, b, mids) in &sl.subdiv_chains {
            let fwd: Vec<usize> = mids.iter().map(|m| base + *m).collect();
            all_chains.push((base + *a, base + *b, fwd));
        }
    }
    restore_subdivided_edges(&all_chains, &mut collar_tris);

    // Lock all perimeter & grid-loop edges, dissolve collinear slivers, then Lawson-flip collar triangles
    let mut locked_edges: HashSet<(usize, usize)> = HashSet::new();
    for &(start, len) in loop_ranges {
        for i in 0..len {
            let u = start + i;
            let v = start + ((i + 1) % len);
            locked_edges.insert(if u < v { (u, v) } else { (v, u) });
        }
    }
    for gloop in &grid_loop_idx_lists {
        let len = gloop.len();
        for i in 0..len {
            let u = gloop[i];
            let v = gloop[(i + 1) % len];
            locked_edges.insert(if u < v { (u, v) } else { (v, u) });
        }
    }
    eliminate_collinear_slivers(&verts, &mut collar_tris, &locked_edges);
    lawson_flip_collar(&verts, &mut collar_tris, &locked_edges);

    interior_tris.extend(collar_tris);
    (verts, interior_tris)
}

fn orient2d_f64(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    let ax = a.x as f64;
    let ay = a.y as f64;
    let bx = b.x as f64;
    let by = b.y as f64;
    let cx = c.x as f64;
    let cy = c.y as f64;
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

fn in_circle_f64(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> f64 {
    let ax = a.x as f64 - d.x as f64;
    let ay = a.y as f64 - d.y as f64;
    let bx = b.x as f64 - d.x as f64;
    let by = b.y as f64 - d.y as f64;
    let cx = c.x as f64 - d.x as f64;
    let cy = c.y as f64 - d.y as f64;

    let alift = ax * ax + ay * ay;
    let blift = bx * bx + by * by;
    let clift = cx * cx + cy * cy;

    let abdet = ax * by - bx * ay;
    let bcdet = bx * cy - cx * by;
    let cadet = cx * ay - ax * cy;

    alift * bcdet + blift * cadet + clift * abdet
}

fn eliminate_collinear_slivers(
    verts: &[Vec2],
    tris: &mut Vec<[usize; 3]>,
    locked_edges: &HashSet<(usize, usize)>,
) {
    if tris.len() < 2 {
        return;
    }
    for _pass in 0..64 {
        let mut edge_map: HashMap<(usize, usize), (usize, usize)> =
            HashMap::with_capacity(tris.len() * 3);
        for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
            edge_map.insert((i0, i1), (ti, i2));
            edge_map.insert((i1, i2), (ti, i0));
            edge_map.insert((i2, i0), (ti, i1));
        }

        let mut flipped = vec![false; tris.len()];
        let mut any_flip = false;

        for ti in 0..tris.len() {
            if flipped[ti] {
                continue;
            }
            let [i0, i1, i2] = tris[ti];
            let p0 = verts[i0];
            let p1 = verts[i1];
            let p2 = verts[i2];
            let d01 = p0.distance_squared(p1) as f64;
            let d12 = p1.distance_squared(p2) as f64;
            let d20 = p2.distance_squared(p0) as f64;
            let max_len_sq = d01.max(d12).max(d20);
            let area_abs = orient2d_f64(p0, p1, p2).abs();
            if area_abs > 1e-6 * max_len_sq.max(1.0) {
                continue;
            }

            let mut edges = [
                (d01, i0, i1, i2),
                (d12, i1, i2, i0),
                (d20, i2, i0, i1),
            ];
            edges.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

            for &(_, u, v, a) in &edges {
                let key = if u < v { (u, v) } else { (v, u) };
                if locked_edges.contains(&key) {
                    continue;
                }
                let Some(&(tj, b)) = edge_map.get(&(v, u)) else {
                    continue;
                };
                if tj == ti || flipped[tj] || a == b {
                    continue;
                }
                let pu = verts[u];
                let pv = verts[v];
                let pa = verts[a];
                let pb = verts[b];
                let new_a1 = orient2d_f64(pa, pb, pv);
                let new_a2 = orient2d_f64(pb, pa, pu);
                if new_a1 > 1e-9 && new_a2 > 1e-9 && new_a1.min(new_a2) > area_abs {
                    tris[ti] = [a, b, v];
                    tris[tj] = [b, a, u];
                    flipped[ti] = true;
                    flipped[tj] = true;
                    any_flip = true;
                    break;
                }
            }
        }

        if !any_flip {
            break;
        }
    }
}

fn lawson_flip_collar(
    verts: &[Vec2],
    tris: &mut Vec<[usize; 3]>,
    locked_edges: &HashSet<(usize, usize)>,
) {
    if tris.len() < 2 {
        return;
    }
    for _pass in 0..1024 {
        let mut edge_map: HashMap<(usize, usize), (usize, usize)> =
            HashMap::with_capacity(tris.len() * 3);
        for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
            edge_map.insert((i0, i1), (ti, i2));
            edge_map.insert((i1, i2), (ti, i0));
            edge_map.insert((i2, i0), (ti, i1));
        }

        let mut flipped = vec![false; tris.len()];
        let mut any_flip = false;

        for ti in 0..tris.len() {
            if flipped[ti] {
                continue;
            }
            let [i0, i1, i2] = tris[ti];
            let edges = [(i0, i1, i2), (i1, i2, i0), (i2, i0, i1)];
            for &(u, v, a) in &edges {
                let key = if u < v { (u, v) } else { (v, u) };
                if locked_edges.contains(&key) {
                    continue;
                }
                let Some(&(tj, b)) = edge_map.get(&(v, u)) else {
                    continue;
                };
                if tj == ti || flipped[tj] || a == b {
                    continue;
                }

                let pu = verts[u];
                let pv = verts[v];
                let pa = verts[a];
                let pb = verts[b];

                // Ensure existing triangle (u, v, a) and flipped triangles [a, b, v], [b, a, u] are strictly CCW
                if orient2d_f64(pu, pv, pa) <= 1e-8
                    || orient2d_f64(pa, pb, pv) <= 1e-8
                    || orient2d_f64(pb, pa, pu) <= 1e-8
                {
                    continue;
                }

                let scale_sq = (pu.distance_squared(pv).max(pa.distance_squared(pb)) as f64).max(1.0);
                if in_circle_f64(pu, pv, pa, pb) > 1e-7 * scale_sq * scale_sq {
                    tris[ti] = [a, b, v];
                    tris[tj] = [b, a, u];
                    flipped[ti] = true;
                    flipped[tj] = true;
                    any_flip = true;
                    break;
                }
            }
        }

        if !any_flip {
            break;
        }
    }
}

fn point_in_footprint(p: Vec2, fp: &Footprint2D) -> bool {
    if !point_in_polygon(p, &fp.outer_ccw) {
        return false;
    }
    for hole in &fp.holes_cw {
        if point_in_polygon(p, hole) {
            return false;
        }
    }
    true
}

fn min_dist_to_fp(p: Vec2, fp: &Footprint2D) -> f32 {
    let mut best = f32::MAX;
    let n = fp.outer_ccw.len();
    for i in 0..n {
        let d = dist_point_to_segment(p, fp.outer_ccw[i], fp.outer_ccw[(i + 1) % n]);
        if d < best {
            best = d;
        }
    }
    for hole in &fp.holes_cw {
        let m = hole.len();
        for i in 0..m {
            let d = dist_point_to_segment(p, hole[i], hole[(i + 1) % m]);
            if d < best {
                best = d;
            }
        }
    }
    best
}

fn segments_intersect_or_touch(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let min_ab = a.min(b);
    let max_ab = a.max(b);
    let min_cd = c.min(d);
    let max_cd = c.max(d);
    if max_ab.x < min_cd.x - 1e-4
        || max_cd.x < min_ab.x - 1e-4
        || max_ab.y < min_cd.y - 1e-4
        || max_cd.y < min_ab.y - 1e-4
    {
        return false;
    }
    let o1 = orient2d_f64(a, b, c);
    let o2 = orient2d_f64(a, b, d);
    let o3 = orient2d_f64(c, d, a);
    let o4 = orient2d_f64(c, d, b);
    (o1 * o2 <= 1e-6) && (o3 * o4 <= 1e-6)
}

fn segment_intersects_fp(a: Vec2, b: Vec2, fp: &Footprint2D) -> bool {
    let n = fp.outer_ccw.len();
    for i in 0..n {
        if segments_intersect_or_touch(a, b, fp.outer_ccw[i], fp.outer_ccw[(i + 1) % n]) {
            return true;
        }
    }
    for hole in &fp.holes_cw {
        let m = hole.len();
        for i in 0..m {
            if segments_intersect_or_touch(a, b, hole[i], hole[(i + 1) % m]) {
                return true;
            }
        }
    }
    false
}

fn add_contour_to_path(builder: &mut lyon_path::path::Builder, pts: &[Vec2]) {
    if pts.len() < 3 {
        return;
    }
    builder.begin(Point2D::new(pts[0].x, pts[0].y));
    for p in &pts[1..] {
        builder.line_to(Point2D::new(p.x, p.y));
    }
    builder.end(true);
}

/// Split any triangle edge that matches a subdivided collinear chain `(a, b)`
/// in case `lyon_tessellation` simplified across collinear intermediate points.
fn restore_subdivided_edges(
    chains: &[(usize, usize, Vec<usize>)],
    tris: &mut Vec<[usize; 3]>,
) {
    if chains.is_empty() {
        return;
    }
    let mut chain_map: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(chains.len() * 2);
    for (ga, gb, fwd) in chains {
        if fwd.is_empty() {
            continue;
        }
        let rev: Vec<usize> = fwd.iter().rev().copied().collect();
        chain_map.insert((*ga, *gb), fwd.clone());
        chain_map.insert((*gb, *ga), rev);
    }

    for _pass in 0..8 {
        let mut next_tris = Vec::with_capacity(tris.len());
        let mut changed = false;

        for &[i0, i1, i2] in tris.iter() {
            let split = if let Some(mids) = chain_map.get(&(i0, i1)) {
                Some((i0, i1, i2, mids))
            } else if let Some(mids) = chain_map.get(&(i1, i2)) {
                Some((i1, i2, i0, mids))
            } else if let Some(mids) = chain_map.get(&(i2, i0)) {
                Some((i2, i0, i1, mids))
            } else {
                None
            };

            if let Some((a, b, opp, mids)) = split {
                changed = true;
                let mut prev = a;
                for &v in mids {
                    next_tris.push([prev, v, opp]);
                    prev = v;
                }
                next_tris.push([prev, b, opp]);
            } else {
                next_tris.push([i0, i1, i2]);
            }
        }

        *tris = next_tris;
        if !changed {
            break;
        }
    }
}

#[derive(Clone, Copy)]
struct DoorExclusionZone {
    center: Vec2,
    along: Vec2,
    perp: Vec2,
    half_along: f32,
    half_perp: f32,
    z_min: f32,
    z_max: f32,
    fade_mm: f32,
    strength: f32,
}

impl DoorExclusionZone {
    fn mask_at(&self, pos_xy: Vec2, z_mm: f32) -> f32 {
        let d = pos_xy - self.center;
        let dx = d.dot(self.along).abs() - self.half_along;
        let dy = d.dot(self.perp).abs() - self.half_perp;
        let dist_xy = Vec2::new(dx.max(0.0), dy.max(0.0)).length();
        let dz = if z_mm < self.z_min {
            self.z_min - z_mm
        } else if z_mm > self.z_max {
            z_mm - self.z_max
        } else {
            0.0
        };
        let dist = (dist_xy * dist_xy + dz * dz).sqrt();
        let raw = smoothstep(0.0, self.fade_mm, dist);
        1.0 - self.strength.clamp(0.0, 1.0) * (1.0 - raw)
    }
}

fn door_suppression_mask(zones: &[DoorExclusionZone], pos_xy: Vec2, z_mm: f32) -> f32 {
    if zones.is_empty() {
        return 1.0;
    }
    let mut acc = 1.0_f32;
    for z in zones {
        acc = acc.min(z.mask_at(pos_xy, z_mm));
        if acc <= 0.0 {
            return 0.0;
        }
    }
    acc
}

fn door_frame_half_dims(wall_t: f32) -> (f32, f32) {
    let half_w = (wall_t * 0.56).clamp(2.8, 7.5);
    let half_d = wall_t * 0.5 + (wall_t * 0.28).clamp(1.6, 4.5);
    (half_w, half_d)
}

pub fn door_opening_top_z(height_pct: f32, eff_wall_h: f32) -> f32 {
    let wall_h = eff_wall_h.max(4.0);
    let pct = height_pct.clamp(MIN_OPENING_HEIGHT_PCT, MAX_OPENING_HEIGHT_PCT) / 100.0;
    (wall_h * pct).clamp(2.5, wall_h)
}

pub fn window_vertical_bounds_for_window(win: &WallWindow, eff_wall_h: f32) -> (f32, f32) {
    if let Some(pct) = win.height_pct {
        let wall_h = eff_wall_h.max(4.5);
        let margin = 1.5_f32.min(wall_h * 0.08);
        let avail_bot = margin;
        let avail_top = (wall_h - margin).max(avail_bot + 2.0);
        let avail_h = (avail_top - avail_bot).max(2.0);
        let mid_z = 0.5 * wall_h;
        let h = (avail_h * (pct.clamp(MIN_OPENING_HEIGHT_PCT, MAX_OPENING_HEIGHT_PCT) / 100.0))
            .clamp(2.0, avail_h);
        let sill_z = (mid_z - 0.5 * h).max(avail_bot);
        let head_z = (mid_z + 0.5 * h).min(avail_top);
        (sill_z, head_z)
    } else {
        window_vertical_bounds(win.sill_height_mm, win.height_mm, eff_wall_h)
    }
}

fn window_vertical_bounds(sill_mm: f32, win_h_mm: f32, eff_wall_h: f32) -> (f32, f32) {
    let wall_h = eff_wall_h.max(4.5);
    let sill_z = sill_mm.clamp(1.5, (wall_h - 3.0).max(1.5));
    let head_z = (sill_z + win_h_mm.max(2.0)).min((wall_h - 1.5).max(sill_z + 1.2));
    (sill_z, head_z)
}

fn window_arch_params(shape: WindowShape, span: f32, sill_z: f32, head_z: f32) -> (f32, f32) {
    let win_h = (head_z - sill_z).max(1.2);
    let half_w = (span * 0.5).max(0.5);
    match shape {
        WindowShape::Square => (head_z, 0.0),
        WindowShape::PointedArch => {
            let rise = (win_h * 0.50)
                .min(half_w * 1.25)
                .max(win_h * 0.32)
                .min(win_h * 0.72);
            (head_z - rise, rise)
        }
        WindowShape::RoundArch => {
            let rise = (win_h * 0.42)
                .min(half_w * 0.95)
                .max(win_h * 0.25)
                .min(win_h * 0.65);
            (head_z - rise, rise)
        }
        WindowShape::Triangular => (sill_z, win_h),
    }
}

fn window_opening_z(
    shape: WindowShape,
    s: f32,
    half_w: f32,
    sill_z: f32,
    head_z: f32,
) -> f32 {
    let (spring_z, arch_rise) = window_arch_params(shape, half_w * 2.0, sill_z, head_z);
    if arch_rise <= 1e-4 {
        return head_z;
    }
    let u = (s.abs() / half_w.max(1e-4)).clamp(0.0, 1.0);
    let frac = match shape {
        WindowShape::Square => 1.0,
        WindowShape::PointedArch => {
            // Two symmetric gothic circular arcs with center u_c = -1.5, R = 2.5
            let y = (6.25_f32 - (u + 1.5).powi(2)).max(0.0).sqrt();
            (y * 0.5).clamp(0.0, 1.0)
        }
        WindowShape::RoundArch => (1.0 - u * u).max(0.0).sqrt(),
        WindowShape::Triangular => (1.0 - u).max(0.0),
    };
    spring_z + arch_rise * frac
}

fn window_frame_dims(wall_t: f32) -> (f32, f32) {
    let trim_w = (wall_t * 0.30).clamp(1.6, 3.2);
    let frame_hd = wall_t * 0.5 + (wall_t * 0.22).clamp(1.2, 2.6);
    (trim_w, frame_hd)
}

fn collect_object_door_zones(
    out: &mut Vec<DoorExclusionZone>,
    obj: &VectorObject,
    scene: &SceneConfig,
) {
    let base_height_mm = obj.effective_height_mm(scene).max(4.0);
    let wall_t = obj.effective_thickness_mm(scene).max(1.0);
    let z_off = scene.floor_base_z_mm(obj.floor_level);
    let (top_style, jagged_amp_mm, jagged_freq, _dome_h, _dome_r) =
        obj.effective_top_config(scene);
    let obj_seed = (obj.id as u32).wrapping_mul(2_654_435_761);
    let (half_w, half_d) = door_frame_half_dims(wall_t);

    let jambs = compute_door_jambs_mm(obj, &scene.grid);
    for (door_idx, jamb) in jambs {
        let door = &obj.doors[door_idx];

        // Suppress relief inside the bare doorway negative-space void so jamb endcaps
        // never bulge into the doorway even when DoorFrameStyle::None.
        let void_delta = jamb.right_pos - jamb.left_pos;
        let void_span = void_delta.length();
        if void_span >= 1.5 {
            let h_l = effective_rim_height(
                jamb.left_pos,
                base_height_mm,
                top_style,
                jagged_amp_mm,
                jagged_freq,
                obj_seed,
            );
            let h_r = effective_rim_height(
                jamb.right_pos,
                base_height_mm,
                top_style,
                jagged_amp_mm,
                jagged_freq,
                obj_seed,
            );
            let void_top_z = door_opening_top_z(door.height_pct, h_l.min(h_r));
            let void_along = void_delta / void_span;
            out.push(DoorExclusionZone {
                center: 0.5 * (jamb.left_pos + jamb.right_pos),
                along: void_along,
                perp: Vec2::new(-void_along.y, void_along.x),
                half_along: 0.5 * void_span,
                half_perp: wall_t * 0.5 + 0.6,
                z_min: z_off,
                z_max: z_off + void_top_z,
                fade_mm: 0.6,
                strength: 1.0,
            });
        }

        let style = obj.effective_door_frame(door, scene);
        if style == DoorFrameStyle::None {
            continue;
        }
        let include_lintel = obj.effective_door_lintel(door, scene);
        let center_a = jamb.left_pos + jamb.left_into_wall * (half_w * 0.72);
        let center_b = jamb.right_pos + jamb.right_into_wall * (half_w * 0.72);
        let ha_raw = effective_rim_height(
            center_a,
            base_height_mm,
            top_style,
            jagged_amp_mm,
            jagged_freq,
            obj_seed,
        );
        let hb_raw = effective_rim_height(
            center_b,
            base_height_mm,
            top_style,
            jagged_amp_mm,
            jagged_freq,
            obj_seed,
        );

        let min_rim_pillar = ha_raw.min(hb_raw);
        let door_top_z = door_opening_top_z(door.height_pct, min_rim_pillar);
        let pillar_max_z = door_top_z.min(base_height_mm);

        let along_a = jamb.left_into_wall.normalize_or(Vec2::X);
        out.push(DoorExclusionZone {
            center: center_a,
            along: along_a,
            perp: Vec2::new(-along_a.y, along_a.x),
            half_along: half_w * 1.25,
            half_perp: half_d * 1.30,
            z_min: z_off,
            z_max: z_off + pillar_max_z + 1.0,
            fade_mm: 1.8,
            strength: 1.0,
        });

        let along_b = jamb.right_into_wall.normalize_or(Vec2::X);
        out.push(DoorExclusionZone {
            center: center_b,
            along: along_b,
            perp: Vec2::new(-along_b.y, along_b.x),
            half_along: half_w * 1.25,
            half_perp: half_d * 1.30,
            z_min: z_off,
            z_max: z_off + pillar_max_z + 1.0,
            fade_mm: 1.8,
            strength: 1.0,
        });

        let span_cc = center_b.distance(center_a);
        if include_lintel && span_cc > 2.0 {
            let h_lvl = door_top_z;
            let (ext, haunch) = match style {
                DoorFrameStyle::None => (0.0, 0.0),
                DoorFrameStyle::WoodenPillars => {
                    (half_w * 1.40, (h_lvl * 0.15).clamp(2.5, 8.5))
                }
                DoorFrameStyle::StoneColumns => {
                    (half_w * 0.58, (h_lvl * 0.22).clamp(3.0, 11.0))
                }
                DoorFrameStyle::StonePilasters => {
                    (half_w * 0.72, (h_lvl * 0.16).clamp(2.8, 8.8) + 1.0)
                }
                DoorFrameStyle::CavePillars => {
                    (half_w * 0.62, (h_lvl * 0.24).clamp(3.0, 11.5) + 1.2)
                }
            };
            let forward = (center_b - center_a) / span_cc;
            out.push(DoorExclusionZone {
                center: center_a.lerp(center_b, 0.5),
                along: forward,
                perp: Vec2::new(-forward.y, forward.x),
                half_along: 0.5 * span_cc + ext + 0.5,
                half_perp: half_d * 1.30,
                z_min: (z_off + h_lvl - haunch - 1.5).max(z_off),
                z_max: (z_off + h_lvl + 3.5).min(z_off + base_height_mm + 1.0),
                fade_mm: 1.8,
                strength: 1.0,
            });
        }
    }

    let supp_frac = (obj.effective_window_texture_suppression_pct(scene) / 100.0).clamp(0.0, 1.0);
    if supp_frac > 1e-4 {
        let (trim_w, frame_hd) = window_frame_dims(wall_t);
        for ws in build_window_spans_with_thickness(obj, &scene.grid, wall_t) {
            let win = &obj.windows[ws.window_idx];
            let style = obj.effective_window_frame(win, scene);
            if style == WindowFrameStyle::None {
                continue;
            }
            let delta = ws.right_pos - ws.left_pos;
            let span = delta.length();
            if span < 1.0 {
                continue;
            }
            let min_rim_h = ws
                .footprint
                .outer_ccw
                .iter()
                .map(|&p| {
                    effective_rim_height(
                        p,
                        base_height_mm,
                        top_style,
                        jagged_amp_mm,
                        jagged_freq,
                        obj_seed,
                    )
                })
                .fold(f32::MAX, f32::min);
            let (sill_z, head_z) = window_vertical_bounds_for_window(win, min_rim_h);
            let forward = delta / span;
            out.push(DoorExclusionZone {
                center: ws.left_pos.lerp(ws.right_pos, 0.5),
                along: forward,
                perp: Vec2::new(-forward.y, forward.x),
                half_along: 0.5 * span + trim_w * (0.35 + 0.65 * supp_frac),
                half_perp: frame_hd * 1.25,
                z_min: (z_off + sill_z - trim_w * (0.45 + 0.50 * supp_frac)).max(z_off),
                z_max: (z_off + head_z + trim_w * (0.45 + 0.50 * supp_frac))
                    .min(z_off + min_rim_h + 0.5),
                fade_mm: 0.5 + 1.0 * supp_frac,
                strength: supp_frac,
            });
        }
    }

    if obj.supports_columns() && !obj.columns.is_empty() {
        let verts_mm = object_column_vertices_mm(&obj.kind, &scene.grid);
        for col in &obj.columns {
            if let Some(&(pos, along)) = verts_mm.get(col.vertex_idx) {
                let r = (col.size_mm * 0.5).clamp(1.5, 25.0);
                let col_h = col.custom_height_mm.unwrap_or(base_height_mm).max(2.0);
                out.push(DoorExclusionZone {
                    center: pos,
                    along,
                    perp: Vec2::new(-along.y, along.x),
                    half_along: r * 0.90,
                    half_perp: r * 0.90,
                    z_min: z_off,
                    z_max: z_off + col_h + 2.0,
                    fade_mm: 1.2,
                    strength: 1.0,
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_window_sections_and_frames(
    out: &mut WallMesh,
    obj: &VectorObject,
    scene: &SceneConfig,
    heightmap: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    true_top_cfg: (TopStyle, f32, f32, f32, f32),
    top_cfg: (TopStyle, f32, f32, f32, f32),
    door_zones: &[DoorExclusionZone],
    top_pin_holes: &[ResolvedPinHole],
    bottom_pin_holes: &[ResolvedPinHole],
    z_floor_offset: f32,
) {
    let wall_full_h = obj.effective_height_mm(scene).max(4.5);
    let wall_t = obj.effective_thickness_mm(scene).max(1.0);
    let spans = build_window_spans_with_thickness(obj, &scene.grid, wall_t);
    if spans.is_empty() {
        return;
    }
    let (top_style, jagged_amp_mm, jagged_freq, _dome_h, _dome_r) = top_cfg;
    let header_top_pins: &[ResolvedPinHole] = if true_top_cfg.0 == TopStyle::Flat {
        top_pin_holes
    } else {
        &[]
    };
    let obj_seed = (obj.id as u32).wrapping_mul(2_654_435_761);
    let obj_id_attr = obj.id as f32;

    for ws in spans {
        let win = &obj.windows[ws.window_idx];
        let min_rim_h = ws
            .footprint
            .outer_ccw
            .iter()
            .map(|&p| {
                effective_rim_height(
                    p,
                    wall_full_h,
                    top_style,
                    jagged_amp_mm,
                    jagged_freq,
                    obj_seed,
                )
            })
            .fold(wall_full_h, f32::min);
        let (sill_z, head_z) = window_vertical_bounds_for_window(win, min_rim_h);

        // Lower wall apron below sill (Z = 0..sill_z)
        append_footprint_mesh(
            out,
            &ws.footprint,
            obj,
            wall_t,
            top_cfg,
            eff_tex,
            heightmap,
            door_zones,
            &[],
            bottom_pin_holes,
            0.0,
            sill_z,
            wall_full_h,
            TopStyle::Flat,
            false,
            z_floor_offset,
        );

        // Upper wall header above window head (Z = head_z..wall_top)
        if min_rim_h - head_z >= 1.2 {
            let z_top_header = (wall_full_h - 0.03).max(head_z + 0.8);
            append_footprint_mesh(
                out,
                &ws.footprint,
                obj,
                wall_t,
                top_cfg,
                eff_tex,
                heightmap,
                door_zones,
                header_top_pins,
                &[],
                head_z,
                z_top_header,
                wall_full_h,
                top_style,
                eff_tex.texture_top,
                z_floor_offset,
            );
        }

        let style = obj.effective_window_frame(win, scene);
        let shape = obj.effective_window_shape(win, scene);
        if shape != WindowShape::Square {
            emit_window_spandrel(
                out,
                ws.left_pos,
                ws.right_pos,
                sill_z,
                head_z,
                min_rim_h,
                wall_full_h,
                wall_t,
                shape,
                eff_tex,
                heightmap,
                door_zones,
                obj_id_attr,
                z_floor_offset,
            );
        }
        if style != WindowFrameStyle::None {
            let max_frame_z = (min_rim_h - 0.04).max(head_z + 0.15);
            emit_window_frame(
                out,
                ws.left_pos,
                ws.right_pos,
                sill_z,
                head_z,
                max_frame_z,
                wall_t,
                style,
                shape,
                ws.window_id,
                obj_id_attr,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_window_spandrel(
    out: &mut WallMesh,
    left_pos: Vec2,
    right_pos: Vec2,
    sill_z: f32,
    head_z: f32,
    min_rim_h: f32,
    wall_full_h: f32,
    wall_t: f32,
    shape: WindowShape,
    texture: &TextureConfig,
    heightmap: Option<&Heightmap>,
    door_zones: &[DoorExclusionZone],
    obj_id: f32,
    z_floor_offset: f32,
) {
    if shape == WindowShape::Square {
        return;
    }
    let delta = right_pos - left_pos;
    let span = delta.length();
    if span < 2.0 {
        return;
    }
    let half_w = 0.5 * span;
    let forward2 = delta / span;
    let perp2 = Vec2::new(-forward2.y, forward2.x);
    let mid2 = 0.5 * (left_pos + right_pos);

    let (spring_z, _arch_rise) = window_arch_params(shape, span, sill_z, head_z);
    let z_top = (head_z + 0.55)
        .min(min_rim_h - 0.12)
        .max(head_z + 0.25);
    let half_t = (wall_t * 0.5 - 0.05).max(0.18);
    let ext = 0.45_f32;

    let step_mm = texture.mesh_step_mm.clamp(0.2, 12.0);
    let tile_mm = (texture.tile_size_in * 25.4).max(2.0);
    let relief_mm = texture.relief_depth_mm.max(0.0);
    let has_base_hm = heightmap.is_some() && relief_mm > 0.01;
    let has_surface_relief = has_base_hm || texture.has_grime_effect(has_base_hm);

    let half_segs = match shape {
        WindowShape::Triangular => {
            if has_surface_relief {
                ((half_w / step_mm).ceil() as usize).clamp(4, 32)
            } else {
                4
            }
        }
        WindowShape::PointedArch | WindowShape::RoundArch => {
            if has_surface_relief {
                ((half_w / step_mm).ceil() as usize).clamp(10, 32)
            } else {
                10
            }
        }
        WindowShape::Square => return,
    };

    let mut s_vals: Vec<f32> = Vec::with_capacity(2 * half_segs + 3);
    let mut z_bots: Vec<f32> = Vec::with_capacity(2 * half_segs + 3);
    s_vals.push(-half_w - ext);
    z_bots.push(spring_z);
    for k in 0..=(2 * half_segs) {
        let frac_s = k as f32 / (2 * half_segs) as f32;
        let s = if k == half_segs {
            0.0
        } else {
            -half_w + frac_s * span
        };
        s_vals.push(s);
        z_bots.push(window_opening_z(shape, s, half_w, sill_z, head_z));
    }
    s_vals.push(half_w + ext);
    z_bots.push(spring_z);

    let m = s_vals.len();
    let nz = if has_surface_relief {
        (((z_top - spring_z) / step_mm).ceil() as usize).clamp(2, 120)
    } else {
        1
    };
    let rows = nz + 1;

    let mut front = vec![Vec3::ZERO; rows * m];
    let mut back = vec![Vec3::ZERO; rows * m];
    let max_inward = (wall_t * 0.22).min(1.25).min(half_t - 0.12).max(0.0);
    let s_min = s_vals[0];
    let s_max = s_vals[m - 1];

    for j in 0..rows {
        let frac_z = j as f32 / nz as f32;
        for i in 0..m {
            let z_bot = z_bots[i];
            let h_col = (z_top - z_bot).max(0.20);
            let z = z_bot + h_col * frac_z;
            let base_xy = mid2 + forward2 * s_vals[i];

            let (disp_f, disp_b) = if has_surface_relief && j > 0 && j < nz && i > 0 && i < m - 1 {
                let border = 1.2_f32.min(h_col * 0.25);
                let taper_z =
                    smoothstep(0.0, border, z - z_bot) * smoothstep(0.0, border, z_top - z);
                let dist_end = (s_vals[i] - s_min).min(s_max - s_vals[i]);
                let taper_s = smoothstep(0.0, 1.2, dist_end);
                let edge_taper = taper_z * taper_s;
                let xy_f = base_xy + perp2 * half_t;
                let xy_b = base_xy - perp2 * half_t;
                let frac_world = (z / wall_full_h.max(1.0)).clamp(0.0, 1.0);
                let v_coord = 1.0 - (z / tile_mm);

                let eval_side = |xy: Vec2, u_coord: f32| -> f32 {
                    let mask = edge_taper * door_suppression_mask(door_zones, xy, z + z_floor_offset);
                    if mask <= 0.0 {
                        return 0.0;
                    }
                    let world_pos = Vec3::new(xy.x, xy.y, z + z_floor_offset);
                    let grime = sample_grime_layer(world_pos, frac_world, texture);
                    let base_disp = match heightmap {
                        Some(hm) if has_base_hm => {
                            hm.sample_tiled(u_coord + grime.uv_warp.x, v_coord + grime.uv_warp.y)
                                * relief_mm
                                * grime.base_scale
                        }
                        _ => 0.0,
                    };
                    (base_disp + grime.offset_mm).max(-max_inward) * mask
                };

                let u_f = (s_vals[i] - s_min) / tile_mm;
                let u_b = (s_max - s_vals[i]) / tile_mm;
                (eval_side(xy_f, u_f), eval_side(xy_b, u_b))
            } else {
                (0.0, 0.0)
            };

            let xy_f = base_xy + perp2 * (half_t + disp_f).max(0.12);
            let xy_b = base_xy - perp2 * (half_t + disp_b).max(0.12);
            front[j * m + i] = Vec3::new(xy_f.x, xy_f.y, z);
            back[j * m + i] = Vec3::new(xy_b.x, xy_b.y, z);
        }
    }

    let push_flat_quad = |out: &mut WallMesh, p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3| {
        let mut n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        if n.length_squared() < 0.25 {
            n = (p2 - p0).cross(p3 - p0).normalize_or_zero();
        }
        let n_arr = if n.length_squared() < 0.25 {
            [0.0, 0.0, 1.0]
        } else {
            n.to_array()
        };
        let base = out.vertices.len() as u32;
        for p in [p0, p1, p2, p3] {
            out.vertices.push(MeshVertex {
                position: p.to_array(),
                normal: n_arr,
                material_id: 0.0,
                object_id: obj_id,
            });
        }
        out.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    // 1. Front face (+perp) and Back face (-perp)
    if has_surface_relief {
        let mut emit_smooth_face = |pts: &[Vec3], flip_winding: bool| {
            let mut accum_n = vec![Vec3::ZERO; rows * m];
            let base_v = out.vertices.len() as u32;
            for j in 0..nz {
                for i in 0..m - 1 {
                    let i00 = j * m + i;
                    let i10 = j * m + (i + 1);
                    let i11 = (j + 1) * m + (i + 1);
                    let i01 = (j + 1) * m + i;
                    let (t1, t2) = if !flip_winding {
                        ([i00, i01, i11], [i00, i11, i10])
                    } else {
                        ([i00, i10, i11], [i00, i11, i01])
                    };
                    let n1 = (pts[t1[1]] - pts[t1[0]]).cross(pts[t1[2]] - pts[t1[0]]);
                    for &idx in &t1 {
                        accum_n[idx] += n1;
                        out.indices.push(base_v + idx as u32);
                    }
                    let n2 = (pts[t2[1]] - pts[t2[0]]).cross(pts[t2[2]] - pts[t2[0]]);
                    for &idx in &t2 {
                        accum_n[idx] += n2;
                        out.indices.push(base_v + idx as u32);
                    }
                }
            }
            let fallback = if !flip_winding {
                Vec3::new(perp2.x, perp2.y, 0.0)
            } else {
                Vec3::new(-perp2.x, -perp2.y, 0.0)
            };
            for idx in 0..(rows * m) {
                let mut n = accum_n[idx].normalize_or_zero();
                if n.length_squared() < 0.25 {
                    n = fallback;
                }
                out.vertices.push(MeshVertex {
                    position: pts[idx].to_array(),
                    normal: n.to_array(),
                    material_id: 0.0,
                    object_id: obj_id,
                });
            }
        };
        emit_smooth_face(&front, false);
        emit_smooth_face(&back, true);
    } else {
        for j in 0..nz {
            for i in 0..m - 1 {
                let i00 = j * m + i;
                let i10 = j * m + (i + 1);
                let i11 = (j + 1) * m + (i + 1);
                let i01 = (j + 1) * m + i;
                push_flat_quad(out, front[i00], front[i01], front[i11], front[i10]);
                push_flat_quad(out, back[i00], back[i10], back[i11], back[i01]);
            }
        }
    }

    // 2. Top strip (j = nz) & bottom arch/gable soffit (j = 0)
    for i in 0..m - 1 {
        let it0 = nz * m + i;
        let it1 = nz * m + (i + 1);
        push_flat_quad(out, front[it1], front[it0], back[it0], back[it1]);

        let ib0 = i;
        let ib1 = i + 1;
        push_flat_quad(out, front[ib0], front[ib1], back[ib1], back[ib0]);
    }

    // 3. Left end (i = 0) & right end (i = m - 1)
    for j in 0..nz {
        let l0 = j * m;
        let l1 = (j + 1) * m;
        push_flat_quad(out, front[l1], front[l0], back[l0], back[l1]);

        let r0 = j * m + (m - 1);
        let r1 = (j + 1) * m + (m - 1);
        push_flat_quad(out, front[r0], front[r1], back[r1], back[r0]);
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn emit_window_frame(
    out: &mut WallMesh,
    left_pos: Vec2,
    right_pos: Vec2,
    sill_z: f32,
    head_z: f32,
    max_top_z: f32,
    wall_t: f32,
    style: WindowFrameStyle,
    shape: WindowShape,
    _window_id: u64,
    obj_id: f32,
) {
    let delta = right_pos - left_pos;
    let span = delta.length();
    if span < 2.0 {
        return;
    }
    let forward2 = delta / span;
    let perp2 = Vec2::new(-forward2.y, forward2.x);
    let forward = Vec3::new(forward2.x, forward2.y, 0.0);
    let u_axis = Vec3::new(-forward2.y, forward2.x, 0.0);
    let v_axis = Vec3::Z;
    let mid = Vec3::new(
        0.5 * (left_pos.x + right_pos.x),
        0.5 * (left_pos.y + right_pos.y),
        0.0,
    );
    let mid2 = 0.5 * (left_pos + right_pos);

    let (trim_w, frame_hd) = window_frame_dims(wall_t);
    let frame_mat = match style {
        WindowFrameStyle::WoodenFrame | WindowFrameStyle::WoodenMullions => 2.0,
        _ => 3.0,
    };

    let make_h_ring = |s: f32, z_bot: f32, z_top: f32, hd: f32, bev: f32| -> Vec<Vec3> {
        let base = mid + forward * s;
        let cz = 0.5 * (z_bot + z_top);
        let hz = (0.5 * (z_top - z_bot)).max(0.35);
        let cu = bev.min(hd * 0.40);
        let cv = bev.min(hz * 0.40);
        let profile = [
            (hd - cu, -hz),
            (hd, -hz + cv),
            (hd, hz - cv),
            (hd - cu, hz),
            (-hd + cu, hz),
            (-hd, hz - cv),
            (-hd, -hz + cv),
            (-hd + cu, -hz),
        ];
        profile
            .iter()
            .map(|&(u, v)| base + u_axis * u + v_axis * (cz + v))
            .collect()
    };

    let emit_h_bar = |out: &mut WallMesh, s0: f32, s1: f32, z_bot: f32, z_top: f32, hd: f32, mat: f32| {
        let rings = vec![
            make_h_ring(s0, z_bot, z_top, hd, 0.45),
            make_h_ring(s1, z_bot, z_top, hd, 0.45),
        ];
        emit_closed_tube(out, &rings, mat, obj_id, false);
    };

    let emit_v_post = |out: &mut WallMesh, s_c: f32, z0: f32, z1: f32, hw: f32, hd: f32, mat: f32| {
        let c = mid2 + forward2 * s_c;
        let ch = (hw.min(hd) * 0.25).clamp(0.25, 0.9);
        let z_lo = z0;
        let z_hi = z1.max(z0 + 0.8);
        let r2d = [
            (z_lo, chamfered_rect_2d(c, forward2, perp2, hw, hd, ch)),
            (z_hi, chamfered_rect_2d(c, forward2, perp2, hw, hd, ch)),
        ];
        emit_closed_tube(out, &rings_2d_to_3d(&r2d), mat, obj_id, false);
    };

    // 1. Projecting bottom sill
    let sill_zb = (sill_z - trim_w * 0.85).max(0.2);
    let sill_zt = (sill_z + trim_w * 0.45).max(sill_zb + 1.0);
    emit_h_bar(
        out,
        -0.5 * span - trim_w * 1.45,
        0.5 * span + trim_w * 1.45,
        sill_zb,
        sill_zt,
        frame_hd * 1.18,
        frame_mat,
    );

    // 2. Top header lintel or arched/gabled trim & 3. Vertical jamb trims
    let (spring_z, _arch_rise) = window_arch_params(shape, span, sill_z, head_z);
    let jamb_hw = trim_w * 0.65;
    let jamb_s = (0.5 * span - trim_w * 0.35).max(jamb_hw);
    let jamb_z0 = sill_z + trim_w * 0.25;

    match shape {
        WindowShape::Square => {
            let head_zt = (head_z + trim_w * 0.90).min(max_top_z).max(head_z + 0.35);
            let head_zb = (head_z - trim_w * 0.45).min(head_zt - 0.8).max(sill_z + 0.5);
            emit_h_bar(
                out,
                -0.5 * span - trim_w * 1.35,
                0.5 * span + trim_w * 1.35,
                head_zb,
                head_zt,
                frame_hd * 1.10,
                frame_mat,
            );

            let jamb_z1 = (head_z - trim_w * 0.25).min(head_zb + 0.2).max(jamb_z0 + 1.0);
            emit_v_post(out, -jamb_s, jamb_z0, jamb_z1, jamb_hw, frame_hd, frame_mat);
            emit_v_post(out, jamb_s, jamb_z0, jamb_z1, jamb_hw, frame_hd, frame_mat);
        }
        WindowShape::PointedArch | WindowShape::RoundArch | WindowShape::Triangular => {
            if spring_z - jamb_z0 >= 1.0 {
                let jamb_z1 = spring_z + 0.05;
                emit_v_post(out, -jamb_s, jamb_z0, jamb_z1, jamb_hw, frame_hd, frame_mat);
                emit_v_post(out, jamb_s, jamb_z0, jamb_z1, jamb_hw, frame_hd, frame_mat);
            }

            let hd_arch = frame_hd * 1.08;
            let hz_rad = trim_w * 0.65;
            let rad_off = trim_w * 0.30;
            let half_n: usize = match shape {
                WindowShape::Triangular => 2,
                _ => 8,
            };
            let n_pts = 2 * half_n + 1;
            let mut arch_s = Vec::with_capacity(n_pts);
            let mut arch_z = Vec::with_capacity(n_pts);
            for k in 0..n_pts {
                let frac = k as f32 / (2 * half_n) as f32;
                let s = if k == half_n {
                    0.0
                } else {
                    -0.5 * span + frac * span
                };
                arch_s.push(s);
                arch_z.push(window_opening_z(shape, s, 0.5 * span, sill_z, head_z));
            }

            let build_arch_ring = |center: Vec3, n_out: Vec3, hz_k: f32| -> Vec<Vec3> {
                let bev = 0.45_f32;
                let cu = bev.min(hd_arch * 0.40);
                let cv = bev.min(hz_k * 0.40);
                let profile = [
                    (hd_arch - cu, -hz_k),
                    (hd_arch, -hz_k + cv),
                    (hd_arch, hz_k - cv),
                    (hd_arch - cu, hz_k),
                    (-hd_arch + cu, hz_k),
                    (-hd_arch, hz_k - cv),
                    (-hd_arch, -hz_k + cv),
                    (-hd_arch + cu, -hz_k),
                ];
                profile
                    .iter()
                    .map(|&(u, v)| center + u_axis * u + n_out * v)
                    .collect()
            };

            let mut arch_rings: Vec<Vec<Vec3>> = Vec::with_capacity(n_pts);
            for k in 0..n_pts {
                let (ds, dz) = if k == 0 {
                    (arch_s[1] - arch_s[0], arch_z[1] - arch_z[0])
                } else if k == n_pts - 1 {
                    (arch_s[k] - arch_s[k - 1], arch_z[k] - arch_z[k - 1])
                } else {
                    (arch_s[k + 1] - arch_s[k - 1], arch_z[k + 1] - arch_z[k - 1])
                };
                let t_len = (ds * ds + dz * dz).sqrt().max(1e-4);
                let t_s = ds / t_len;
                let t_z = dz / t_len;

                let (center_k, n_out_k, hz_k) = if shape == WindowShape::Triangular && k == 0 {
                    let ds_l = arch_s[1] - arch_s[0];
                    let dz_l = arch_z[1] - arch_z[0];
                    let len_l = (ds_l * ds_l + dz_l * dz_l).sqrt().max(1e-4);
                    let sin_a = (dz_l / len_l).abs().max(0.55);
                    let n_out = -forward;
                    let hz_k = (hz_rad / sin_a).min(hz_rad * 1.65);
                    let center = mid
                        + forward * arch_s[0]
                        + Vec3::Z * (sill_z + trim_w * 0.25)
                        + n_out * (rad_off / sin_a).min(rad_off * 1.65);
                    (center, n_out, hz_k)
                } else if shape == WindowShape::Triangular && k == n_pts - 1 {
                    let ds_r = arch_s[k] - arch_s[k - 1];
                    let dz_r = arch_z[k] - arch_z[k - 1];
                    let len_r = (ds_r * ds_r + dz_r * dz_r).sqrt().max(1e-4);
                    let sin_a = (dz_r / len_r).abs().max(0.55);
                    let n_out = forward;
                    let hz_k = (hz_rad / sin_a).min(hz_rad * 1.65);
                    let center = mid
                        + forward * arch_s[k]
                        + Vec3::Z * (sill_z + trim_w * 0.25)
                        + n_out * (rad_off / sin_a).min(rad_off * 1.65);
                    (center, n_out, hz_k)
                } else if k == half_n
                    && matches!(shape, WindowShape::PointedArch | WindowShape::Triangular)
                {
                    let ds_l = arch_s[half_n] - arch_s[half_n - 1];
                    let dz_l = arch_z[half_n] - arch_z[half_n - 1];
                    let len_l = (ds_l * ds_l + dz_l * dz_l).sqrt().max(1e-4);
                    let cos_a = (ds_l / len_l).abs().max(0.55);
                    let hz_k = hz_rad / cos_a;
                    let center = mid + Vec3::Z * (head_z + rad_off / cos_a);
                    (center, Vec3::Z, hz_k)
                } else {
                    let n_out = (-t_z * forward + t_s * Vec3::Z).normalize_or_zero();
                    let center =
                        mid + forward * arch_s[k] + Vec3::Z * arch_z[k] + n_out * rad_off;
                    (center, n_out, hz_rad)
                };

                let mut clamped_center = center_k;
                let mut clamped_hz = hz_k;
                let nz_abs = n_out_k.z.abs();
                if clamped_center.z + nz_abs * clamped_hz > max_top_z {
                    let bot_z = clamped_center.z - nz_abs * clamped_hz;
                    clamped_hz = clamped_hz
                        .min(((max_top_z - bot_z) * 0.5).max(0.28));
                    clamped_center.z = (max_top_z - nz_abs * clamped_hz).max(sill_z + 0.35);
                }
                arch_rings.push(build_arch_ring(clamped_center, n_out_k, clamped_hz));
            }
            emit_closed_tube(out, &arch_rings, frame_mat, obj_id, false);

            // Proud stone keystone on stone/dungeon arched windows
            if matches!(style, WindowFrameStyle::StoneFrame | WindowFrameStyle::DungeonBars)
                && matches!(shape, WindowShape::PointedArch | WindowShape::RoundArch)
            {
                let key_hw = trim_w * 0.65;
                let key_z1 = (head_z + rad_off + trim_w * 0.75).min(max_top_z);
                let key_z0 = (key_z1 - trim_w * 1.50).max(sill_z + 0.5);
                if key_z1 - key_z0 >= 0.7 {
                    emit_v_post(out, 0.0, key_z0, key_z1, key_hw, frame_hd * 1.22, frame_mat);
                }
            }
        }
    }

    // 4. Optional mullions or iron bars inside the window opening
    match style {
        WindowFrameStyle::WoodenMullions => {
            let m_z0 = sill_z + trim_w * 0.20;
            let m_z1 = (head_z - trim_w * 0.10).max(m_z0 + 1.0);
            if m_z1 - m_z0 > trim_w * 1.2 {
                let hw_m = (wall_t * 0.14).clamp(0.75, 1.4);
                let hd_m = (wall_t * 0.30).max(1.2);
                emit_v_post(out, 0.0, m_z0, m_z1, hw_m, hd_m, 2.0);
            }
            let (z_mid, half_transom) = match shape {
                WindowShape::Square => (0.5 * (sill_z + head_z), 0.5 * span - trim_w * 0.20),
                WindowShape::PointedArch | WindowShape::RoundArch => {
                    (spring_z, 0.5 * span - trim_w * 0.20)
                }
                WindowShape::Triangular => {
                    let zm = sill_z + 0.36 * (head_z - sill_z);
                    let hs = 0.5 * span * (1.0 - 0.36) - trim_w * 0.25;
                    (zm, hs)
                }
            };
            if half_transom > 1.2 && span > trim_w * 2.0 {
                let hz_t = (wall_t * 0.13).clamp(0.70, 1.3);
                // Strictly narrower hd than vertical mullion so their cross has zero coincident edges
                let hd_t = (wall_t * 0.20).max(0.8);
                emit_h_bar(
                    out,
                    -half_transom,
                    half_transom,
                    z_mid - hz_t,
                    z_mid + hz_t,
                    hd_t,
                    2.0,
                );
            }
        }
        WindowFrameStyle::DungeonBars => {
            let bar_count = ((span / 7.0).round() as usize).clamp(2, 6);
            let inner_span = (span - trim_w * 1.4).max(2.0);
            let r_bar = (wall_t * 0.12).clamp(0.65, 1.25);
            let b_z0 = sill_z + trim_w * 0.20;
            for k in 0..bar_count {
                let f = (k as f32 + 1.0) / (bar_count as f32 + 1.0);
                let s_c = -0.5 * inner_span + inner_span * f;
                let b_z1 = window_opening_z(shape, s_c, 0.5 * span, sill_z, head_z) - trim_w * 0.10;
                if b_z1 - b_z0 >= 1.5 {
                    emit_v_post(out, s_c, b_z0, b_z1, r_bar, r_bar, 4.0);
                }
            }
        }
        WindowFrameStyle::None | WindowFrameStyle::WoodenFrame | WindowFrameStyle::StoneFrame => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn append_door_headers(
    out: &mut WallMesh,
    obj: &VectorObject,
    scene: &SceneConfig,
    heightmap: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    true_top_cfg: (TopStyle, f32, f32, f32, f32),
    top_cfg: (TopStyle, f32, f32, f32, f32),
    door_zones: &[DoorExclusionZone],
    top_pin_holes: &[ResolvedPinHole],
    z_floor_offset: f32,
) {
    let wall_full_h = obj.effective_height_mm(scene).max(4.0);
    let wall_t = obj.effective_thickness_mm(scene).max(1.0);
    let spans = build_door_spans_with_thickness(obj, &scene.grid, wall_t);
    if spans.is_empty() {
        return;
    }
    let (top_style, jagged_amp_mm, jagged_freq, _dome_h, _dome_r) = top_cfg;
    let header_top_pins: &[ResolvedPinHole] = if true_top_cfg.0 == TopStyle::Flat {
        top_pin_holes
    } else {
        &[]
    };
    let obj_seed = (obj.id as u32).wrapping_mul(2_654_435_761);

    for ds in spans {
        let door = &obj.doors[ds.door_idx];
        let min_rim_h = ds
            .footprint
            .outer_ccw
            .iter()
            .map(|&p| {
                effective_rim_height(
                    p,
                    wall_full_h,
                    top_style,
                    jagged_amp_mm,
                    jagged_freq,
                    obj_seed,
                )
            })
            .fold(wall_full_h, f32::min);
        let door_top_z = door_opening_top_z(door.height_pct, min_rim_h);
        if min_rim_h - door_top_z >= 1.2 {
            let z_top_header = (wall_full_h - 0.03).max(door_top_z + 0.8);
            append_footprint_mesh(
                out,
                &ds.footprint,
                obj,
                wall_t,
                top_cfg,
                eff_tex,
                heightmap,
                door_zones,
                header_top_pins,
                &[],
                door_top_z,
                z_top_header,
                wall_full_h,
                top_style,
                eff_tex.texture_top,
                z_floor_offset,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_door_frames(
    out: &mut WallMesh,
    obj: &VectorObject,
    scene: &SceneConfig,
    global_hm: Option<&Heightmap>,
    wall_hm_cache: &mut HashMap<(PresetTexture, i32, bool, u32), Heightmap>,
    eff_tex: &TextureConfig,
    z_floor_offset: f32,
) {
    let jambs = compute_door_jambs_mm(obj, &scene.grid);
    if jambs.is_empty() {
        return;
    }

    let base_height_mm = obj.effective_height_mm(scene).max(4.0);
    let wall_t = obj.effective_thickness_mm(scene).max(1.0);
    let (top_style, jagged_amp_mm, jagged_freq, _dome_h, _dome_r) =
        obj.effective_top_config(scene);
    let obj_seed = (obj.id as u32).wrapping_mul(2_654_435_761);
    let obj_id_attr = obj.id as f32;
    let relief_mm = scene.wall.detail_relief_mm.clamp(0.0, 3.0);
    let step_mm = eff_tex.mesh_step_mm.clamp(0.85, 8.0);

    let (half_w, half_d) = door_frame_half_dims(wall_t);

    for (door_idx, jamb) in jambs {
        let door = &obj.doors[door_idx];
        let style = obj.effective_door_frame(door, scene);
        if style == DoorFrameStyle::None {
            continue;
        }
        let tex_mode = obj.effective_door_texture(door, scene);
        let detail_hm = resolve_detail_heightmap(
            tex_mode,
            eff_tex,
            &scene.texture,
            global_hm,
            wall_hm_cache,
        );
        let apply_grime = tex_mode == DetailTextureMode::MatchWall
            && eff_tex.grime_enabled
            && eff_tex.grime_depth_mm > 0.01;
        let include_lintel = obj.effective_door_lintel(door, scene);
        let mat_id = match style {
            DoorFrameStyle::WoodenPillars => 2.0,
            _ => 3.0,
        };

        let center_a = jamb.left_pos + jamb.left_into_wall * (half_w * 0.72);
        let center_b = jamb.right_pos + jamb.right_into_wall * (half_w * 0.72);

        let ha_raw = effective_rim_height(
            center_a,
            base_height_mm,
            top_style,
            jagged_amp_mm,
            jagged_freq,
            obj_seed,
        );
        let hb_raw = effective_rim_height(
            center_b,
            base_height_mm,
            top_style,
            jagged_amp_mm,
            jagged_freq,
            obj_seed,
        );
        let max_rim_a = (ha_raw - 0.05).max(2.5);
        let max_rim_b = (hb_raw - 0.05).max(2.5);
        let max_rim_min = max_rim_a.min(max_rim_b);
        let door_top_z = door_opening_top_z(door.height_pct, max_rim_min);
        let (h_a, h_b) = if include_lintel {
            let h = door_top_z.min(max_rim_min);
            (h, h)
        } else {
            (door_top_z.min(max_rim_a), door_top_z.min(max_rim_b))
        };

        let door_seed_base = (jamb.door_id as u32).wrapping_mul(2_246_822_519);
        emit_door_pillar(
            out,
            center_a,
            jamb.left_into_wall,
            h_a,
            wall_t,
            half_w,
            half_d,
            style,
            door_seed_base ^ 0xA5A5_1357,
            mat_id,
            obj_id_attr,
            detail_hm,
            eff_tex,
            apply_grime,
            relief_mm,
            step_mm,
            z_floor_offset,
        );
        emit_door_pillar(
            out,
            center_b,
            jamb.right_into_wall,
            h_b,
            wall_t,
            half_w,
            half_d,
            style,
            door_seed_base ^ 0x5A5A_2468,
            mat_id,
            obj_id_attr,
            detail_hm,
            eff_tex,
            apply_grime,
            relief_mm,
            step_mm,
            z_floor_offset,
        );

        if include_lintel && center_b.distance(center_a) > 2.0 {
            emit_door_lintel(
                out,
                center_a,
                center_b,
                h_a,
                max_rim_min,
                half_w,
                half_d,
                style,
                door_seed_base ^ 0x9E37_79B9,
                mat_id,
                obj_id_attr,
                detail_hm,
                eff_tex,
                apply_grime,
                relief_mm,
                step_mm,
                z_floor_offset,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_door_pillar(
    out: &mut WallMesh,
    center: Vec2,
    along_raw: Vec2,
    height_mm: f32,
    wall_t: f32,
    half_w: f32,
    half_d: f32,
    style: DoorFrameStyle,
    seed: u32,
    material_id: f32,
    obj_id: f32,
    hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    apply_grime: bool,
    relief_mm: f32,
    step_mm: f32,
    z_floor_offset: f32,
) {
    let along = along_raw.normalize_or(Vec2::X);
    let perp = Vec2::new(-along.y, along.x);
    let ch = (half_w.min(half_d) * 0.24).clamp(0.4, 1.4);
    let h = height_mm.max(2.5);

    let rings_2d: Vec<(f32, Vec<Vec2>)> = match style {
        DoorFrameStyle::None => return,
        DoorFrameStyle::WoodenPillars => {
            let z0 = 0.0_f32;
            let z1 = (h * 0.10).clamp(0.25, 4.8);
            let z2 = z1 + (h * 0.03).clamp(0.12, 0.8);
            let z6 = h;
            let z5 = z6 - (h * 0.03).clamp(0.12, 0.6);
            let z4 = z5 - (h * 0.09).clamp(0.25, 3.6);
            let z3 = z4 - (h * 0.03).clamp(0.12, 0.8);
            vec![
                (z0, chamfered_rect_2d(center, along, perp, half_w * 1.18, half_d * 1.18, ch)),
                (z1, chamfered_rect_2d(center, along, perp, half_w * 1.18, half_d * 1.18, ch)),
                (z2, chamfered_rect_2d(center, along, perp, half_w, half_d, ch)),
                (z3, chamfered_rect_2d(center, along, perp, half_w * 0.98, half_d * 0.98, ch)),
                (z4, chamfered_rect_2d(center, along, perp, half_w * 1.16, half_d * 1.16, ch)),
                (z5, chamfered_rect_2d(center, along, perp, half_w * 1.16, half_d * 1.16, ch)),
                (z6, chamfered_rect_2d(center, along, perp, half_w * 1.04, half_d * 1.04, ch)),
            ]
        }
        DoorFrameStyle::StoneColumns => {
            let z0 = 0.0_f32;
            let z1 = (h * 0.09).clamp(0.22, 4.2);
            let z2 = z1 + (h * 0.02).clamp(0.10, 0.35);
            let z3 = z2 + (h * 0.035).clamp(0.12, 1.6);
            let z4 = z3 + (h * 0.03).clamp(0.12, 1.3);
            let z9 = h;
            let z8 = z9 - (h * 0.025).clamp(0.10, 0.55);
            let z7 = z8 - (h * 0.07).clamp(0.20, 2.2);
            let z6 = z7 - (h * 0.02).clamp(0.10, 0.35);
            let z5 = z6 - (h * 0.05).clamp(0.15, 2.0);
            let r_base = half_w.max(half_d * 0.92).max((wall_t * 0.5 + 0.45) / 0.78);
            vec![
                (z0, square_16_2d(center, along, perp, half_w * 1.16, half_d * 1.16)),
                (z1, square_16_2d(center, along, perp, half_w * 1.16, half_d * 1.16)),
                (z2, fluted_circle_16_2d(center, along, perp, r_base * 1.08, r_base * 1.08)),
                (z3, fluted_circle_16_2d(center, along, perp, r_base * 0.98, r_base * 0.98)),
                (z4, fluted_circle_16_2d(center, along, perp, r_base * 0.94, r_base * 0.85)),
                (z5, fluted_circle_16_2d(center, along, perp, r_base * 0.86, r_base * 0.78)),
                (z6, fluted_circle_16_2d(center, along, perp, r_base * 1.05, r_base * 1.05)),
                (z7, square_16_2d(center, along, perp, half_w * 1.18, half_d * 1.18)),
                (z8, square_16_2d(center, along, perp, half_w * 1.18, half_d * 1.18)),
                (z9, square_16_2d(center, along, perp, half_w * 1.06, half_d * 1.06)),
            ]
        }
        DoorFrameStyle::StonePilasters => {
            let z0 = 0.0_f32;
            let z_plinth = (h * 0.10).clamp(0.25, 4.8);
            let z_crown = h;
            let z_cap = z_crown - (h * 0.025).clamp(0.10, 0.55);
            let z_neck = z_cap - (h * 0.07).clamp(0.25, 3.0);
            let z_shaft_top = z_neck - (h * 0.02).clamp(0.10, 0.28);
            let span = z_shaft_top - z_plinth;
            let mut v = vec![
                (z0, chamfered_rect_2d(center, along, perp, half_w * 1.18, half_d * 1.18, ch)),
                (
                    z_plinth,
                    chamfered_rect_2d(center, along, perp, half_w * 1.18, half_d * 1.18, ch),
                ),
            ];
            if span >= 6.0 {
                let courses = 5usize;
                let step = span / courses as f32;
                let dz_bev = (step * 0.14).clamp(0.18, 0.45);
                for c in 0..courses {
                    let za = z_plinth + step * c as f32;
                    let zb = z_plinth + step * (c + 1) as f32;
                    let s = if c % 2 == 0 { 1.05 } else { 0.93 };
                    v.push((
                        za + dz_bev,
                        chamfered_rect_2d(center, along, perp, half_w * s, half_d * s, ch * 0.85),
                    ));
                    v.push((
                        zb - dz_bev,
                        chamfered_rect_2d(center, along, perp, half_w * s, half_d * s, ch * 0.85),
                    ));
                    if c + 1 < courses {
                        v.push((
                            zb,
                            chamfered_rect_2d(
                                center,
                                along,
                                perp,
                                half_w * 0.87,
                                half_d * 0.87,
                                ch * 0.75,
                            ),
                        ));
                    }
                }
            } else {
                v.push((
                    z_plinth + (span * 0.18).max(0.10),
                    chamfered_rect_2d(center, along, perp, half_w, half_d, ch),
                ));
                v.push((
                    z_shaft_top - (span * 0.18).max(0.10),
                    chamfered_rect_2d(center, along, perp, half_w * 0.96, half_d * 0.96, ch),
                ));
            }
            v.push((
                z_neck,
                chamfered_rect_2d(center, along, perp, half_w * 1.18, half_d * 1.18, ch),
            ));
            v.push((
                z_cap,
                chamfered_rect_2d(center, along, perp, half_w * 1.18, half_d * 1.18, ch),
            ));
            v.push((
                z_crown,
                chamfered_rect_2d(center, along, perp, half_w * 1.05, half_d * 1.05, ch),
            ));
            v
        }
        DoorFrameStyle::CavePillars => {
            let steps = 7usize;
            let top_z = h;
            let min_hd = wall_t * 0.5 + 0.45;
            (0..=steps)
                .map(|k| {
                    let frac = k as f32 / steps as f32;
                    let z = frac * top_z;
                    let taper = 1.24 - 0.32 * frac + 0.06 * (frac * std::f32::consts::PI).sin();
                    (
                        z,
                        rough_stone_10_2d(
                            center,
                            along,
                            perp,
                            half_w * taper,
                            (half_d * taper).max(min_hd / 0.80),
                            z,
                            seed,
                        ),
                    )
                })
                .collect()
        }
    };

    let rings_3d = rings_2d_to_3d(&rings_2d);
    emit_textured_closed_tube(
        out,
        &rings_3d,
        material_id,
        obj_id,
        false,
        hm,
        eff_tex,
        apply_grime,
        relief_mm,
        step_mm,
        z_floor_offset,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_door_lintel(
    out: &mut WallMesh,
    center_a: Vec2,
    center_b: Vec2,
    h_mm: f32,
    max_top_z: f32,
    half_w: f32,
    half_d: f32,
    style: DoorFrameStyle,
    seed: u32,
    material_id: f32,
    obj_id: f32,
    hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    apply_grime: bool,
    relief_mm: f32,
    step_mm: f32,
    z_floor_offset: f32,
) {
    let delta = center_b - center_a;
    let span_cc = delta.length();
    if span_cc < 2.0 {
        return;
    }
    let forward2 = delta / span_cc;
    let forward = Vec3::new(forward2.x, forward2.y, 0.0);
    let u_axis = Vec3::new(-forward2.y, forward2.x, 0.0);
    let v_axis = Vec3::Z;
    let mid = Vec3::new(
        0.5 * (center_a.x + center_b.x),
        0.5 * (center_a.y + center_b.y),
        0.0,
    );

    let make_ring = |s: f32, z_bot: f32, z_top: f32, hd: f32, bev_u: f32| -> Vec<Vec3> {
        let base = mid + forward * s;
        let cz = 0.5 * (z_bot + z_top);
        let hz = (0.5 * (z_top - z_bot)).max(0.5);
        let cu = bev_u.min(hd * 0.42);
        let cv = bev_u.min(hz * 0.42);
        let profile = [
            (hd - cu, -hz),
            (hd, -hz + cv),
            (hd, hz - cv),
            (hd - cu, hz),
            (-hd + cu, hz),
            (-hd, hz - cv),
            (-hd, -hz + cv),
            (-hd + cu, -hz),
        ];
        profile
            .iter()
            .map(|&(u, v)| base + u_axis * u + v_axis * (cz + v))
            .collect()
    };

    let ceil_z = max_top_z.max(h_mm.min(max_top_z)).max(2.2);
    let mut rings: Vec<Vec<Vec3>> = Vec::new();
    match style {
        DoorFrameStyle::None => return,
        DoorFrameStyle::WoodenPillars => {
            let ext = half_w * 1.40;
            let s0 = -0.5 * span_cc - ext;
            let s3 = 0.5 * span_cc + ext;
            let bev = 0.6_f32.min(ext * 0.25);
            let s1 = s0 + bev;
            let s2 = s3 - bev;
            let beam_h = (h_mm * 0.16).clamp(1.6, 8.5);
            let z_top = (h_mm + 1.35).min(ceil_z);
            let z_bot = (z_top - beam_h).max(0.6).min(z_top - 1.2);
            let hd = half_d * 1.06;
            rings.push(make_ring(s0, z_bot + 0.4, z_top - 0.4, hd * 0.90, 0.5));
            rings.push(make_ring(s1, z_bot, z_top, hd, 0.65));
            rings.push(make_ring(s2, z_bot, z_top, hd, 0.65));
            rings.push(make_ring(s3, z_bot + 0.4, z_top - 0.4, hd * 0.90, 0.5));
        }
        DoorFrameStyle::StoneColumns => {
            let ext = half_w * 0.58;
            let s_min = -0.5 * span_cc - ext;
            let s_max = 0.5 * span_cc + ext;
            let stations = 10usize;
            let haunch = (h_mm * 0.22).clamp(2.2, 11.0);
            let arch_rise = (span_cc * 0.16).min(haunch * 0.58);
            let hd = half_d * 0.94;
            for k in 0..=stations {
                let f = k as f32 / stations as f32;
                let s = s_min + (s_max - s_min) * f;
                let t_arch = ((s + 0.5 * span_cc) / span_cc).clamp(0.0, 1.0);
                let curve = (t_arch * std::f32::consts::PI).sin();
                let z_top = (h_mm + 1.35 + 1.25 * curve).min(ceil_z);
                let z_bot = (h_mm - haunch + arch_rise * curve)
                    .min(z_top - 1.2)
                    .max(0.6);
                rings.push(make_ring(s, z_bot, z_top, hd, 0.65));
            }
        }
        DoorFrameStyle::StonePilasters => {
            let ext = half_w * 0.72;
            let s_min = -0.5 * span_cc - ext;
            let s_max = 0.5 * span_cc + ext;
            let haunch = (h_mm * 0.18).clamp(1.8, 8.8);
            let ks = (span_cc * 0.11).clamp(2.2, 5.5);
            let stops: [(f32, f32, f32, f32); 8] = [
                (s_min, h_mm - haunch, h_mm + 1.35, half_d * 1.02),
                (s_min + 0.5, h_mm - haunch, h_mm + 1.35, half_d * 1.02),
                (-ks - 0.4, h_mm - haunch + 0.5, h_mm + 1.35, half_d * 1.02),
                (-ks, h_mm - haunch - 0.8, h_mm + 2.85, half_d * 1.14),
                (ks, h_mm - haunch - 0.8, h_mm + 2.85, half_d * 1.14),
                (ks + 0.4, h_mm - haunch + 0.5, h_mm + 1.35, half_d * 1.02),
                (s_max - 0.5, h_mm - haunch, h_mm + 1.35, half_d * 1.02),
                (s_max, h_mm - haunch, h_mm + 1.35, half_d * 1.02),
            ];
            for &(s, zb, zt, hd) in &stops {
                let zt_c = zt.min(ceil_z);
                let zb_c = zb.min(zt_c - 1.2).max(0.6);
                rings.push(make_ring(s, zb_c, zt_c, hd, 0.7));
            }
        }
        DoorFrameStyle::CavePillars => {
            let ext = half_w * 0.62;
            let s_min = -0.5 * span_cc - ext;
            let s_max = 0.5 * span_cc + ext;
            let stations = 10usize;
            let haunch = (h_mm * 0.24).clamp(2.2, 11.5);
            let arch_rise = (span_cc * 0.14).min(haunch * 0.52);
            for k in 0..=stations {
                let f = k as f32 / stations as f32;
                let s = s_min + (s_max - s_min) * f;
                let t_arch = ((s + 0.5 * span_cc) / span_cc).clamp(0.0, 1.0);
                let curve = (t_arch * std::f32::consts::PI).sin();
                let base = mid + forward * s;
                let n1 = value_noise_3d(base.x / 10.0, base.y / 10.0, f * 3.1, seed);
                let n2 = value_noise_3d(
                    base.x / 5.5 + 7.1,
                    base.y / 5.5 - 4.3,
                    f * 5.7,
                    seed.wrapping_add(53),
                );
                let z_top = (h_mm + 1.45 + 1.4 * curve + (n2 - 0.5) * 1.8)
                    .min(ceil_z)
                    .max(1.8);
                let z_bot = (h_mm - haunch + arch_rise * curve + (n1 - 0.5) * 2.2)
                    .min(z_top - 1.4)
                    .max(0.5);
                let hd = half_d * (0.94 + 0.24 * n1);
                let mut ring = make_ring(s, z_bot, z_top, hd, 0.85);
                for (vi, pt) in ring.iter_mut().enumerate() {
                    let nv = value_noise_3d(
                        pt.x / 8.0 + vi as f32 * 1.3,
                        pt.y / 8.0,
                        pt.z / 8.0,
                        seed.wrapping_add(97),
                    );
                    *pt += u_axis * ((nv - 0.5) * 0.85) + v_axis * ((nv - 0.5) * 0.55);
                    pt.z = pt.z.clamp(0.2, ceil_z);
                }
                rings.push(ring);
            }
        }
    }

    emit_textured_closed_tube(
        out,
        &rings,
        material_id,
        obj_id,
        false,
        hm,
        eff_tex,
        apply_grime,
        relief_mm,
        step_mm,
        z_floor_offset,
    );
}

fn chamfered_rect_2d(
    center: Vec2,
    along: Vec2,
    perp: Vec2,
    hw: f32,
    hd: f32,
    ch: f32,
) -> Vec<Vec2> {
    let c = ch.min(hw * 0.45).min(hd * 0.45).max(0.05);
    let local = [
        (hw - c, -hd),
        (hw, -hd + c),
        (hw, hd - c),
        (hw - c, hd),
        (-hw + c, hd),
        (-hw, hd - c),
        (-hw, -hd + c),
        (-hw + c, -hd),
    ];
    local
        .iter()
        .map(|&(u, v)| center + along * u + perp * v)
        .collect()
}

fn square_16_2d(center: Vec2, along: Vec2, perp: Vec2, hw: f32, hd: f32) -> Vec<Vec2> {
    let n = 16usize;
    (0..n)
        .map(|k| {
            let ang = (k as f32) * (std::f32::consts::TAU / n as f32);
            let ca = ang.cos();
            let sa = ang.sin();
            let sx = if ca.abs() > 1e-6 { hw / ca.abs() } else { f32::MAX };
            let sy = if sa.abs() > 1e-6 { hd / sa.abs() } else { f32::MAX };
            let scale = sx.min(sy);
            center + along * (ca * scale) + perp * (sa * scale)
        })
        .collect()
}

fn fluted_circle_16_2d(
    center: Vec2,
    along: Vec2,
    perp: Vec2,
    r_outer: f32,
    r_flute: f32,
) -> Vec<Vec2> {
    let n = 16usize;
    (0..n)
        .map(|k| {
            let ang = (k as f32) * (std::f32::consts::TAU / n as f32);
            let r = if k % 2 == 0 { r_outer } else { r_flute };
            center + along * (ang.cos() * r) + perp * (ang.sin() * r)
        })
        .collect()
}

fn rough_stone_10_2d(
    center: Vec2,
    along: Vec2,
    perp: Vec2,
    hw: f32,
    hd: f32,
    z_mm: f32,
    seed: u32,
) -> Vec<Vec2> {
    let n = 10usize;
    (0..n)
        .map(|k| {
            let ang = (k as f32) * (std::f32::consts::TAU / n as f32);
            let nv = value_noise_3d(
                ang.cos() * 1.8 + k as f32 * 0.7,
                ang.sin() * 1.8,
                z_mm / 11.0,
                seed,
            );
            let jitter = 0.80 + 0.42 * nv;
            center + along * (ang.cos() * hw * jitter) + perp * (ang.sin() * hd * jitter)
        })
        .collect()
}

fn rings_2d_to_3d(rings_2d: &[(f32, Vec<Vec2>)]) -> Vec<Vec<Vec3>> {
    rings_2d
        .iter()
        .map(|(z, pts)| pts.iter().map(|&p| Vec3::new(p.x, p.y, *z)).collect())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn emit_textured_closed_tube(
    out: &mut WallMesh,
    rings: &[Vec<Vec3>],
    material_id: f32,
    obj_id: f32,
    smooth_sides: bool,
    hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    apply_grime: bool,
    relief_mm: f32,
    step_mm: f32,
    z_floor_offset: f32,
) {
    if (hm.is_none() && !apply_grime) || relief_mm <= 0.01 || rings.len() < 2 {
        emit_closed_tube(out, rings, material_id, obj_id, smooth_sides);
        return;
    }
    let n = rings[0].len();
    if n < 3 || rings.iter().any(|r| r.len() != n) {
        emit_closed_tube(out, rings, material_id, obj_id, smooth_sides);
        return;
    }

    let step = step_mm.clamp(0.85, 8.0);
    let tile_mm = (eff_tex.tile_size_in * 25.4).max(2.0);

    // 1. Uniform circumferential subdivision counts per profile edge across all rings
    let edge_subs: Vec<usize> = (0..n)
        .map(|i| {
            let i_next = (i + 1) % n;
            let max_len = rings
                .iter()
                .map(|r| r[i].distance(r[i_next]))
                .fold(0.0_f32, f32::max);
            ((max_len / step).ceil() as usize).clamp(1, 12)
        })
        .collect();

    let resampled_rings: Vec<Vec<Vec3>> = rings
        .iter()
        .map(|ring| {
            let c: Vec3 = ring.iter().copied().sum::<Vec3>() / n as f32;
            let mut r_min = f32::MAX;
            let mut r_max = 0.0_f32;
            let mut r_sum = 0.0_f32;
            for &p in ring {
                let d = p.distance(c);
                r_min = r_min.min(d);
                r_max = r_max.max(d);
                r_sum += d;
            }
            let avg_rad = r_sum / n as f32;
            let is_circle = avg_rad > 1e-3 && (r_max - r_min) < 0.05;

            let mut out_ring = Vec::with_capacity(edge_subs.iter().sum());
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                let sub = edge_subs[i];
                for s in 0..sub {
                    let t = s as f32 / sub as f32;
                    let mut p = a.lerp(b, t);
                    if is_circle && s > 0 {
                        let radial = (p - c).normalize_or_zero();
                        if radial.length_squared() > 0.5 {
                            p = c + radial * avg_rad;
                        }
                    }
                    out_ring.push(p);
                }
            }
            out_ring
        })
        .collect();

    let m = resampled_rings[0].len();
    if m < 3 {
        emit_closed_tube(out, rings, material_id, obj_id, smooth_sides);
        return;
    }

    // 2. Longitudinal subdivision between consecutive rings
    let mut sub_rings: Vec<Vec<Vec3>> = Vec::with_capacity(resampled_rings.len() * 3);
    sub_rings.push(resampled_rings[0].clone());
    for r in 0..(resampled_rings.len() - 1) {
        let ra = &resampled_rings[r];
        let rb = &resampled_rings[r + 1];
        let max_span = (0..m)
            .map(|j| ra[j].distance(rb[j]))
            .fold(0.0_f32, f32::max);
        let sub_z = ((max_span / step).ceil() as usize).clamp(1, 48);
        for s in 1..=sub_z {
            let t = s as f32 / sub_z as f32;
            sub_rings.push((0..m).map(|j| ra[j].lerp(rb[j], t)).collect());
        }
    }

    let rows = sub_rings.len();
    if rows < 3 {
        emit_closed_tube(out, &sub_rings, material_id, obj_id, smooth_sides);
        return;
    }

    // 3. Longitudinal arc coordinate along tube centroids
    let centroids: Vec<Vec3> = sub_rings
        .iter()
        .map(|ring| ring.iter().copied().sum::<Vec3>() / m as f32)
        .collect();
    let mut s_along = vec![0.0_f32; rows];
    for row in 1..rows {
        s_along[row] = s_along[row - 1] + centroids[row].distance(centroids[row - 1]);
    }
    let s_total = s_along[rows - 1].max(1e-4);

    // Keep first and last rings strictly undisplaced so end caps remain planar & circular
    let mut displaced = sub_rings.clone();
    for row in 1..(rows - 1) {
        let end_taper =
            smoothstep(0.0, 1.0, s_along[row]) * smoothstep(0.0, 1.0, s_total - s_along[row]);
        if end_taper <= 0.001 {
            continue;
        }
        let ring = &sub_rings[row];
        let c = centroids[row];
        let min_r = ring
            .iter()
            .map(|&p| p.distance(c))
            .fold(f32::MAX, f32::min);
        let max_inward = (min_r * 0.24).min(0.55);
        let t_tube = (centroids[row + 1] - centroids[row - 1]).normalize_or(Vec3::Z);

        let mut arc_u = vec![0.0_f32; m];
        for j in 1..m {
            arc_u[j] = arc_u[j - 1] + ring[j].distance(ring[j - 1]);
        }

        for j in 0..m {
            let p = ring[j];
            let p_prev = ring[(j + m - 1) % m];
            let p_next = ring[(j + 1) % m];
            let t_ring = (p_next - p_prev).normalize_or_zero();
            let radial = (p - c).normalize_or_zero();
            let mut n_out = t_ring.cross(t_tube).normalize_or_zero();
            if n_out.length_squared() < 0.25 {
                n_out = radial;
            } else if n_out.dot(radial) < 0.0 {
                n_out = -n_out;
            }
            if n_out.length_squared() < 0.25 {
                continue;
            }

            let u_coord = arc_u[j] / tile_mm;
            let v_coord = 1.0 - s_along[row] / tile_mm;
            let world_pos = Vec3::new(p.x, p.y, p.z + z_floor_offset);
            let frac_h = (s_along[row] / s_total).clamp(0.0, 1.0);
            let grime = if apply_grime {
                sample_grime_layer(world_pos, frac_h, eff_tex)
            } else {
                GrimeSample {
                    uv_warp: Vec2::ZERO,
                    base_scale: 1.0,
                    offset_mm: 0.0,
                }
            };
            let base_disp = match hm {
                Some(h) => {
                    h.sample_tiled(u_coord + grime.uv_warp.x, v_coord + grime.uv_warp.y)
                        * relief_mm
                        * grime.base_scale
                }
                None => 0.0,
            };
            let disp = (base_disp + grime.offset_mm)
                .clamp(-max_inward, relief_mm * 1.15)
                * end_taper;
            displaced[row][j] = p + n_out * disp;
        }
    }

    emit_closed_tube(out, &displaced, material_id, obj_id, true);
}

#[allow(clippy::too_many_arguments)]
fn apply_surface_texture_to_submesh(
    out: &mut WallMesh,
    start_v: usize,
    start_i: usize,
    hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    apply_grime: bool,
    relief_mm: f32,
    step_mm: f32,
    z_floor_offset: f32,
) {
    if (hm.is_none() && !apply_grime) || relief_mm <= 0.01 || start_i + 3 > out.indices.len() {
        return;
    }

    // 1. Weld submesh vertices by 1 µm quantized position key so shared edges stay conformal
    let mut v_map: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut verts: Vec<Vec3> = Vec::new();
    let mut tris: Vec<([usize; 3], f32, f32)> =
        Vec::with_capacity((out.indices.len() - start_i) / 3);

    let qkey = |p: [f32; 3]| -> (i64, i64, i64) {
        (
            (p[0] as f64 * 1000.0).round() as i64,
            (p[1] as f64 * 1000.0).round() as i64,
            (p[2] as f64 * 1000.0).round() as i64,
        )
    };
    let get_or_insert =
        |p: [f32; 3], map: &mut HashMap<(i64, i64, i64), usize>, vs: &mut Vec<Vec3>| -> usize {
            let k = qkey(p);
            if let Some(&idx) = map.get(&k) {
                idx
            } else {
                let idx = vs.len();
                vs.push(Vec3::from_array(p));
                map.insert(k, idx);
                idx
            }
        };

    for tri in out.indices[start_i..].chunks_exact(3) {
        let v0 = &out.vertices[tri[0] as usize];
        let v1 = &out.vertices[tri[1] as usize];
        let v2 = &out.vertices[tri[2] as usize];
        let i0 = get_or_insert(v0.position, &mut v_map, &mut verts);
        let i1 = get_or_insert(v1.position, &mut v_map, &mut verts);
        let i2 = get_or_insert(v2.position, &mut v_map, &mut verts);
        if i0 != i1 && i1 != i2 && i2 != i0 {
            tris.push(([i0, i1, i2], v0.material_id, v0.object_id));
        }
    }
    if tris.is_empty() {
        return;
    }

    // 2. Conformal edge-midpoint subdivision (watertight across all shared edges)
    let target_edge = step_mm.clamp(1.1, 8.0) * 1.35;
    let max_tris = if step_mm > 2.8 { 10_000 } else { 48_000 };
    let ekey = |a: usize, b: usize| -> (usize, usize) {
        if a <= b {
            (a, b)
        } else {
            (b, a)
        }
    };
    for _pass in 0..5 {
        if tris.len() >= max_tris {
            break;
        }
        let mut split_map: HashMap<(usize, usize), usize> = HashMap::new();
        for &(t, _, _) in &tris {
            for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let k = ekey(a, b);
                if !split_map.contains_key(&k) && verts[a].distance(verts[b]) > target_edge {
                    let mid = 0.5 * (verts[a] + verts[b]);
                    let mi = verts.len();
                    verts.push(mid);
                    split_map.insert(k, mi);
                }
            }
        }
        if split_map.is_empty() {
            break;
        }

        let mut next_tris = Vec::with_capacity(tris.len() + split_map.len() * 2);
        for (t, mat, oid) in tris {
            let [a, b, c] = t;
            let mab = split_map.get(&ekey(a, b)).copied();
            let mbc = split_map.get(&ekey(b, c)).copied();
            let mca = split_map.get(&ekey(c, a)).copied();
            match (mab, mbc, mca) {
                (None, None, None) => next_tris.push(([a, b, c], mat, oid)),
                (Some(m), None, None) => {
                    next_tris.push(([a, m, c], mat, oid));
                    next_tris.push(([m, b, c], mat, oid));
                }
                (None, Some(m), None) => {
                    next_tris.push(([b, m, a], mat, oid));
                    next_tris.push(([m, c, a], mat, oid));
                }
                (None, None, Some(m)) => {
                    next_tris.push(([c, m, b], mat, oid));
                    next_tris.push(([m, a, b], mat, oid));
                }
                (Some(m0), Some(m1), None) => {
                    next_tris.push(([m0, b, m1], mat, oid));
                    if verts[a].distance_squared(verts[m1]) <= verts[m0].distance_squared(verts[c]) {
                        next_tris.push(([a, m0, m1], mat, oid));
                        next_tris.push(([a, m1, c], mat, oid));
                    } else {
                        next_tris.push(([a, m0, c], mat, oid));
                        next_tris.push(([m0, m1, c], mat, oid));
                    }
                }
                (None, Some(m0), Some(m1)) => {
                    next_tris.push(([m0, c, m1], mat, oid));
                    if verts[b].distance_squared(verts[m1]) <= verts[m0].distance_squared(verts[a]) {
                        next_tris.push(([b, m0, m1], mat, oid));
                        next_tris.push(([b, m1, a], mat, oid));
                    } else {
                        next_tris.push(([b, m0, a], mat, oid));
                        next_tris.push(([m0, m1, a], mat, oid));
                    }
                }
                (Some(m1), None, Some(m0)) => {
                    next_tris.push(([m0, a, m1], mat, oid));
                    if verts[c].distance_squared(verts[m1]) <= verts[m0].distance_squared(verts[b]) {
                        next_tris.push(([c, m0, m1], mat, oid));
                        next_tris.push(([c, m1, b], mat, oid));
                    } else {
                        next_tris.push(([c, m0, b], mat, oid));
                        next_tris.push(([m0, m1, b], mat, oid));
                    }
                }
                (Some(m01), Some(m12), Some(m20)) => {
                    next_tris.push(([a, m01, m20], mat, oid));
                    next_tris.push(([m01, b, m12], mat, oid));
                    next_tris.push(([m20, m12, c], mat, oid));
                    next_tris.push(([m01, m12, m20], mat, oid));
                }
            }
        }
        tris = next_tris;
    }

    // 3. Compute incident triangles, area-weighted normals, and hard-crease pins
    let nv = verts.len();
    let mut tri_normals: Vec<Vec3> = Vec::with_capacity(tris.len());
    let mut avg_n = vec![Vec3::ZERO; nv];
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut z_max = 0.0_f32;
    for (ti, &(t, _, _)) in tris.iter().enumerate() {
        let p0 = verts[t[0]];
        let p1 = verts[t[1]];
        let p2 = verts[t[2]];
        z_max = z_max.max(p0.z).max(p1.z).max(p2.z);
        let cross = (p1 - p0).cross(p2 - p0);
        let n_unit = cross.normalize_or_zero();
        tri_normals.push(n_unit);
        for &vi in &t {
            avg_n[vi] += cross;
            inc[vi].push(ti);
        }
    }
    let z_max_safe = z_max.max(1.0);

    let mut is_pinned = vec![false; nv];
    for v in 0..nv {
        if verts[v].z <= 0.05 {
            is_pinned[v] = true;
            continue;
        }
        let list = &inc[v];
        'crease: for a in 0..list.len() {
            let na = tri_normals[list[a]];
            if na.length_squared() < 0.25 {
                continue;
            }
            for &tb in &list[(a + 1)..] {
                let nb = tri_normals[tb];
                if nb.length_squared() >= 0.25 && na.dot(nb) < 0.72 {
                    is_pinned[v] = true;
                    break 'crease;
                }
            }
        }
    }

    // 2-pass crease taper mask (0.0 pinned -> 0.45 ring 1 -> 0.80 ring 2 -> 1.0 interior)
    let mut mask1 = vec![1.0_f32; nv];
    for v in 0..nv {
        if is_pinned[v] {
            mask1[v] = 0.0;
        }
    }
    for &(t, _, _) in &tris {
        let has_pin = is_pinned[t[0]] || is_pinned[t[1]] || is_pinned[t[2]];
        if has_pin {
            for &vi in &t {
                if !is_pinned[vi] {
                    mask1[vi] = mask1[vi].min(0.45);
                }
            }
        }
    }
    let mut mask = mask1.clone();
    for &(t, _, _) in &tris {
        let near_pin = mask1[t[0]] < 0.5 || mask1[t[1]] < 0.5 || mask1[t[2]] < 0.5;
        if near_pin {
            for &vi in &t {
                if mask1[vi] > 0.5 {
                    mask[vi] = mask[vi].min(0.80);
                }
            }
        }
    }

    // 4. Displace interior vertices along average normal with triplanar UVs
    let tile_mm = (eff_tex.tile_size_in * 25.4).max(2.0);
    let max_inward = 0.40_f32.min(relief_mm * 0.45);
    let max_outward = relief_mm * 1.15;
    for v in 0..nv {
        let m = mask[v];
        if m <= 0.001 {
            continue;
        }
        let n = avg_n[v].normalize_or_zero();
        if n.length_squared() < 0.25 {
            continue;
        }
        let p = verts[v];
        let ax = n.x.abs();
        let ay = n.y.abs();
        let az = n.z.abs();
        let uv_mm = if az >= ax && az >= ay {
            Vec2::new(p.x, p.y)
        } else if ax >= ay {
            Vec2::new(p.y, p.z)
        } else {
            Vec2::new(p.x, p.z)
        };
        let u_coord = uv_mm.x / tile_mm;
        let v_coord = 1.0 - uv_mm.y / tile_mm;
        let world_pos = Vec3::new(p.x, p.y, p.z + z_floor_offset);
        let frac_h = (p.z / z_max_safe).clamp(0.0, 1.0);
        let grime = if apply_grime {
            sample_grime_layer(world_pos, frac_h, eff_tex)
        } else {
            GrimeSample {
                uv_warp: Vec2::ZERO,
                base_scale: 1.0,
                offset_mm: 0.0,
            }
        };
        let base_disp = match hm {
            Some(h) => {
                h.sample_tiled(u_coord + grime.uv_warp.x, v_coord + grime.uv_warp.y)
                    * relief_mm
                    * grime.base_scale
            }
            None => 0.0,
        };
        let disp = (base_disp + grime.offset_mm).clamp(-max_inward, max_outward) * m;
        let mut next_p = p + n * disp;
        if next_p.z < 0.0 {
            next_p.z = 0.0;
        }
        verts[v] = next_p;
    }

    // 5. Recompute face normals & emit crease-aware smooth vertices back into out
    let new_tri_n: Vec<Vec3> = tris
        .iter()
        .map(|&(t, _, _)| (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]).normalize_or_zero())
        .collect();

    out.vertices.truncate(start_v);
    out.indices.truncate(start_i);
    for (ti, &(t, mat, oid)) in tris.iter().enumerate() {
        let fn_t = new_tri_n[ti];
        let base_idx = out.vertices.len() as u32;
        for &vi in &t {
            let mut n_acc = Vec3::ZERO;
            for &oti in &inc[vi] {
                let no = new_tri_n[oti];
                if no.length_squared() >= 0.25 && no.dot(fn_t) >= 0.65 {
                    n_acc += no;
                }
            }
            let n_final = n_acc.normalize_or(fn_t);
            out.vertices.push(MeshVertex {
                position: verts[vi].to_array(),
                normal: n_final.to_array(),
                material_id: mat,
                object_id: oid,
            });
        }
        out.indices
            .extend_from_slice(&[base_idx, base_idx + 1, base_idx + 2]);
    }
}

fn emit_closed_tube(
    out: &mut WallMesh,
    rings: &[Vec<Vec3>],
    material_id: f32,
    obj_id: f32,
    smooth_sides: bool,
) {
    if rings.len() < 2 {
        return;
    }
    let n = rings[0].len();
    if n < 3 || rings.iter().any(|r| r.len() != n) {
        return;
    }

    // Start cap (rings[0])
    let c0: Vec3 = rings[0].iter().copied().sum::<Vec3>() / n as f32;
    let n0 = (rings[0][1] - c0).cross(rings[0][0] - c0).normalize_or_zero();
    let cap0_base = out.vertices.len() as u32;
    out.vertices.push(MeshVertex {
        position: c0.to_array(),
        normal: n0.to_array(),
        material_id,
        object_id: obj_id,
    });
    for &p in &rings[0] {
        out.vertices.push(MeshVertex {
            position: p.to_array(),
            normal: n0.to_array(),
            material_id,
            object_id: obj_id,
        });
    }
    for i in 0..n {
        let i_next = (i + 1) % n;
        out.indices.extend_from_slice(&[
            cap0_base,
            cap0_base + 1 + i_next as u32,
            cap0_base + 1 + i as u32,
        ]);
    }

    // End cap (rings[last])
    let last = &rings[rings.len() - 1];
    let c1: Vec3 = last.iter().copied().sum::<Vec3>() / n as f32;
    let n1 = (last[0] - c1).cross(last[1] - c1).normalize_or_zero();
    let cap1_base = out.vertices.len() as u32;
    out.vertices.push(MeshVertex {
        position: c1.to_array(),
        normal: n1.to_array(),
        material_id,
        object_id: obj_id,
    });
    for &p in last {
        out.vertices.push(MeshVertex {
            position: p.to_array(),
            normal: n1.to_array(),
            material_id,
            object_id: obj_id,
        });
    }
    for i in 0..n {
        let i_next = (i + 1) % n;
        out.indices.extend_from_slice(&[
            cap1_base,
            cap1_base + 1 + i as u32,
            cap1_base + 1 + i_next as u32,
        ]);
    }

    // Side walls between consecutive rings
    if smooth_sides {
        let rows = rings.len();
        let mut accum_n = vec![Vec3::ZERO; rows * n];
        let base_v = out.vertices.len() as u32;
        for r in 0..(rows - 1) {
            for i in 0..n {
                let i_next = (i + 1) % n;
                let a0 = rings[r][i];
                let a1 = rings[r][i_next];
                let b1 = rings[r + 1][i_next];
                let b0 = rings[r + 1][i];

                let idx00 = r * n + i;
                let idx10 = r * n + i_next;
                let idx11 = (r + 1) * n + i_next;
                let idx01 = (r + 1) * n + i;

                let fn1 = (a1 - a0).cross(b1 - a0);
                accum_n[idx00] += fn1;
                accum_n[idx10] += fn1;
                accum_n[idx11] += fn1;

                let fn2 = (b1 - a0).cross(b0 - a0);
                accum_n[idx00] += fn2;
                accum_n[idx11] += fn2;
                accum_n[idx01] += fn2;

                out.indices.extend_from_slice(&[
                    base_v + idx00 as u32,
                    base_v + idx10 as u32,
                    base_v + idx11 as u32,
                    base_v + idx00 as u32,
                    base_v + idx11 as u32,
                    base_v + idx01 as u32,
                ]);
            }
        }
        for r in 0..rows {
            for i in 0..n {
                let nvec = accum_n[r * n + i].normalize_or_zero();
                out.vertices.push(MeshVertex {
                    position: rings[r][i].to_array(),
                    normal: nvec.to_array(),
                    material_id,
                    object_id: obj_id,
                });
            }
        }
    } else {
        for r in 0..(rings.len() - 1) {
            for i in 0..n {
                let i_next = (i + 1) % n;
                let a0 = rings[r][i];
                let a1 = rings[r][i_next];
                let b1 = rings[r + 1][i_next];
                let b0 = rings[r + 1][i];
                let fn_vec = (a1 - a0).cross(b1 - a0).normalize_or_zero().to_array();
                let base_v = out.vertices.len() as u32;
                for p in [a0, a1, b1, b0] {
                    out.vertices.push(MeshVertex {
                        position: p.to_array(),
                        normal: fn_vec,
                        material_id,
                        object_id: obj_id,
                    });
                }
                out.indices.extend_from_slice(&[
                    base_v,
                    base_v + 1,
                    base_v + 2,
                    base_v,
                    base_v + 2,
                    base_v + 3,
                ]);
            }
        }
    }
}

fn append_floor_mesh(
    out: &mut WallMesh,
    obj: &VectorObject,
    scene: &SceneConfig,
    floor_hm_cache: &mut HashMap<PresetTexture, Heightmap>,
) {
    let Some(floor) = obj.effective_floor_config() else {
        return;
    };
    let fps = build_floor_footprints_for_scene_mm(obj, scene);
    if fps.is_empty() {
        return;
    }

    let floor_h = floor.thickness_mm.clamp(1.2, 20.0);
    let square_mm = scene.grid.square_size_mm().max(2.0);
    let grid_type = scene.grid.grid_type;
    let obj_id = obj.id as f32;
    let mat_id = match floor.texture {
        FloorTexture::WoodPlanks => 6.0,
        _ => 5.0,
    };

    let has_tex = floor.texture != FloorTexture::None && floor.relief_depth_mm > 0.01;
    let needs_grid = has_tex || floor.show_grid;
    let step_mm = scene.texture.mesh_step_mm.clamp(0.45, 8.0);

    for fp in &fps {
        append_single_floor_footprint_mesh(
            out,
            fp,
            &floor,
            floor_h,
            square_mm,
            grid_type,
            obj_id,
            mat_id,
            has_tex,
            needs_grid,
            step_mm,
            floor_hm_cache,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn append_single_floor_footprint_mesh(
    out: &mut WallMesh,
    fp: &Footprint2D,
    floor: &crate::model::FloorConfig,
    floor_h: f32,
    square_mm: f32,
    grid_type: GridType,
    obj_id: f32,
    mat_id: f32,
    has_tex: bool,
    needs_grid: bool,
    step_mm: f32,
    floor_hm_cache: &mut HashMap<PresetTexture, Heightmap>,
) {
    let mut sub_loops: Vec<SubdividedLoop> = Vec::with_capacity(1 + fp.holes_cw.len());
    sub_loops.push(subdivide_loop(&fp.outer_ccw, needs_grid, step_mm));
    if sub_loops[0].pts.len() < 3 {
        return;
    }
    for hole in &fp.holes_cw {
        let hsl = subdivide_loop(hole, needs_grid, step_mm);
        if hsl.pts.len() >= 3 {
            sub_loops.push(hsl);
        }
    }

    let mut all_pts: Vec<Vec2> = Vec::new();
    let mut loop_ranges: Vec<(usize, usize)> = Vec::with_capacity(sub_loops.len());
    for sl in &sub_loops {
        let start = all_pts.len();
        all_pts.extend_from_slice(&sl.pts);
        loop_ranges.push((start, sl.pts.len()));
    }

    // 1. Bottom Cap (flat on Z = 0.0)
    let (bot_verts, bot_tris) =
        tessellate_footprint_coarse(fp, &all_pts, &loop_ranges, &sub_loops);
    let bot_base = out.vertices.len() as u32;
    for &p in &bot_verts {
        out.vertices.push(MeshVertex {
            position: [p.x, p.y, 0.0],
            normal: [0.0, 0.0, -1.0],
            material_id: mat_id,
            object_id: obj_id,
        });
    }
    for &[a, b, c] in &bot_tris {
        out.indices
            .extend_from_slice(&[bot_base + a as u32, bot_base + c as u32, bot_base + b as u32]);
    }

    // 2. Vertical side rims (Z = 0.0 .. floor_h) for outer contour and any interior holes
    for sl in &sub_loops {
        let m = sl.pts.len();
        for i in 0..m {
            let p0 = sl.pts[i];
            let p1 = sl.pts[(i + 1) % m];
            let d = (p1 - p0).normalize_or_zero();
            let n3 = [d.y, -d.x, 0.0];
            let base_v = out.vertices.len() as u32;
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, 0.0],
                normal: n3,
                material_id: mat_id,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, 0.0],
                normal: n3,
                material_id: mat_id,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p1.x, p1.y, floor_h],
                normal: n3,
                material_id: mat_id,
                object_id: obj_id,
            });
            out.vertices.push(MeshVertex {
                position: [p0.x, p0.y, floor_h],
                normal: n3,
                material_id: mat_id,
                object_id: obj_id,
            });
            out.indices.extend_from_slice(&[
                base_v,
                base_v + 1,
                base_v + 2,
                base_v,
                base_v + 2,
                base_v + 3,
            ]);
        }
    }

    // 3. Top Cap (either smooth coarse cap or textured + world-grid-engraved surface)
    if !needs_grid {
        let top_base = out.vertices.len() as u32;
        for &p in &bot_verts {
            out.vertices.push(MeshVertex {
                position: [p.x, p.y, floor_h],
                normal: [0.0, 0.0, 1.0],
                material_id: mat_id,
                object_id: obj_id,
            });
        }
        for &[a, b, c] in &bot_tris {
            out.indices
                .extend_from_slice(&[top_base + a as u32, top_base + b as u32, top_base + c as u32]);
        }
        return;
    }

    let boundary_count = all_pts.len();
    let (top_verts, top_tris) = build_uniform_top_triangulation(
        fp,
        &all_pts,
        &loop_ranges,
        &sub_loops,
        step_mm,
        if floor.show_grid && !grid_type.is_hex() {
            Some(square_mm)
        } else {
            None
        },
    );
    if top_tris.is_empty() {
        return;
    }

    let mut bmin = Vec2::splat(f32::MAX);
    let mut bmax = Vec2::splat(f32::MIN);
    for &p in &fp.outer_ccw {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let bbox_w = (bmax.x - bmin.x).max(0.1);
    let bbox_h = (bmax.y - bmin.y).max(0.1);
    let actual_step = if floor.show_grid && !grid_type.is_hex() {
        floor_grid_step(bbox_w, bbox_h, step_mm, square_mm)
    } else {
        step_mm.max(((bbox_w * bbox_h) / 120_000.0).sqrt())
    };
    let min_groove_mult = if grid_type.is_hex() { 0.95 } else { 0.85 };
    let eff_half_w = (floor.grid_width_mm * 0.5)
        .clamp(0.3, 3.0)
        .max(actual_step * min_groove_mult);
    let groove_depth = floor.grid_depth_mm.clamp(0.0, (floor_h - 0.6).max(0.0));
    let tile_mm = (floor.tile_size_in * 25.4).max(2.0);
    let relief_mm = floor.relief_depth_mm.max(0.0);

    let floor_hm: Option<&Heightmap> = if has_tex {
        let preset = floor.texture.to_preset();
        if preset != PresetTexture::None {
            Some(floor_hm_cache.entry(preset).or_insert_with(|| {
                let mut hm = Heightmap::from_preset(preset).expect("non-None preset");
                hm.apply_processing(1.15, false, 0);
                hm
            }))
        } else {
            None
        }
    } else {
        None
    };

    let mut pos3: Vec<Vec3> = top_verts
        .iter()
        .map(|&p| Vec3::new(p.x, p.y, floor_h))
        .collect();

    for vi in boundary_count..top_verts.len() {
        let p = top_verts[vi];
        let edge_taper = smoothstep(0.0, 1.0, min_dist_to_fp(p, fp));
        if edge_taper <= 0.0 {
            continue;
        }
        let groove = if floor.show_grid {
            let d_grid = grid_edge_distance_mm(p, square_mm, grid_type);
            1.0 - smoothstep(eff_half_w * 0.12, eff_half_w, d_grid)
        } else {
            0.0
        };
        let tex_disp = match floor_hm {
            Some(hm) => hm.sample_tiled(p.x / tile_mm, p.y / tile_mm) * relief_mm,
            None => 0.0,
        };
        let dz = (tex_disp * (1.0 - 0.75 * groove) - groove * groove_depth) * edge_taper;
        pos3[vi].z = (floor_h + dz).max(0.4);
    }

    let mut final_norm = vec![Vec3::ZERO; top_verts.len()];
    let top_base = out.vertices.len() as u32;
    for &[a, b, c] in &top_tris {
        let pa = pos3[a];
        let pb = pos3[b];
        let pc = pos3[c];
        let fn_vec = (pb - pa).cross(pc - pa);
        final_norm[a] += fn_vec;
        final_norm[b] += fn_vec;
        final_norm[c] += fn_vec;
        out.indices
            .extend_from_slice(&[top_base + a as u32, top_base + b as u32, top_base + c as u32]);
    }

    for vi in 0..top_verts.len() {
        let n = final_norm[vi].normalize_or_zero();
        out.vertices.push(MeshVertex {
            position: pos3[vi].to_array(),
            normal: if n.length_squared() > 0.1 {
                n.to_array()
            } else {
                [0.0, 0.0, 1.0]
            },
            material_id: mat_id,
            object_id: obj_id,
        });
    }
}

fn emit_quad_p(
    out: &mut WallMesh,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    n_hint: Vec3,
    mat_id: f32,
    obj_id: f32,
) {
    let computed = (p1 - p0).cross(p2 - p0);
    let n = if computed.length_squared() > 1e-8 {
        computed.normalize()
    } else {
        n_hint.normalize_or(Vec3::Z)
    };
    let n3 = n.to_array();
    let b = out.vertices.len() as u32;
    for p in [p0, p1, p2, p3] {
        out.vertices.push(MeshVertex {
            position: p.to_array(),
            normal: n3,
            material_id: mat_id,
            object_id: obj_id,
        });
    }
    out.indices
        .extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
}

fn emit_tri_p(
    out: &mut WallMesh,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    n_hint: Vec3,
    mat_id: f32,
    obj_id: f32,
) {
    let computed = (p1 - p0).cross(p2 - p0);
    let n = if computed.length_squared() > 1e-8 {
        computed.normalize()
    } else {
        n_hint.normalize_or(Vec3::Z)
    };
    let n3 = n.to_array();
    let b = out.vertices.len() as u32;
    for p in [p0, p1, p2] {
        out.vertices.push(MeshVertex {
            position: p.to_array(),
            normal: n3,
            material_id: mat_id,
            object_id: obj_id,
        });
    }
    out.indices.extend_from_slice(&[b, b + 1, b + 2]);
}

fn emit_vertical_strip_zipper(
    out: &mut WallMesh,
    p_left: &[Vec3],
    p_right: &[Vec3],
    n_hint: Vec3,
    flip_winding: bool,
    mat_id: f32,
    obj_id: f32,
) {
    let nl = p_left.len();
    let nr = p_right.len();
    if nl < 2 || nr < 2 {
        return;
    }
    let mut il = 0usize;
    let mut ir = 0usize;
    let mut emit = |a: Vec3, b: Vec3, c: Vec3| {
        if flip_winding {
            emit_tri_p(out, a, c, b, n_hint, mat_id, obj_id);
        } else {
            emit_tri_p(out, a, b, c, n_hint, mat_id, obj_id);
        }
    };
    while il + 1 < nl || ir + 1 < nr {
        let a = p_left[il];
        let b = p_right[ir];
        if il + 1 == nl {
            emit(a, b, p_right[ir + 1]);
            ir += 1;
        } else if ir + 1 == nr || p_left[il + 1].z <= p_right[ir + 1].z {
            emit(a, b, p_left[il + 1]);
            il += 1;
        } else {
            emit(a, b, p_right[ir + 1]);
            ir += 1;
        }
    }
}

fn connector_frame_mm(obj: &VectorObject, sq_mm: f32) -> Option<(Vec2, Vec2, Vec2, f32, f32)> {
    match &obj.kind {
        ShapeKind::Rectangle {
            min,
            max,
            rotation_rad,
        } => Some(rect_roof_frame_mm(*min, *max, *rotation_rad, 0, sq_mm)),
        _ => {
            let (bmin, bmax) = obj.kind.grid_aabb_approx()?;
            Some((
                Vec2::new(bmin[0] * sq_mm, bmin[1] * sq_mm),
                Vec2::X,
                Vec2::Y,
                ((bmax[0] - bmin[0]) * sq_mm).max(2.0),
                ((bmax[1] - bmin[1]) * sq_mm).max(2.0),
            ))
        }
    }
}

fn append_stairs_mesh(out: &mut WallMesh, obj: &VectorObject, scene: &SceneConfig) {
    if obj.is_spiral_stairs() {
        append_spiral_stairs_mesh(out, obj, scene);
        return;
    }
    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let Some((origin, e_u, e_v, width_u, depth_v)) = connector_frame_mm(obj, sq_mm) else {
        return;
    };
    let total_h = scene.connector_target_height_mm(obj).max(4.0);
    let max_steps_for_h = (total_h / 0.8).floor().max(3.0) as usize;
    let steps = (obj.stairs.step_count.clamp(3, 24) as usize).min(max_steps_for_h);
    let mat_id = obj.stairs.material.material_id();
    let obj_id = obj.id as f32;

    let pt3 = |u: f32, v: f32, z: f32| -> Vec3 {
        let p2 = origin + e_u * u + e_v * v;
        Vec3::new(p2.x, p2.y, z)
    };
    let e_u3 = Vec3::new(e_u.x, e_u.y, 0.0);
    let e_v3 = Vec3::new(e_v.x, e_v.y, 0.0);
    let step_h = total_h / steps as f32;

    if obj.stairs.solid_base && (!obj.stairs.side_rails || depth_v <= 6.0) {
        // Single conformal watertight stepped solid across v in [0, depth_v]
        for k in 0..steps {
            let u0 = width_u * (k as f32 / steps as f32);
            let u1 = width_u * ((k + 1) as f32 / steps as f32);
            let z0 = total_h * (k as f32 / steps as f32);
            let z1 = total_h * ((k + 1) as f32 / steps as f32);

            emit_quad_p(
                out,
                pt3(u0, 0.0, 0.0),
                pt3(u0, depth_v, 0.0),
                pt3(u1, depth_v, 0.0),
                pt3(u1, 0.0, 0.0),
                -Vec3::Z,
                mat_id,
                obj_id,
            );
            emit_quad_p(
                out,
                pt3(u0, 0.0, z1),
                pt3(u1, 0.0, z1),
                pt3(u1, depth_v, z1),
                pt3(u0, depth_v, z1),
                Vec3::Z,
                mat_id,
                obj_id,
            );
            emit_quad_p(
                out,
                pt3(u0, depth_v, z0),
                pt3(u0, 0.0, z0),
                pt3(u0, 0.0, z1),
                pt3(u0, depth_v, z1),
                -e_u3,
                mat_id,
                obj_id,
            );

            if k == 0 {
                emit_quad_p(
                    out,
                    pt3(u0, 0.0, 0.0),
                    pt3(u1, 0.0, 0.0),
                    pt3(u1, 0.0, z1),
                    pt3(u0, 0.0, z1),
                    -e_v3,
                    mat_id,
                    obj_id,
                );
                emit_quad_p(
                    out,
                    pt3(u0, depth_v, 0.0),
                    pt3(u0, depth_v, z1),
                    pt3(u1, depth_v, z1),
                    pt3(u1, depth_v, 0.0),
                    e_v3,
                    mat_id,
                    obj_id,
                );
            } else {
                let kl = pt3(u0, 0.0, z0);
                let al = pt3(u0, 0.0, 0.0);
                let bl = pt3(u1, 0.0, 0.0);
                let cl = pt3(u1, 0.0, z1);
                let dl = pt3(u0, 0.0, z1);
                emit_tri_p(out, kl, al, bl, -e_v3, mat_id, obj_id);
                emit_tri_p(out, kl, bl, cl, -e_v3, mat_id, obj_id);
                emit_tri_p(out, kl, cl, dl, -e_v3, mat_id, obj_id);

                let kr = pt3(u0, depth_v, z0);
                let ar = pt3(u0, depth_v, 0.0);
                let br = pt3(u1, depth_v, 0.0);
                let cr = pt3(u1, depth_v, z1);
                let dr = pt3(u0, depth_v, z1);
                emit_tri_p(out, kr, br, ar, e_v3, mat_id, obj_id);
                emit_tri_p(out, kr, cr, br, e_v3, mat_id, obj_id);
                emit_tri_p(out, kr, dr, cr, e_v3, mat_id, obj_id);
            }
        }
        emit_quad_p(
            out,
            pt3(width_u, 0.0, 0.0),
            pt3(width_u, depth_v, 0.0),
            pt3(width_u, depth_v, total_h),
            pt3(width_u, 0.0, total_h),
            e_u3,
            mat_id,
            obj_id,
        );
        return;
    }

    if obj.stairs.solid_base {
        // Single unified conformal stepped masonry block WITH integrated side rails
        let rail_w = (depth_v * 0.11).clamp(1.6, (depth_v * 0.25).min(3.8));
        let rail_h = (total_h * 0.14).clamp(step_h + 1.0, (step_h + 7.5).max(8.5));
        let vl = rail_w;
        let vr = depth_v - rail_w;

        for k in 0..steps {
            let u0 = width_u * (k as f32 / steps as f32);
            let u1 = width_u * ((k + 1) as f32 / steps as f32);
            let z0 = total_h * (k as f32 / steps as f32);
            let z1 = total_h * ((k + 1) as f32 / steps as f32);
            let r0 = z0 + rail_h;
            let r1 = z1 + rail_h;

            // Bottom quads across all 3 bands [0..vl], [vl..vr], [vr..depth_v]
            for (va, vb) in [(0.0, vl), (vl, vr), (vr, depth_v)] {
                emit_quad_p(
                    out,
                    pt3(u0, va, 0.0),
                    pt3(u0, vb, 0.0),
                    pt3(u1, vb, 0.0),
                    pt3(u1, va, 0.0),
                    -Vec3::Z,
                    mat_id,
                    obj_id,
                );
            }

            // Outer left & right rail walls
            emit_quad_p(
                out,
                pt3(u0, 0.0, 0.0),
                pt3(u1, 0.0, 0.0),
                pt3(u1, 0.0, r1),
                pt3(u0, 0.0, r0),
                -e_v3,
                mat_id,
                obj_id,
            );
            emit_quad_p(
                out,
                pt3(u0, depth_v, 0.0),
                pt3(u0, depth_v, r0),
                pt3(u1, depth_v, r1),
                pt3(u1, depth_v, 0.0),
                e_v3,
                mat_id,
                obj_id,
            );

            // Sloped rail top faces
            emit_quad_p(
                out,
                pt3(u0, 0.0, r0),
                pt3(u1, 0.0, r1),
                pt3(u1, vl, r1),
                pt3(u0, vl, r0),
                Vec3::Z,
                mat_id,
                obj_id,
            );
            emit_quad_p(
                out,
                pt3(u0, vr, r0),
                pt3(u1, vr, r1),
                pt3(u1, depth_v, r1),
                pt3(u0, depth_v, r0),
                Vec3::Z,
                mat_id,
                obj_id,
            );

            // Center tread & front riser
            emit_quad_p(
                out,
                pt3(u0, vl, z1),
                pt3(u1, vl, z1),
                pt3(u1, vr, z1),
                pt3(u0, vr, z1),
                Vec3::Z,
                mat_id,
                obj_id,
            );
            emit_quad_p(
                out,
                pt3(u0, vr, z0),
                pt3(u0, vl, z0),
                pt3(u0, vl, z1),
                pt3(u0, vr, z1),
                -e_u3,
                mat_id,
                obj_id,
            );

            // Exposed inner rail walls above tread z1, conformal with next step's riser edge
            let right_zs: Vec<f32> = if k + 1 < steps {
                vec![z1, total_h * ((k + 2) as f32 / steps as f32), r1]
            } else {
                vec![z1, r1]
            };
            let pl_l = vec![pt3(u0, vl, z1), pt3(u0, vl, r0)];
            let pr_l: Vec<Vec3> = right_zs.iter().map(|&z| pt3(u1, vl, z)).collect();
            emit_vertical_strip_zipper(out, &pl_l, &pr_l, e_v3, true, mat_id, obj_id);

            let pl_r = vec![pt3(u0, vr, z1), pt3(u0, vr, r0)];
            let pr_r: Vec<Vec3> = right_zs.iter().map(|&z| pt3(u1, vr, z)).collect();
            emit_vertical_strip_zipper(out, &pl_r, &pr_r, -e_v3, false, mat_id, obj_id);
        }

        // Front endcaps for left & right rails at u = 0
        let z1 = total_h / steps as f32;
        emit_vertical_strip_zipper(
            out,
            &[pt3(0.0, 0.0, 0.0), pt3(0.0, 0.0, rail_h)],
            &[pt3(0.0, vl, 0.0), pt3(0.0, vl, z1), pt3(0.0, vl, rail_h)],
            -e_u3,
            true,
            mat_id,
            obj_id,
        );
        emit_vertical_strip_zipper(
            out,
            &[pt3(0.0, vr, 0.0), pt3(0.0, vr, z1), pt3(0.0, vr, rail_h)],
            &[pt3(0.0, depth_v, 0.0), pt3(0.0, depth_v, rail_h)],
            -e_u3,
            true,
            mat_id,
            obj_id,
        );

        // Back wall at u = width_u
        emit_quad_p(
            out,
            pt3(width_u, vl, 0.0),
            pt3(width_u, vr, 0.0),
            pt3(width_u, vr, total_h),
            pt3(width_u, vl, total_h),
            e_u3,
            mat_id,
            obj_id,
        );
        let r_back = total_h + rail_h;
        emit_vertical_strip_zipper(
            out,
            &[pt3(width_u, 0.0, 0.0), pt3(width_u, 0.0, r_back)],
            &[
                pt3(width_u, vl, 0.0),
                pt3(width_u, vl, total_h),
                pt3(width_u, vl, r_back),
            ],
            e_u3,
            false,
            mat_id,
            obj_id,
        );
        emit_vertical_strip_zipper(
            out,
            &[
                pt3(width_u, vr, 0.0),
                pt3(width_u, vr, total_h),
                pt3(width_u, vr, r_back),
            ],
            &[pt3(width_u, depth_v, 0.0), pt3(width_u, depth_v, r_back)],
            e_u3,
            false,
            mat_id,
            obj_id,
        );
        return;
    }

    // Open-underside stairs: single conformal shell fusing side stringers (+ optional rails) with open treads
    let stringer_w = (depth_v * 0.16).clamp(1.8, (depth_v * 0.28).max(2.0));
    let vl = stringer_w;
    let vr = depth_v - stringer_w;
    let tread_thick = (step_h * 0.60).min((step_h - 0.18).max(0.25)).max(0.25);
    let top_extra = if obj.stairs.side_rails && depth_v > 6.0 {
        (total_h * 0.14).clamp(step_h + 1.0, (step_h + 7.5).max(8.5))
    } else {
        step_h + 0.6
    };

    let mut t_bot = Vec::with_capacity(steps);
    let mut t_top = Vec::with_capacity(steps);
    for k in 0..steps {
        let zt = total_h * ((k + 1) as f32 / steps as f32);
        let zb = (zt - tread_thick).max(0.18);
        t_top.push(zt);
        t_bot.push(zb);
    }

    let mut zb = Vec::with_capacity(steps + 1);
    let mut zt = Vec::with_capacity(steps + 1);
    for j in 0..=steps {
        let z_j = total_h * (j as f32 / steps as f32);
        let mut z_low = (z_j - tread_thick - 1.5).max(0.0);
        if j > 0 {
            z_low = z_low.min((t_bot[j - 1] - 0.14).max(0.0));
        }
        if j < steps {
            z_low = z_low.min((t_bot[j] - 0.14).max(0.0));
        }
        zb.push(z_low);
        zt.push(z_j + top_extra);
    }

    for k in 0..steps {
        let u0 = width_u * (k as f32 / steps as f32);
        let u1 = width_u * ((k + 1) as f32 / steps as f32);

        // Tread exposed 4 faces across center [vl..vr] (left/right ends fused directly to stringers)
        emit_quad_p(
            out,
            pt3(u0, vl, t_bot[k]),
            pt3(u0, vr, t_bot[k]),
            pt3(u1, vr, t_bot[k]),
            pt3(u1, vl, t_bot[k]),
            -Vec3::Z,
            mat_id,
            obj_id,
        );
        emit_quad_p(
            out,
            pt3(u0, vl, t_top[k]),
            pt3(u1, vl, t_top[k]),
            pt3(u1, vr, t_top[k]),
            pt3(u0, vr, t_top[k]),
            Vec3::Z,
            mat_id,
            obj_id,
        );
        emit_quad_p(
            out,
            pt3(u0, vr, t_bot[k]),
            pt3(u0, vl, t_bot[k]),
            pt3(u0, vl, t_top[k]),
            pt3(u0, vr, t_top[k]),
            -e_u3,
            mat_id,
            obj_id,
        );
        emit_quad_p(
            out,
            pt3(u1, vl, t_bot[k]),
            pt3(u1, vr, t_bot[k]),
            pt3(u1, vr, t_top[k]),
            pt3(u1, vl, t_top[k]),
            e_u3,
            mat_id,
            obj_id,
        );

        // Left & right stringer outer walls, bottoms, and tops
        emit_quad_p(
            out,
            pt3(u0, 0.0, zb[k]),
            pt3(u1, 0.0, zb[k + 1]),
            pt3(u1, 0.0, zt[k + 1]),
            pt3(u0, 0.0, zt[k]),
            -e_v3,
            mat_id,
            obj_id,
        );
        emit_quad_p(
            out,
            pt3(u0, depth_v, zb[k]),
            pt3(u0, depth_v, zt[k]),
            pt3(u1, depth_v, zt[k + 1]),
            pt3(u1, depth_v, zb[k + 1]),
            e_v3,
            mat_id,
            obj_id,
        );
        emit_quad_p(
            out,
            pt3(u0, 0.0, zb[k]),
            pt3(u0, vl, zb[k]),
            pt3(u1, vl, zb[k + 1]),
            pt3(u1, 0.0, zb[k + 1]),
            -Vec3::Z,
            mat_id,
            obj_id,
        );
        emit_quad_p(
            out,
            pt3(u0, vr, zb[k]),
            pt3(u0, depth_v, zb[k]),
            pt3(u1, depth_v, zb[k + 1]),
            pt3(u1, vr, zb[k + 1]),
            -Vec3::Z,
            mat_id,
            obj_id,
        );
        emit_quad_p(
            out,
            pt3(u0, 0.0, zt[k]),
            pt3(u1, 0.0, zt[k + 1]),
            pt3(u1, vl, zt[k + 1]),
            pt3(u0, vl, zt[k]),
            Vec3::Z,
            mat_id,
            obj_id,
        );
        emit_quad_p(
            out,
            pt3(u0, vr, zt[k]),
            pt3(u1, vr, zt[k + 1]),
            pt3(u1, depth_v, zt[k + 1]),
            pt3(u0, depth_v, zt[k]),
            Vec3::Z,
            mat_id,
            obj_id,
        );

        // Exposed stringer inner walls below & above tread k, omitting the tread attachment footprint
        let mut low_left = vec![zb[k]];
        if k > 0 {
            low_left.push(t_bot[k - 1]);
            low_left.push(t_top[k - 1]);
        }
        low_left.push(t_bot[k]);
        let low_right = vec![zb[k + 1], t_bot[k]];

        let up_left = vec![t_top[k], zt[k]];
        let mut up_right = vec![t_top[k]];
        if k + 1 < steps {
            up_right.push(t_bot[k + 1]);
            up_right.push(t_top[k + 1]);
        }
        up_right.push(zt[k + 1]);

        for &(v_inner, norm, flip) in &[(vl, e_v3, true), (vr, -e_v3, false)] {
            let ll: Vec<Vec3> = low_left.iter().map(|&z| pt3(u0, v_inner, z)).collect();
            let lr: Vec<Vec3> = low_right.iter().map(|&z| pt3(u1, v_inner, z)).collect();
            emit_vertical_strip_zipper(out, &ll, &lr, norm, flip, mat_id, obj_id);

            let ul: Vec<Vec3> = up_left.iter().map(|&z| pt3(u0, v_inner, z)).collect();
            let ur: Vec<Vec3> = up_right.iter().map(|&z| pt3(u1, v_inner, z)).collect();
            emit_vertical_strip_zipper(out, &ul, &ur, norm, flip, mat_id, obj_id);
        }
    }

    // Stringer front (u = 0) and back (u = width_u) endcaps conformal with tread ends
    emit_vertical_strip_zipper(
        out,
        &[pt3(0.0, 0.0, zb[0]), pt3(0.0, 0.0, zt[0])],
        &[
            pt3(0.0, vl, zb[0]),
            pt3(0.0, vl, t_bot[0]),
            pt3(0.0, vl, t_top[0]),
            pt3(0.0, vl, zt[0]),
        ],
        -e_u3,
        true,
        mat_id,
        obj_id,
    );
    emit_vertical_strip_zipper(
        out,
        &[
            pt3(0.0, vr, zb[0]),
            pt3(0.0, vr, t_bot[0]),
            pt3(0.0, vr, t_top[0]),
            pt3(0.0, vr, zt[0]),
        ],
        &[pt3(0.0, depth_v, zb[0]), pt3(0.0, depth_v, zt[0])],
        -e_u3,
        true,
        mat_id,
        obj_id,
    );

    emit_vertical_strip_zipper(
        out,
        &[pt3(width_u, 0.0, zb[steps]), pt3(width_u, 0.0, zt[steps])],
        &[
            pt3(width_u, vl, zb[steps]),
            pt3(width_u, vl, t_bot[steps - 1]),
            pt3(width_u, vl, t_top[steps - 1]),
            pt3(width_u, vl, zt[steps]),
        ],
        e_u3,
        false,
        mat_id,
        obj_id,
    );
    emit_vertical_strip_zipper(
        out,
        &[
            pt3(width_u, vr, zb[steps]),
            pt3(width_u, vr, t_bot[steps - 1]),
            pt3(width_u, vr, t_top[steps - 1]),
            pt3(width_u, vr, zt[steps]),
        ],
        &[
            pt3(width_u, depth_v, zb[steps]),
            pt3(width_u, depth_v, zt[steps]),
        ],
        e_u3,
        false,
        mat_id,
        obj_id,
    );
}

fn append_spiral_stairs_mesh(out: &mut WallMesh, obj: &VectorObject, scene: &SceneConfig) {
    let ShapeKind::Circle { center, radius, .. } = obj.kind else {
        return;
    };
    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let center_mm = Vec2::from_array(center) * sq_mm;
    let r_out = (radius.abs() * sq_mm).max(6.0);
    let w_eff_mm = (obj.stairs.spiral_width_squares * sq_mm).clamp(3.0_f32.min(r_out), r_out);
    let r_in_raw = (r_out - w_eff_mm).max(0.0);
    let has_hole = r_in_raw >= (0.07 * sq_mm).max(1.5);
    let r_in = if has_hole { r_in_raw } else { 0.0 };
    let band_w = (r_out - r_in).max(2.0);

    let total_h = scene.connector_target_height_mm(obj).max(4.0);
    let max_steps_for_h = (total_h / 0.8).floor().max(3.0) as usize;
    let steps = (obj.stairs.step_count.clamp(3, 32) as usize).min(max_steps_for_h);
    let step_h = total_h / steps as f32;

    let sweep_deg = obj.stairs.spiral_sweep_deg.clamp(45.0, 360.0);
    let is_full_turn = sweep_deg >= 359.5;
    let sweep_rad = if is_full_turn {
        std::f32::consts::TAU
    } else {
        sweep_deg.to_radians()
    };
    let start_rad = obj.stairs.spiral_start_angle_deg.to_radians();
    let cw = obj.stairs.spiral_clockwise;
    let mat_id = obj.stairs.material.material_id();
    let obj_id = obj.id as f32;

    let arc_sub = (((sweep_deg / steps as f32) / 8.0).ceil() as usize).clamp(2, 8);
    let total_segs = steps * arc_sub;

    let mut cs: Vec<(f32, f32)> = Vec::with_capacity(total_segs + 1);
    for j in 0..=total_segs {
        if is_full_turn && j == total_segs {
            cs.push(cs[0]);
        } else {
            let u = j as f32 / total_segs as f32;
            let ang = if cw {
                start_rad - u * sweep_rad
            } else {
                start_rad + u * sweep_rad
            };
            cs.push((ang.cos(), ang.sin()));
        }
    }

    let pt = |j: usize, r: f32, z: f32| -> Vec3 {
        if r <= 1e-5 {
            Vec3::new(center_mm.x, center_mm.y, z)
        } else {
            let (ca, sa) = cs[j];
            Vec3::new(center_mm.x + ca * r, center_mm.y + sa * r, z)
        }
    };

    let emit_q = |out: &mut WallMesh, a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
        if cw {
            let n = (d - a).cross(c - a).normalize_or(Vec3::Z);
            emit_quad_p(out, a, d, c, b, n, mat_id, obj_id);
        } else {
            let n = (b - a).cross(c - a).normalize_or(Vec3::Z);
            emit_quad_p(out, a, b, c, d, n, mat_id, obj_id);
        }
    };
    let emit_t = |out: &mut WallMesh, a: Vec3, b: Vec3, c: Vec3| {
        if cw {
            let n = (c - a).cross(b - a).normalize_or(Vec3::Z);
            emit_tri_p(out, a, c, b, n, mat_id, obj_id);
        } else {
            let n = (b - a).cross(c - a).normalize_or(Vec3::Z);
            emit_tri_p(out, a, b, c, n, mat_id, obj_id);
        }
    };
    let emit_zip = |out: &mut WallMesh, p_left: &[Vec3], p_right: &[Vec3], flip_ccw: bool| {
        let flip = flip_ccw ^ cw;
        let base_cross = if p_left.len() >= 2 {
            (p_right[0] - p_left[0]).cross(p_left[1] - p_left[0])
        } else {
            (p_right[1] - p_left[0]).cross(p_left[0] - p_right[0])
        };
        let n = if flip { -base_cross } else { base_cross }.normalize_or(Vec3::X);
        emit_vertical_strip_zipper(out, p_left, p_right, n, flip, mat_id, obj_id);
    };

    // Prepare open-underside geometry parameters & check full-turn clearance
    let tread_t = (step_h * 0.58).min((step_h - 0.18).max(0.25)).max(0.25);
    let mut t_top = Vec::with_capacity(steps);
    let mut t_bot = Vec::with_capacity(steps);
    for k in 0..steps {
        let zt_k = total_h * ((k + 1) as f32 / steps as f32);
        let zb_k = (zt_k - tread_t).max(0.25);
        t_top.push(zt_k);
        t_bot.push(zb_k);
    }

    let want_rails = obj.stairs.side_rails && band_w > 5.0;
    let top_extra_open = if want_rails {
        (total_h * 0.14).clamp(step_h + 1.0, (step_h + 7.5).max(8.5))
    } else {
        step_h + 0.6
    };
    let mut zb_open = Vec::with_capacity(total_segs + 1);
    let mut zt_open = Vec::with_capacity(total_segs + 1);
    for j in 0..=total_segs {
        let z_j = total_h * (j as f32 / total_segs as f32);
        let k_right = (j / arc_sub).min(steps - 1);
        let mut z_low = if j == 0 {
            0.0
        } else {
            (z_j - tread_t - 1.4).max(0.0)
        };
        if j > 0 {
            let k_left = ((j - 1) / arc_sub).min(steps - 1);
            z_low = z_low.min((t_bot[k_left] - 0.14).max(0.0));
        }
        if j < total_segs {
            z_low = z_low.min((t_bot[k_right] - 0.14).max(0.0));
        }
        zb_open.push(z_low);
        zt_open.push(z_j + top_extra_open);
    }

    let open_possible = !obj.stairs.solid_base
        && t_bot.iter().zip(t_top.iter().skip(1).chain(std::iter::once(&total_h))).all(|_| true)
        && (1..steps).all(|k| t_bot[k] > t_top[k - 1] + 0.12)
        && (!is_full_turn || !has_hole || zb_open[total_segs] > zt_open[0] + 0.4)
        && (!is_full_turn || has_hole || !want_rails || zb_open[total_segs] > zt_open[0] + 0.4);

    if open_possible {
        let stringer_w = (band_w * 0.16).clamp(1.2, (band_w * 0.25).min(3.8));
        let emit_helical_stringer = |out: &mut WallMesh,
                                         r_s_in: f32,
                                         r_s_out: f32,
                                         face_treads_on_outer: bool| {
            let (r_tread_side, norm_flip, face_norm_flip) = if face_treads_on_outer {
                (r_s_out, true, false)
            } else {
                (r_s_in, false, true)
            };
            let (r_ext_side, ext_flip) = if face_treads_on_outer {
                (r_s_in, true)
            } else {
                (r_s_out, false)
            };
            let _ = norm_flip;

            for k in 0..steps {
                let j_start = k * arc_sub;
                for s in 0..arc_sub {
                    let ja = j_start + s;
                    let jb = ja + 1;
                    // Stringer bottom & top
                    emit_q(
                        out,
                        pt(ja, r_s_in, zb_open[ja]),
                        pt(jb, r_s_in, zb_open[jb]),
                        pt(jb, r_s_out, zb_open[jb]),
                        pt(ja, r_s_out, zb_open[ja]),
                    );
                    emit_q(
                        out,
                        pt(ja, r_s_in, zt_open[ja]),
                        pt(ja, r_s_out, zt_open[ja]),
                        pt(jb, r_s_out, zt_open[jb]),
                        pt(jb, r_s_in, zt_open[jb]),
                    );
                    // External wall (away from treads)
                    let ext_l = [pt(ja, r_ext_side, zb_open[ja]), pt(ja, r_ext_side, zt_open[ja])];
                    let ext_r = [pt(jb, r_ext_side, zb_open[jb]), pt(jb, r_ext_side, zt_open[jb])];
                    emit_zip(out, &ext_l, &ext_r, ext_flip);

                    // Tread-facing conformal walls below and above tread k
                    let mut low_l = vec![zb_open[ja]];
                    if s == 0 && k > 0 {
                        low_l.push(t_bot[k - 1]);
                        low_l.push(t_top[k - 1]);
                    }
                    low_l.push(t_bot[k]);
                    let low_r = vec![zb_open[jb], t_bot[k]];
                    let low_lp: Vec<Vec3> = low_l.iter().map(|&z| pt(ja, r_tread_side, z)).collect();
                    let low_rp: Vec<Vec3> = low_r.iter().map(|&z| pt(jb, r_tread_side, z)).collect();
                    emit_zip(out, &low_lp, &low_rp, face_norm_flip);

                    let up_l = vec![t_top[k], zt_open[ja]];
                    let mut up_r = vec![t_top[k]];
                    if s + 1 == arc_sub && k + 1 < steps {
                        up_r.push(t_bot[k + 1]);
                        up_r.push(t_top[k + 1]);
                    }
                    up_r.push(zt_open[jb]);
                    let up_lp: Vec<Vec3> = up_l.iter().map(|&z| pt(ja, r_tread_side, z)).collect();
                    let up_rp: Vec<Vec3> = up_r.iter().map(|&z| pt(jb, r_tread_side, z)).collect();
                    emit_zip(out, &up_lp, &up_rp, face_norm_flip);
                }
            }

            // Front (j = 0) and Back (j = total_segs) endcaps conformal with step 0 & last step tread
            let (j0_l, j0_r, jn_l, jn_r) = if face_treads_on_outer {
                (
                    vec![pt(0, r_s_in, zb_open[0]), pt(0, r_s_in, zt_open[0])],
                    vec![
                        pt(0, r_s_out, zb_open[0]),
                        pt(0, r_s_out, t_bot[0]),
                        pt(0, r_s_out, t_top[0]),
                        pt(0, r_s_out, zt_open[0]),
                    ],
                    vec![pt(total_segs, r_s_in, zb_open[total_segs]), pt(total_segs, r_s_in, zt_open[total_segs])],
                    vec![
                        pt(total_segs, r_s_out, zb_open[total_segs]),
                        pt(total_segs, r_s_out, t_bot[steps - 1]),
                        pt(total_segs, r_s_out, t_top[steps - 1]),
                        pt(total_segs, r_s_out, zt_open[total_segs]),
                    ],
                )
            } else {
                (
                    vec![
                        pt(0, r_s_in, zb_open[0]),
                        pt(0, r_s_in, t_bot[0]),
                        pt(0, r_s_in, t_top[0]),
                        pt(0, r_s_in, zt_open[0]),
                    ],
                    vec![pt(0, r_s_out, zb_open[0]), pt(0, r_s_out, zt_open[0])],
                    vec![
                        pt(total_segs, r_s_in, zb_open[total_segs]),
                        pt(total_segs, r_s_in, t_bot[steps - 1]),
                        pt(total_segs, r_s_in, t_top[steps - 1]),
                        pt(total_segs, r_s_in, zt_open[total_segs]),
                    ],
                    vec![pt(total_segs, r_s_out, zb_open[total_segs]), pt(total_segs, r_s_out, zt_open[total_segs])],
                )
            };
            emit_zip(out, &j0_l, &j0_r, false);
            emit_zip(out, &jn_l, &jn_r, true);
        };

        if has_hole {
            let r_i_out = r_in + stringer_w;
            let r_o_in = r_out - stringer_w;
            for k in 0..steps {
                let j_start = k * arc_sub;
                let j_end = j_start + arc_sub;
                for s in 0..arc_sub {
                    let ja = j_start + s;
                    let jb = ja + 1;
                    emit_q(
                        out,
                        pt(ja, r_i_out, t_bot[k]),
                        pt(jb, r_i_out, t_bot[k]),
                        pt(jb, r_o_in, t_bot[k]),
                        pt(ja, r_o_in, t_bot[k]),
                    );
                    emit_q(
                        out,
                        pt(ja, r_i_out, t_top[k]),
                        pt(ja, r_o_in, t_top[k]),
                        pt(jb, r_o_in, t_top[k]),
                        pt(jb, r_i_out, t_top[k]),
                    );
                }
                emit_q(
                    out,
                    pt(j_start, r_i_out, t_bot[k]),
                    pt(j_start, r_o_in, t_bot[k]),
                    pt(j_start, r_o_in, t_top[k]),
                    pt(j_start, r_i_out, t_top[k]),
                );
                emit_q(
                    out,
                    pt(j_end, r_o_in, t_bot[k]),
                    pt(j_end, r_i_out, t_bot[k]),
                    pt(j_end, r_i_out, t_top[k]),
                    pt(j_end, r_o_in, t_top[k]),
                );
            }
            emit_helical_stringer(out, r_in, r_i_out, true);
            emit_helical_stringer(out, r_o_in, r_out, false);
            return;
        }

        // Full-radius open stairs: solid central newel column + cantilevered treads (+ optional outer rail stringer)
        let r_core = (r_out * 0.18).clamp(2.2, 5.5).min(r_out * 0.35);
        let r_o_in = (r_out - stringer_w).max(r_core + 1.0);
        let use_outer_str = want_rails && r_o_in > r_core + 1.2;
        let r_tread_out = if use_outer_str { r_o_in } else { r_out };

        // Core bottom & top circle fans
        for ja in 0..total_segs {
            let jb = ja + 1;
            emit_t(out, pt(0, 0.0, 0.0), pt(jb, r_core, 0.0), pt(ja, r_core, 0.0));
            emit_t(
                out,
                pt(0, 0.0, total_h),
                pt(ja, r_core, total_h),
                pt(jb, r_core, total_h),
            );
        }

        // Core endcaps along theta = 0 / total_segs when not a closed 360 cylinder
        if !is_full_turn {
            emit_zip(
                out,
                &[pt(0, 0.0, 0.0), pt(0, 0.0, total_h)],
                &[
                    pt(0, r_core, 0.0),
                    pt(0, r_core, t_bot[0]),
                    pt(0, r_core, t_top[0]),
                    pt(0, r_core, total_h),
                ],
                false,
            );
            emit_zip(
                out,
                &[pt(total_segs, 0.0, 0.0), pt(total_segs, 0.0, total_h)],
                &[
                    pt(total_segs, r_core, 0.0),
                    pt(total_segs, r_core, t_bot[steps - 1]),
                    pt(total_segs, r_core, total_h),
                ],
                true,
            );
        }

        // Core cylindrical wall + treads
        for k in 0..steps {
            let j_start = k * arc_sub;
            let j_end = j_start + arc_sub;
            for s in 0..arc_sub {
                let ja = j_start + s;
                let jb = ja + 1;
                // Tread top & bottom
                emit_q(
                    out,
                    pt(ja, r_core, t_bot[k]),
                    pt(jb, r_core, t_bot[k]),
                    pt(jb, r_tread_out, t_bot[k]),
                    pt(ja, r_tread_out, t_bot[k]),
                );
                emit_q(
                    out,
                    pt(ja, r_core, t_top[k]),
                    pt(ja, r_tread_out, t_top[k]),
                    pt(jb, r_tread_out, t_top[k]),
                    pt(jb, r_core, t_top[k]),
                );
                if !use_outer_str {
                    emit_q(
                        out,
                        pt(ja, r_out, t_bot[k]),
                        pt(jb, r_out, t_bot[k]),
                        pt(jb, r_out, t_top[k]),
                        pt(ja, r_out, t_top[k]),
                    );
                }

                // Core wall below tread k
                let mut low_l = vec![0.0];
                if s == 0 && k > 0 {
                    low_l.push(t_bot[k - 1]);
                    low_l.push(t_top[k - 1]);
                }
                low_l.push(t_bot[k]);
                let mut low_r = vec![0.0];
                if is_full_turn && k + 1 == steps && s + 1 == arc_sub {
                    low_r.push(t_bot[0]);
                    low_r.push(t_top[0]);
                }
                low_r.push(t_bot[k]);
                let low_lp: Vec<Vec3> = low_l.iter().map(|&z| pt(ja, r_core, z)).collect();
                let low_rp: Vec<Vec3> = low_r.iter().map(|&z| pt(jb, r_core, z)).collect();
                emit_zip(out, &low_lp, &low_rp, false);

                // Core wall above tread k (steps < steps - 1)
                if k + 1 < steps {
                    let mut up_l = vec![t_top[k]];
                    if is_full_turn && k == 0 && s == 0 {
                        up_l.push(t_bot[steps - 1]);
                    }
                    up_l.push(total_h);
                    let mut up_r = vec![t_top[k]];
                    if s + 1 == arc_sub && k + 1 < steps {
                        up_r.push(t_bot[k + 1]);
                        up_r.push(t_top[k + 1]);
                    }
                    if *up_r.last().unwrap_or(&0.0) < total_h - 1e-4 {
                        up_r.push(total_h);
                    }
                    let up_lp: Vec<Vec3> = up_l.iter().map(|&z| pt(ja, r_core, z)).collect();
                    let up_rp: Vec<Vec3> = up_r.iter().map(|&z| pt(jb, r_core, z)).collect();
                    emit_zip(out, &up_lp, &up_rp, false);
                }
            }
            emit_q(
                out,
                pt(j_start, r_core, t_bot[k]),
                pt(j_start, r_tread_out, t_bot[k]),
                pt(j_start, r_tread_out, t_top[k]),
                pt(j_start, r_core, t_top[k]),
            );
            emit_q(
                out,
                pt(j_end, r_tread_out, t_bot[k]),
                pt(j_end, r_core, t_bot[k]),
                pt(j_end, r_core, t_top[k]),
                pt(j_end, r_tread_out, t_top[k]),
            );
        }

        if use_outer_str {
            emit_helical_stringer(out, r_o_in, r_out, false);
        }
        return;
    }

    // Solid-base helical spiral stairs (with or without outer helical curb/rail)
    let use_rail = want_rails && band_w > 7.0;
    let rail_w = if use_rail {
        (band_w * 0.14).clamp(1.6, 3.6)
    } else {
        0.0
    };
    let r_rail = r_out - rail_w;
    let mut rail_h = (total_h * 0.14).clamp(step_h + 1.0, (step_h + 7.5).max(8.5));
    if is_full_turn {
        rail_h = rail_h.min((total_h - 0.5 * step_h).max(step_h + 0.4));
    }
    let r_top: Vec<f32> = (0..=total_segs)
        .map(|j| total_h * (j as f32 / total_segs as f32) + rail_h)
        .collect();
    let z_step0 = total_h / steps as f32;
    let z_back0 = if is_full_turn { z_step0 } else { 0.0 };

    if !use_rail {
        for k in 0..steps {
            let z0 = total_h * (k as f32 / steps as f32);
            let z1 = total_h * ((k + 1) as f32 / steps as f32);
            let j_start = k * arc_sub;

            for s in 0..arc_sub {
                let ja = j_start + s;
                let jb = ja + 1;
                if has_hole {
                    emit_q(
                        out,
                        pt(ja, r_in, 0.0),
                        pt(jb, r_in, 0.0),
                        pt(jb, r_out, 0.0),
                        pt(ja, r_out, 0.0),
                    );
                    emit_q(
                        out,
                        pt(ja, r_in, z1),
                        pt(ja, r_out, z1),
                        pt(jb, r_out, z1),
                        pt(jb, r_in, z1),
                    );
                } else {
                    emit_t(out, pt(0, 0.0, 0.0), pt(jb, r_out, 0.0), pt(ja, r_out, 0.0));
                    emit_t(out, pt(0, 0.0, z1), pt(ja, r_out, z1), pt(jb, r_out, z1));
                }

                let mut l_zs = vec![0.0];
                if s == 0 && k > 0 {
                    l_zs.push(z0);
                }
                l_zs.push(z1);
                let mut r_zs = vec![0.0];
                if is_full_turn && k + 1 == steps && s + 1 == arc_sub {
                    r_zs.push(z_step0);
                }
                r_zs.push(z1);

                let out_l: Vec<Vec3> = l_zs.iter().map(|&z| pt(ja, r_out, z)).collect();
                let out_r: Vec<Vec3> = r_zs.iter().map(|&z| pt(jb, r_out, z)).collect();
                emit_zip(out, &out_l, &out_r, false);

                if has_hole {
                    let in_l: Vec<Vec3> = l_zs.iter().map(|&z| pt(ja, r_in, z)).collect();
                    let in_r: Vec<Vec3> = r_zs.iter().map(|&z| pt(jb, r_in, z)).collect();
                    emit_zip(out, &in_l, &in_r, true);
                }
            }

            if !(k == 0 && is_full_turn) {
                emit_q(
                    out,
                    pt(j_start, r_in, z0),
                    pt(j_start, r_out, z0),
                    pt(j_start, r_out, z1),
                    pt(j_start, r_in, z1),
                );
            }
        }

        let start_m = if is_full_turn { 1 } else { 0 };
        let inner_back: Vec<Vec3> = if !has_hole {
            (start_m..=steps)
                .map(|m| pt(total_segs, r_in, total_h * (m as f32 / steps as f32)))
                .collect()
        } else {
            vec![pt(total_segs, r_in, z_back0), pt(total_segs, r_in, total_h)]
        };
        let outer_back = vec![pt(total_segs, r_out, z_back0), pt(total_segs, r_out, total_h)];
        emit_zip(out, &inner_back, &outer_back, true);
    } else {
        for k in 0..steps {
            let z0 = total_h * (k as f32 / steps as f32);
            let z1 = total_h * ((k + 1) as f32 / steps as f32);
            let j_start = k * arc_sub;

            for s in 0..arc_sub {
                let ja = j_start + s;
                let jb = ja + 1;

                if has_hole {
                    emit_q(
                        out,
                        pt(ja, r_in, 0.0),
                        pt(jb, r_in, 0.0),
                        pt(jb, r_rail, 0.0),
                        pt(ja, r_rail, 0.0),
                    );
                    emit_q(
                        out,
                        pt(ja, r_in, z1),
                        pt(ja, r_rail, z1),
                        pt(jb, r_rail, z1),
                        pt(jb, r_in, z1),
                    );
                } else {
                    emit_t(out, pt(0, 0.0, 0.0), pt(jb, r_rail, 0.0), pt(ja, r_rail, 0.0));
                    emit_t(out, pt(0, 0.0, z1), pt(ja, r_rail, z1), pt(jb, r_rail, z1));
                }
                emit_q(
                    out,
                    pt(ja, r_rail, 0.0),
                    pt(jb, r_rail, 0.0),
                    pt(jb, r_out, 0.0),
                    pt(ja, r_out, 0.0),
                );
                emit_q(
                    out,
                    pt(ja, r_rail, r_top[ja]),
                    pt(ja, r_out, r_top[ja]),
                    pt(jb, r_out, r_top[jb]),
                    pt(jb, r_rail, r_top[jb]),
                );

                // Outer rail cylinder wall (r_out)
                let out_l = [pt(ja, r_out, 0.0), pt(ja, r_out, r_top[ja])];
                let mut out_r_zs = vec![0.0];
                if is_full_turn && k + 1 == steps && s + 1 == arc_sub {
                    out_r_zs.push(rail_h);
                }
                out_r_zs.push(r_top[jb]);
                let out_r: Vec<Vec3> = out_r_zs.iter().map(|&z| pt(jb, r_out, z)).collect();
                emit_zip(out, &out_l, &out_r, false);

                // Inner tread well wall (r_in)
                if has_hole {
                    let mut l_zs = vec![0.0];
                    if s == 0 && k > 0 {
                        l_zs.push(z0);
                    }
                    l_zs.push(z1);
                    let mut r_zs = vec![0.0];
                    if is_full_turn && k + 1 == steps && s + 1 == arc_sub {
                        r_zs.push(z_step0);
                    }
                    r_zs.push(z1);
                    let in_l: Vec<Vec3> = l_zs.iter().map(|&z| pt(ja, r_in, z)).collect();
                    let in_r: Vec<Vec3> = r_zs.iter().map(|&z| pt(jb, r_in, z)).collect();
                    emit_zip(out, &in_l, &in_r, true);
                }

                // Exposed inner face of outer rail above tread z1 (r_rail, facing -r)
                let rl = [pt(ja, r_rail, z1), pt(ja, r_rail, r_top[ja])];
                let mut rr_zs = vec![z1];
                if s + 1 == arc_sub && k + 1 < steps {
                    rr_zs.push(total_h * ((k + 2) as f32 / steps as f32));
                }
                rr_zs.push(r_top[jb]);
                let rr: Vec<Vec3> = rr_zs.iter().map(|&z| pt(jb, r_rail, z)).collect();
                emit_zip(out, &rl, &rr, true);
            }

            if !(k == 0 && is_full_turn) {
                emit_q(
                    out,
                    pt(j_start, r_in, z0),
                    pt(j_start, r_rail, z0),
                    pt(j_start, r_rail, z1),
                    pt(j_start, r_in, z1),
                );
            }
        }

        if !is_full_turn {
            emit_zip(
                out,
                &[
                    pt(0, r_rail, 0.0),
                    pt(0, r_rail, z_step0),
                    pt(0, r_rail, rail_h),
                ],
                &[pt(0, r_out, 0.0), pt(0, r_out, rail_h)],
                false,
            );
        }

        let start_m = if is_full_turn { 1 } else { 0 };
        let tread_inner_back: Vec<Vec3> = if !has_hole {
            (start_m..=steps)
                .map(|m| pt(total_segs, r_in, total_h * (m as f32 / steps as f32)))
                .collect()
        } else {
            vec![pt(total_segs, r_in, z_back0), pt(total_segs, r_in, total_h)]
        };
        let mut tread_outer_zs = vec![z_back0];
        if is_full_turn && rail_h > z_back0 + 1e-4 && rail_h < total_h - 1e-4 {
            tread_outer_zs.push(rail_h);
        }
        tread_outer_zs.push(total_h);
        let tread_outer_back: Vec<Vec3> = tread_outer_zs
            .iter()
            .map(|&z| pt(total_segs, r_rail, z))
            .collect();
        emit_zip(out, &tread_inner_back, &tread_outer_back, true);

        let rail_z0 = if is_full_turn { rail_h } else { 0.0 };
        let mut rail_in_zs = vec![rail_z0];
        if total_h > rail_z0 + 1e-4 {
            rail_in_zs.push(total_h);
        }
        rail_in_zs.push(r_top[total_segs]);
        let rail_in_back: Vec<Vec3> = rail_in_zs
            .iter()
            .map(|&z| pt(total_segs, r_rail, z))
            .collect();
        let rail_out_back = vec![
            pt(total_segs, r_out, rail_z0),
            pt(total_segs, r_out, r_top[total_segs]),
        ];
        emit_zip(out, &rail_in_back, &rail_out_back, true);
    }
}

fn append_ladder_mesh(out: &mut WallMesh, obj: &VectorObject, scene: &SceneConfig) {
    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let Some((origin, e_u, e_v, width_u, depth_v)) = connector_frame_mm(obj, sq_mm) else {
        return;
    };
    let total_h = scene.connector_target_height_mm(obj).max(4.0);
    let rail_t = obj
        .ladder
        .rail_thickness_mm
        .clamp(1.6, (width_u * 0.35).min(8.0));
    let rungs = obj.ladder.rung_count.clamp(2, 20) as usize;
    let mat_id = obj.ladder.material.material_id();
    let obj_id = obj.id as f32;

    let pt3 = |u: f32, v: f32, z: f32| -> Vec3 {
        let p2 = origin + e_u * u + e_v * v;
        Vec3::new(p2.x, p2.y, z)
    };
    let e_u3 = Vec3::new(e_u.x, e_u.y, 0.0);
    let e_v3 = Vec3::new(e_v.x, e_v.y, 0.0);

    let rail_top_z = total_h + 2.5;
    let max_shift = (width_u - rail_t - 1.5).max(0.0);
    let lean_tan = obj.ladder.lean_angle_deg.clamp(0.0, 25.0).to_radians().tan();
    let shift = (rail_top_z * lean_tan).min(max_shift);
    let u_bot = 0.5 * (width_u - shift);
    let hr = rail_t * 0.5;
    let h_rung = (hr * 0.72).clamp(0.45, (hr - 0.12).max(0.45));

    let max_ladder_w = (depth_v - 1.2).max(rail_t * 2.6);
    let ladder_w = (depth_v * 0.64).clamp(rail_t * 2.6, max_ladder_w);
    let v_left0 = 0.5 * (depth_v - ladder_w);
    let v_left1 = v_left0 + rail_t;
    let v_right1 = v_left0 + ladder_w;
    let v_right0 = v_right1 - rail_t;

    // Single conformal sheared-grid boundary extraction fusing rails + rungs with zero internal faces
    let du_coords = [-hr, -h_rung, h_rung, hr];
    let v_coords = [v_left0, v_left1, v_right0, v_right1];
    let rung_step_z = total_h / (rungs + 1) as f32;
    let rung_half_z = (hr * 0.72).clamp(0.35, (rung_step_z * 0.36).max(0.35));

    let mut z_coords = Vec::with_capacity(2 * rungs + 2);
    z_coords.push(0.0_f32);
    for r in 1..=rungs {
        let z_mid = rung_step_z * r as f32;
        z_coords.push((z_mid - rung_half_z).max(0.12));
        z_coords.push((z_mid + rung_half_z).min(rail_top_z - 0.12));
    }
    z_coords.push(rail_top_z);

    let nz = z_coords.len() - 1;
    let is_solid = |iu: usize, iv: usize, iz: usize| -> bool {
        if iv == 0 || iv == 2 {
            true
        } else {
            iu == 1 && (iz % 2 == 1)
        }
    };
    let lp = |iu: usize, iv: usize, iz: usize| -> Vec3 {
        let z = z_coords[iz];
        let u = u_bot + shift * (z / rail_top_z) + du_coords[iu];
        pt3(u, v_coords[iv], z)
    };

    for iu in 0..3 {
        for iv in 0..3 {
            for iz in 0..nz {
                if !is_solid(iu, iv, iz) {
                    continue;
                }
                if iu == 0 || !is_solid(iu - 1, iv, iz) {
                    emit_quad_p(
                        out,
                        lp(iu, iv + 1, iz),
                        lp(iu, iv, iz),
                        lp(iu, iv, iz + 1),
                        lp(iu, iv + 1, iz + 1),
                        -e_u3,
                        mat_id,
                        obj_id,
                    );
                }
                if iu == 2 || !is_solid(iu + 1, iv, iz) {
                    emit_quad_p(
                        out,
                        lp(iu + 1, iv, iz),
                        lp(iu + 1, iv + 1, iz),
                        lp(iu + 1, iv + 1, iz + 1),
                        lp(iu + 1, iv, iz + 1),
                        e_u3,
                        mat_id,
                        obj_id,
                    );
                }
                if iv == 0 || !is_solid(iu, iv - 1, iz) {
                    emit_quad_p(
                        out,
                        lp(iu, iv, iz),
                        lp(iu + 1, iv, iz),
                        lp(iu + 1, iv, iz + 1),
                        lp(iu, iv, iz + 1),
                        -e_v3,
                        mat_id,
                        obj_id,
                    );
                }
                if iv == 2 || !is_solid(iu, iv + 1, iz) {
                    emit_quad_p(
                        out,
                        lp(iu + 1, iv + 1, iz),
                        lp(iu, iv + 1, iz),
                        lp(iu, iv + 1, iz + 1),
                        lp(iu + 1, iv + 1, iz + 1),
                        e_v3,
                        mat_id,
                        obj_id,
                    );
                }
                if iz == 0 || !is_solid(iu, iv, iz - 1) {
                    emit_quad_p(
                        out,
                        lp(iu, iv, iz),
                        lp(iu, iv + 1, iz),
                        lp(iu + 1, iv + 1, iz),
                        lp(iu + 1, iv, iz),
                        -Vec3::Z,
                        mat_id,
                        obj_id,
                    );
                }
                if iz + 1 == nz || !is_solid(iu, iv, iz + 1) {
                    emit_quad_p(
                        out,
                        lp(iu, iv, iz + 1),
                        lp(iu + 1, iv, iz + 1),
                        lp(iu + 1, iv + 1, iz + 1),
                        lp(iu, iv + 1, iz + 1),
                        Vec3::Z,
                        mat_id,
                        obj_id,
                    );
                }
            }
        }
    }
}

fn append_rock_cluster_mesh(
    out: &mut WallMesh,
    obj: &VectorObject,
    scene: &SceneConfig,
    wall_margin_mm: f32,
    geometry_only: bool,
    lod_scale: f32,
) {
    if !obj.is_rocks() {
        return;
    }
    let blockers = collect_wall_priority_footprints(scene, obj.id);
    let rocks = compute_rock_placements(obj, &scene.grid, &blockers, wall_margin_mm);
    if rocks.is_empty() {
        return;
    }

    let obj_id = obj.id as f32;
    if geometry_only || lod_scale >= 2.2 {
        let coarse_tpl = build_unit_icosphere(1);
        for rock in rocks {
            emit_cleaved_rock(out, &coarse_tpl, rock, obj.rocks.jaggedness, 7.0, obj_id);
        }
        return;
    }

    let templates = [
        build_unit_icosphere(1),
        build_unit_icosphere(2),
        build_unit_icosphere(if lod_scale >= 1.35 { 2 } else { 3 }),
    ];
    for rock in rocks {
        let r_dom = rock.rx.max(rock.ry);
        let template = if r_dom >= 7.5 {
            &templates[2]
        } else if r_dom >= 3.8 {
            &templates[1]
        } else {
            &templates[0]
        };
        emit_cleaved_rock(out, template, rock, obj.rocks.jaggedness, 7.0, obj_id);
    }
}

struct UnitSphereTemplate {
    dirs: Vec<Vec3>,
    triangles: Vec<[usize; 3]>,
}

fn build_unit_icosphere(subdivisions: u32) -> UnitSphereTemplate {
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let raw_verts: [(f32, f32, f32); 12] = [
        (-1.0, phi, 0.0),
        (1.0, phi, 0.0),
        (-1.0, -phi, 0.0),
        (1.0, -phi, 0.0),
        (0.0, -1.0, phi),
        (0.0, 1.0, phi),
        (0.0, -1.0, -phi),
        (0.0, 1.0, -phi),
        (phi, 0.0, -1.0),
        (phi, 0.0, 1.0),
        (-phi, 0.0, -1.0),
        (-phi, 0.0, 1.0),
    ];
    let mut dirs: Vec<Vec3> = raw_verts
        .iter()
        .map(|&(x, y, z)| Vec3::new(x, y, z).normalize())
        .collect();

    let raw_faces: [[usize; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let mut triangles: Vec<[usize; 3]> = raw_faces
        .iter()
        .map(|&[a, b, c]| {
            let v0 = dirs[a];
            let v1 = dirs[b];
            let v2 = dirs[c];
            if (v1 - v0).cross(v2 - v0).dot(v0) >= 0.0 {
                [a, b, c]
            } else {
                [a, c, b]
            }
        })
        .collect();

    for _ in 0..subdivisions {
        let mut edge_cache: std::collections::HashMap<(usize, usize), usize> =
            std::collections::HashMap::with_capacity(triangles.len() * 2);
        let mut midpoint = |a: usize, b: usize| -> usize {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = edge_cache.get(&key) {
                return idx;
            }
            let idx = dirs.len();
            dirs.push((dirs[a] + dirs[b]).normalize());
            edge_cache.insert(key, idx);
            idx
        };

        let mut next_tris = Vec::with_capacity(triangles.len() * 4);
        for &[a, b, c] in &triangles {
            let ab = midpoint(a, b);
            let bc = midpoint(b, c);
            let ca = midpoint(c, a);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        triangles = next_tris;
    }

    UnitSphereTemplate { dirs, triangles }
}

#[derive(Clone, Copy)]
enum RockArchetype {
    BlockyGranite,
    TiltedSlab,
    CraggySpire,
    AngularShard,
}

fn emit_cleaved_rock(
    out: &mut WallMesh,
    template: &UnitSphereTemplate,
    rock: RockPlacement,
    jaggedness: f32,
    material_id: f32,
    obj_id: f32,
) {
    let jag = jaggedness.clamp(0.1, 1.0);
    let mut rng_state = rock.seed ^ 0x9E37_79B9;
    if rng_state == 0 {
        rng_state = 0x6C07_8965;
    }
    let mut next_f32 = || -> f32 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        (rng_state & 0x00FF_FFFF) as f32 / 16_777_215.0
    };

    let archetype = match (rock.seed ^ (rock.seed >> 7)) % 4 {
        0 => RockArchetype::BlockyGranite,
        1 => RockArchetype::TiltedSlab,
        2 => RockArchetype::CraggySpire,
        _ => RockArchetype::AngularShard,
    };

    // Normalized interior origin so z_norm = 0 lies strictly on the floor plane Z = 0.
    let z_center_norm = 0.34_f32;
    let mut planes: Vec<(Vec3, f32)> = Vec::with_capacity(20);
    // Keep top bounded safely inside the local height envelope.
    planes.push((Vec3::Z, 0.72 - 0.14 * next_f32()));

    let az_base = next_f32() * std::f32::consts::TAU;
    let rand_dir = |az: f32, elev: f32| -> Vec3 {
        let ce = elev.cos();
        Vec3::new(az.cos() * ce, az.sin() * ce, elev.sin()).normalize()
    };

    let (strata_axis, strata_freq, strata_amp, crack_amp) = match archetype {
        RockArchetype::BlockyGranite => {
            for k in 0..4 {
                let az = az_base + (k as f32) * std::f32::consts::FRAC_PI_2 + (next_f32() - 0.5) * 0.28;
                let elev = 0.06 + next_f32() * 0.26;
                planes.push((rand_dir(az, elev), 0.64 + next_f32() * 0.28));
            }
            // Sloped crystalline crown + shoulder chamfers
            let crown_az = az_base + next_f32() * std::f32::consts::TAU;
            planes.push((rand_dir(crown_az, 1.05 + next_f32() * 0.32), 0.54 + next_f32() * 0.16));
            for _ in 0..4 {
                let az = next_f32() * std::f32::consts::TAU;
                let elev = 0.42 + next_f32() * 0.58;
                planes.push((rand_dir(az, elev), 0.62 + next_f32() * 0.28));
            }
            let axis = rand_dir(az_base + 0.3, 1.38);
            (axis, 5.0 + 3.0 * next_f32(), 0.028 * jag, 0.055 * jag)
        }
        RockArchetype::TiltedSlab => {
            let bed_az = az_base;
            let bed_elev = 0.84 + next_f32() * 0.34;
            let bed_n = rand_dir(bed_az, bed_elev);
            planes.push((bed_n, 0.40 + next_f32() * 0.16));
            planes.push((
                rand_dir(bed_az + (next_f32() - 0.5) * 0.4, bed_elev - 0.25),
                0.46 + next_f32() * 0.18,
            ));
            // Steep cleavage walls roughly orthogonal to bedding plane
            let t1 = if bed_n.z.abs() < 0.9 {
                bed_n.cross(Vec3::Z).normalize()
            } else {
                bed_n.cross(Vec3::X).normalize()
            };
            let t2 = bed_n.cross(t1).normalize();
            let side_count = 5;
            for k in 0..side_count {
                let ang = (k as f32) * (std::f32::consts::TAU / side_count as f32)
                    + (next_f32() - 0.5) * 0.42;
                let n = (t1 * ang.cos() + t2 * ang.sin() + bed_n * ((next_f32() - 0.5) * 0.35))
                    .normalize();
                planes.push((n, 0.66 + next_f32() * 0.34));
            }
            (bed_n, 7.0 + 4.0 * next_f32(), 0.052 * jag, 0.048 * jag)
        }
        RockArchetype::CraggySpire => {
            let ridge_count = 6;
            for k in 0..ridge_count {
                let az = az_base
                    + (k as f32) * (std::f32::consts::TAU / ridge_count as f32)
                    + (next_f32() - 0.5) * 0.48;
                let elev = 0.28 + next_f32() * 0.68;
                planes.push((rand_dir(az, elev), 0.46 + next_f32() * 0.34));
            }
            for _ in 0..2 {
                let az = next_f32() * std::f32::consts::TAU;
                let elev = 0.75 + next_f32() * 0.50;
                planes.push((rand_dir(az, elev), 0.58 + next_f32() * 0.20));
            }
            let axis = rand_dir(az_base + 1.1, 1.25);
            (axis, 5.5 + 3.5 * next_f32(), 0.036 * jag, 0.072 * jag)
        }
        RockArchetype::AngularShard => {
            // Sharp diagonal cleavage + wedge side faces
            let split_az = az_base;
            planes.push((rand_dir(split_az, 0.68 + next_f32() * 0.42), 0.38 + next_f32() * 0.16));
            planes.push((
                rand_dir(split_az + std::f32::consts::PI + (next_f32() - 0.5) * 0.6, 0.32 + next_f32() * 0.35),
                0.48 + next_f32() * 0.26,
            ));
            for k in 0..4 {
                let az = split_az + 0.55 + (k as f32) * 1.45 + (next_f32() - 0.5) * 0.35;
                let elev = 0.08 + next_f32() * 0.46;
                planes.push((rand_dir(az, elev), 0.56 + next_f32() * 0.32));
            }
            let axis = rand_dir(split_az + 0.8, 1.12);
            (axis, 6.0 + 3.0 * next_f32(), 0.032 * jag, 0.062 * jag)
        }
    };

    // Secondary corner chipping planes for conchoidal / fractured edges
    let chip_count = 4 + ((jag * 4.0).round() as usize).min(4);
    for _ in 0..chip_count {
        let az = next_f32() * std::f32::consts::TAU;
        let elev = 0.15 + next_f32() * 0.95;
        planes.push((rand_dir(az, elev), 0.68 + next_f32() * 0.28));
    }

    let strata_phase = next_f32() * 10.0;
    let ux = Vec2::new(rock.rot_rad.cos(), rock.rot_rad.sin());
    let uy = Vec2::new(-ux.y, ux.x);
    let lean_ang = next_f32() * std::f32::consts::TAU;
    let lean_mag = 0.06 * jag;
    let lean_xy = Vec2::new(lean_ang.cos(), lean_ang.sin()) * lean_mag;

    let mut world_verts: Vec<Vec3> = Vec::with_capacity(template.dirs.len());
    for &dir in &template.dirs {
        let mut t_rock = 1.42_f32;
        let mut t_second = 1.42_f32;
        for &(n, d) in &planes {
            let denom = n.dot(dir);
            if denom > 1e-4 {
                let t = d / denom;
                if t < t_rock {
                    t_second = t_rock;
                    t_rock = t;
                } else if t < t_second {
                    t_second = t;
                }
            }
        }

        let t_floor = if dir.z < -1e-4 {
            z_center_norm / (-dir.z)
        } else {
            f32::INFINITY
        };
        let on_floor = t_floor <= t_rock + 1e-4;

        let p_norm = if on_floor {
            Vec3::new(dir.x * t_floor, dir.y * t_floor, 0.0)
        } else {
            let p_base = Vec3::new(dir.x * t_rock, dir.y * t_rock, z_center_norm + dir.z * t_rock);
            let warp = value_noise_3d(
                p_base.x * 1.45,
                p_base.y * 1.45,
                p_base.z * 1.45,
                rock.seed ^ 0xA11C,
            );
            let s_val = p_base.dot(strata_axis) * strata_freq + strata_phase + (warp - 0.5) * 0.85;
            let s_frac = s_val.rem_euclid(1.0);
            let strata_step = (smoothstep(0.66, 0.92, s_frac) - 0.5) * strata_amp;

            let nv_crack = value_noise_3d(
                p_base.x * 3.1,
                p_base.y * 3.1,
                p_base.z * 3.1,
                rock.seed ^ 0x51F0,
            );
            let ridge = 1.0 - (2.0 * (nv_crack - 0.5)).abs();
            let crack_cut = -crack_amp * ridge.powi(3);

            let edge_proximity = 1.0 - smoothstep(0.0, 0.14, t_second - t_rock);
            let nv_chip = value_noise_3d(
                p_base.x * 5.8,
                p_base.y * 5.8,
                p_base.z * 5.8,
                rock.seed ^ 0xC419,
            );
            let micro = (nv_chip - 0.5) * (0.032 + 0.052 * edge_proximity) * jag;

            let z_mm = (p_base.z.max(0.0)) * rock.height_mm;
            let floor_taper = smoothstep(0.0, 0.14, p_base.z) * smoothstep(0.0, 1.2, z_mm);
            let disp = (strata_step + crack_cut + micro) * floor_taper;

            let t_disp = (t_rock + disp).clamp(0.18, 1.38);
            let t_final = if dir.z < -1e-4 {
                t_disp.min(t_floor)
            } else {
                t_disp
            };
            let hit_floor_after = dir.z < -1e-4 && t_final >= t_floor - 1e-5;
            let z_norm = if hit_floor_after {
                0.0
            } else {
                (z_center_norm + dir.z * t_final).max(0.0)
            };
            Vec3::new(dir.x * t_final, dir.y * t_final, z_norm)
        };

        let p_xy_local = Vec2::new(p_norm.x, p_norm.y) + lean_xy * p_norm.z;
        let world_xy = rock.center + ux * (p_xy_local.x * rock.rx) + uy * (p_xy_local.y * rock.ry);
        let world_z = p_norm.z * rock.height_mm;
        world_verts.push(Vec3::new(world_xy.x, world_xy.y, world_z));
    }

    // Clamp radial XY footprint to <= 1.18 * rock.rx so protruding cleavage corners remain
    // strictly inside the priority clearance envelope without distorting Z = 0.0.
    let max_allow_xy = rock.rx.max(rock.ry) * 1.18;
    let mut actual_max_xy = 0.0_f32;
    for v in &world_verts {
        let d = (Vec2::new(v.x, v.y) - rock.center).length();
        actual_max_xy = actual_max_xy.max(d);
    }
    if actual_max_xy > max_allow_xy && actual_max_xy > 1e-4 {
        let s = max_allow_xy / actual_max_xy;
        for v in &mut world_verts {
            let rel = Vec2::new(v.x, v.y) - rock.center;
            let clamped = rock.center + rel * s;
            v.x = clamped.x;
            v.y = clamped.y;
        }
    }

    for &[i0, i1, i2] in &template.triangles {
        let p0 = world_verts[i0];
        let p1 = world_verts[i1];
        let p2 = world_verts[i2];
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        let n_arr = if n.length_squared() < 0.25 {
            [0.0, 0.0, 1.0]
        } else {
            n.to_array()
        };
        let base = out.vertices.len() as u32;
        out.vertices.push(MeshVertex {
            position: p0.to_array(),
            normal: n_arr,
            material_id,
            object_id: obj_id,
        });
        out.vertices.push(MeshVertex {
            position: p1.to_array(),
            normal: n_arr,
            material_id,
            object_id: obj_id,
        });
        out.vertices.push(MeshVertex {
            position: p2.to_array(),
            normal: n_arr,
            material_id,
            object_id: obj_id,
        });
        out.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
}

fn canonical_seg_lerp3(a: Vec3, b: Vec3, idx: usize, total: usize) -> Vec3 {
    if idx == 0 {
        return a;
    }
    if idx >= total {
        return b;
    }
    if (a.x, a.y, a.z) <= (b.x, b.y, b.z) {
        a.lerp(b, idx as f32 / total as f32)
    } else {
        b.lerp(a, (total - idx) as f32 / total as f32)
    }
}

fn build_explicit_subdivided_loop(
    edges: &[(Vec2, Vec2, usize, f32, f32)],
) -> (SubdividedLoop, Vec<f32>) {
    let mut pts: Vec<Vec2> = Vec::new();
    let mut arc_s: Vec<f32> = Vec::new();
    let mut local_heights: Vec<f32> = Vec::new();
    let mut subdiv_chains: Vec<(usize, usize, Vec<usize>)> = Vec::new();

    let mut cum = 0.0_f32;
    let mut corner_indices: Vec<usize> = Vec::with_capacity(edges.len());

    for &(p0, p1, n_seg, z0, z1) in edges {
        let segs = n_seg.max(1);
        let c0_idx = pts.len();
        corner_indices.push(c0_idx);
        pts.push(p0);
        arc_s.push(cum);
        local_heights.push(z0);

        let a3 = Vec3::new(p0.x, p0.y, z0);
        let b3 = Vec3::new(p1.x, p1.y, z1);
        let edge_len = p0.distance(p1);
        let mut mids = Vec::with_capacity(segs.saturating_sub(1));
        for k in 1..segs {
            let t = k as f32 / segs as f32;
            let p3 = canonical_seg_lerp3(a3, b3, k, segs);
            mids.push(pts.len());
            pts.push(Vec2::new(p3.x, p3.y));
            arc_s.push(cum + edge_len * t);
            local_heights.push(p3.z);
        }
        cum += edge_len;
        subdiv_chains.push((c0_idx, 0, mids));
    }

    let total_corners = corner_indices.len();
    for ci in 0..total_corners {
        subdiv_chains[ci].1 = corner_indices[(ci + 1) % total_corners];
    }

    let m = pts.len();
    let mut disp_n = Vec::with_capacity(m);
    for i in 0..m {
        let prev = pts[(i + m - 1) % m];
        let curr = pts[i];
        let next = pts[(i + 1) % m];
        let e0 = (curr - prev).normalize_or_zero();
        let e1 = (next - curr).normalize_or_zero();
        let n0 = Vec2::new(e0.y, -e0.x);
        let n1 = Vec2::new(e1.y, -e1.x);
        let avg = n0 + n1;
        let len = avg.length();
        if len > 1e-4 {
            let miter_dir = avg / len;
            let cos_half = miter_dir.dot(n1).max(0.45);
            disp_n.push(miter_dir / cos_half);
        } else {
            disp_n.push(n1);
        }
    }

    (
        SubdividedLoop {
            pts,
            arc_s,
            disp_n,
            subdiv_chains,
        },
        local_heights,
    )
}

fn emit_convex_bottom_cap(out: &mut WallMesh, center_2d: Vec2, pts: &[Vec2], obj_id: f32) {
    let m = pts.len();
    if m < 3 {
        return;
    }
    let base = out.vertices.len() as u32;
    out.vertices.push(MeshVertex {
        position: [center_2d.x, center_2d.y, 0.0],
        normal: [0.0, 0.0, -1.0],
        material_id: 1.0,
        object_id: obj_id,
    });
    for &p in pts {
        out.vertices.push(MeshVertex {
            position: [p.x, p.y, 0.0],
            normal: [0.0, 0.0, -1.0],
            material_id: 1.0,
            object_id: obj_id,
        });
    }
    for i in 0..m {
        let i_next = (i + 1) % m;
        out.indices.extend_from_slice(&[
            base,
            base + 1 + i_next as u32,
            base + 1 + i as u32,
        ]);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_roof_quad_facet(
    out: &mut WallMesh,
    p00: Vec3,
    p10: Vec3,
    p11: Vec3,
    p01: Vec3,
    n_u: usize,
    n_v: usize,
    hm: &Heightmap,
    tile_mm: f32,
    relief_mm: f32,
    mat_id: f32,
    obj_id: f32,
) {
    let nu = n_u.max(1);
    let nv = n_v.max(1);
    let u_len = 0.5 * (p10.distance(p00) + p11.distance(p01));
    let v_len = 0.5 * (p01.distance(p00) + p11.distance(p10));
    let n_face = (p10 - p00).cross(p01 - p00).normalize_or_zero();
    let cols = nu + 1;
    let rows = nv + 1;
    let mut positions = vec![Vec3::ZERO; cols * rows];
    let mut accum_n = vec![Vec3::ZERO; cols * rows];

    for j in 0..rows {
        let tv = j as f32 / nv as f32;
        let dv_mm = (tv * v_len).min((1.0 - tv) * v_len);
        let taper_v = if j == 0 || j == nv {
            0.0
        } else {
            smoothstep(0.0, 1.2, dv_mm)
        };
        for i in 0..cols {
            let tu = i as f32 / nu as f32;
            let du_mm = (tu * u_len).min((1.0 - tu) * u_len);
            let taper_u = if i == 0 || i == nu {
                0.0
            } else {
                smoothstep(0.0, 1.2, du_mm)
            };
            let taper = taper_u * taper_v;

            let base_p = if j == 0 {
                canonical_seg_lerp3(p00, p10, i, nu)
            } else if j == nv {
                canonical_seg_lerp3(p01, p11, i, nu)
            } else if i == 0 {
                canonical_seg_lerp3(p00, p01, j, nv)
            } else if i == nu {
                canonical_seg_lerp3(p10, p11, j, nv)
            } else {
                let bot = p00.lerp(p10, tu);
                let top = p01.lerp(p11, tu);
                bot.lerp(top, tv)
            };
            let disp = if taper > 0.0 && relief_mm > 0.01 {
                let u_coord = (tu * u_len) / tile_mm;
                let v_coord = (tv * v_len) / tile_mm;
                let du_tiles = (u_len / nu as f32) / tile_mm;
                let dv_tiles = (v_len / nv as f32) / tile_mm;
                hm.sample_tiled_filtered(u_coord, v_coord, du_tiles, dv_tiles) * relief_mm * taper
            } else {
                0.0
            };
            positions[j * cols + i] = base_p + n_face * disp;
        }
    }

    let base_v = out.vertices.len() as u32;
    for j in 0..nv {
        for i in 0..nu {
            let idx00 = j * cols + i;
            let idx10 = j * cols + (i + 1);
            let idx11 = (j + 1) * cols + (i + 1);
            let idx01 = (j + 1) * cols + i;

            let a = positions[idx00];
            let b = positions[idx10];
            let c = positions[idx11];
            let d = positions[idx01];

            let n1 = (b - a).cross(c - a);
            accum_n[idx00] += n1;
            accum_n[idx10] += n1;
            accum_n[idx11] += n1;

            let n2 = (c - a).cross(d - a);
            accum_n[idx00] += n2;
            accum_n[idx11] += n2;
            accum_n[idx01] += n2;

            out.indices.extend_from_slice(&[
                base_v + idx00 as u32,
                base_v + idx10 as u32,
                base_v + idx11 as u32,
                base_v + idx00 as u32,
                base_v + idx11 as u32,
                base_v + idx01 as u32,
            ]);
        }
    }

    for idx in 0..positions.len() {
        let n = accum_n[idx].normalize_or_zero();
        let n_arr = if n.length_squared() < 1e-4 {
            n_face.to_array()
        } else {
            n.to_array()
        };
        out.vertices.push(MeshVertex {
            position: positions[idx].to_array(),
            normal: n_arr,
            material_id: mat_id,
            object_id: obj_id,
        });
    }
}

const MAX_ROOF_OUTER_VERTS: f32 = 220_000.0;

fn roof_effective_step_mm(
    base_step_mm: f32,
    total_outer_area_mm2: f32,
    geometry_only: bool,
) -> f32 {
    if geometry_only {
        16.0
    } else {
        base_step_mm.max((total_outer_area_mm2.max(1.0) / MAX_ROOF_OUTER_VERTS).sqrt())
    }
}

fn roof_edge_segs(len_mm: f32, step_mm: f32, min_segs: usize, max_segs: usize) -> usize {
    ((len_mm / step_mm.max(0.2)).ceil() as usize).clamp(min_segs, max_segs)
}

#[derive(Clone, Copy)]
struct SmoothRadialSeam {
    n_left: Vec3,
    n_right: Vec3,
    slope_left: f32,
    slope_right: f32,
    az_left: f32,
    az_right_interp: f32,
    az_right_exact: f32,
    base_circum_mm: f32,
    roof_tex: RoofTexture,
}

#[allow(clippy::too_many_arguments)]
fn emit_triangular_roof_facet(
    out: &mut WallMesh,
    p_a: Vec2,
    p_b: Vec2,
    apex_2d: Vec2,
    z_eave: f32,
    z_apex: f32,
    n_base: usize,
    n_rows: usize,
    surf_step_mm: f32,
    smooth_seam: Option<SmoothRadialSeam>,
    hm: &Heightmap,
    tile_mm: f32,
    relief_mm: f32,
    mat_id: f32,
    obj_id: f32,
) {
    let nb = n_base.max(1);
    let nr = n_rows.max(2);
    let step = surf_step_mm.max(0.25);

    let p00 = Vec3::new(p_a.x, p_a.y, z_eave);
    let p10 = Vec3::new(p_b.x, p_b.y, z_eave);
    let p_apex = Vec3::new(apex_2d.x, apex_2d.y, z_apex);
    let n_face = (p10 - p00).cross(p_apex - p00).normalize_or_zero();

    let eave_u3 = (p10 - p00).normalize_or(Vec3::X);
    let apex_off3 = p_apex - p00;
    let v_perp3 = apex_off3 - eave_u3 * apex_off3.dot(eave_u3);
    let h_tri_3d = v_perp3.length().max(0.5);

    let mut rows: Vec<Vec<Vec3>> = Vec::with_capacity(nr + 1);
    let mut row_v_offsets: Vec<usize> = Vec::with_capacity(nr + 1);
    let mut total_verts = 0usize;

    for r in 0..=nr {
        row_v_offsets.push(total_verts);
        if r == nr {
            rows.push(vec![p_apex]);
            total_verts += 1;
            continue;
        }
        let frac = r as f32 / nr as f32;
        let z = z_eave + (z_apex - z_eave) * frac;
        let left_2d = p_a.lerp(apex_2d, frac);
        let right_2d = p_b.lerp(apex_2d, frac);
        let row_len = left_2d.distance(right_2d);
        let seg_r = if r == 0 {
            nb
        } else {
            let min_c = if smooth_seam.is_none() && relief_mm > 0.01 && row_len > 1.2 {
                2
            } else {
                1
            };
            ((row_len / step).ceil() as usize).max(min_c)
        };
        let dv_mm = (frac * h_tri_3d).min((1.0 - frac) * h_tri_3d);

        let mut row_pts = Vec::with_capacity(seg_r + 1);
        for c in 0..=seg_r {
            let ct = c as f32 / seg_r as f32;
            let base_p = if r == 0 {
                canonical_seg_lerp3(p00, p10, c, seg_r)
            } else if c == 0 {
                canonical_seg_lerp3(p00, p_apex, r, nr)
            } else if c == seg_r {
                canonical_seg_lerp3(p10, p_apex, r, nr)
            } else {
                let p2 = left_2d.lerp(right_2d, ct);
                Vec3::new(p2.x, p2.y, z)
            };

            let disp_vec = if let Some(ss) = smooth_seam {
                let (n_dir, slope, az_coord) = if c == 0 {
                    (ss.n_left, ss.slope_left, ss.az_left)
                } else if c == seg_r {
                    (ss.n_right, ss.slope_right, ss.az_right_exact)
                } else {
                    (
                        ss.n_left.lerp(ss.n_right, ct).normalize_or_zero(),
                        ss.slope_left + (ss.slope_right - ss.slope_left) * ct,
                        ss.az_left + (ss.az_right_interp - ss.az_left) * ct,
                    )
                };
                let v_mm = frac * slope;
                let dist_to_apex = (1.0 - frac) * slope;
                let taper = if r == 0 || r == nr {
                    0.0
                } else {
                    smoothstep(0.0, 1.2, v_mm) * smoothstep(0.0, 2.0, dist_to_apex)
                };
                if taper > 0.0 && relief_mm > 0.01 {
                    let courses = roof_texture_courses_per_tile(ss.roof_tex);
                    let course_h = (tile_mm / courses).max(0.5);
                    let course_idx = (v_mm / course_h).floor().max(0.0);
                    let v_mid = (course_idx + 0.5) * course_h;
                    let course_circum = (ss.base_circum_mm
                        * (1.0 - (v_mid / slope.max(0.5)).clamp(0.0, 0.995)))
                    .max(1.0);
                    let val = sample_roof_texture_course(
                        ss.roof_tex,
                        az_coord,
                        v_mm,
                        course_circum,
                        tile_mm,
                    );
                    n_dir * (val * relief_mm * taper)
                } else {
                    Vec3::ZERO
                }
            } else {
                let taper_edge = 1.2_f32.min(0.30 * row_len.max(0.5));
                let du_mm = (ct * row_len).min((1.0 - ct) * row_len);
                let taper = if r == 0 || c == 0 || c == seg_r {
                    0.0
                } else {
                    smoothstep(0.0, 1.2, dv_mm) * smoothstep(0.0, taper_edge, du_mm)
                };
                if taper > 0.0 && relief_mm > 0.01 {
                    let u_mm = (base_p - p00).dot(eave_u3);
                    let v_mm = frac * h_tri_3d;
                    let u_coord = u_mm / tile_mm;
                    let v_coord = v_mm / tile_mm;
                    let du_tiles = (row_len / seg_r as f32) / tile_mm;
                    let dv_tiles = (h_tri_3d / nr as f32) / tile_mm;
                    n_face
                        * (hm.sample_tiled_filtered(u_coord, v_coord, du_tiles, dv_tiles)
                            * relief_mm
                            * taper)
                } else {
                    Vec3::ZERO
                }
            };

            row_pts.push(base_p + disp_vec);
            total_verts += 1;
        }
        rows.push(row_pts);
    }

    let flat_positions: Vec<Vec3> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    let mut accum_n = vec![Vec3::ZERO; flat_positions.len()];
    let base_v = out.vertices.len() as u32;

    let mut emit_tri = |a: usize, b: usize, c: usize| {
        let n = (flat_positions[b] - flat_positions[a]).cross(flat_positions[c] - flat_positions[a]);
        accum_n[a] += n;
        accum_n[b] += n;
        accum_n[c] += n;
        out.indices
            .extend_from_slice(&[base_v + a as u32, base_v + b as u32, base_v + c as u32]);
    };

    for r in 0..nr {
        let a = rows[r].len() - 1;
        let b = rows[r + 1].len() - 1;
        let u_off = row_v_offsets[r];
        let v_off = row_v_offsets[r + 1];
        let mut ui = 0usize;
        let mut vi = 0usize;
        while ui < a || vi < b {
            let take_u = ui < a
                && (vi == b
                    || (b > 0 && (ui + 1) as f32 / a as f32 <= (vi + 1) as f32 / b as f32));
            if take_u {
                emit_tri(u_off + ui, u_off + ui + 1, v_off + vi);
                ui += 1;
            } else {
                emit_tri(u_off + ui, v_off + vi + 1, v_off + vi);
                vi += 1;
            }
        }
    }

    for (idx, p) in flat_positions.iter().enumerate() {
        let n = accum_n[idx].normalize_or_zero();
        let n_arr = if n.length_squared() < 1e-4 {
            n_face.to_array()
        } else {
            n.to_array()
        };
        out.vertices.push(MeshVertex {
            position: p.to_array(),
            normal: n_arr,
            material_id: mat_id,
            object_id: obj_id,
        });
    }
}

struct MeridianArcTable {
    cum_s: Vec<f32>,
    total_arc: f32,
}

impl MeridianArcTable {
    fn new(r_ref: f32, roof_h: f32) -> Self {
        const STEPS: usize = 256;
        let r = r_ref.max(0.25);
        let h = roof_h.max(0.25);
        let mut cum_s = Vec::with_capacity(STEPS + 1);
        cum_s.push(0.0);
        let mut prev_r = r;
        let mut prev_z = 0.0_f32;
        let mut acc = 0.0_f32;
        for k in 1..=STEPS {
            let phi = (k as f32 / STEPS as f32) * std::f32::consts::FRAC_PI_2;
            let cr = r * phi.cos();
            let cz = h * phi.sin();
            acc += (cr - prev_r).hypot(cz - prev_z);
            cum_s.push(acc);
            prev_r = cr;
            prev_z = cz;
        }
        Self {
            total_arc: acc.max(0.5),
            cum_s,
        }
    }

    fn phi_at_arc_frac(&self, target_s: f32) -> f32 {
        let s = target_s.clamp(0.0, self.total_arc);
        let steps = self.cum_s.len() - 1;
        let pos = self.cum_s.partition_point(|&v| v < s);
        if pos == 0 {
            0.0
        } else if pos > steps {
            std::f32::consts::FRAC_PI_2
        } else {
            let s0 = self.cum_s[pos - 1];
            let s1 = self.cum_s[pos];
            let denom = (s1 - s0).max(1e-6);
            let frac = ((s - s0) / denom).clamp(0.0, 1.0);
            (((pos - 1) as f32 + frac) / steps as f32) * std::f32::consts::FRAC_PI_2
        }
    }

    fn build_phi_rows(&self, nr: usize) -> Vec<f32> {
        let n = nr.max(2);
        let mut rows = Vec::with_capacity(n + 1);
        rows.push(0.0);
        for r in 1..n {
            let target_s = (r as f32 / n as f32) * self.total_arc;
            rows.push(self.phi_at_arc_frac(target_s));
        }
        rows.push(std::f32::consts::FRAC_PI_2);
        rows
    }

    fn r_norm_at_arc_mm(&self, s_mm: f32) -> f32 {
        self.phi_at_arc_frac(s_mm).cos().max(0.0)
    }

    fn arc_at_phi(&self, phi: f32) -> f32 {
        let steps = self.cum_s.len() - 1;
        let f = (phi / std::f32::consts::FRAC_PI_2).clamp(0.0, 1.0) * steps as f32;
        let i0 = (f.floor() as usize).min(steps);
        let i1 = (i0 + 1).min(steps);
        let t = f - i0 as f32;
        self.cum_s[i0] + (self.cum_s[i1] - self.cum_s[i0]) * t
    }
}

struct SmoothDomeSeam<'a> {
    dir_left: Vec2,
    dir_right: Vec2,
    r_left: f32,
    r_right: f32,
    arc_left: &'a [f32],
    arc_right: &'a [f32],
    az_left: f32,
    az_right_interp: f32,
    az_right_exact: f32,
    base_circum_mm: f32,
    roof_tex: RoofTexture,
    arc_table: &'a MeridianArcTable,
    zero_left: bool,
    zero_right: bool,
}

#[allow(clippy::too_many_arguments)]
fn emit_dome_roof_facet(
    out: &mut WallMesh,
    p_a: Vec2,
    p_b: Vec2,
    apex_2d: Vec2,
    z_eave: f32,
    roof_h: f32,
    n_base: usize,
    phi_rows: &[f32],
    surf_step_mm: f32,
    smooth_seam: Option<&SmoothDomeSeam<'_>>,
    hm: &Heightmap,
    tile_mm: f32,
    relief_mm: f32,
    mat_id: f32,
    obj_id: f32,
) {
    let nb = n_base.max(1);
    let nr = phi_rows.len().saturating_sub(1).max(2);
    let step = surf_step_mm.max(0.25);
    let z_apex = z_eave + roof_h;

    let p00 = Vec3::new(p_a.x, p_a.y, z_eave);
    let p10 = Vec3::new(p_b.x, p_b.y, z_eave);
    let p_apex = Vec3::new(apex_2d.x, apex_2d.y, z_apex);
    let n_fallback = (p10 - p00).cross(p_apex - p00).normalize_or_zero();

    let eave_dir = (p_b - p_a).normalize_or(Vec2::X);
    let mut e_out = Vec2::new(eave_dir.y, -eave_dir.x);
    if (p_a - apex_2d).dot(e_out) < 0.0 {
        e_out = -e_out;
    }
    let d_edge = (p_a - apex_2d).dot(e_out).abs().max(0.5);

    let facet_arc_s: Vec<f32> = if smooth_seam.is_none() {
        let mut s = Vec::with_capacity(nr + 1);
        s.push(0.0);
        let mut prev_d = d_edge;
        let mut prev_z = 0.0_f32;
        let mut acc = 0.0_f32;
        for &phi in phi_rows.iter().skip(1) {
            let cd = d_edge * phi.cos();
            let cz = roof_h * phi.sin();
            acc += (cd - prev_d).hypot(cz - prev_z);
            s.push(acc);
            prev_d = cd;
            prev_z = cz;
        }
        s
    } else {
        Vec::new()
    };

    let mut rows: Vec<Vec<Vec3>> = Vec::with_capacity(nr + 1);
    let mut row_v_offsets: Vec<usize> = Vec::with_capacity(nr + 1);
    let mut total_verts = 0usize;

    for r in 0..=nr {
        row_v_offsets.push(total_verts);
        if r == nr {
            rows.push(vec![p_apex]);
            total_verts += 1;
            continue;
        }
        let phi = phi_rows[r];
        let c_phi = phi.cos();
        let s_phi = phi.sin();
        let z = z_eave + roof_h * s_phi;
        let left_2d = apex_2d + (p_a - apex_2d) * c_phi;
        let right_2d = apex_2d + (p_b - apex_2d) * c_phi;
        let row_len = left_2d.distance(right_2d);
        let seg_r = if r == 0 {
            nb
        } else {
            let min_c = if smooth_seam.is_none() && relief_mm > 0.01 && row_len > 1.2 {
                2
            } else {
                1
            };
            ((row_len / step).ceil() as usize).max(min_c)
        };

        let mut row_pts = Vec::with_capacity(seg_r + 1);
        for c in 0..=seg_r {
            let ct = c as f32 / seg_r as f32;
            let base_p = if r == 0 {
                canonical_seg_lerp3(p00, p10, c, seg_r)
            } else if c == 0 {
                Vec3::new(left_2d.x, left_2d.y, z)
            } else if c == seg_r {
                Vec3::new(right_2d.x, right_2d.y, z)
            } else {
                let p2 = left_2d.lerp(right_2d, ct);
                Vec3::new(p2.x, p2.y, z)
            };

            let disp_vec = if r == 0 || relief_mm <= 0.01 {
                Vec3::ZERO
            } else if let Some(ss) = smooth_seam {
                if (ss.zero_left && c == 0) || (ss.zero_right && c == seg_r) {
                    Vec3::ZERO
                } else {
                    let (dir2, r_val, v_mm, arc_end, az_coord) = if c == 0 {
                        (
                            ss.dir_left,
                            ss.r_left,
                            ss.arc_left[r],
                            *ss.arc_left.last().unwrap_or(&1.0),
                            ss.az_left,
                        )
                    } else if c == seg_r {
                        (
                            ss.dir_right,
                            ss.r_right,
                            ss.arc_right[r],
                            *ss.arc_right.last().unwrap_or(&1.0),
                            ss.az_right_exact,
                        )
                    } else {
                        let v_l = ss.arc_left[r];
                        let v_r = ss.arc_right[r];
                        let end_l = *ss.arc_left.last().unwrap_or(&1.0);
                        let end_r = *ss.arc_right.last().unwrap_or(&1.0);
                        (
                            ss.dir_left.lerp(ss.dir_right, ct).normalize_or(ss.dir_left),
                            ss.r_left + (ss.r_right - ss.r_left) * ct,
                            v_l + (v_r - v_l) * ct,
                            end_l + (end_r - end_l) * ct,
                            ss.az_left + (ss.az_right_interp - ss.az_left) * ct,
                        )
                    };
                    let dist_to_apex = (arc_end - v_mm).max(0.0);
                    let mut taper = smoothstep(0.0, 1.2, v_mm) * smoothstep(0.0, 2.0, dist_to_apex);
                    let fade_w = 1.2_f32.min(0.45 * row_len.max(0.05));
                    if ss.zero_left && c < seg_r {
                        taper *= smoothstep(0.0, fade_w, ct * row_len);
                    }
                    if ss.zero_right && c > 0 {
                        taper *= smoothstep(0.0, fade_w, (1.0 - ct) * row_len);
                    }
                    if taper > 0.0 {
                        let n_dir = Vec3::new(
                            dir2.x * roof_h * c_phi,
                            dir2.y * roof_h * c_phi,
                            r_val * s_phi,
                        )
                        .normalize_or(Vec3::Z);
                        let courses = roof_texture_courses_per_tile(ss.roof_tex);
                        let course_h = (tile_mm / courses).max(0.5);
                        let course_idx = (v_mm / course_h).floor().max(0.0);
                        let v_mid = (course_idx + 0.5) * course_h;
                        let course_circum =
                            (ss.base_circum_mm * ss.arc_table.r_norm_at_arc_mm(v_mid)).max(1.0);
                        let val = sample_roof_texture_course(
                            ss.roof_tex,
                            az_coord,
                            v_mm,
                            course_circum,
                            tile_mm,
                        );
                        n_dir * (val * relief_mm * taper)
                    } else {
                        Vec3::ZERO
                    }
                }
            } else if c == 0 || c == seg_r {
                Vec3::ZERO
            } else {
                let v_mm = facet_arc_s[r];
                let total_s = *facet_arc_s.last().unwrap_or(&1.0);
                let dv_mm = v_mm.min((total_s - v_mm).max(0.0));
                let du_mm = (ct * row_len).min((1.0 - ct) * row_len);
                let taper_edge = 1.2_f32.min(0.30 * row_len.max(0.5));
                let taper = smoothstep(0.0, 1.2, dv_mm) * smoothstep(0.0, taper_edge, du_mm);
                if taper > 0.0 {
                    let n_vault = Vec3::new(
                        e_out.x * roof_h * c_phi,
                        e_out.y * roof_h * c_phi,
                        d_edge * s_phi,
                    )
                    .normalize_or(Vec3::Z);
                    let u_mm = (Vec2::new(base_p.x, base_p.y) - p_a).dot(eave_dir);
                    let du_tiles = (row_len / seg_r as f32) / tile_mm;
                    let dv_tiles =
                        ((facet_arc_s[r] - facet_arc_s[r - 1]).abs().max(0.2)) / tile_mm;
                    n_vault
                        * (hm.sample_tiled_filtered(u_mm / tile_mm, v_mm / tile_mm, du_tiles, dv_tiles)
                            * relief_mm
                            * taper)
                } else {
                    Vec3::ZERO
                }
            };

            row_pts.push(base_p + disp_vec);
            total_verts += 1;
        }
        rows.push(row_pts);
    }

    let flat_positions: Vec<Vec3> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    let mut accum_n = vec![Vec3::ZERO; flat_positions.len()];
    let base_v = out.vertices.len() as u32;

    let mut emit_tri = |a: usize, b: usize, c: usize| {
        let n = (flat_positions[b] - flat_positions[a]).cross(flat_positions[c] - flat_positions[a]);
        accum_n[a] += n;
        accum_n[b] += n;
        accum_n[c] += n;
        out.indices
            .extend_from_slice(&[base_v + a as u32, base_v + b as u32, base_v + c as u32]);
    };

    for r in 0..nr {
        let a = rows[r].len() - 1;
        let b = rows[r + 1].len() - 1;
        let u_off = row_v_offsets[r];
        let v_off = row_v_offsets[r + 1];
        let mut ui = 0usize;
        let mut vi = 0usize;
        while ui < a || vi < b {
            let take_u = ui < a
                && (vi == b
                    || (b > 0 && (ui + 1) as f32 / a as f32 <= (vi + 1) as f32 / b as f32));
            if take_u {
                emit_tri(u_off + ui, u_off + ui + 1, v_off + vi);
                ui += 1;
            } else {
                emit_tri(u_off + ui, v_off + vi + 1, v_off + vi);
                vi += 1;
            }
        }
    }

    for (idx, p) in flat_positions.iter().enumerate() {
        let n = accum_n[idx].normalize_or_zero();
        let n_arr = if n.length_squared() < 1e-4 {
            n_fallback.to_array()
        } else {
            n.to_array()
        };
        out.vertices.push(MeshVertex {
            position: p.to_array(),
            normal: n_arr,
            material_id: mat_id,
            object_id: obj_id,
        });
    }
}

fn emit_curved_stone_strut_blocks(
    out: &mut WallMesh,
    curves: &[Vec<(Vec3, Vec3)>],
    strut_width_mm: f32,
    obj_seed: u32,
    obj_id: f32,
) {
    let bw = strut_width_mm.clamp(1.6, 10.0);
    let bh = bw * 0.72;
    let block_target = (bw * 1.45).clamp(2.8, 12.0);
    let mat_id = 3.0_f32;

    for (si, curve) in curves.iter().enumerate() {
        if curve.len() < 2 {
            continue;
        }
        let mut cum_s = Vec::with_capacity(curve.len());
        cum_s.push(0.0_f32);
        let mut total_len = 0.0_f32;
        for k in 1..curve.len() {
            total_len += curve[k].0.distance(curve[k - 1].0);
            cum_s.push(total_len);
        }
        if total_len < 1.5 {
            continue;
        }

        let sample_at = |s_target: f32| -> (Vec3, Vec3, Vec3) {
            let s = s_target.clamp(0.0, total_len);
            let pos = cum_s.partition_point(|&v| v < s);
            let idx0 = if pos == 0 {
                0
            } else if pos >= curve.len() {
                curve.len() - 2
            } else {
                pos - 1
            };
            let idx1 = idx0 + 1;
            let ds = (cum_s[idx1] - cum_s[idx0]).max(1e-5);
            let t = ((s - cum_s[idx0]) / ds).clamp(0.0, 1.0);
            let p = curve[idx0].0.lerp(curve[idx1].0, t);
            let mut dir = (curve[idx1].0 - curve[idx0].0).normalize_or_zero();
            if idx0 > 0 && t < 0.25 {
                let d_prev = (curve[idx0].0 - curve[idx0 - 1].0).normalize_or(dir);
                dir = d_prev.lerp(dir, 0.5 + 2.0 * t).normalize_or(dir);
            } else if idx1 + 1 < curve.len() && t > 0.75 {
                let d_next = (curve[idx1 + 1].0 - curve[idx1].0).normalize_or(dir);
                dir = dir.lerp(d_next, 2.0 * (t - 0.75)).normalize_or(dir);
            }
            if dir.length_squared() < 1e-4 {
                dir = Vec3::Z;
            }
            let n_hint = curve[idx0]
                .1
                .lerp(curve[idx1].1, t)
                .normalize_or(Vec3::Z);
            (p, dir, n_hint)
        };

        let n_blocks = (total_len / block_target).round().clamp(3.0, 256.0) as usize;
        let seg_len = total_len / n_blocks as f32;
        let gap = (seg_len * 0.08).clamp(0.12, 0.38);
        let usable = (seg_len - gap).max(0.6);
        let bev_s = (usable * 0.16).clamp(0.12, 0.45);

        for bi in 0..n_blocks {
            let h1 = hash_2d_unbounded(si as i32, bi as i32, obj_seed);
            let h2 = hash_2d_unbounded(si as i32, bi as i32, obj_seed.wrapping_add(53));
            let w_scale = 0.94 + 0.12 * h1;
            let h_scale = 0.92 + 0.16 * h2;
            let hw = bw * 0.5 * w_scale;
            let ch = (hw * 0.28).clamp(0.18, 0.85);
            let y_bot = -bh * 0.35;
            let y_top = bh * 0.65 * h_scale;

            let s_start = (bi as f32) * seg_len + 0.5 * gap;
            let s_end = s_start + usable;
            let stations = [
                (s_start, 0.86_f32),
                (s_start + bev_s, 1.0),
                (s_end - bev_s, 1.0),
                (s_end, 0.86_f32),
            ];

            let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(stations.len());
            for &(s, sc) in &stations {
                let (c, dir, up_hint) = sample_at(s);
                let mut side = up_hint.cross(dir);
                if side.length_squared() < 1e-4 {
                    side = Vec3::Y.cross(dir);
                    if side.length_squared() < 1e-4 {
                        side = Vec3::X.cross(dir);
                    }
                }
                side = side.normalize();
                let up = dir.cross(side).normalize();
                let hws = hw * sc;
                let y0 = y_bot;
                let y1 = (y_top * (0.88 + 0.12 * sc)).max(y0 + 0.4);
                let c0 = ch * sc;
                let pts = vec![
                    c - side * hws + up * y0,
                    c + side * hws + up * y0,
                    c + side * hws + up * (y1 - c0),
                    c + side * (hws - c0) + up * y1,
                    c - side * (hws - c0) + up * y1,
                    c - side * hws + up * (y1 - c0),
                ];
                rings.push(pts);
            }
            emit_closed_tube(out, &rings, mat_id, obj_id, false);
        }
    }
}

fn emit_stone_strut_blocks(
    out: &mut WallMesh,
    struts: &[(Vec3, Vec3, Vec3)],
    strut_width_mm: f32,
    obj_seed: u32,
    obj_id: f32,
) {
    let bw = strut_width_mm.clamp(1.6, 10.0);
    let bh = bw * 0.72;
    let block_target = (bw * 1.45).clamp(2.8, 12.0);
    let mat_id = 3.0_f32;

    for (si, &(p_start, p_end, hint)) in struts.iter().enumerate() {
        let delta = p_end - p_start;
        let len = delta.length();
        if len < 1.5 {
            continue;
        }
        let dir = delta / len;
        let up_cand = (hint + Vec3::Z * 0.35).normalize_or(Vec3::Z);
        let mut side = up_cand.cross(dir);
        if side.length_squared() < 1e-4 {
            side = Vec3::Y.cross(dir);
            if side.length_squared() < 1e-4 {
                side = Vec3::X.cross(dir);
            }
        }
        side = side.normalize();
        // Side × up == dir ensures emit_closed_tube end-cap & side normals point outward
        let up = dir.cross(side).normalize();

        let n_blocks = (len / block_target).round().clamp(2.0, 400.0) as usize;
        let seg_len = len / n_blocks as f32;
        let gap = (seg_len * 0.08).clamp(0.12, 0.38);
        let usable = (seg_len - gap).max(0.6);
        let bev_s = (usable * 0.16).clamp(0.12, 0.45);

        for bi in 0..n_blocks {
            let h1 = hash_2d_unbounded(si as i32, bi as i32, obj_seed);
            let h2 = hash_2d_unbounded(si as i32, bi as i32, obj_seed.wrapping_add(53));
            let w_scale = 0.94 + 0.12 * h1;
            let h_scale = 0.92 + 0.16 * h2;
            let hw = bw * 0.5 * w_scale;
            let ch = (hw * 0.28).clamp(0.18, 0.85);
            let y_bot = -bh * 0.35;
            let y_top = bh * 0.65 * h_scale;

            let s_start = (bi as f32) * seg_len + 0.5 * gap;
            let s_end = s_start + usable;
            let stations = [
                (s_start, 0.86_f32),
                (s_start + bev_s, 1.0),
                (s_end - bev_s, 1.0),
                (s_end, 0.86_f32),
            ];

            let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(stations.len());
            for &(s, sc) in &stations {
                let c = p_start + dir * s;
                let hws = hw * sc;
                let y0 = y_bot;
                let y1 = (y_top * (0.88 + 0.12 * sc)).max(y0 + 0.4);
                let c0 = ch * sc;
                // 6-vertex chamfered stone ridge cap profile CCW around +dir in (side, up)
                let pts = vec![
                    c - side * hws + up * y0,
                    c + side * hws + up * y0,
                    c + side * hws + up * (y1 - c0),
                    c + side * (hws - c0) + up * y1,
                    c - side * (hws - c0) + up * y1,
                    c - side * hws + up * (y1 - c0),
                ];
                rings.push(pts);
            }
            emit_closed_tube(out, &rings, mat_id, obj_id, false);
        }
    }
}

fn emit_apex_capstone(
    out: &mut WallMesh,
    apex_2d: Vec2,
    z_apex: f32,
    strut_width_mm: f32,
    obj_id: f32,
) {
    let r = (strut_width_mm * 0.78).clamp(1.8, 7.5);
    let bh = (strut_width_mm * 0.72).clamp(1.6, 7.0);
    let z0 = (z_apex - bh * 0.45).max(0.2);
    let z1 = z0 + bh * 0.65;
    let z2 = z1 + bh * 0.55;
    let z3 = z2 + bh * 0.35;

    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(4);
    for &(z, rad) in &[(z0, r * 1.10), (z1, r * 1.05), (z2, r * 0.72), (z3, r * 0.35)] {
        let mut ring = Vec::with_capacity(8);
        for k in 0..8 {
            let ang = (k as f32) * (std::f32::consts::TAU / 8.0);
            ring.push(Vec3::new(
                apex_2d.x + ang.cos() * rad,
                apex_2d.y + ang.sin() * rad,
                z,
            ));
        }
        rings.push(ring);
    }
    emit_closed_tube(out, &rings, 3.0, obj_id, false);
}

fn canonical_seam_segs(a: Vec3, b: Vec3, step_mm: f32) -> usize {
    let (p0, p1) = if (a.x, a.y, a.z) <= (b.x, b.y, b.z) {
        (a, b)
    } else {
        (b, a)
    };
    ((p0.distance(p1) / step_mm.max(0.2)).ceil() as usize).clamp(1, 1024)
}

fn build_panel_loop(
    edges: &[(Vec2, Vec2, Vec3, Vec3, usize)],
    boundary_2d: &mut Vec<Vec2>,
    boundary_3d: &mut Vec<Vec3>,
) -> ((usize, usize), SubdividedLoop) {
    let base = boundary_2d.len();
    let mut pts: Vec<Vec2> = Vec::new();
    let mut arc_s: Vec<f32> = Vec::new();
    let mut subdiv_chains: Vec<(usize, usize, Vec<usize>)> = Vec::with_capacity(edges.len());
    let mut corner_indices: Vec<usize> = Vec::with_capacity(edges.len());
    let mut cum = 0.0_f32;

    for &(a2, b2, a3, b3, n_seg) in edges {
        let segs = n_seg.max(1);
        let c0 = pts.len();
        corner_indices.push(c0);
        pts.push(a2);
        arc_s.push(cum);
        boundary_2d.push(a2);
        boundary_3d.push(a3);

        let edge_len = a2.distance(b2);
        let swap = (a3.x, a3.y, a3.z) > (b3.x, b3.y, b3.z);
        let mut mids = Vec::with_capacity(segs.saturating_sub(1));
        for k in 1..segs {
            let t = k as f32 / segs as f32;
            let p2 = if swap {
                b2.lerp(a2, (segs - k) as f32 / segs as f32)
            } else {
                a2.lerp(b2, t)
            };
            let p3 = canonical_seg_lerp3(a3, b3, k, segs);
            let local_idx = pts.len();
            mids.push(local_idx);
            pts.push(p2);
            arc_s.push(cum + edge_len * t);
            boundary_2d.push(p2);
            boundary_3d.push(p3);
        }
        cum += edge_len;
        subdiv_chains.push((c0, 0, mids));
    }

    let nc = corner_indices.len();
    for ci in 0..nc {
        subdiv_chains[ci].1 = corner_indices[(ci + 1) % nc];
    }

    let m = pts.len();
    let mut disp_n = Vec::with_capacity(m);
    for i in 0..m {
        let prev = pts[(i + m - 1) % m];
        let curr = pts[i];
        let next = pts[(i + 1) % m];
        let d0 = (curr - prev).normalize_or_zero();
        let d1 = (next - curr).normalize_or_zero();
        let n0 = Vec2::new(d0.y, -d0.x);
        let n1 = Vec2::new(d1.y, -d1.x);
        let avg = (n0 + n1).normalize_or_zero();
        disp_n.push(if avg.length_squared() > 1e-4 { avg } else { n1 });
    }

    (
        (base, pts.len()),
        SubdividedLoop {
            pts,
            arc_s,
            disp_n,
            subdiv_chains,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_planar_panel_3d(
    out: &mut WallMesh,
    outer_edges: &[(Vec2, Vec2, Vec3, Vec3, usize)],
    holes_cw: &[Vec<(Vec2, Vec2, Vec3, Vec3, usize)>],
    lift: impl Fn(Vec2) -> Vec3,
    n_face: Vec3,
    dense_step_mm: Option<f32>,
    displace_interior: impl Fn(Vec2, Vec3, f32) -> f32,
    mat_id: f32,
    obj_id: f32,
) {
    if outer_edges.len() < 3 {
        return;
    }
    let outer_ccw: Vec<Vec2> = outer_edges.iter().map(|e| e.0).collect();
    if signed_area(&outer_ccw) <= 1e-3 {
        return;
    }
    let holes_2d: Vec<Vec<Vec2>> = holes_cw
        .iter()
        .filter(|h| h.len() >= 3)
        .map(|h| h.iter().map(|e| e.0).collect())
        .collect();
    let fp = Footprint2D {
        outer_ccw,
        holes_cw: holes_2d,
        warning: None,
    };

    let mut boundary_2d: Vec<Vec2> = Vec::new();
    let mut boundary_3d: Vec<Vec3> = Vec::new();
    let mut loop_ranges: Vec<(usize, usize)> = Vec::with_capacity(1 + holes_cw.len());
    let mut sub_loops: Vec<SubdividedLoop> = Vec::with_capacity(1 + holes_cw.len());

    let (r_out, sl_out) = build_panel_loop(outer_edges, &mut boundary_2d, &mut boundary_3d);
    loop_ranges.push(r_out);
    sub_loops.push(sl_out);
    for hole in holes_cw {
        if hole.len() >= 3 {
            let (r_h, sl_h) = build_panel_loop(hole, &mut boundary_2d, &mut boundary_3d);
            loop_ranges.push(r_h);
            sub_loops.push(sl_h);
        }
    }

    let (verts_2d, tris) = if let Some(step) = dense_step_mm {
        build_uniform_top_triangulation(&fp, &boundary_2d, &loop_ranges, &sub_loops, step, None)
    } else {
        tessellate_footprint_coarse(&fp, &boundary_2d, &loop_ranges, &sub_loops)
    };
    if tris.is_empty() {
        return;
    }

    let boundary_count = boundary_3d.len();
    let mut pos3 = Vec::with_capacity(verts_2d.len());
    for idx in 0..verts_2d.len() {
        if idx < boundary_count {
            pos3.push(boundary_3d[idx]);
        } else {
            let p2 = verts_2d[idx];
            let base = lift(p2);
            let min_d = min_dist_to_fp(p2, &fp);
            let disp = displace_interior(p2, base, min_d);
            pos3.push(base + n_face * disp);
        }
    }

    let frame_n = (lift(Vec2::X) - lift(Vec2::ZERO)).cross(lift(Vec2::Y) - lift(Vec2::ZERO));
    let flip = frame_n.dot(n_face) < 0.0;

    let base_v = out.vertices.len() as u32;
    if dense_step_mm.is_some() {
        let mut accum_n = vec![Vec3::ZERO; pos3.len()];
        for &[a, b, c] in &tris {
            let (i0, i1, i2) = if flip { (a, c, b) } else { (a, b, c) };
            let fn_v = (pos3[i1] - pos3[i0]).cross(pos3[i2] - pos3[i0]);
            accum_n[i0] += fn_v;
            accum_n[i1] += fn_v;
            accum_n[i2] += fn_v;
            out.indices
                .extend_from_slice(&[base_v + i0 as u32, base_v + i1 as u32, base_v + i2 as u32]);
        }
        for idx in 0..pos3.len() {
            let n = accum_n[idx].normalize_or_zero();
            let n_arr = if n.length_squared() < 1e-4 {
                n_face.to_array()
            } else {
                n.to_array()
            };
            out.vertices.push(MeshVertex {
                position: pos3[idx].to_array(),
                normal: n_arr,
                material_id: mat_id,
                object_id: obj_id,
            });
        }
    } else {
        let n_arr = n_face.normalize_or_zero().to_array();
        for &p in &pos3 {
            out.vertices.push(MeshVertex {
                position: p.to_array(),
                normal: n_arr,
                material_id: mat_id,
                object_id: obj_id,
            });
        }
        for &[a, b, c] in &tris {
            let (i0, i1, i2) = if flip { (a, c, b) } else { (a, b, c) };
            out.indices
                .extend_from_slice(&[base_v + i0 as u32, base_v + i1 as u32, base_v + i2 as u32]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_curved_panel_3d(
    out: &mut WallMesh,
    outer_edges: &[(Vec2, Vec2, Vec3, Vec3, usize)],
    holes_cw: &[Vec<(Vec2, Vec2, Vec3, Vec3, usize)>],
    lift: impl Fn(Vec2) -> Vec3,
    normal_at: impl Fn(Vec2) -> Vec3,
    flip: bool,
    dense_step_mm: Option<f32>,
    displace_interior: impl Fn(Vec2, Vec3, f32) -> f32,
    mat_id: f32,
    obj_id: f32,
) {
    if outer_edges.len() < 3 {
        return;
    }
    let outer_ccw: Vec<Vec2> = outer_edges.iter().map(|e| e.0).collect();
    if signed_area(&outer_ccw) <= 1e-3 {
        return;
    }
    let holes_2d: Vec<Vec<Vec2>> = holes_cw
        .iter()
        .filter(|h| h.len() >= 3)
        .map(|h| h.iter().map(|e| e.0).collect())
        .collect();
    let fp = Footprint2D {
        outer_ccw,
        holes_cw: holes_2d,
        warning: None,
    };

    let mut boundary_2d: Vec<Vec2> = Vec::new();
    let mut boundary_3d: Vec<Vec3> = Vec::new();
    let mut loop_ranges: Vec<(usize, usize)> = Vec::with_capacity(1 + holes_cw.len());
    let mut sub_loops: Vec<SubdividedLoop> = Vec::with_capacity(1 + holes_cw.len());

    let (r_out, sl_out) = build_panel_loop(outer_edges, &mut boundary_2d, &mut boundary_3d);
    loop_ranges.push(r_out);
    sub_loops.push(sl_out);
    for hole in holes_cw {
        if hole.len() >= 3 {
            let (r_h, sl_h) = build_panel_loop(hole, &mut boundary_2d, &mut boundary_3d);
            loop_ranges.push(r_h);
            sub_loops.push(sl_h);
        }
    }

    let (verts_2d, tris) = if let Some(step) = dense_step_mm {
        build_uniform_top_triangulation(&fp, &boundary_2d, &loop_ranges, &sub_loops, step, None)
    } else {
        tessellate_footprint_coarse(&fp, &boundary_2d, &loop_ranges, &sub_loops)
    };
    if tris.is_empty() {
        return;
    }

    let boundary_count = boundary_3d.len();
    let mut pos3 = Vec::with_capacity(verts_2d.len());
    for idx in 0..verts_2d.len() {
        if idx < boundary_count {
            pos3.push(boundary_3d[idx]);
        } else {
            let p2 = verts_2d[idx];
            let base = lift(p2);
            let min_d = min_dist_to_fp(p2, &fp);
            let disp = displace_interior(p2, base, min_d);
            let n_dir = normal_at(p2).normalize_or(Vec3::Z);
            pos3.push(base + n_dir * disp);
        }
    }

    let base_v = out.vertices.len() as u32;
    let mut accum_n = vec![Vec3::ZERO; pos3.len()];
    for &[a, b, c] in &tris {
        let (i0, i1, i2) = if flip { (a, c, b) } else { (a, b, c) };
        let fn_v = (pos3[i1] - pos3[i0]).cross(pos3[i2] - pos3[i0]);
        accum_n[i0] += fn_v;
        accum_n[i1] += fn_v;
        accum_n[i2] += fn_v;
        out.indices
            .extend_from_slice(&[base_v + i0 as u32, base_v + i1 as u32, base_v + i2 as u32]);
    }
    for idx in 0..pos3.len() {
        let n = accum_n[idx].normalize_or_zero();
        let n_arr = if n.length_squared() < 1e-4 {
            normal_at(verts_2d[idx]).normalize_or(Vec3::Z).to_array()
        } else {
            n.to_array()
        };
        out.vertices.push(MeshVertex {
            position: pos3[idx].to_array(),
            normal: n_arr,
            material_id: mat_id,
            object_id: obj_id,
        });
    }
}

fn emit_inner_wall_strip_with_heights(
    out: &mut WallMesh,
    inner_sl_ccw: &SubdividedLoop,
    local_heights: &[f32],
    obj_id: f32,
) {
    let m = inner_sl_ccw.pts.len();
    if m < 3 || local_heights.len() != m {
        return;
    }
    for i in 0..m {
        let i_next = (i + 1) % m;
        let p0 = inner_sl_ccw.pts[i];
        let p1 = inner_sl_ccw.pts[i_next];
        let h0 = local_heights[i];
        let h1 = local_heights[i_next];
        let d = (p1 - p0).normalize_or_zero();
        let n3 = [-d.y, d.x, 0.0];

        let base_idx = out.vertices.len() as u32;
        out.vertices.push(MeshVertex {
            position: [p1.x, p1.y, 0.0],
            normal: n3,
            material_id: 0.0,
            object_id: obj_id,
        });
        out.vertices.push(MeshVertex {
            position: [p0.x, p0.y, 0.0],
            normal: n3,
            material_id: 0.0,
            object_id: obj_id,
        });
        out.vertices.push(MeshVertex {
            position: [p0.x, p0.y, h0],
            normal: n3,
            material_id: 0.0,
            object_id: obj_id,
        });
        out.vertices.push(MeshVertex {
            position: [p1.x, p1.y, h1],
            normal: n3,
            material_id: 0.0,
            object_id: obj_id,
        });
        out.indices.extend_from_slice(&[
            base_idx,
            base_idx + 1,
            base_idx + 2,
            base_idx,
            base_idx + 2,
            base_idx + 3,
        ]);
    }
}

fn emit_hollow_roof_bottom_cap(
    out: &mut WallMesh,
    outer_edges_2d: &[(Vec2, Vec2, usize)],
    inner_edges_2d_ccw: &[(Vec2, Vec2, usize)],
    bottom_pin_holes: &[ResolvedPinHole],
    max_cavity_z_mm: f32,
    obj_id: f32,
) {
    let outer_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = outer_edges_2d
        .iter()
        .map(|&(a, b, n)| (a, b, Vec3::new(a.x, a.y, 0.0), Vec3::new(b.x, b.y, 0.0), n))
        .collect();
    let hole_cw: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = inner_edges_2d_ccw
        .iter()
        .rev()
        .map(|&(a, b, n)| (b, a, Vec3::new(b.x, b.y, 0.0), Vec3::new(a.x, a.y, 0.0), n))
        .collect();
    let mut holes = vec![hole_cw];
    let mut emitted_pins: Vec<(ResolvedPinHole, Vec<Vec2>)> = Vec::new();
    if !bottom_pin_holes.is_empty() && max_cavity_z_mm >= 1.3 {
        let roof_fp = Footprint2D {
            outer_ccw: outer_edges_2d.iter().map(|e| e.0).collect(),
            holes_cw: vec![inner_edges_2d_ccw.iter().rev().map(|e| e.1).collect()],
            warning: None,
        };
        let accepted = filter_cap_pin_holes(
            bottom_pin_holes,
            &roof_fp,
            max_cavity_z_mm - 0.8,
            0.30,
        );
        for pin in accepted {
            let circle = pin_circle_cw(pin.center_mm, pin.radius_mm);
            let m = circle.len();
            let pin_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..m)
                .map(|i| {
                    let a = circle[i];
                    let b = circle[(i + 1) % m];
                    (a, b, Vec3::new(a.x, a.y, 0.0), Vec3::new(b.x, b.y, 0.0), 1)
                })
                .collect();
            holes.push(pin_edges);
            emitted_pins.push((pin, circle));
        }
    }
    emit_planar_panel_3d(
        out,
        &outer_edges,
        &holes,
        |p| Vec3::new(p.x, p.y, 0.0),
        -Vec3::Z,
        None,
        |_, _, _| 0.0,
        1.0,
        obj_id,
    );
    for (pin, circle) in &emitted_pins {
        emit_blind_pin_cavity(out, *pin, circle, 0.0, false, obj_id);
    }
}

fn roof_inner_heights_multi_slope(
    z_eave: f32,
    roof_h: f32,
    min_run_mm: f32,
    max_run_mm: f32,
    shell_t: f32,
) -> Option<(f32, f32)> {
    let r_min = min_run_mm.max(0.5);
    let r_max = max_run_mm.max(r_min);
    if r_min <= shell_t + 1.5 {
        return None;
    }
    let sl_max = r_min.hypot(roof_h);
    let cos_max = (r_min / sl_max).max(0.08);
    let sl_min = r_max.hypot(roof_h);
    let sin_min = roof_h / sl_min;
    let cos_min = (r_max / sl_min).max(0.08);

    let z_apex_in = z_eave + roof_h - shell_t / cos_max;
    let z_eave_in = (z_eave - shell_t * (1.0 - sin_min) / cos_min).max(0.25);
    if z_apex_in <= z_eave_in + 0.5 || z_eave_in >= z_eave + shell_t * (roof_h / r_min) - 0.15 {
        return None;
    }
    Some((z_eave_in, z_apex_in))
}

fn gambrel_inner_profile(
    d_mm: f32,
    z_eave: f32,
    z_knee: f32,
    z_apex: f32,
    shell_t: f32,
) -> Option<(f32, f32, f32, f32)> {
    if d_mm <= 2.0 * shell_t + 3.0 {
        return None;
    }
    let p0 = Vec2::new(0.0, z_eave);
    let p1 = Vec2::new(0.22 * d_mm, z_knee);
    let p2 = Vec2::new(0.50 * d_mm, z_apex);
    let d_low = (p1 - p0).normalize_or_zero();
    let d_up = (p2 - p1).normalize_or_zero();
    let in_low = Vec2::new(d_low.y, -d_low.x);
    let in_up = Vec2::new(d_up.y, -d_up.x);
    let q0 = p0 + in_low * shell_t;
    let q1_low = p1 + in_low * shell_t;
    let q1_up = p1 + in_up * shell_t;
    let q2 = p2 + in_up * shell_t;

    let denom = d_low.x * d_up.y - d_low.y * d_up.x;
    let q_knee = if denom.abs() > 1e-4 {
        let diff = q1_up - q0;
        let t = (diff.x * d_up.y - diff.y * d_up.x) / denom;
        q0 + d_low * t
    } else {
        0.5 * (q1_low + q1_up)
    };
    let z_eave_in = (q0.y + ((shell_t - q0.x) / d_low.x.max(0.08)) * d_low.y).max(0.25);
    let z_apex_in = q2.y + ((0.50 * d_mm - q2.x) / d_up.x.max(0.08)) * d_up.y;
    let v_knee_in = q_knee.x;
    let z_knee_in = q_knee.y;

    if v_knee_in <= shell_t + 0.5
        || v_knee_in >= 0.50 * d_mm - 0.5
        || z_knee_in <= z_eave_in + 0.4
        || z_apex_in <= z_knee_in + 0.4
    {
        return None;
    }
    Some((v_knee_in, z_eave_in, z_knee_in, z_apex_in))
}

fn shed_inner_heights(d_mm: f32, z_eave: f32, z_apex: f32, shell_t: f32) -> Option<(f32, f32)> {
    if d_mm <= 2.0 * shell_t + 2.0 {
        return None;
    }
    let rise = (z_apex - z_eave).max(1.0);
    let sl = d_mm.hypot(rise);
    let cos_t = (d_mm / sl).max(0.08);
    let tan_t = rise / d_mm;
    let z_low_in = (z_eave + shell_t * tan_t - shell_t / cos_t).max(0.25);
    let z_high_in = z_eave + (d_mm - shell_t) * tan_t - shell_t / cos_t;
    if z_high_in <= z_low_in + 0.5 {
        return None;
    }
    Some((z_low_in, z_high_in))
}

fn compute_roof_inner_loop(
    outer_corners_ccw: &[Vec2],
    apex_2d: Vec2,
    shell_t: f32,
) -> Option<Vec<Vec2>> {
    let is_valid_inner = |inner: &[Vec2]| -> bool {
        if inner.len() < 3 || signed_area(inner) <= 4.0 || loop_self_intersects(inner) {
            return false;
        }
        if !point_in_polygon(apex_2d, inner) || min_dist_to_loop(apex_2d, inner) < 0.8 {
            return false;
        }
        let m = inner.len();
        let n = outer_corners_ccw.len();
        for i in 0..m {
            let p = inner[i];
            if !point_in_polygon(p, outer_corners_ccw)
                || min_dist_to_loop(p, outer_corners_ccw) < 0.35
            {
                return false;
            }
            let q = inner[(i + 1) % m];
            if (q - p).perp_dot(apex_2d - p) <= 0.1 {
                return false;
            }
            for j in 0..n {
                if segments_properly_intersect(
                    p,
                    q,
                    outer_corners_ccw[j],
                    outer_corners_ccw[(j + 1) % n],
                ) {
                    return false;
                }
            }
        }
        true
    };

    let mut offset_pts = offset_closed_loop(outer_corners_ccw, -shell_t, false);
    untangle_self_intersections(&mut offset_pts);
    let mut cleaned = clean_consecutive_dups(&offset_pts, true, 0.25);
    ensure_ccw(&mut cleaned);
    if is_valid_inner(&cleaned) {
        return Some(cleaned);
    }

    let d_min = min_dist_to_loop(apex_2d, outer_corners_ccw);
    if d_min > shell_t + 1.5 {
        let s = ((d_min - shell_t) / d_min).clamp(0.25, 0.95);
        let mut radial: Vec<Vec2> = outer_corners_ccw
            .iter()
            .map(|&p| apex_2d + (p - apex_2d) * s)
            .collect();
        ensure_ccw(&mut radial);
        if is_valid_inner(&radial) {
            return Some(radial);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct RoofEdgeWindow {
    window_idx: usize,
    u_center: f32,
    span: f32,
    sill_mm: f32,
    height_mm: f32,
    height_pct: Option<f32>,
}

#[derive(Clone, Copy)]
enum RoofSlopeShape {
    Quad {
        v_out_max: f32,
        u_in_0: f32,
        u_in_1: f32,
        v_in_max: f32,
        top_out_l3: Vec3,
        top_out_r3: Vec3,
        top_in_l3: Vec3,
        top_in_r3: Vec3,
    },
    Triangle {
        apex_2d: Vec2,
        u_apex: f32,
        v_apex: f32,
        u_in_0: f32,
        u_in_1: f32,
        v_in_0: f32,
        v_in_1: f32,
    },
}

struct DormerGeom {
    win_idx: usize,
    u_out_l: f32,
    u_out_r: f32,
    u_l: f32,
    u_r: f32,
    u_mid: f32,
    sill_z: f32,
    head_z: f32,
    z_de_out: f32,
    z_dp_out: f32,
    z_de_in: f32,
    z_dp_in: f32,
    v_eave_out: f32,
    v_peak_out: f32,
    v_eave_in: f32,
    v_peak_in: f32,
}

struct EaveWindowHole {
    win_idx: usize,
    u_l: f32,
    u_r: f32,
    sill_z: f32,
    head_z: f32,
}

#[allow(clippy::too_many_arguments)]
fn eval_wall_panel_disp(
    world_xy: Vec2,
    z_rel: f32,
    z_top_nominal: f32,
    min_d: f32,
    u_mm: f32,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    wall_tile_mm: f32,
    wall_relief_mm: f32,
    max_inward: f32,
    door_zones: &[DoorExclusionZone],
    z_floor_offset: f32,
) -> f32 {
    let has_base_hm = wall_hm.is_some() && wall_relief_mm > 0.01;
    if !has_base_hm && !eff_tex.has_grime_effect(has_base_hm) {
        return 0.0;
    }
    let taper = smoothstep(0.0, 1.2, min_d);
    if taper <= 0.0 {
        return 0.0;
    }
    let mask = taper * door_suppression_mask(door_zones, world_xy, z_rel + z_floor_offset);
    if mask <= 0.0 {
        return 0.0;
    }
    let wp = Vec3::new(world_xy.x, world_xy.y, z_rel + z_floor_offset);
    let frac_world = (z_rel / z_top_nominal.max(1.0)).clamp(0.0, 1.0);
    let grime = sample_grime_layer(wp, frac_world, eff_tex);
    let base_disp = match wall_hm {
        Some(hm) if has_base_hm => {
            hm.sample_tiled(
                u_mm / wall_tile_mm + grime.uv_warp.x,
                (1.0 - z_rel / wall_tile_mm) + grime.uv_warp.y,
            ) * wall_relief_mm
                * grime.base_scale
        }
        _ => 0.0,
    };
    (base_disp + grime.offset_mm).max(-max_inward) * mask
}

fn eval_roof_panel_disp(
    u_mm: f32,
    v_mm: f32,
    min_d: f32,
    roof_hm: &Heightmap,
    roof_tile_mm: f32,
    roof_relief_mm: f32,
    cell_step_mm: f32,
) -> f32 {
    if roof_relief_mm <= 0.01 {
        return 0.0;
    }
    let taper = smoothstep(0.0, 1.2, min_d);
    if taper <= 0.0 {
        return 0.0;
    }
    let d_tiles = cell_step_mm.max(0.2) / roof_tile_mm.max(1.0);
    roof_hm.sample_tiled_filtered(u_mm / roof_tile_mm, v_mm / roof_tile_mm, d_tiles, d_tiles)
        * roof_relief_mm
        * taper
}

fn collect_roof_windows_by_edge(
    obj: &VectorObject,
    corners_ccw: &[Vec2],
    sq_mm: f32,
) -> Vec<Vec<RoofEdgeWindow>> {
    let nc = corners_ccw.len();
    let mut by_edge: Vec<Vec<RoofEdgeWindow>> = vec![Vec::new(); nc];
    if nc < 3 || obj.windows.is_empty() {
        return by_edge;
    }
    let (cl_pts, cl_closed, _) = shape_centerline_points_mm(&obj.kind, sq_mm);
    if cl_pts.len() < 2 {
        return by_edge;
    }

    for (window_idx, win) in obj.windows.iter().enumerate() {
        let Some((pos, _)) = sample_centerline_at_t(&cl_pts, cl_closed, win.t) else {
            continue;
        };
        let mut best: Option<(f32, usize, f32)> = None;
        for ei in 0..nc {
            let a = corners_ccw[ei];
            let b = corners_ccw[(ei + 1) % nc];
            let ab = b - a;
            let len = ab.length();
            if len < 1.0 {
                continue;
            }
            let dir = ab / len;
            let u = ((pos - a).dot(dir)).clamp(0.0, len);
            let proj = a + dir * u;
            let dist = pos.distance(proj);
            if best.as_ref().map_or(true, |b| dist < b.0) {
                best = Some((dist, ei, u));
            }
        }
        if let Some((_, ei, u_center)) = best {
            by_edge[ei].push(RoofEdgeWindow {
                window_idx,
                u_center,
                span: (win.width_squares * sq_mm).clamp(2.5, 4.0 * sq_mm),
                sill_mm: win.sill_height_mm.max(1.0),
                height_mm: win.height_mm.max(2.5),
                height_pct: win.height_pct,
            });
        }
    }

    for list in &mut by_edge {
        list.sort_by(|a, b| a.u_center.partial_cmp(&b.u_center).unwrap_or(std::cmp::Ordering::Equal));
    }
    by_edge
}

fn prepare_circle_roof_corners_with_windows(
    c_mm: Vec2,
    r_mm: f32,
    n_wedges: usize,
    obj: &VectorObject,
    sq_mm: f32,
    shell_t: f32,
) -> Vec<Vec2> {
    let default_corners = || -> Vec<Vec2> {
        (0..n_wedges)
            .map(|k| {
                let ang = (k as f32) * (std::f32::consts::TAU / n_wedges as f32);
                c_mm + Vec2::new(ang.cos() * r_mm, ang.sin() * r_mm)
            })
            .collect()
    };
    if obj.windows.is_empty() || r_mm < 4.0 {
        return default_corners();
    }
    let (cl_pts, cl_closed, _) = shape_centerline_points_mm(&obj.kind, sq_mm);
    let tau = std::f32::consts::TAU;
    let mut sectors: Vec<(f32, f32)> = Vec::new();
    for win in &obj.windows {
        let Some((pos, _)) = sample_centerline_at_t(&cl_pts, cl_closed, win.t) else {
            continue;
        };
        let delta = pos - c_mm;
        if delta.length_squared() < 1e-4 {
            continue;
        }
        let mut alpha = delta.y.atan2(delta.x).rem_euclid(tau);
        let w_span = (win.width_squares * sq_mm).clamp(3.0, r_mm * 1.15);
        let w_outer = w_span + 2.0 * shell_t.min(w_span * 0.35).max(1.2);
        let chord_len = (w_outer * 1.9).clamp(w_outer + 6.0, (1.55 * r_mm).max(w_outer + 2.0)).min(1.85 * r_mm);
        let half_ang = (0.5 * chord_len / r_mm).clamp(0.10, 0.90).asin();
        if alpha < half_ang {
            alpha += tau;
        }
        sectors.push((alpha - half_ang, alpha + half_ang));
    }
    if sectors.is_empty() {
        return default_corners();
    }
    sectors.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept_sectors: Vec<(f32, f32)> = Vec::new();
    for &(s0, s1) in &sectors {
        let overlaps = kept_sectors.iter().any(|&(k0, k1)| {
            for shift in [-tau, 0.0, tau] {
                if s0 + shift < k1 + 0.04 && s1 + shift > k0 - 0.04 {
                    return true;
                }
            }
            false
        });
        if !overlaps {
            kept_sectors.push((s0, s1));
        }
    }

    let mut angles: Vec<f32> = Vec::new();
    for &(s0, s1) in &kept_sectors {
        angles.push(s0.rem_euclid(tau));
        angles.push(s1.rem_euclid(tau));
    }
    for k in 0..n_wedges {
        let ang = (k as f32) * (tau / n_wedges as f32);
        let inside = kept_sectors.iter().any(|&(s0, s1)| {
            for shift in [-tau, 0.0, tau] {
                let a = ang + shift;
                if a >= s0 - 0.05 && a <= s1 + 0.05 {
                    return true;
                }
            }
            false
        });
        if !inside {
            angles.push(ang);
        }
    }
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    angles.dedup_by(|a, b| (*a - *b).abs() < 1e-3);
    if angles.len() < 3 {
        return default_corners();
    }
    let mut pts: Vec<Vec2> = angles
        .into_iter()
        .map(|a| c_mm + Vec2::new(a.cos() * r_mm, a.sin() * r_mm))
        .collect();
    ensure_ccw(&mut pts);
    pts
}

fn prepare_freehand_roof_corners_with_windows(
    corners_ccw: Vec<Vec2>,
    apex_2d: Vec2,
    obj: &VectorObject,
    sq_mm: f32,
    shell_t: f32,
) -> Vec<Vec2> {
    if obj.windows.is_empty() || corners_ccw.len() < 6 {
        return corners_ccw;
    }
    let (cl_pts, cl_closed, _) = shape_centerline_points_mm(&obj.kind, sq_mm);
    if cl_pts.len() < 2 {
        return corners_ccw;
    }

    let mut cur = corners_ccw;
    ensure_ccw(&mut cur);
    for win in &obj.windows {
        let Some((pos, _)) = sample_centerline_at_t(&cl_pts, cl_closed, win.t) else {
            continue;
        };
        let nc = cur.len();
        if nc < 5 {
            break;
        }
        let w_span = (win.width_squares * sq_mm).clamp(3.0, 4.0 * sq_mm);
        let w_outer = w_span + 2.0 * shell_t.min(w_span * 0.35).max(1.2);
        let target_len = (w_outer * 1.85).max(w_outer + 5.0);

        let mut best_ei = 0usize;
        let mut best_d = f32::MAX;
        for ei in 0..nc {
            let d = dist_point_to_segment(pos, cur[ei], cur[(ei + 1) % nc]);
            if d < best_d {
                best_d = d;
                best_ei = ei;
            }
        }
        let cur_edge_len = cur[best_ei].distance(cur[(best_ei + 1) % nc]);
        if cur_edge_len >= target_len {
            continue;
        }

        let mut i0 = best_ei;
        let mut i1 = (best_ei + 1) % nc;
        let max_span = nc.saturating_sub(3);
        let mut removed = 0usize;
        while cur[i0].distance(cur[i1]) < target_len && removed + 2 <= max_span {
            i0 = (i0 + nc - 1) % nc;
            removed += 1;
            if cur[i0].distance(cur[i1]) >= target_len || removed + 2 > max_span {
                break;
            }
            i1 = (i1 + 1) % nc;
            removed += 1;
        }
        if removed == 0 {
            continue;
        }

        let mut cand = Vec::with_capacity(nc - removed);
        let mut idx = i1;
        loop {
            cand.push(cur[idx]);
            if idx == i0 {
                break;
            }
            idx = (idx + 1) % nc;
        }
        if cand.len() >= 3 && !loop_self_intersects(&cand) {
            ensure_ccw(&mut cand);
            let valid_star = signed_area(&cand) > 4.0
                && point_in_polygon(apex_2d, &cand)
                && min_dist_to_loop(apex_2d, &cand) >= 1.0
                && (0..cand.len()).all(|k| {
                    let a = cand[k];
                    let b = cand[(k + 1) % cand.len()];
                    (b - a).perp_dot(apex_2d - a) > 0.2
                });
            if valid_star {
                cur = cand;
            }
        }
    }
    cur
}

#[allow(clippy::too_many_arguments)]
fn emit_roof_window_reveals_and_trim(
    out: &mut WallMesh,
    p_a: Vec2,
    e_dir: Vec2,
    e_in: Vec2,
    v_in: f32,
    u_l: f32,
    u_r: f32,
    sill_z: f32,
    head_z: f32,
    z_eave_in_split: Option<f32>,
    z_top_spandrel_limit: f32,
    step_mm: f32,
    obj: &VectorObject,
    win_idx: usize,
    scene: &SceneConfig,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    door_zones: &[DoorExclusionZone],
    obj_id: f32,
    z_floor_offset: f32,
) {
    let pt3 = |u: f32, v: f32, z: f32| -> Vec3 {
        let p = p_a + e_dir * u + e_in * v;
        Vec3::new(p.x, p.y, z)
    };
    let e_dir3 = Vec3::new(e_dir.x, e_dir.y, 0.0);

    // 1. Bottom sill (+Z)
    let sb00 = Vec2::new(u_l, 0.0);
    let sb10 = Vec2::new(u_r, 0.0);
    let sb11 = Vec2::new(u_r, v_in);
    let sb01 = Vec2::new(u_l, v_in);
    let sb00_3 = pt3(u_l, 0.0, sill_z);
    let sb10_3 = pt3(u_r, 0.0, sill_z);
    let sb11_3 = pt3(u_r, v_in, sill_z);
    let sb01_3 = pt3(u_l, v_in, sill_z);
    let sill_edges = [
        (sb00, sb10, sb00_3, sb10_3, canonical_seam_segs(sb00_3, sb10_3, step_mm)),
        (sb10, sb11, sb10_3, sb11_3, canonical_seam_segs(sb10_3, sb11_3, step_mm)),
        (sb11, sb01, sb11_3, sb01_3, canonical_seam_segs(sb11_3, sb01_3, step_mm)),
        (sb01, sb00, sb01_3, sb00_3, canonical_seam_segs(sb01_3, sb00_3, step_mm)),
    ];
    emit_planar_panel_3d(
        out,
        &sill_edges,
        &[],
        |p| pt3(p.x, p.y, sill_z),
        Vec3::Z,
        None,
        |_, _, _| 0.0,
        0.0,
        obj_id,
    );

    // 2. Top head (-Z)
    let sh00_3 = pt3(u_l, 0.0, head_z);
    let sh10_3 = pt3(u_r, 0.0, head_z);
    let sh11_3 = pt3(u_r, v_in, head_z);
    let sh01_3 = pt3(u_l, v_in, head_z);
    let head_edges = [
        (sb00, sb10, sh00_3, sh10_3, canonical_seam_segs(sh00_3, sh10_3, step_mm)),
        (sb10, sb11, sh10_3, sh11_3, canonical_seam_segs(sh10_3, sh11_3, step_mm)),
        (sb11, sb01, sh11_3, sh01_3, canonical_seam_segs(sh11_3, sh01_3, step_mm)),
        (sb01, sb00, sh01_3, sh00_3, canonical_seam_segs(sh01_3, sh00_3, step_mm)),
    ];
    emit_planar_panel_3d(
        out,
        &head_edges,
        &[],
        |p| pt3(p.x, p.y, head_z),
        -Vec3::Z,
        None,
        |_, _, _| 0.0,
        0.0,
        obj_id,
    );

    // 3. Left (+e_dir) & Right (-e_dir) jambs
    let has_split = z_eave_in_split.is_some_and(|ze| ze > sill_z + 0.05 && ze < head_z - 0.05);
    for (u_jamb, n_jamb) in [(u_l, e_dir3), (u_r, -e_dir3)] {
        let j00 = Vec2::new(0.0, sill_z);
        let j10 = Vec2::new(v_in, sill_z);
        let j11 = Vec2::new(v_in, head_z);
        let j01 = Vec2::new(0.0, head_z);
        let j00_3 = pt3(u_jamb, 0.0, sill_z);
        let j10_3 = pt3(u_jamb, v_in, sill_z);
        let j11_3 = pt3(u_jamb, v_in, head_z);
        let j01_3 = pt3(u_jamb, 0.0, head_z);
        let mut jamb_edges = Vec::with_capacity(5);
        jamb_edges.push((j00, j10, j00_3, j10_3, canonical_seam_segs(j00_3, j10_3, step_mm)));
        if has_split {
            let ze = z_eave_in_split.unwrap();
            let jmid = Vec2::new(v_in, ze);
            let jmid_3 = pt3(u_jamb, v_in, ze);
            jamb_edges.push((j10, jmid, j10_3, jmid_3, canonical_seam_segs(j10_3, jmid_3, step_mm)));
            jamb_edges.push((jmid, j11, jmid_3, j11_3, canonical_seam_segs(jmid_3, j11_3, step_mm)));
        } else {
            jamb_edges.push((j10, j11, j10_3, j11_3, canonical_seam_segs(j10_3, j11_3, step_mm)));
        }
        jamb_edges.push((j11, j01, j11_3, j01_3, canonical_seam_segs(j11_3, j01_3, step_mm)));
        jamb_edges.push((j01, j00, j01_3, j00_3, canonical_seam_segs(j01_3, j00_3, step_mm)));
        emit_planar_panel_3d(
            out,
            &jamb_edges,
            &[],
            |p| pt3(u_jamb, p.x, p.y),
            n_jamb,
            None,
            |_, _, _| 0.0,
            0.0,
            obj_id,
        );
    }

    // 4. Optional Arch/Triangular spandrel + window frame trim
    let win = &obj.windows[win_idx];
    let left_pos = p_a + e_dir * u_l + e_in * (0.5 * v_in);
    let right_pos = p_a + e_dir * u_r + e_in * (0.5 * v_in);
    let style = obj.effective_window_frame(win, scene);
    let shape = obj.effective_window_shape(win, scene);
    if shape != WindowShape::Square {
        emit_window_spandrel(
            out,
            left_pos,
            right_pos,
            sill_z,
            head_z,
            z_top_spandrel_limit,
            z_top_spandrel_limit,
            v_in,
            shape,
            eff_tex,
            wall_hm,
            door_zones,
            obj_id,
            z_floor_offset,
        );
    }
    if style != WindowFrameStyle::None {
        let max_roof_frame_z = (z_top_spandrel_limit + 6.0).max(head_z + 2.0);
        emit_window_frame(
            out,
            left_pos,
            right_pos,
            sill_z,
            head_z,
            max_roof_frame_z,
            v_in,
            style,
            shape,
            win.id,
            obj_id,
        );
    }
}

fn eval_piecewise_profile_z(profile_uz: &[(f32, Vec3)], u: f32) -> f32 {
    if profile_uz.is_empty() {
        return 0.0;
    }
    if u <= profile_uz[0].0 {
        return profile_uz[0].1.z;
    }
    for w in profile_uz.windows(2) {
        if u <= w[1].0 + 1e-4 {
            let span = (w[1].0 - w[0].0).max(1e-4);
            let t = ((u - w[0].0) / span).clamp(0.0, 1.0);
            return w[0].1.z + (w[1].1.z - w[0].1.z) * t;
        }
    }
    profile_uz.last().unwrap().1.z
}

#[allow(clippy::too_many_arguments)]
fn emit_roof_vertical_wall_with_windows(
    out: &mut WallMesh,
    p_a: Vec2,
    e_dir: Vec2,
    e_in: Vec2,
    v_in: f32,
    outer_top: &[(f32, Vec3)],
    inner_top: &[(f32, Vec3)],
    edge_windows: &[RoofEdgeWindow],
    step_mm: f32,
    scene: &SceneConfig,
    obj: &VectorObject,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    wall_tile_mm: f32,
    wall_relief_mm: f32,
    door_zones: &[DoorExclusionZone],
    obj_id: f32,
    z_floor_offset: f32,
    outer_bot_edges: &mut Vec<(Vec2, Vec2, usize)>,
    inner_bot_edges: &mut Vec<(Vec2, Vec2, usize)>,
) {
    if outer_top.len() < 2 || inner_top.len() < 2 {
        return;
    }
    let u_out_0 = outer_top[0].0;
    let u_out_1 = outer_top.last().unwrap().0;
    let u_in_0 = inner_top[0].0;
    let u_in_1 = inner_top.last().unwrap().0;
    let z_max_top = outer_top.iter().map(|p| p.1.z).fold(1.0_f32, f32::max);

    let pt3_out = |u: f32, z: f32| -> Vec3 {
        let p = p_a + e_dir * u;
        Vec3::new(p.x, p.y, z)
    };
    let pt3_in = |u: f32, z: f32| -> Vec3 {
        let p = p_a + e_dir * u + e_in * v_in;
        Vec3::new(p.x, p.y, z)
    };

    // Validate non-overlapping windows inside inner wall span
    let mut holes_cw: Vec<Vec<(Vec2, Vec2, Vec3, Vec3, usize)>> = Vec::new();
    let mut holes_cw_in: Vec<Vec<(Vec2, Vec2, Vec3, Vec3, usize)>> = Vec::new();
    let mut valid_wins: Vec<(usize, f32, f32, f32, f32, f32)> = Vec::new();
    let mut prev_u_r = u_in_0;

    for rw in edge_windows {
        let u_min_l = (prev_u_r + 0.8).max(u_in_0 + 0.8).max(u_out_0 + 0.8);
        let u_max_r = (u_in_1 - 0.8).min(u_out_1 - 0.8);
        if u_max_r - u_min_l < 3.0 {
            continue;
        }
        let span = rw.span.min(u_max_r - u_min_l).max(3.0);
        let u_c = rw.u_center.clamp(u_min_l + 0.5 * span, u_max_r - 0.5 * span);
        let u_l = u_c - 0.5 * span;
        let u_r = u_c + 0.5 * span;

        let z_rim_in = eval_piecewise_profile_z(inner_top, u_l)
            .min(eval_piecewise_profile_z(inner_top, 0.5 * (u_l + u_r)))
            .min(eval_piecewise_profile_z(inner_top, u_r));
        let head_max = z_rim_in - 0.8;
        if head_max < 3.5 {
            continue;
        }
        let (sill_z, head_z) = if let Some(pct) = rw.height_pct {
            let avail = (head_max - 1.0).max(2.5);
            let mid_z = 0.5 * (1.0 + head_max);
            let h = (avail * (pct.clamp(MIN_OPENING_HEIGHT_PCT, MAX_OPENING_HEIGHT_PCT) / 100.0))
                .clamp(2.5, avail);
            let sz = (mid_z - 0.5 * h).max(1.0);
            let hz = (mid_z + 0.5 * h).clamp(sz + 2.5, head_max);
            (sz, hz)
        } else {
            let sz = rw.sill_mm.min(head_max - 2.5).max(1.0);
            let hz = (sz + rw.height_mm).clamp(sz + 2.5, head_max);
            (sz, hz)
        };
        prev_u_r = u_r;

        let bl = Vec2::new(u_l, sill_z);
        let tl = Vec2::new(u_l, head_z);
        let tr = Vec2::new(u_r, head_z);
        let br = Vec2::new(u_r, sill_z);

        let build_hole = |is_inner: bool| -> Vec<(Vec2, Vec2, Vec3, Vec3, usize)> {
            let m = |p: Vec2| if is_inner { pt3_in(p.x, p.y) } else { pt3_out(p.x, p.y) };
            let (p0, p1, p2, p3) = (m(bl), m(tl), m(tr), m(br));
            vec![
                (bl, tl, p0, p1, canonical_seam_segs(p0, p1, step_mm)),
                (tl, tr, p1, p2, canonical_seam_segs(p1, p2, step_mm)),
                (tr, br, p2, p3, canonical_seam_segs(p2, p3, step_mm)),
                (br, bl, p3, p0, canonical_seam_segs(p3, p0, step_mm)),
            ]
        };
        holes_cw.push(build_hole(false));
        holes_cw_in.push(build_hole(true));
        valid_wins.push((rw.window_idx, u_l, u_r, sill_z, head_z, z_rim_in));
    }

    // Build CCW wall loop using the exact shared Vec3 endpoints along top & bottom seams
    let build_wall_loop = |top: &[(f32, Vec3)]| -> Vec<(Vec2, Vec2, Vec3, Vec3, usize)> {
        let mut pts = Vec::with_capacity(top.len() + 2);
        let p_bl = top[0].1;
        let p_br = top.last().unwrap().1;
        pts.push((Vec2::new(top[0].0, 0.0), Vec3::new(p_bl.x, p_bl.y, 0.0)));
        pts.push((Vec2::new(top.last().unwrap().0, 0.0), Vec3::new(p_br.x, p_br.y, 0.0)));
        for &(u, p3) in top.iter().rev() {
            pts.push((Vec2::new(u, p3.z), p3));
        }
        (0..pts.len())
            .map(|k| {
                let (a2, a3) = pts[k];
                let (b2, b3) = pts[(k + 1) % pts.len()];
                (a2, b2, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect()
    };

    let outer_loop = build_wall_loop(outer_top);
    let inner_loop = build_wall_loop(inner_top);
    let n_out = Vec3::new(e_in.x, e_in.y, 0.0) * -1.0;
    let n_in = Vec3::new(e_in.x, e_in.y, 0.0);
    let max_inward = (v_in * 0.22).min(1.25);

    let has_base_hm = wall_hm.is_some() && wall_relief_mm > 0.01;
    let wall_dense = if has_base_hm || eff_tex.has_grime_effect(has_base_hm) {
        Some(step_mm)
    } else {
        None
    };

    emit_planar_panel_3d(
        out,
        &outer_loop,
        &holes_cw,
        |p| pt3_out(p.x, p.y),
        n_out,
        wall_dense,
        |p2, wp, min_d| {
            eval_wall_panel_disp(
                Vec2::new(wp.x, wp.y),
                p2.y,
                z_max_top,
                min_d,
                p2.x,
                wall_hm,
                eff_tex,
                wall_tile_mm,
                wall_relief_mm,
                max_inward,
                door_zones,
                z_floor_offset,
            )
        },
        0.0,
        obj_id,
    );
    emit_planar_panel_3d(
        out,
        &inner_loop,
        &holes_cw_in,
        |p| pt3_in(p.x, p.y),
        n_in,
        None,
        |_, _, _| 0.0,
        0.0,
        obj_id,
    );

    let b0_out = Vec2::new(outer_loop[0].2.x, outer_loop[0].2.y);
    let b1_out = Vec2::new(outer_loop[0].3.x, outer_loop[0].3.y);
    let b0_in = Vec2::new(inner_loop[0].2.x, inner_loop[0].2.y);
    let b1_in = Vec2::new(inner_loop[0].3.x, inner_loop[0].3.y);
    outer_bot_edges.push((b0_out, b1_out, outer_loop[0].4));
    inner_bot_edges.push((b0_in, b1_in, inner_loop[0].4));

    for (win_idx, u_l, u_r, sill_z, head_z, z_rim_in) in valid_wins {
        emit_roof_window_reveals_and_trim(
            out,
            p_a,
            e_dir,
            e_in,
            v_in,
            u_l,
            u_r,
            sill_z,
            head_z,
            None,
            z_rim_in,
            step_mm,
            obj,
            win_idx,
            scene,
            wall_hm,
            eff_tex,
            door_zones,
            obj_id,
            z_floor_offset,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_dormer_stone_struts(
    out: &mut WallMesh,
    d: &DormerGeom,
    e_dir3: Vec3,
    n_out_wall: Vec3,
    n_roof_out: Vec3,
    pt3_out_uz: &impl Fn(f32, f32, f32) -> Vec3,
    curved_valleys: Option<(Vec<(Vec3, Vec3)>, Vec<(Vec3, Vec3)>)>,
    strut_width_mm: f32,
    obj_seed: u32,
    win_idx: usize,
    obj_id: f32,
) {
    let bw = (strut_width_mm * 0.72).clamp(1.6, 4.5);
    let seed = obj_seed ^ ((win_idx as u32).wrapping_mul(0x9E37_79B9));

    let p_fl_top = pt3_out_uz(d.u_out_l, 0.0, d.z_de_out);
    let p_fp_top = pt3_out_uz(d.u_mid, 0.0, d.z_dp_out);
    let p_fr_top = pt3_out_uz(d.u_out_r, 0.0, d.z_de_out);
    let p_bl_eave = pt3_out_uz(d.u_out_l, d.v_eave_out, d.z_de_out);
    let p_br_eave = pt3_out_uz(d.u_out_r, d.v_eave_out, d.z_de_out);
    let p_bp_top = pt3_out_uz(d.u_mid, d.v_peak_out, d.z_dp_out);

    let z_bot = 0.25_f32.min(d.z_de_out * 0.25);
    let p_fl_bot = pt3_out_uz(d.u_out_l, 0.0, z_bot);
    let p_fr_bot = pt3_out_uz(d.u_out_r, 0.0, z_bot);

    let mut struts = vec![
        // Front gable rakes
        (
            p_fl_top,
            p_fp_top,
            (n_out_wall - e_dir3 + Vec3::Z * 0.85).normalize_or(Vec3::Z),
        ),
        (
            p_fp_top,
            p_fr_top,
            (n_out_wall + e_dir3 + Vec3::Z * 0.85).normalize_or(Vec3::Z),
        ),
        // Dormer mini-ridge
        (p_fp_top, p_bp_top, Vec3::Z),
        // Cheek eaves
        (
            p_fl_top,
            p_bl_eave,
            (-e_dir3 + Vec3::Z * 0.85).normalize_or(Vec3::Z),
        ),
        (
            p_fr_top,
            p_br_eave,
            (e_dir3 + Vec3::Z * 0.85).normalize_or(Vec3::Z),
        ),
        // Front vertical corner quoins
        (
            p_fl_bot,
            p_fl_top,
            (n_out_wall - e_dir3 * 0.45).normalize_or(n_out_wall),
        ),
        (
            p_fr_bot,
            p_fr_top,
            (n_out_wall + e_dir3 * 0.45).normalize_or(n_out_wall),
        ),
    ];

    if let Some((left_curve, right_curve)) = curved_valleys {
        emit_stone_strut_blocks(out, &struts, bw, seed, obj_id);
        emit_curved_stone_strut_blocks(
            out,
            &[left_curve, right_curve],
            bw,
            seed.wrapping_add(17),
            obj_id,
        );
    } else {
        // Straight valleys on sloped roof face
        struts.push((
            p_bl_eave,
            p_bp_top,
            (n_roof_out - e_dir3 * 0.6).normalize_or(Vec3::Z),
        ));
        struts.push((
            p_br_eave,
            p_bp_top,
            (n_roof_out + e_dir3 * 0.6).normalize_or(Vec3::Z),
        ));
        emit_stone_strut_blocks(out, &struts, bw, seed, obj_id);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_sloped_roof_face_with_dormers(
    out: &mut WallMesh,
    p_a: Vec2,
    p_b: Vec2,
    q_a: Vec2,
    q_b: Vec2,
    slope_shape: RoofSlopeShape,
    z_eave: f32,
    z_top_out: f32,
    z_eave_in: f32,
    z_top_in: f32,
    edge_windows: &[RoofEdgeWindow],
    step_mm: f32,
    scene: &SceneConfig,
    obj: &VectorObject,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    wall_tile_mm: f32,
    wall_relief_mm: f32,
    door_zones: &[DoorExclusionZone],
    roof_hm: &Heightmap,
    roof_tile_mm: f32,
    roof_relief_mm: f32,
    roof_mat_id: f32,
    obj_id: f32,
    z_floor_offset: f32,
    outer_bot_edges: &mut Vec<(Vec2, Vec2, usize)>,
    inner_bot_edges: &mut Vec<(Vec2, Vec2, usize)>,
) {
    let edge_len = p_a.distance(p_b);
    if edge_len < 1.0 {
        return;
    }
    let e_dir = (p_b - p_a) / edge_len;
    let e_in = Vec2::new(-e_dir.y, e_dir.x);

    let (v_out_max, u_in_0, u_in_1, v_in_0, v_in_1, v_in_max, is_tri, u_apex, v_apex, quad_corners) =
        match slope_shape {
            RoofSlopeShape::Quad {
                v_out_max,
                u_in_0,
                u_in_1,
                v_in_max,
                top_out_l3,
                top_out_r3,
                top_in_l3,
                top_in_r3,
            } => {
                let vin = (q_a - p_a).dot(e_in);
                (
                    v_out_max,
                    u_in_0,
                    u_in_1,
                    vin,
                    vin,
                    v_in_max,
                    false,
                    0.0,
                    v_out_max,
                    Some((Vec2::ZERO, top_out_l3, top_out_r3, top_in_l3, top_in_r3)),
                )
            }
            RoofSlopeShape::Triangle {
                apex_2d,
                u_apex,
                v_apex,
                u_in_0,
                u_in_1,
                v_in_0,
                v_in_1,
            } => (
                v_apex,
                u_in_0,
                u_in_1,
                v_in_0,
                v_in_1,
                v_apex,
                true,
                u_apex,
                v_apex,
                Some((apex_2d, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)),
            ),
        };

    let is_parallel_inner = (v_in_0 - v_in_1).abs() <= 0.15;
    let v_in = 0.5 * (v_in_0 + v_in_1);
    let slope_tan_out = ((z_top_out - z_eave) / v_out_max.max(0.5)).max(0.04);
    let slope_tan_in = ((z_top_in - z_eave_in) / (v_in_max - v_in).max(0.5)).max(0.04);

    let pt3_out_uv = |u: f32, v: f32| -> Vec3 {
        let p = p_a + e_dir * u + e_in * v;
        Vec3::new(p.x, p.y, z_eave + slope_tan_out * v)
    };
    let pt3_in_uv = |u: f32, v: f32| -> Vec3 {
        let p = p_a + e_dir * u + e_in * v;
        Vec3::new(p.x, p.y, z_eave_in + slope_tan_in * (v - v_in))
    };
    let pt3_out_uz = |u: f32, v: f32, z: f32| -> Vec3 {
        let p = p_a + e_dir * u + e_in * v;
        Vec3::new(p.x, p.y, z)
    };

    // Triangle hip-edge clearance helpers in (u, v) plan coordinates
    let v_limit_out = |u: f32| -> f32 {
        if !is_tri {
            return v_out_max - 0.6;
        }
        let mut vm = v_apex - 0.8;
        if u_apex > 1e-3 {
            vm = vm.min((u - 0.6) * v_apex / u_apex);
        }
        if edge_len - u_apex > 1e-3 {
            vm = vm.min((edge_len - 0.6 - u) * v_apex / (edge_len - u_apex));
        }
        vm
    };
    let v_limit_in = |u: f32| -> f32 {
        if !is_tri {
            return v_in_max - 0.5;
        }
        let dv = (v_apex - v_in).max(0.5);
        let mut vm = v_apex - 0.6;
        if u_apex - u_in_0 > 1e-3 {
            vm = vm.min(v_in + (u - u_in_0 - 0.5) * dv / (u_apex - u_in_0));
        }
        if u_in_1 - u_apex > 1e-3 {
            vm = vm.min(v_in + (u_in_1 - 0.5 - u) * dv / (u_in_1 - u_apex));
        }
        vm
    };

    // Classify windows along this edge into Dormers vs pure eave-wall windows
    let mut dormers: Vec<DormerGeom> = Vec::new();
    let mut eave_windows: Vec<EaveWindowHole> = Vec::new();

    if is_parallel_inner && v_in >= 1.0 {
        let mut prev_u_out_r = 0.0_f32;
        let mut prev_u_r_any = u_in_0;

        for rw in edge_windows {
            let t_cheek = v_in.min(rw.span * 0.35).max(1.2);
            let u_min_l = (0.6 + t_cheek)
                .max(u_in_0 + 0.6)
                .max(prev_u_out_r + 0.8 + t_cheek)
                .max(prev_u_r_any + 0.8);
            let u_max_r = (edge_len - 0.6 - t_cheek).min(u_in_1 - 0.6);
            if u_max_r - u_min_l < 3.0 {
                continue;
            }
            let max_avail_span = u_max_r - u_min_l;
            let mut span = rw.span.min(max_avail_span).max(3.0);
            let desired_head = if let Some(pct) = rw.height_pct {
                let est_top = z_top_in.max(z_eave_in + 2.0);
                let mid = 0.5 * (1.0 + est_top);
                mid + 0.5 * (est_top - 1.0) * (pct.clamp(20.0, 100.0) / 100.0)
            } else {
                rw.sill_mm + rw.height_mm
            };

            // Pure eave-wall window if entire opening comfortably fits below z_eave_in
            if desired_head + 0.8 <= z_eave_in {
                let u_c = rw.u_center.clamp(u_min_l + 0.5 * span, u_max_r - 0.5 * span);
                let u_l = u_c - 0.5 * span;
                let u_r = u_c + 0.5 * span;
                let (sill_z, head_z) = if let Some(pct) = rw.height_pct {
                    let avail = (z_eave_in - 1.8).max(2.5);
                    let mid = 0.5 * (1.0 + z_eave_in - 0.8);
                    let h = (avail * (pct.clamp(20.0, 100.0) / 100.0)).clamp(2.5, avail);
                    let sz = (mid - 0.5 * h).clamp(1.0, (z_eave_in - 3.3).max(1.0));
                    let hz = (mid + 0.5 * h).clamp(sz + 2.5, z_eave_in - 0.8);
                    (sz, hz)
                } else {
                    let sz = rw.sill_mm.clamp(1.0, (z_eave_in - 3.3).max(1.0));
                    let hz = desired_head.clamp(sz + 2.5, z_eave_in - 0.8);
                    (sz, hz)
                };
                if head_z >= sill_z + 2.5 {
                    eave_windows.push(EaveWindowHole {
                        win_idx: rw.window_idx,
                        u_l,
                        u_r,
                        sill_z,
                        head_z,
                    });
                    prev_u_out_r = u_r + 0.2;
                    prev_u_r_any = u_r;
                }
                continue;
            }

            // Dormer window on sloped roof face: search pitch/span if needed to clear hip/ridge
            let mut chosen: Option<DormerGeom> = None;
            'fit_loop: for &pitch in &[0.58_f32, 0.44_f32, 0.32_f32] {
                for &span_scale in &[1.0_f32, 0.78_f32, 0.58_f32] {
                    let s_cand = (span * span_scale).max(3.0).min(max_avail_span);
                    let u_c = rw.u_center.clamp(u_min_l + 0.5 * s_cand, u_max_r - 0.5 * s_cand);
                    let u_l = u_c - 0.5 * s_cand;
                    let u_r = u_c + 0.5 * s_cand;
                    let u_out_l = u_l - t_cheek;
                    let u_out_r = u_r + t_cheek;
                    let u_mid = u_c;

                    let cos_phi = (1.0_f32 + pitch * pitch).sqrt().recip();
                    let sin_phi = pitch * cos_phi;
                    let dz_cheek = t_cheek * (1.0 - sin_phi) / cos_phi;
                    let inner_rise = 0.5 * s_cand * pitch;
                    let outer_rise = (0.5 * s_cand + t_cheek) * pitch;

                    let v_out_eave_max = v_limit_out(u_out_l).min(v_limit_out(u_out_r));
                    let v_out_mid_max = v_limit_out(u_mid);
                    let v_in_eave_max = v_limit_in(u_l).min(v_limit_in(u_r));
                    let v_in_mid_max = v_limit_in(u_mid);

                    if v_out_eave_max <= 0.3
                        || v_out_mid_max <= 0.5
                        || v_in_eave_max <= v_in + 0.2
                        || v_in_mid_max <= v_in + 0.4
                    {
                        continue;
                    }

                    let z_de_in_max = (z_eave + slope_tan_out * v_out_eave_max - dz_cheek)
                        .min(z_eave + slope_tan_out * v_out_mid_max - dz_cheek - outer_rise)
                        .min(z_eave_in + slope_tan_in * (v_in_eave_max - v_in))
                        .min(z_eave_in + slope_tan_in * (v_in_mid_max - v_in) - inner_rise);
                    let z_de_in_min = (z_eave_in + 1.35).max(z_eave + 0.8 - dz_cheek);
                    if z_de_in_max < z_de_in_min {
                        continue;
                    }
                    let head_z_max = z_de_in_max - 1.0;
                    let head_z_min = (z_de_in_min - 1.0).max(z_eave_in + 0.35);
                    if head_z_max < head_z_min || head_z_max < 3.6 {
                        continue;
                    }

                    let (mut sill_z, mut head_z) = if let Some(pct) = rw.height_pct {
                        let avail = (head_z_max - 1.0).max(2.5);
                        let mid = 0.5 * (1.0 + head_z_max);
                        let h = (avail * (pct.clamp(20.0, 100.0) / 100.0)).clamp(2.5, avail);
                        let sz = (mid - 0.5 * h).clamp(1.0, (head_z_max - 2.5).max(1.0));
                        let hz = (mid + 0.5 * h).clamp(sz + 2.5, head_z_max);
                        (sz, hz)
                    } else {
                        let sz = rw.sill_mm.clamp(1.0, (head_z_max - 2.5).max(1.0));
                        let hz = desired_head.clamp(sz + 2.5, head_z_max);
                        (sz, hz)
                    };
                    if head_z < head_z_min {
                        head_z = head_z_min.min(head_z_max);
                        if head_z - sill_z < 2.5 {
                            sill_z = (head_z - 2.5).max(1.0);
                        }
                    }
                    if head_z - sill_z < 2.2 {
                        continue;
                    }
                    // Prevent micro-edges (< 0.25 mm) when sill_z lands right on z_eave_in
                    if (sill_z - z_eave_in).abs() < 0.25 {
                        if z_eave_in + 0.25 <= head_z - 2.2 {
                            sill_z = z_eave_in + 0.25;
                        } else if z_eave_in - 0.25 >= 1.0 {
                            sill_z = z_eave_in - 0.25;
                        } else {
                            continue;
                        }
                    }

                    let z_de_in = (head_z + 1.0).max(z_de_in_min);
                    let z_de_out = z_de_in + dz_cheek;
                    let z_dp_in = z_de_in + inner_rise;
                    let z_dp_out = z_de_out + outer_rise;
                    let v_eave_out = (z_de_out - z_eave) / slope_tan_out;
                    let v_peak_out = (z_dp_out - z_eave) / slope_tan_out;
                    let v_eave_in = v_in + (z_de_in - z_eave_in) / slope_tan_in;
                    let v_peak_in = v_in + (z_dp_in - z_eave_in) / slope_tan_in;

                    chosen = Some(DormerGeom {
                        win_idx: rw.window_idx,
                        u_out_l,
                        u_out_r,
                        u_l,
                        u_r,
                        u_mid,
                        sill_z,
                        head_z,
                        z_de_out,
                        z_dp_out,
                        z_de_in,
                        z_dp_in,
                        v_eave_out,
                        v_peak_out,
                        v_eave_in,
                        v_peak_in,
                    });
                    span = s_cand;
                    break 'fit_loop;
                }
            }

            if let Some(d) = chosen {
                prev_u_out_r = d.u_out_r;
                prev_u_r_any = d.u_r;
                // Drop any eave window that accidentally overlaps this dormer's outer cheeks
                eave_windows.retain(|ew| ew.u_r + 0.6 <= d.u_out_l || ew.u_l >= d.u_out_r + 0.6);
                let _ = span;
                dormers.push(d);
            }
        }
    }

    let max_inward = (v_in.max(1.2) * 0.22).min(1.25);
    let has_base_hm = wall_hm.is_some() && wall_relief_mm > 0.01;
    let wall_dense = if has_base_hm || eff_tex.has_grime_effect(has_base_hm) {
        Some(step_mm)
    } else {
        None
    };
    let slope_sec_out = (1.0 + slope_tan_out * slope_tan_out).sqrt();
    let roof_panel_area = edge_len * (v_out_max * slope_sec_out) * if is_tri { 0.5 } else { 1.0 };
    let roof_dense = if roof_relief_mm > 0.01 {
        Some(roof_effective_step_mm(step_mm, roof_panel_area * 4.0, false))
    } else {
        None
    };
    let n_out_wall = Vec3::new(e_in.x, e_in.y, 0.0) * -1.0;
    let n_in_wall = Vec3::new(e_in.x, e_in.y, 0.0);
    let e_dir3 = Vec3::new(e_dir.x, e_dir.y, 0.0);

    // 1. Eave walls (outer and inner) outside dormers
    let emit_wall_span = |out: &mut WallMesh,
                          u0: f32,
                          u1: f32,
                          is_inner: bool,
                          bot_collector: &mut Vec<(Vec2, Vec2, usize)>| {
        if u1 - u0 < 0.05 {
            return;
        }
        let v_val = if is_inner { v_in } else { 0.0 };
        let z_top = if is_inner { z_eave_in } else { z_eave };
        let wall_pt_xy = |u: f32| -> Vec2 {
            if !is_inner {
                if u.abs() < 1e-4 {
                    p_a
                } else if (u - edge_len).abs() < 1e-4 {
                    p_b
                } else {
                    p_a + e_dir * u
                }
            } else if (u - u_in_0).abs() < 1e-4 {
                q_a
            } else if (u - u_in_1).abs() < 1e-4 {
                q_b
            } else {
                p_a + e_dir * u + e_in * v_in
            }
        };
        let p2 = [
            Vec2::new(u0, 0.0),
            Vec2::new(u1, 0.0),
            Vec2::new(u1, z_top),
            Vec2::new(u0, z_top),
        ];
        let p3: Vec<Vec3> = p2
            .iter()
            .map(|&p| {
                let xy = wall_pt_xy(p.x);
                Vec3::new(xy.x, xy.y, p.y)
            })
            .collect();
        let outer_loop: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..4)
            .map(|k| {
                let a = p2[k];
                let b = p2[(k + 1) % 4];
                (a, b, p3[k], p3[(k + 1) % 4], canonical_seam_segs(p3[k], p3[(k + 1) % 4], step_mm))
            })
            .collect();
        bot_collector.push((
            wall_pt_xy(u0),
            wall_pt_xy(u1),
            outer_loop[0].4,
        ));

        let mut span_holes: Vec<Vec<(Vec2, Vec2, Vec3, Vec3, usize)>> = Vec::new();
        for ew in &eave_windows {
            if ew.u_l > u0 + 0.05 && ew.u_r < u1 - 0.05 {
                let h2 = [
                    Vec2::new(ew.u_l, ew.sill_z),
                    Vec2::new(ew.u_l, ew.head_z),
                    Vec2::new(ew.u_r, ew.head_z),
                    Vec2::new(ew.u_r, ew.sill_z),
                ];
                let h3: Vec<Vec3> = h2.iter().map(|&p| pt3_out_uz(p.x, v_val, p.y)).collect();
                span_holes.push(
                    (0..4)
                        .map(|k| {
                            (
                                h2[k],
                                h2[(k + 1) % 4],
                                h3[k],
                                h3[(k + 1) % 4],
                                canonical_seam_segs(h3[k], h3[(k + 1) % 4], step_mm),
                            )
                        })
                        .collect(),
                );
            }
        }

        if is_inner {
            emit_planar_panel_3d(
                out,
                &outer_loop,
                &span_holes,
                |p| pt3_out_uz(p.x, v_in, p.y),
                n_in_wall,
                None,
                |_, _, _| 0.0,
                0.0,
                obj_id,
            );
        } else {
            emit_planar_panel_3d(
                out,
                &outer_loop,
                &span_holes,
                |p| pt3_out_uz(p.x, 0.0, p.y),
                n_out_wall,
                wall_dense,
                |p2, wp, min_d| {
                    eval_wall_panel_disp(
                        Vec2::new(wp.x, wp.y),
                        p2.y,
                        z_eave,
                        min_d,
                        p2.x,
                        wall_hm,
                        eff_tex,
                        wall_tile_mm,
                        wall_relief_mm,
                        max_inward,
                        door_zones,
                        z_floor_offset,
                    )
                },
                0.0,
                obj_id,
            );
        }
    };

    if dormers.is_empty() {
        emit_wall_span(out, 0.0, edge_len, false, outer_bot_edges);
        if is_parallel_inner {
            emit_wall_span(out, u_in_0, u_in_1, true, inner_bot_edges);
        } else {
            // Non-parallel fallback inner wall quad using exact endpoints q_a -> q_b
            let qb0 = Vec2::new(0.0, 0.0);
            let qb1 = Vec2::new(q_a.distance(q_b), 0.0);
            let qt1 = Vec2::new(qb1.x, z_eave_in);
            let qt0 = Vec2::new(0.0, z_eave_in);
            let qdir = (q_b - q_a).normalize_or(e_dir);
            let qin = Vec2::new(-qdir.y, qdir.x);
            let lift_q = |p: Vec2| {
                let xy = q_a + qdir * p.x;
                Vec3::new(xy.x, xy.y, p.y)
            };
            let qloop: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = [(qb0, qb1), (qb1, qt1), (qt1, qt0), (qt0, qb0)]
                .into_iter()
                .map(|(a, b)| {
                    let a3 = lift_q(a);
                    let b3 = lift_q(b);
                    (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
                })
                .collect();
            inner_bot_edges.push((q_a, q_b, qloop[0].4));
            emit_planar_panel_3d(
                out,
                &qloop,
                &[],
                lift_q,
                Vec3::new(qin.x, qin.y, 0.0),
                None,
                |_, _, _| 0.0,
                0.0,
                obj_id,
            );
        }
    } else {
        let mut cursor_out = 0.0_f32;
        for d in &dormers {
            emit_wall_span(out, cursor_out, d.u_out_l, false, outer_bot_edges);
            let f0_3 = pt3_out_uz(d.u_out_l, 0.0, 0.0);
            let f1_3 = pt3_out_uz(d.u_out_r, 0.0, 0.0);
            outer_bot_edges.push((
                p_a + e_dir * d.u_out_l,
                p_a + e_dir * d.u_out_r,
                canonical_seam_segs(f0_3, f1_3, step_mm),
            ));
            cursor_out = d.u_out_r;
        }
        emit_wall_span(out, cursor_out, edge_len, false, outer_bot_edges);

        let mut cursor_in = u_in_0;
        for d in &dormers {
            emit_wall_span(out, cursor_in, d.u_l, true, inner_bot_edges);
            let a0_3 = pt3_out_uz(d.u_l, v_in, 0.0);
            let a1_3 = pt3_out_uz(d.u_r, v_in, 0.0);
            inner_bot_edges.push((
                p_a + e_dir * d.u_l + e_in * v_in,
                p_a + e_dir * d.u_r + e_in * v_in,
                canonical_seam_segs(a0_3, a1_3, step_mm),
            ));
            cursor_in = d.u_r;
        }
        emit_wall_span(out, cursor_in, u_in_1, true, inner_bot_edges);
    }

    for ew in &eave_windows {
        emit_roof_window_reveals_and_trim(
            out,
            p_a,
            e_dir,
            e_in,
            v_in,
            ew.u_l,
            ew.u_r,
            ew.sill_z,
            ew.head_z,
            None,
            z_eave_in,
            step_mm,
            obj,
            ew.win_idx,
            scene,
            wall_hm,
            eff_tex,
            door_zones,
            obj_id,
            z_floor_offset,
        );
    }

    // 2. Notched outer main roof face (u, v) using exact shared structural corner Vec3s
    let (apex_2d, top_out_l3, top_out_r3, top_in_l3, top_in_r3) = quad_corners.unwrap();
    let mut outer_roof_pts: Vec<(Vec2, Vec3)> = Vec::with_capacity(8 + dormers.len() * 5);
    outer_roof_pts.push((Vec2::new(0.0, 0.0), Vec3::new(p_a.x, p_a.y, z_eave)));
    for d in &dormers {
        for uv in [
            Vec2::new(d.u_out_l, 0.0),
            Vec2::new(d.u_out_l, d.v_eave_out),
            Vec2::new(d.u_mid, d.v_peak_out),
            Vec2::new(d.u_out_r, d.v_eave_out),
            Vec2::new(d.u_out_r, 0.0),
        ] {
            outer_roof_pts.push((uv, pt3_out_uv(uv.x, uv.y)));
        }
    }
    outer_roof_pts.push((Vec2::new(edge_len, 0.0), Vec3::new(p_b.x, p_b.y, z_eave)));
    if is_tri {
        outer_roof_pts.push((
            Vec2::new(u_apex, v_apex),
            Vec3::new(apex_2d.x, apex_2d.y, z_top_out),
        ));
    } else {
        outer_roof_pts.push((Vec2::new(edge_len, v_out_max), top_out_r3));
        outer_roof_pts.push((Vec2::new(0.0, v_out_max), top_out_l3));
    }
    let outer_roof_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..outer_roof_pts.len())
        .map(|k| {
            let (a, a3) = outer_roof_pts[k];
            let (b, b3) = outer_roof_pts[(k + 1) % outer_roof_pts.len()];
            (
                Vec2::new(a.x, a.y * slope_sec_out),
                Vec2::new(b.x, b.y * slope_sec_out),
                a3,
                b3,
                canonical_seam_segs(a3, b3, step_mm),
            )
        })
        .collect();
    let tangent_v_out = Vec3::new(e_in.x, e_in.y, slope_tan_out);
    let n_roof_out = {
        let v = e_dir3.cross(tangent_v_out).normalize_or(Vec3::Z);
        if v.z >= 0.0 { v } else { -v }
    };
    emit_planar_panel_3d(
        out,
        &outer_roof_edges,
        &[],
        |p| pt3_out_uv(p.x, p.y / slope_sec_out),
        n_roof_out,
        roof_dense,
        |p2, _, min_d| {
            eval_roof_panel_disp(
                p2.x,
                p2.y,
                min_d,
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_dense.unwrap_or(step_mm),
            )
        },
        roof_mat_id,
        obj_id,
    );

    // 3. Notched inner main roof ceiling using exact shared structural corner Vec3s
    if is_parallel_inner {
        let mut inner_roof_pts: Vec<(Vec2, Vec3)> = Vec::with_capacity(8 + dormers.len() * 5);
        inner_roof_pts.push((Vec2::new(u_in_0, v_in), Vec3::new(q_a.x, q_a.y, z_eave_in)));
        for d in &dormers {
            for uv in [
                Vec2::new(d.u_l, v_in),
                Vec2::new(d.u_l, d.v_eave_in),
                Vec2::new(d.u_mid, d.v_peak_in),
                Vec2::new(d.u_r, d.v_eave_in),
                Vec2::new(d.u_r, v_in),
            ] {
                inner_roof_pts.push((uv, pt3_in_uv(uv.x, uv.y)));
            }
        }
        inner_roof_pts.push((Vec2::new(u_in_1, v_in), Vec3::new(q_b.x, q_b.y, z_eave_in)));
        if is_tri {
            inner_roof_pts.push((
                Vec2::new(u_apex, v_apex),
                Vec3::new(apex_2d.x, apex_2d.y, z_top_in),
            ));
        } else {
            inner_roof_pts.push((Vec2::new(u_in_1, v_in_max), top_in_r3));
            inner_roof_pts.push((Vec2::new(u_in_0, v_in_max), top_in_l3));
        }
        let inner_roof_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..inner_roof_pts.len())
            .map(|k| {
                let (a, a3) = inner_roof_pts[k];
                let (b, b3) = inner_roof_pts[(k + 1) % inner_roof_pts.len()];
                (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect();
        let tangent_v_in = Vec3::new(e_in.x, e_in.y, slope_tan_in);
        let n_in_plane = {
            let v = e_dir3.cross(tangent_v_in).normalize_or(Vec3::Z);
            if v.z <= 0.0 { v } else { -v }
        };
        emit_planar_panel_3d(
            out,
            &inner_roof_edges,
            &[],
            |p| pt3_in_uv(p.x, p.y),
            n_in_plane,
            None,
            |_, _, _| 0.0,
            0.0,
            obj_id,
        );
    } else {
        // Non-parallel triangle ceiling using exact inner endpoints q_a, q_b
        let qa_uv = Vec2::new(u_in_0, v_in_0);
        let qb_uv = Vec2::new(u_in_1, v_in_1);
        let apex_uv = Vec2::new(u_apex, v_apex);
        let qa_3 = Vec3::new(q_a.x, q_a.y, z_eave_in);
        let qb_3 = Vec3::new(q_b.x, q_b.y, z_eave_in);
        let apx_3 = Vec3::new(apex_2d.x, apex_2d.y, z_top_in);
        let n_tri = (qb_3 - qa_3).cross(apx_3 - qa_3).normalize_or(-Vec3::Z);
        let n_in_plane = if n_tri.z <= 0.0 { n_tri } else { -n_tri };
        let e3 = [
            (qa_uv, qb_uv, qa_3, qb_3, canonical_seam_segs(qa_3, qb_3, step_mm)),
            (qb_uv, apex_uv, qb_3, apx_3, canonical_seam_segs(qb_3, apx_3, step_mm)),
            (apex_uv, qa_uv, apx_3, qa_3, canonical_seam_segs(apx_3, qa_3, step_mm)),
        ];
        emit_planar_panel_3d(
            out,
            &e3,
            &[],
            |p| {
                // Linear barycentric height in this triangle
                let xy = p_a + e_dir * p.x + e_in * p.y;
                let area_all = (qb_uv - qa_uv).perp_dot(apex_uv - qa_uv).max(1e-4);
                let w_apx = ((qb_uv - qa_uv).perp_dot(p - qa_uv) / area_all).clamp(0.0, 1.0);
                Vec3::new(xy.x, xy.y, z_eave_in + (z_top_in - z_eave_in) * w_apx)
            },
            n_in_plane,
            None,
            |_, _, _| 0.0,
            0.0,
            obj_id,
        );
    }

    // 4. Emit full 3D dormer assemblies (front wall, inner apron+header, cheeks, dormer gable roof & ceiling, reveals & frame)
    for d in &dormers {
        // 4a. Outer dormer front pentagon at v = 0 with CW window hole
        let out_front_pts2 = [
            Vec2::new(d.u_out_l, 0.0),
            Vec2::new(d.u_out_r, 0.0),
            Vec2::new(d.u_out_r, z_eave),
            Vec2::new(d.u_out_r, d.z_de_out),
            Vec2::new(d.u_mid, d.z_dp_out),
            Vec2::new(d.u_out_l, d.z_de_out),
            Vec2::new(d.u_out_l, z_eave),
        ];
        let out_front_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..out_front_pts2.len())
            .map(|k| {
                let a = out_front_pts2[k];
                let b = out_front_pts2[(k + 1) % out_front_pts2.len()];
                let a3 = pt3_out_uz(a.x, 0.0, a.y);
                let b3 = pt3_out_uz(b.x, 0.0, b.y);
                (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect();
        let hole_pts2 = [
            Vec2::new(d.u_l, d.sill_z),
            Vec2::new(d.u_l, d.head_z),
            Vec2::new(d.u_r, d.head_z),
            Vec2::new(d.u_r, d.sill_z),
        ];
        let hole_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..4)
            .map(|k| {
                let a = hole_pts2[k];
                let b = hole_pts2[(k + 1) % 4];
                let a3 = pt3_out_uz(a.x, 0.0, a.y);
                let b3 = pt3_out_uz(b.x, 0.0, b.y);
                (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect();
        emit_planar_panel_3d(
            out,
            &out_front_edges,
            &[hole_edges],
            |p| pt3_out_uz(p.x, 0.0, p.y),
            n_out_wall,
            wall_dense,
            |p2, wp, min_d| {
                eval_wall_panel_disp(
                    Vec2::new(wp.x, wp.y),
                    p2.y,
                    d.z_dp_out,
                    min_d,
                    p2.x,
                    wall_hm,
                    eff_tex,
                    wall_tile_mm,
                    wall_relief_mm,
                    max_inward,
                    door_zones,
                    z_floor_offset,
                )
            },
            0.0,
            obj_id,
        );

        // 4b. Inner dormer apron (0..sill_z) & inner header (head_z..z_dp_in) at v = v_in
        let mut apron_pts2 = Vec::with_capacity(6);
        apron_pts2.push(Vec2::new(d.u_l, 0.0));
        apron_pts2.push(Vec2::new(d.u_r, 0.0));
        if d.sill_z > z_eave_in + 0.05 {
            apron_pts2.push(Vec2::new(d.u_r, z_eave_in));
        }
        apron_pts2.push(Vec2::new(d.u_r, d.sill_z));
        apron_pts2.push(Vec2::new(d.u_l, d.sill_z));
        if d.sill_z > z_eave_in + 0.05 {
            apron_pts2.push(Vec2::new(d.u_l, z_eave_in));
        }
        let apron_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..apron_pts2.len())
            .map(|k| {
                let a = apron_pts2[k];
                let b = apron_pts2[(k + 1) % apron_pts2.len()];
                let a3 = pt3_out_uz(a.x, v_in, a.y);
                let b3 = pt3_out_uz(b.x, v_in, b.y);
                (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect();
        emit_planar_panel_3d(
            out,
            &apron_edges,
            &[],
            |p| pt3_out_uz(p.x, v_in, p.y),
            n_in_wall,
            None,
            |_, _, _| 0.0,
            0.0,
            obj_id,
        );

        let hdr_pts2 = [
            Vec2::new(d.u_l, d.head_z),
            Vec2::new(d.u_r, d.head_z),
            Vec2::new(d.u_r, d.z_de_in),
            Vec2::new(d.u_mid, d.z_dp_in),
            Vec2::new(d.u_l, d.z_de_in),
        ];
        let hdr_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..hdr_pts2.len())
            .map(|k| {
                let a = hdr_pts2[k];
                let b = hdr_pts2[(k + 1) % hdr_pts2.len()];
                let a3 = pt3_out_uz(a.x, v_in, a.y);
                let b3 = pt3_out_uz(b.x, v_in, b.y);
                (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect();
        emit_planar_panel_3d(
            out,
            &hdr_edges,
            &[],
            |p| pt3_out_uz(p.x, v_in, p.y),
            n_in_wall,
            None,
            |_, _, _| 0.0,
            0.0,
            obj_id,
        );

        // 4c. Outer side cheeks (-e_dir on left u_out_l, +e_dir on right u_out_r)
        for (u_chk, n_chk) in [(d.u_out_l, -e_dir3), (d.u_out_r, e_dir3)] {
            let chk_pts2 = [
                Vec2::new(0.0, z_eave),
                Vec2::new(d.v_eave_out, d.z_de_out),
                Vec2::new(0.0, d.z_de_out),
            ];
            let chk_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..3)
                .map(|k| {
                    let a = chk_pts2[k];
                    let b = chk_pts2[(k + 1) % 3];
                    let a3 = pt3_out_uz(u_chk, a.x, a.y);
                    let b3 = pt3_out_uz(u_chk, b.x, b.y);
                    (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
                })
                .collect();
            emit_planar_panel_3d(
                out,
                &chk_edges,
                &[],
                |p| pt3_out_uz(u_chk, p.x, p.y),
                n_chk,
                wall_dense,
                |p2, wp, min_d| {
                    eval_wall_panel_disp(
                        Vec2::new(wp.x, wp.y),
                        p2.y,
                        d.z_de_out,
                        min_d,
                        p2.x,
                        wall_hm,
                        eff_tex,
                        wall_tile_mm,
                        wall_relief_mm,
                        max_inward,
                        door_zones,
                        z_floor_offset,
                    )
                },
                0.0,
                obj_id,
            );
        }

        // 4d. Inner side cheeks (+e_dir on left u_l, -e_dir on right u_r)
        for (u_chk, n_chk) in [(d.u_l, e_dir3), (d.u_r, -e_dir3)] {
            let mut chk_pts2 = Vec::with_capacity(5);
            chk_pts2.push(Vec2::new(v_in, z_eave_in));
            chk_pts2.push(Vec2::new(d.v_eave_in, d.z_de_in));
            chk_pts2.push(Vec2::new(v_in, d.z_de_in));
            if d.head_z > z_eave_in + 0.05 && d.head_z < d.z_de_in - 0.05 {
                chk_pts2.push(Vec2::new(v_in, d.head_z));
            }
            if d.sill_z > z_eave_in + 0.05 && d.sill_z < d.head_z - 0.05 {
                chk_pts2.push(Vec2::new(v_in, d.sill_z));
            }
            let chk_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..chk_pts2.len())
                .map(|k| {
                    let a = chk_pts2[k];
                    let b = chk_pts2[(k + 1) % chk_pts2.len()];
                    let a3 = pt3_out_uz(u_chk, a.x, a.y);
                    let b3 = pt3_out_uz(u_chk, b.x, b.y);
                    (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
                })
                .collect();
            emit_planar_panel_3d(
                out,
                &chk_edges,
                &[],
                |p| pt3_out_uz(u_chk, p.x, p.y),
                n_chk,
                None,
                |_, _, _| 0.0,
                0.0,
                obj_id,
            );
        }

        // 4e. Dormer outer mini-gable roof (left & right sloped panels)
        let emit_dormer_slope = |out: &mut WallMesh,
                                 u0: f32,
                                 u1: f32,
                                 v_back0: f32,
                                 v_back1: f32,
                                 z0: f32,
                                 z1: f32,
                                 v_front: f32,
                                 want_up: bool,
                                 dense: Option<f32>,
                                 mat: f32| {
            let p0 = pt3_out_uz(u0, v_front, z0);
            let p1 = pt3_out_uz(u1, v_front, z1);
            let p2 = pt3_out_uz(u1, v_back1, z1);
            let p3 = pt3_out_uz(u0, v_back0, z0);
            let du = u1 - u0;
            let dz = z1 - z0;
            let slope_l = du.hypot(dz).max(0.5);
            let s_from_u = |u: f32| -> f32 { ((u - u0) / du).clamp(0.0, 1.0) * slope_l };
            let z_from_s = |s: f32| -> f32 { z0 + dz * (s / slope_l) };
            let e_in3 = Vec3::new(e_in.x, e_in.y, 0.0);
            let lift_s = |p: Vec2| -> Vec3 {
                let frac = (p.x / slope_l).clamp(0.0, 1.0);
                let u = u0 + du * frac;
                let xy = p_a + e_dir * u + e_in * p.y;
                Vec3::new(xy.x, xy.y, z_from_s(p.x))
            };
            let pts2 = [
                Vec2::new(0.0, v_front),
                Vec2::new(slope_l, v_front),
                Vec2::new(slope_l, v_back1),
                Vec2::new(0.0, v_back0),
            ];
            let pts3 = [p0, p1, p2, p3];
            let mut n_f = (p1 - p0).cross(e_in3).normalize_or(Vec3::Z);
            if want_up && n_f.z < 0.0 {
                n_f = -n_f;
            } else if !want_up && n_f.z > 0.0 {
                n_f = -n_f;
            }
            let _ = s_from_u;
            let edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..4)
                .map(|k| {
                    (
                        pts2[k],
                        pts2[(k + 1) % 4],
                        pts3[k],
                        pts3[(k + 1) % 4],
                        canonical_seam_segs(pts3[k], pts3[(k + 1) % 4], step_mm),
                    )
                })
                .collect();
            emit_planar_panel_3d(
                out,
                &edges,
                &[],
                lift_s,
                n_f,
                dense,
                |p2, _, min_d| {
                    if let Some(cs) = dense {
                        eval_roof_panel_disp(
                            p2.x,
                            p2.y - v_front,
                            min_d,
                            roof_hm,
                            roof_tile_mm,
                            roof_relief_mm,
                            cs,
                        )
                    } else {
                        0.0
                    }
                },
                mat,
                obj_id,
            );
        };

        emit_dormer_slope(
            out,
            d.u_out_l,
            d.u_mid,
            d.v_eave_out,
            d.v_peak_out,
            d.z_de_out,
            d.z_dp_out,
            0.0,
            true,
            roof_dense,
            roof_mat_id,
        );
        emit_dormer_slope(
            out,
            d.u_mid,
            d.u_out_r,
            d.v_peak_out,
            d.v_eave_out,
            d.z_dp_out,
            d.z_de_out,
            0.0,
            true,
            roof_dense,
            roof_mat_id,
        );

        // 4f. Dormer inner ceiling (left & right sloped panels)
        emit_dormer_slope(
            out,
            d.u_l,
            d.u_mid,
            d.v_eave_in,
            d.v_peak_in,
            d.z_de_in,
            d.z_dp_in,
            v_in,
            false,
            None,
            0.0,
        );
        emit_dormer_slope(
            out,
            d.u_mid,
            d.u_r,
            d.v_peak_in,
            d.v_eave_in,
            d.z_dp_in,
            d.z_de_in,
            v_in,
            false,
            None,
            0.0,
        );

        // 4g. Window reveals, arch/triangle spandrel, & trim
        emit_roof_window_reveals_and_trim(
            out,
            p_a,
            e_dir,
            e_in,
            v_in,
            d.u_l,
            d.u_r,
            d.sill_z,
            d.head_z,
            Some(z_eave_in),
            d.z_de_in,
            step_mm,
            obj,
            d.win_idx,
            scene,
            wall_hm,
            eff_tex,
            door_zones,
            obj_id,
            z_floor_offset,
        );

        // 4h. Optional stone accent blocks along dormer edges
        if obj.roof.stone_struts && obj.roof.dormer_stone_struts {
            let n_roof_out = (n_out_wall * slope_tan_out + Vec3::Z).normalize_or(Vec3::Z);
            emit_dormer_stone_struts(
                out,
                d,
                e_dir3,
                n_out_wall,
                n_roof_out,
                &pt3_out_uz,
                None,
                obj.roof.strut_width_mm,
                (obj.id as u32).wrapping_mul(2_654_435_761),
                d.win_idx,
                obj_id,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_polygon_roof_with_windows_impl(
    out: &mut WallMesh,
    corners: &[Vec2],
    inner_corners: &[Vec2],
    apex_2d: Vec2,
    z_eave: f32,
    z_apex: f32,
    z_eave_in: f32,
    z_apex_in: f32,
    sq_mm: f32,
    step_mm: f32,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    wall_tile_mm: f32,
    wall_relief_mm: f32,
    door_zones: &[DoorExclusionZone],
    bottom_pin_holes: &[ResolvedPinHole],
    roof_hm: &Heightmap,
    roof_tile_mm: f32,
    roof_relief_mm: f32,
    roof_mat_id: f32,
    obj: &VectorObject,
    scene: &SceneConfig,
    obj_id: f32,
    z_floor_offset: f32,
) {
    let nc = corners.len();
    let win_by_edge = collect_roof_windows_by_edge(obj, corners, sq_mm);
    let mut outer_bot_edges: Vec<(Vec2, Vec2, usize)> = Vec::new();
    let mut inner_bot_edges: Vec<(Vec2, Vec2, usize)> = Vec::new();

    for i in 0..nc {
        let p_a = corners[i];
        let p_b = corners[(i + 1) % nc];
        let edge_len = p_a.distance(p_b);
        if edge_len < 1.0 {
            continue;
        }
        let q_a = inner_corners[i];
        let q_b = inner_corners[(i + 1) % nc];
        let e_dir = (p_b - p_a) / edge_len;
        let e_in = Vec2::new(-e_dir.y, e_dir.x);
        let u_apex = (apex_2d - p_a).dot(e_dir);
        let v_apex = (apex_2d - p_a).dot(e_in).max(0.5);
        let u_in_0 = (q_a - p_a).dot(e_dir);
        let u_in_1 = (q_b - p_a).dot(e_dir);
        let v_in_0 = (q_a - p_a).dot(e_in);
        let v_in_1 = (q_b - p_a).dot(e_in);

        emit_sloped_roof_face_with_dormers(
            out,
            p_a,
            p_b,
            q_a,
            q_b,
            RoofSlopeShape::Triangle {
                apex_2d,
                u_apex,
                v_apex,
                u_in_0,
                u_in_1,
                v_in_0,
                v_in_1,
            },
            z_eave,
            z_apex,
            z_eave_in,
            z_apex_in,
            &win_by_edge[i],
            step_mm,
            scene,
            obj,
            wall_hm,
            eff_tex,
            wall_tile_mm,
            wall_relief_mm,
            door_zones,
            roof_hm,
            roof_tile_mm,
            roof_relief_mm,
            roof_mat_id,
            obj_id,
            z_floor_offset,
            &mut outer_bot_edges,
            &mut inner_bot_edges,
        );
    }
    emit_hollow_roof_bottom_cap(
        out,
        &outer_bot_edges,
        &inner_bot_edges,
        bottom_pin_holes,
        z_eave.min(z_eave_in),
        obj_id,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_dome_roof_face_with_dormers(
    out: &mut WallMesh,
    p_a: Vec2,
    p_b: Vec2,
    q_a: Vec2,
    q_b: Vec2,
    apex_2d: Vec2,
    z_eave: f32,
    roof_h: f32,
    roof_h_in: f32,
    phi_rows: &[f32],
    phi_rows_in: &[f32],
    edge_windows: &[RoofEdgeWindow],
    outer_step: f32,
    inner_step: f32,
    step_mm: f32,
    scene: &SceneConfig,
    obj: &VectorObject,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    wall_tile_mm: f32,
    wall_relief_mm: f32,
    door_zones: &[DoorExclusionZone],
    roof_hm: &Heightmap,
    roof_tile_mm: f32,
    roof_relief_mm: f32,
    roof_mat_id: f32,
    obj_id: f32,
    z_floor_offset: f32,
    outer_bot_edges: &mut Vec<(Vec2, Vec2, usize)>,
    inner_bot_edges: &mut Vec<(Vec2, Vec2, usize)>,
) {
    const DOME_VALLEY_SEGS: usize = 6;

    let edge_len = p_a.distance(p_b);
    if edge_len < 1.0 {
        return;
    }
    let e_dir = (p_b - p_a) / edge_len;
    let e_in = Vec2::new(-e_dir.y, e_dir.x);
    let u_apex = (apex_2d - p_a).dot(e_dir);
    let v_apex = (apex_2d - p_a).dot(e_in).max(1.0);
    let u_in_0 = (q_a - p_a).dot(e_dir);
    let u_in_1 = (q_b - p_a).dot(e_dir);
    let v_in_0 = (q_a - p_a).dot(e_in);
    let v_in_1 = (q_b - p_a).dot(e_in);
    let v_in = 0.5 * (v_in_0 + v_in_1);
    let v_in_run = (v_apex - v_in).max(0.5);

    let facet_arc_out = MeridianArcTable::new(v_apex, roof_h);
    let facet_arc_in = MeridianArcTable::new(v_in_run, roof_h_in);
    let z_top_out = z_eave + roof_h;
    let z_top_in = z_eave + roof_h_in;

    let pt3_out_uz = |u: f32, v: f32, z: f32| -> Vec3 {
        let p = p_a + e_dir * u + e_in * v;
        Vec3::new(p.x, p.y, z)
    };
    let z_dome_out_at_v = |v: f32| -> f32 {
        let cos_phi = (1.0 - v / v_apex).clamp(0.0, 1.0);
        let sin_phi = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
        z_eave + roof_h * sin_phi
    };
    let z_dome_in_at_v = |v: f32| -> f32 {
        let cos_phi = (1.0 - (v - v_in) / v_in_run).clamp(0.0, 1.0);
        let sin_phi = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
        z_eave + roof_h_in * sin_phi
    };
    let phi_out_at_z = |z: f32| -> f32 { ((z - z_eave) / roof_h).clamp(0.0, 1.0).asin() };
    let phi_in_at_z = |z: f32| -> f32 { ((z - z_eave) / roof_h_in).clamp(0.0, 1.0).asin() };
    let v_out_at_z = |z: f32| -> f32 { v_apex * (1.0 - phi_out_at_z(z).cos()) };
    let v_in_at_z = |z: f32| -> f32 { v_in + v_in_run * (1.0 - phi_in_at_z(z).cos()) };

    let v_limit_out = |u: f32| -> f32 {
        let mut vm = v_apex - 0.9;
        if u_apex > 1e-3 {
            vm = vm.min((u - 0.6) * v_apex / u_apex);
        }
        if edge_len - u_apex > 1e-3 {
            vm = vm.min((edge_len - 0.6 - u) * v_apex / (edge_len - u_apex));
        }
        vm
    };
    let v_limit_in = |u: f32| -> f32 {
        let dv = (v_apex - v_in).max(0.5);
        let mut vm = v_apex - 0.7;
        if u_apex - u_in_0 > 1e-3 {
            vm = vm.min(v_in + (u - u_in_0 - 0.5) * dv / (u_apex - u_in_0));
        }
        if u_in_1 - u_apex > 1e-3 {
            vm = vm.min(v_in + (u_in_1 - 0.5 - u) * dv / (u_in_1 - u_apex));
        }
        vm
    };

    let phi_min_out = (1.0 - 0.55 / v_apex).clamp(0.0, 1.0).acos();
    let z_de_out_min = z_eave + roof_h * phi_min_out.sin();
    let phi_min_in = (1.0 - 0.55 / v_in_run).clamp(0.0, 1.0).acos();
    let z_de_in_base_min = z_eave + roof_h_in * phi_min_in.sin();

    let mut dormers: Vec<DormerGeom> = Vec::new();
    let mut eave_windows: Vec<EaveWindowHole> = Vec::new();

    if v_in >= 1.0 {
        let mut prev_u_out_r = 0.0_f32;
        let mut prev_u_r_any = u_in_0;

        for rw in edge_windows {
            let t_cheek = v_in.min(rw.span * 0.35).max(1.2);
            let u_min_l = (0.6 + t_cheek)
                .max(u_in_0 + 0.6)
                .max(prev_u_out_r + 0.8 + t_cheek)
                .max(prev_u_r_any + 0.8);
            let u_max_r = (edge_len - 0.6 - t_cheek).min(u_in_1 - 0.6);
            if u_max_r - u_min_l < 3.0 {
                continue;
            }
            let max_avail_span = u_max_r - u_min_l;
            let span = rw.span.min(max_avail_span).max(3.0);
            let desired_head = if let Some(pct) = rw.height_pct {
                let est_top = z_top_in.max(z_eave + 2.0);
                let mid = 0.5 * (1.0 + est_top);
                mid + 0.5 * (est_top - 1.0) * (pct.clamp(20.0, 100.0) / 100.0)
            } else {
                rw.sill_mm + rw.height_mm
            };

            if desired_head + 0.8 <= z_eave {
                let u_c = rw.u_center.clamp(u_min_l + 0.5 * span, u_max_r - 0.5 * span);
                let u_l = u_c - 0.5 * span;
                let u_r = u_c + 0.5 * span;
                let (sill_z, head_z) = if let Some(pct) = rw.height_pct {
                    let avail = (z_eave - 1.8).max(2.5);
                    let mid = 0.5 * (1.0 + z_eave - 0.8);
                    let h = (avail * (pct.clamp(20.0, 100.0) / 100.0)).clamp(2.5, avail);
                    let sz = (mid - 0.5 * h).clamp(1.0, (z_eave - 3.3).max(1.0));
                    let hz = (mid + 0.5 * h).clamp(sz + 2.5, z_eave - 0.8);
                    (sz, hz)
                } else {
                    let sz = rw.sill_mm.clamp(1.0, (z_eave - 3.3).max(1.0));
                    let hz = desired_head.clamp(sz + 2.5, z_eave - 0.8);
                    (sz, hz)
                };
                if head_z >= sill_z + 2.5 {
                    eave_windows.push(EaveWindowHole {
                        win_idx: rw.window_idx,
                        u_l,
                        u_r,
                        sill_z,
                        head_z,
                    });
                    prev_u_out_r = u_r + 0.2;
                    prev_u_r_any = u_r;
                }
                continue;
            }

            let mut chosen: Option<DormerGeom> = None;
            'fit_loop: for &pitch in &[0.58_f32, 0.44_f32, 0.32_f32] {
                for &span_scale in &[1.0_f32, 0.78_f32, 0.58_f32] {
                    let s_cand = (span * span_scale).max(3.0).min(max_avail_span);
                    let u_c = rw
                        .u_center
                        .clamp(u_min_l + 0.5 * s_cand, u_max_r - 0.5 * s_cand);
                    let u_l = u_c - 0.5 * s_cand;
                    let u_r = u_c + 0.5 * s_cand;
                    let u_out_l = u_l - t_cheek;
                    let u_out_r = u_r + t_cheek;
                    let u_mid = u_c;

                    let cos_phi = (1.0_f32 + pitch * pitch).sqrt().recip();
                    let sin_phi = pitch * cos_phi;
                    let dz_cheek = t_cheek * (1.0 - sin_phi) / cos_phi;
                    let inner_rise = 0.5 * s_cand * pitch;
                    let outer_rise = (0.5 * s_cand + t_cheek) * pitch;

                    let v_out_eave_max = v_limit_out(u_out_l).min(v_limit_out(u_out_r));
                    let v_out_mid_max = v_limit_out(u_mid);
                    let v_in_eave_max = v_limit_in(u_l).min(v_limit_in(u_r));
                    let v_in_mid_max = v_limit_in(u_mid);

                    if v_out_eave_max <= 0.6
                        || v_out_mid_max <= 0.8
                        || v_in_eave_max <= v_in + 0.6
                        || v_in_mid_max <= v_in + 0.8
                    {
                        continue;
                    }

                    let z_out_eave_max = z_dome_out_at_v(v_out_eave_max);
                    let z_out_mid_max = z_dome_out_at_v(v_out_mid_max);
                    let z_in_eave_max = z_dome_in_at_v(v_in_eave_max);
                    let z_in_mid_max = z_dome_in_at_v(v_in_mid_max);

                    let z_de_in_max = (z_out_eave_max - dz_cheek)
                        .min(z_out_mid_max - dz_cheek - outer_rise)
                        .min(z_in_eave_max)
                        .min(z_in_mid_max - inner_rise);
                    let z_de_in_min = (z_eave + 1.35)
                        .max(z_de_out_min - dz_cheek)
                        .max(z_de_in_base_min);
                    if z_de_in_max < z_de_in_min {
                        continue;
                    }
                    let head_z_max = z_de_in_max - 1.0;
                    let head_z_min = (z_de_in_min - 1.0).max(z_eave + 0.35);
                    if head_z_max < head_z_min || head_z_max < 3.6 {
                        continue;
                    }

                    let (mut sill_z, mut head_z) = if let Some(pct) = rw.height_pct {
                        let avail = (head_z_max - 1.0).max(2.5);
                        let mid = 0.5 * (1.0 + head_z_max);
                        let h = (avail * (pct.clamp(20.0, 100.0) / 100.0)).clamp(2.5, avail);
                        let sz = (mid - 0.5 * h).clamp(1.0, (head_z_max - 2.5).max(1.0));
                        let hz = (mid + 0.5 * h).clamp(sz + 2.5, head_z_max);
                        (sz, hz)
                    } else {
                        let sz = rw.sill_mm.clamp(1.0, (head_z_max - 2.5).max(1.0));
                        let hz = desired_head.clamp(sz + 2.5, head_z_max);
                        (sz, hz)
                    };
                    if head_z < head_z_min {
                        head_z = head_z_min.min(head_z_max);
                        if head_z - sill_z < 2.5 {
                            sill_z = (head_z - 2.5).max(1.0);
                        }
                    }
                    if head_z - sill_z < 2.2 {
                        continue;
                    }
                    if (sill_z - z_eave).abs() < 0.25 {
                        if z_eave + 0.25 <= head_z - 2.2 {
                            sill_z = z_eave + 0.25;
                        } else if z_eave - 0.25 >= 1.0 {
                            sill_z = z_eave - 0.25;
                        } else {
                            continue;
                        }
                    }

                    let z_de_in = (head_z + 1.0).max(z_de_in_min);
                    let z_de_out = z_de_in + dz_cheek;
                    let z_dp_in = z_de_in + inner_rise;
                    let z_dp_out = z_de_out + outer_rise;
                    let v_eave_out = v_out_at_z(z_de_out);
                    let v_peak_out = v_out_at_z(z_dp_out);
                    let v_eave_in = v_in_at_z(z_de_in);
                    let v_peak_in = v_in_at_z(z_dp_in);
                    if v_eave_out < 0.45
                        || v_eave_in - v_in < 0.45
                        || v_peak_out <= v_eave_out + 0.05
                        || v_peak_in <= v_eave_in + 0.05
                    {
                        continue;
                    }

                    chosen = Some(DormerGeom {
                        win_idx: rw.window_idx,
                        u_out_l,
                        u_out_r,
                        u_l,
                        u_r,
                        u_mid,
                        sill_z,
                        head_z,
                        z_de_out,
                        z_dp_out,
                        z_de_in,
                        z_dp_in,
                        v_eave_out,
                        v_peak_out,
                        v_eave_in,
                        v_peak_in,
                    });
                    break 'fit_loop;
                }
            }

            if let Some(d) = chosen {
                prev_u_out_r = d.u_out_r;
                prev_u_r_any = d.u_r;
                eave_windows.retain(|ew| ew.u_r + 0.6 <= d.u_out_l || ew.u_l >= d.u_out_r + 0.6);
                dormers.push(d);
            }
        }
    }

    let max_inward = (v_in.max(1.2) * 0.22).min(1.25);
    let has_base_hm = wall_hm.is_some() && wall_relief_mm > 0.01;
    let wall_dense = if has_base_hm || eff_tex.has_grime_effect(has_base_hm) {
        Some(step_mm)
    } else {
        None
    };
    let roof_dense = if roof_relief_mm > 0.01 {
        Some(outer_step)
    } else {
        None
    };
    let n_out_wall = Vec3::new(e_in.x, e_in.y, 0.0) * -1.0;
    let n_in_wall = Vec3::new(e_in.x, e_in.y, 0.0);
    let e_dir3 = Vec3::new(e_dir.x, e_dir.y, 0.0);

    // 1. Eave walls (outer and inner) outside dormers
    let emit_wall_span = |out: &mut WallMesh,
                          u0: f32,
                          u1: f32,
                          is_inner: bool,
                          split_left_z: Option<f32>,
                          split_right_z: Option<f32>,
                          bot_collector: &mut Vec<(Vec2, Vec2, usize)>| {
        if u1 - u0 < 0.05 {
            return;
        }
        let v_val = if is_inner { v_in } else { 0.0 };
        let wall_pt_xy = |u: f32| -> Vec2 {
            if !is_inner {
                if u.abs() < 1e-4 {
                    p_a
                } else if (u - edge_len).abs() < 1e-4 {
                    p_b
                } else {
                    p_a + e_dir * u
                }
            } else if (u - u_in_0).abs() < 1e-4 {
                q_a
            } else if (u - u_in_1).abs() < 1e-4 {
                q_b
            } else {
                p_a + e_dir * u + e_in * v_in
            }
        };
        let mut p2 = Vec::with_capacity(6);
        p2.push(Vec2::new(u0, 0.0));
        p2.push(Vec2::new(u1, 0.0));
        if let Some(sz) = split_right_z {
            if sz > 0.05 && sz < z_eave - 0.05 {
                p2.push(Vec2::new(u1, sz));
            }
        }
        p2.push(Vec2::new(u1, z_eave));
        p2.push(Vec2::new(u0, z_eave));
        if let Some(sz) = split_left_z {
            if sz > 0.05 && sz < z_eave - 0.05 {
                p2.push(Vec2::new(u0, sz));
            }
        }
        let p3: Vec<Vec3> = p2
            .iter()
            .map(|&p| {
                let xy = wall_pt_xy(p.x);
                Vec3::new(xy.x, xy.y, p.y)
            })
            .collect();
        let outer_loop: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..p2.len())
            .map(|k| {
                let a = p2[k];
                let b = p2[(k + 1) % p2.len()];
                (
                    a,
                    b,
                    p3[k],
                    p3[(k + 1) % p2.len()],
                    canonical_seam_segs(p3[k], p3[(k + 1) % p2.len()], step_mm),
                )
            })
            .collect();
        bot_collector.push((wall_pt_xy(u0), wall_pt_xy(u1), outer_loop[0].4));

        let mut span_holes: Vec<Vec<(Vec2, Vec2, Vec3, Vec3, usize)>> = Vec::new();
        for ew in &eave_windows {
            if ew.u_l > u0 + 0.05 && ew.u_r < u1 - 0.05 {
                let h2 = [
                    Vec2::new(ew.u_l, ew.sill_z),
                    Vec2::new(ew.u_l, ew.head_z),
                    Vec2::new(ew.u_r, ew.head_z),
                    Vec2::new(ew.u_r, ew.sill_z),
                ];
                let h3: Vec<Vec3> = h2.iter().map(|&p| pt3_out_uz(p.x, v_val, p.y)).collect();
                span_holes.push(
                    (0..4)
                        .map(|k| {
                            (
                                h2[k],
                                h2[(k + 1) % 4],
                                h3[k],
                                h3[(k + 1) % 4],
                                canonical_seam_segs(h3[k], h3[(k + 1) % 4], step_mm),
                            )
                        })
                        .collect(),
                );
            }
        }

        if is_inner {
            emit_planar_panel_3d(
                out,
                &outer_loop,
                &span_holes,
                |p| pt3_out_uz(p.x, v_in, p.y),
                n_in_wall,
                None,
                |_, _, _| 0.0,
                0.0,
                obj_id,
            );
        } else {
            emit_planar_panel_3d(
                out,
                &outer_loop,
                &span_holes,
                |p| pt3_out_uz(p.x, 0.0, p.y),
                n_out_wall,
                wall_dense,
                |p2, wp, min_d| {
                    eval_wall_panel_disp(
                        Vec2::new(wp.x, wp.y),
                        p2.y,
                        z_eave,
                        min_d,
                        p2.x,
                        wall_hm,
                        eff_tex,
                        wall_tile_mm,
                        wall_relief_mm,
                        max_inward,
                        door_zones,
                        z_floor_offset,
                    )
                },
                0.0,
                obj_id,
            );
        }
    };

    if dormers.is_empty() {
        emit_wall_span(out, 0.0, edge_len, false, None, None, outer_bot_edges);
        emit_wall_span(out, u_in_0, u_in_1, true, None, None, inner_bot_edges);
    } else {
        let mut cursor_out = 0.0_f32;
        for d in &dormers {
            emit_wall_span(out, cursor_out, d.u_out_l, false, None, None, outer_bot_edges);
            let f0_3 = pt3_out_uz(d.u_out_l, 0.0, 0.0);
            let f1_3 = pt3_out_uz(d.u_out_r, 0.0, 0.0);
            outer_bot_edges.push((
                p_a + e_dir * d.u_out_l,
                p_a + e_dir * d.u_out_r,
                canonical_seam_segs(f0_3, f1_3, step_mm),
            ));
            cursor_out = d.u_out_r;
        }
        emit_wall_span(out, cursor_out, edge_len, false, None, None, outer_bot_edges);

        let mut cursor_in = u_in_0;
        let mut prev_split: Option<f32> = None;
        for d in &dormers {
            let right_split = if d.sill_z < z_eave - 0.05 {
                Some(d.sill_z)
            } else {
                None
            };
            emit_wall_span(
                out,
                cursor_in,
                d.u_l,
                true,
                prev_split,
                right_split,
                inner_bot_edges,
            );
            let a0_3 = pt3_out_uz(d.u_l, v_in, 0.0);
            let a1_3 = pt3_out_uz(d.u_r, v_in, 0.0);
            inner_bot_edges.push((
                p_a + e_dir * d.u_l + e_in * v_in,
                p_a + e_dir * d.u_r + e_in * v_in,
                canonical_seam_segs(a0_3, a1_3, step_mm),
            ));
            cursor_in = d.u_r;
            prev_split = right_split;
        }
        emit_wall_span(out, cursor_in, u_in_1, true, prev_split, None, inner_bot_edges);
    }

    for ew in &eave_windows {
        emit_roof_window_reveals_and_trim(
            out,
            p_a,
            e_dir,
            e_in,
            v_in,
            ew.u_l,
            ew.u_r,
            ew.sill_z,
            ew.head_z,
            None,
            z_eave,
            step_mm,
            obj,
            ew.win_idx,
            scene,
            wall_hm,
            eff_tex,
            door_zones,
            obj_id,
            z_floor_offset,
        );
    }

    // 2. Notched outer curved dome panel (u, s) with shared meridian vertices
    let dome_outer_valley = |u: f32, phi: f32| -> (Vec2, Vec3) {
        let s_arc = facet_arc_out.arc_at_phi(phi);
        let v = v_apex * (1.0 - phi.cos());
        let z = z_eave + roof_h * phi.sin();
        (Vec2::new(u, s_arc), pt3_out_uz(u, v, z))
    };
    let mut outer_dome_pts: Vec<(Vec2, Vec3)> = Vec::new();
    outer_dome_pts.push((Vec2::new(0.0, 0.0), Vec3::new(p_a.x, p_a.y, z_eave)));
    for d in &dormers {
        let phi_de = phi_out_at_z(d.z_de_out);
        outer_dome_pts.push((
            Vec2::new(d.u_out_l, 0.0),
            pt3_out_uz(d.u_out_l, 0.0, z_eave),
        ));
        for k in 1..=DOME_VALLEY_SEGS {
            let phi = phi_de * (k as f32 / DOME_VALLEY_SEGS as f32);
            outer_dome_pts.push(dome_outer_valley(d.u_out_l, phi));
        }
        for k in 1..=DOME_VALLEY_SEGS {
            let t = k as f32 / DOME_VALLEY_SEGS as f32;
            let u = d.u_out_l + (d.u_mid - d.u_out_l) * t;
            let z_lin = d.z_de_out + (d.z_dp_out - d.z_de_out) * t;
            outer_dome_pts.push(dome_outer_valley(u, phi_out_at_z(z_lin)));
        }
        for k in 1..=DOME_VALLEY_SEGS {
            let t = k as f32 / DOME_VALLEY_SEGS as f32;
            let u = d.u_mid + (d.u_out_r - d.u_mid) * t;
            let z_lin = d.z_dp_out + (d.z_de_out - d.z_dp_out) * t;
            outer_dome_pts.push(dome_outer_valley(u, phi_out_at_z(z_lin)));
        }
        for k in (0..DOME_VALLEY_SEGS).rev() {
            let phi = phi_de * (k as f32 / DOME_VALLEY_SEGS as f32);
            outer_dome_pts.push(dome_outer_valley(d.u_out_r, phi));
        }
    }
    outer_dome_pts.push((
        Vec2::new(edge_len, 0.0),
        Vec3::new(p_b.x, p_b.y, z_eave),
    ));
    let nr_out = phi_rows.len() - 1;
    for r in 1..nr_out {
        let phi = phi_rows[r];
        let c = phi.cos();
        let s_p = phi.sin();
        let s_arc = facet_arc_out.arc_at_phi(phi);
        let u = edge_len + (u_apex - edge_len) * (1.0 - c);
        let xy = apex_2d + (p_b - apex_2d) * c;
        outer_dome_pts.push((
            Vec2::new(u, s_arc),
            Vec3::new(xy.x, xy.y, z_eave + roof_h * s_p),
        ));
    }
    outer_dome_pts.push((
        Vec2::new(u_apex, facet_arc_out.total_arc),
        Vec3::new(apex_2d.x, apex_2d.y, z_top_out),
    ));
    for r in (1..nr_out).rev() {
        let phi = phi_rows[r];
        let c = phi.cos();
        let s_p = phi.sin();
        let s_arc = facet_arc_out.arc_at_phi(phi);
        let u = u_apex * (1.0 - c);
        let xy = apex_2d + (p_a - apex_2d) * c;
        outer_dome_pts.push((
            Vec2::new(u, s_arc),
            Vec3::new(xy.x, xy.y, z_eave + roof_h * s_p),
        ));
    }
    let outer_dome_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..outer_dome_pts.len())
        .map(|k| {
            let (a2, a3) = outer_dome_pts[k];
            let (b2, b3) = outer_dome_pts[(k + 1) % outer_dome_pts.len()];
            let segs = if a2.y.abs() < 1e-4 && b2.y.abs() < 1e-4 {
                canonical_seam_segs(a3, b3, step_mm)
            } else {
                1
            };
            (a2, b2, a3, b3, segs)
        })
        .collect();

    emit_curved_panel_3d(
        out,
        &outer_dome_edges,
        &[],
        |p2| {
            let phi = facet_arc_out.phi_at_arc_frac(p2.y);
            let v = v_apex * (1.0 - phi.cos());
            let z = z_eave + roof_h * phi.sin();
            pt3_out_uz(p2.x, v, z)
        },
        |p2| {
            let phi = facet_arc_out.phi_at_arc_frac(p2.y);
            Vec3::new(
                -e_in.x * roof_h * phi.cos(),
                -e_in.y * roof_h * phi.cos(),
                v_apex * phi.sin(),
            )
            .normalize_or(Vec3::Z)
        },
        false,
        Some(outer_step),
        |p2, _, min_d| {
            eval_roof_panel_disp(
                p2.x,
                p2.y,
                min_d,
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                outer_step,
            )
        },
        roof_mat_id,
        obj_id,
    );

    // 3. Notched inner curved dome panel sharing inner meridian vertices
    let dome_inner_valley = |u: f32, phi: f32| -> (Vec2, Vec3) {
        let s_arc = facet_arc_in.arc_at_phi(phi);
        let v = v_in + v_in_run * (1.0 - phi.cos());
        let z = z_eave + roof_h_in * phi.sin();
        (Vec2::new(u, s_arc), pt3_out_uz(u, v, z))
    };
    let mut inner_dome_pts: Vec<(Vec2, Vec3)> = Vec::new();
    inner_dome_pts.push((Vec2::new(u_in_0, 0.0), Vec3::new(q_a.x, q_a.y, z_eave)));
    for d in &dormers {
        let phi_de = phi_in_at_z(d.z_de_in);
        inner_dome_pts.push((Vec2::new(d.u_l, 0.0), pt3_out_uz(d.u_l, v_in, z_eave)));
        for k in 1..=DOME_VALLEY_SEGS {
            let phi = phi_de * (k as f32 / DOME_VALLEY_SEGS as f32);
            inner_dome_pts.push(dome_inner_valley(d.u_l, phi));
        }
        for k in 1..=DOME_VALLEY_SEGS {
            let t = k as f32 / DOME_VALLEY_SEGS as f32;
            let u = d.u_l + (d.u_mid - d.u_l) * t;
            let z_lin = d.z_de_in + (d.z_dp_in - d.z_de_in) * t;
            inner_dome_pts.push(dome_inner_valley(u, phi_in_at_z(z_lin)));
        }
        for k in 1..=DOME_VALLEY_SEGS {
            let t = k as f32 / DOME_VALLEY_SEGS as f32;
            let u = d.u_mid + (d.u_r - d.u_mid) * t;
            let z_lin = d.z_dp_in + (d.z_de_in - d.z_dp_in) * t;
            inner_dome_pts.push(dome_inner_valley(u, phi_in_at_z(z_lin)));
        }
        for k in (0..DOME_VALLEY_SEGS).rev() {
            let phi = phi_de * (k as f32 / DOME_VALLEY_SEGS as f32);
            inner_dome_pts.push(dome_inner_valley(d.u_r, phi));
        }
    }
    inner_dome_pts.push((Vec2::new(u_in_1, 0.0), Vec3::new(q_b.x, q_b.y, z_eave)));
    let nr_in = phi_rows_in.len() - 1;
    for r in 1..nr_in {
        let phi = phi_rows_in[r];
        let c = phi.cos();
        let s_p = phi.sin();
        let s_arc = facet_arc_in.arc_at_phi(phi);
        let u = u_in_1 + (u_apex - u_in_1) * (1.0 - c);
        let xy = apex_2d + (q_b - apex_2d) * c;
        inner_dome_pts.push((
            Vec2::new(u, s_arc),
            Vec3::new(xy.x, xy.y, z_eave + roof_h_in * s_p),
        ));
    }
    inner_dome_pts.push((
        Vec2::new(u_apex, facet_arc_in.total_arc),
        Vec3::new(apex_2d.x, apex_2d.y, z_top_in),
    ));
    for r in (1..nr_in).rev() {
        let phi = phi_rows_in[r];
        let c = phi.cos();
        let s_p = phi.sin();
        let s_arc = facet_arc_in.arc_at_phi(phi);
        let u = u_in_0 + (u_apex - u_in_0) * (1.0 - c);
        let xy = apex_2d + (q_a - apex_2d) * c;
        inner_dome_pts.push((
            Vec2::new(u, s_arc),
            Vec3::new(xy.x, xy.y, z_eave + roof_h_in * s_p),
        ));
    }
    let inner_dome_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..inner_dome_pts.len())
        .map(|k| {
            let (a2, a3) = inner_dome_pts[k];
            let (b2, b3) = inner_dome_pts[(k + 1) % inner_dome_pts.len()];
            let segs = if a2.y.abs() < 1e-4 && b2.y.abs() < 1e-4 {
                canonical_seam_segs(a3, b3, step_mm)
            } else {
                1
            };
            (a2, b2, a3, b3, segs)
        })
        .collect();

    emit_curved_panel_3d(
        out,
        &inner_dome_edges,
        &[],
        |p2| {
            let phi = facet_arc_in.phi_at_arc_frac(p2.y);
            let v = v_in + v_in_run * (1.0 - phi.cos());
            let z = z_eave + roof_h_in * phi.sin();
            pt3_out_uz(p2.x, v, z)
        },
        |p2| {
            let phi = facet_arc_in.phi_at_arc_frac(p2.y);
            -Vec3::new(
                -e_in.x * roof_h_in * phi.cos(),
                -e_in.y * roof_h_in * phi.cos(),
                v_in_run * phi.sin(),
            )
            .normalize_or(Vec3::Z)
        },
        true,
        Some(inner_step),
        |_, _, _| 0.0,
        0.0,
        obj_id,
    );

    // 4. Emit full 3D dormer assemblies with exact curved dome-valley intersections
    for d in &dormers {
        // 4a. Outer dormer front wall pentagon at v = 0 with CW window hole
        let out_front_pts2 = [
            Vec2::new(d.u_out_l, 0.0),
            Vec2::new(d.u_out_r, 0.0),
            Vec2::new(d.u_out_r, z_eave),
            Vec2::new(d.u_out_r, d.z_de_out),
            Vec2::new(d.u_mid, d.z_dp_out),
            Vec2::new(d.u_out_l, d.z_de_out),
            Vec2::new(d.u_out_l, z_eave),
        ];
        let out_front_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..out_front_pts2.len())
            .map(|k| {
                let a = out_front_pts2[k];
                let b = out_front_pts2[(k + 1) % out_front_pts2.len()];
                let a3 = pt3_out_uz(a.x, 0.0, a.y);
                let b3 = pt3_out_uz(b.x, 0.0, b.y);
                (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect();
        let hole_pts2 = [
            Vec2::new(d.u_l, d.sill_z),
            Vec2::new(d.u_l, d.head_z),
            Vec2::new(d.u_r, d.head_z),
            Vec2::new(d.u_r, d.sill_z),
        ];
        let hole_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..4)
            .map(|k| {
                let a = hole_pts2[k];
                let b = hole_pts2[(k + 1) % 4];
                let a3 = pt3_out_uz(a.x, 0.0, a.y);
                let b3 = pt3_out_uz(b.x, 0.0, b.y);
                (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect();
        emit_planar_panel_3d(
            out,
            &out_front_edges,
            &[hole_edges],
            |p| pt3_out_uz(p.x, 0.0, p.y),
            n_out_wall,
            wall_dense,
            |p2, wp, min_d| {
                eval_wall_panel_disp(
                    Vec2::new(wp.x, wp.y),
                    p2.y,
                    d.z_dp_out,
                    min_d,
                    p2.x,
                    wall_hm,
                    eff_tex,
                    wall_tile_mm,
                    wall_relief_mm,
                    max_inward,
                    door_zones,
                    z_floor_offset,
                )
            },
            0.0,
            obj_id,
        );

        // 4b. Inner dormer apron (0..sill_z) & inner header (head_z..z_dp_in) at v = v_in
        let mut apron_pts2 = Vec::with_capacity(6);
        apron_pts2.push(Vec2::new(d.u_l, 0.0));
        apron_pts2.push(Vec2::new(d.u_r, 0.0));
        if d.sill_z > z_eave + 0.05 {
            apron_pts2.push(Vec2::new(d.u_r, z_eave));
        }
        apron_pts2.push(Vec2::new(d.u_r, d.sill_z));
        apron_pts2.push(Vec2::new(d.u_l, d.sill_z));
        if d.sill_z > z_eave + 0.05 {
            apron_pts2.push(Vec2::new(d.u_l, z_eave));
        }
        let apron_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..apron_pts2.len())
            .map(|k| {
                let a = apron_pts2[k];
                let b = apron_pts2[(k + 1) % apron_pts2.len()];
                let a3 = pt3_out_uz(a.x, v_in, a.y);
                let b3 = pt3_out_uz(b.x, v_in, b.y);
                (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect();
        emit_planar_panel_3d(
            out,
            &apron_edges,
            &[],
            |p| pt3_out_uz(p.x, v_in, p.y),
            n_in_wall,
            None,
            |_, _, _| 0.0,
            0.0,
            obj_id,
        );

        let hdr_pts2 = [
            Vec2::new(d.u_l, d.head_z),
            Vec2::new(d.u_r, d.head_z),
            Vec2::new(d.u_r, d.z_de_in),
            Vec2::new(d.u_mid, d.z_dp_in),
            Vec2::new(d.u_l, d.z_de_in),
        ];
        let hdr_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..hdr_pts2.len())
            .map(|k| {
                let a = hdr_pts2[k];
                let b = hdr_pts2[(k + 1) % hdr_pts2.len()];
                let a3 = pt3_out_uz(a.x, v_in, a.y);
                let b3 = pt3_out_uz(b.x, v_in, b.y);
                (a, b, a3, b3, canonical_seam_segs(a3, b3, step_mm))
            })
            .collect();
        emit_planar_panel_3d(
            out,
            &hdr_edges,
            &[],
            |p| pt3_out_uz(p.x, v_in, p.y),
            n_in_wall,
            None,
            |_, _, _| 0.0,
            0.0,
            obj_id,
        );

        // 4c. Outer curved side cheeks (exact shared valley curve phi = 0..phi_de_out)
        let phi_de_out = phi_out_at_z(d.z_de_out);
        for (u_chk, n_chk) in [(d.u_out_l, -e_dir3), (d.u_out_r, e_dir3)] {
            let mut chk_pts2 = Vec::with_capacity(DOME_VALLEY_SEGS + 2);
            chk_pts2.push((Vec2::new(0.0, z_eave), true));
            for k in 1..=DOME_VALLEY_SEGS {
                let phi = phi_de_out * (k as f32 / DOME_VALLEY_SEGS as f32);
                let v = v_apex * (1.0 - phi.cos());
                let z = z_eave + roof_h * phi.sin();
                chk_pts2.push((Vec2::new(v, z), k < DOME_VALLEY_SEGS));
            }
            chk_pts2.push((Vec2::new(0.0, d.z_de_out), false));
            let chk_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..chk_pts2.len())
                .map(|k| {
                    let (a, a_curve) = chk_pts2[k];
                    let (b, _) = chk_pts2[(k + 1) % chk_pts2.len()];
                    let a3 = pt3_out_uz(u_chk, a.x, a.y);
                    let b3 = pt3_out_uz(u_chk, b.x, b.y);
                    let segs = if a_curve && k < DOME_VALLEY_SEGS {
                        1
                    } else {
                        canonical_seam_segs(a3, b3, step_mm)
                    };
                    (a, b, a3, b3, segs)
                })
                .collect();
            emit_planar_panel_3d(
                out,
                &chk_edges,
                &[],
                |p| pt3_out_uz(u_chk, p.x, p.y),
                n_chk,
                wall_dense,
                |p2, wp, min_d| {
                    eval_wall_panel_disp(
                        Vec2::new(wp.x, wp.y),
                        p2.y,
                        d.z_de_out,
                        min_d,
                        p2.x,
                        wall_hm,
                        eff_tex,
                        wall_tile_mm,
                        wall_relief_mm,
                        max_inward,
                        door_zones,
                        z_floor_offset,
                    )
                },
                0.0,
                obj_id,
            );
        }

        // 4d. Inner curved side cheeks
        let phi_de_in = phi_in_at_z(d.z_de_in);
        for (u_chk, n_chk) in [(d.u_l, e_dir3), (d.u_r, -e_dir3)] {
            let mut chk_pts2 = Vec::with_capacity(DOME_VALLEY_SEGS + 4);
            chk_pts2.push((Vec2::new(v_in, z_eave), true));
            for k in 1..=DOME_VALLEY_SEGS {
                let phi = phi_de_in * (k as f32 / DOME_VALLEY_SEGS as f32);
                let v = v_in + v_in_run * (1.0 - phi.cos());
                let z = z_eave + roof_h_in * phi.sin();
                chk_pts2.push((Vec2::new(v, z), k < DOME_VALLEY_SEGS));
            }
            chk_pts2.push((Vec2::new(v_in, d.z_de_in), false));
            if d.head_z > z_eave + 0.05 && d.head_z < d.z_de_in - 0.05 {
                chk_pts2.push((Vec2::new(v_in, d.head_z), false));
            }
            if d.sill_z > z_eave + 0.05 && d.sill_z < d.head_z - 0.05 {
                chk_pts2.push((Vec2::new(v_in, d.sill_z), false));
            }
            let chk_edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..chk_pts2.len())
                .map(|k| {
                    let (a, a_curve) = chk_pts2[k];
                    let (b, _) = chk_pts2[(k + 1) % chk_pts2.len()];
                    let a3 = pt3_out_uz(u_chk, a.x, a.y);
                    let b3 = pt3_out_uz(u_chk, b.x, b.y);
                    let segs = if a_curve && k < DOME_VALLEY_SEGS {
                        1
                    } else {
                        canonical_seam_segs(a3, b3, step_mm)
                    };
                    (a, b, a3, b3, segs)
                })
                .collect();
            emit_planar_panel_3d(
                out,
                &chk_edges,
                &[],
                |p| pt3_out_uz(u_chk, p.x, p.y),
                n_chk,
                None,
                |_, _, _| 0.0,
                0.0,
                obj_id,
            );
        }

        // 4e/4f. Outer & inner dormer mini-gable roof slopes sharing exact curved dome valleys
        let emit_dome_dormer_slope = |out: &mut WallMesh,
                                      u0: f32,
                                      u1: f32,
                                      z0: f32,
                                      z1: f32,
                                      v_front: f32,
                                      is_outer: bool,
                                      want_up: bool,
                                      dense: Option<f32>,
                                      mat: f32| {
            let p0 = pt3_out_uz(u0, v_front, z0);
            let p1 = pt3_out_uz(u1, v_front, z1);
            let du = u1 - u0;
            let dz = z1 - z0;
            let slope_l = du.hypot(dz).max(0.5);
            let z_from_s = |s: f32| -> f32 { z0 + dz * (s / slope_l) };
            let e_in3 = Vec3::new(e_in.x, e_in.y, 0.0);
            let lift_s = |p: Vec2| -> Vec3 {
                let frac = (p.x / slope_l).clamp(0.0, 1.0);
                let u = u0 + du * frac;
                let xy = p_a + e_dir * u + e_in * p.y;
                Vec3::new(xy.x, xy.y, z_from_s(p.x))
            };
            let mut n_f = (p1 - p0).cross(e_in3).normalize_or(Vec3::Z);
            if want_up && n_f.z < 0.0 {
                n_f = -n_f;
            } else if !want_up && n_f.z > 0.0 {
                n_f = -n_f;
            }

            let mut loop_pts: Vec<(Vec2, Vec3)> = Vec::with_capacity(DOME_VALLEY_SEGS + 3);
            loop_pts.push((Vec2::new(0.0, v_front), p0));
            loop_pts.push((Vec2::new(slope_l, v_front), p1));
            for k in (0..=DOME_VALLEY_SEGS).rev() {
                let t = k as f32 / DOME_VALLEY_SEGS as f32;
                let u = u0 + du * t;
                let z_lin = z0 + dz * t;
                let (v, z) = if is_outer {
                    let phi = phi_out_at_z(z_lin);
                    (v_apex * (1.0 - phi.cos()), z_eave + roof_h * phi.sin())
                } else {
                    let phi = phi_in_at_z(z_lin);
                    (
                        v_in + v_in_run * (1.0 - phi.cos()),
                        z_eave + roof_h_in * phi.sin(),
                    )
                };
                loop_pts.push((Vec2::new(t * slope_l, v), pt3_out_uz(u, v, z)));
            }
            let edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..loop_pts.len())
                .map(|k| {
                    let (a, a3) = loop_pts[k];
                    let (b, b3) = loop_pts[(k + 1) % loop_pts.len()];
                    let segs = if k >= 2 && k < 2 + DOME_VALLEY_SEGS {
                        1
                    } else {
                        canonical_seam_segs(a3, b3, step_mm)
                    };
                    (a, b, a3, b3, segs)
                })
                .collect();
            emit_planar_panel_3d(
                out,
                &edges,
                &[],
                lift_s,
                n_f,
                dense,
                |p2, _, min_d| {
                    if let Some(cs) = dense {
                        eval_roof_panel_disp(
                            p2.x,
                            p2.y - v_front,
                            min_d,
                            roof_hm,
                            roof_tile_mm,
                            roof_relief_mm,
                            cs,
                        )
                    } else {
                        0.0
                    }
                },
                mat,
                obj_id,
            );
        };

        emit_dome_dormer_slope(
            out,
            d.u_out_l,
            d.u_mid,
            d.z_de_out,
            d.z_dp_out,
            0.0,
            true,
            true,
            roof_dense,
            roof_mat_id,
        );
        emit_dome_dormer_slope(
            out,
            d.u_mid,
            d.u_out_r,
            d.z_dp_out,
            d.z_de_out,
            0.0,
            true,
            true,
            roof_dense,
            roof_mat_id,
        );
        emit_dome_dormer_slope(
            out,
            d.u_l,
            d.u_mid,
            d.z_de_in,
            d.z_dp_in,
            v_in,
            false,
            false,
            None,
            0.0,
        );
        emit_dome_dormer_slope(
            out,
            d.u_mid,
            d.u_r,
            d.z_dp_in,
            d.z_de_in,
            v_in,
            false,
            false,
            None,
            0.0,
        );

        // 4g. Window reveals, arch/triangle spandrel, & trim
        emit_roof_window_reveals_and_trim(
            out,
            p_a,
            e_dir,
            e_in,
            v_in,
            d.u_l,
            d.u_r,
            d.sill_z,
            d.head_z,
            Some(z_eave),
            d.z_de_in,
            step_mm,
            obj,
            d.win_idx,
            scene,
            wall_hm,
            eff_tex,
            door_zones,
            obj_id,
            z_floor_offset,
        );

        // 4h. Optional stone accent blocks along dormer edges and curved valleys
        if obj.roof.stone_struts && obj.roof.dormer_stone_struts {
            let mut left_curve = Vec::with_capacity(DOME_VALLEY_SEGS + 1);
            let mut right_curve = Vec::with_capacity(DOME_VALLEY_SEGS + 1);
            for k in 0..=DOME_VALLEY_SEGS {
                let t = k as f32 / DOME_VALLEY_SEGS as f32;
                let z = d.z_de_out + (d.z_dp_out - d.z_de_out) * t;
                let u_l = d.u_out_l + (d.u_mid - d.u_out_l) * t;
                let u_r = d.u_out_r + (d.u_mid - d.u_out_r) * t;
                let v = v_out_at_z(z);
                let phi = phi_out_at_z(z);
                let n_dome = (n_out_wall * (roof_h * phi.cos()) + Vec3::Z * (v_apex * phi.sin()))
                    .normalize_or(Vec3::Z);
                left_curve.push((
                    pt3_out_uz(u_l, v, z),
                    (n_dome - e_dir3 * 0.6).normalize_or(Vec3::Z),
                ));
                right_curve.push((
                    pt3_out_uz(u_r, v, z),
                    (n_dome + e_dir3 * 0.6).normalize_or(Vec3::Z),
                ));
            }
            emit_dormer_stone_struts(
                out,
                d,
                e_dir3,
                n_out_wall,
                Vec3::Z,
                &pt3_out_uz,
                Some((left_curve, right_curve)),
                obj.roof.strut_width_mm,
                (obj.id as u32).wrapping_mul(2_654_435_761),
                d.win_idx,
                obj_id,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_dome_roof_body(
    out: &mut WallMesh,
    corners_in: &[Vec2],
    apex_2d: Vec2,
    smooth_dome: bool,
    circle_r_mm: Option<f32>,
    z_eave: f32,
    roof_h: f32,
    wall_t: f32,
    step_mm: f32,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    wall_tile_mm: f32,
    wall_relief_mm: f32,
    door_zones: &[DoorExclusionZone],
    bottom_pin_holes: &[ResolvedPinHole],
    roof_hm: &Heightmap,
    roof_tile_mm: f32,
    roof_relief_mm: f32,
    roof_mat_id: f32,
    obj: &VectorObject,
    scene: &SceneConfig,
    obj_seed: u32,
    obj_id: f32,
    z_floor_offset: f32,
    geometry_only: bool,
) {
    let mut corners = corners_in.to_vec();
    if corners.len() < 3 || signed_area(&corners).abs() < 1.0 {
        return;
    }
    ensure_ccw(&mut corners);
    let shell_t = obj.roof.wall_thickness_mm.clamp(1.2, 12.0);
    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let z_apex = z_eave + roof_h;

    if !obj.windows.is_empty() {
        let mut win_corners = if let Some(r_mm) = circle_r_mm {
            prepare_circle_roof_corners_with_windows(
                apex_2d,
                r_mm,
                corners.len(),
                obj,
                sq_mm,
                shell_t,
            )
        } else if smooth_dome {
            prepare_freehand_roof_corners_with_windows(
                corners.clone(),
                apex_2d,
                obj,
                sq_mm,
                shell_t,
            )
        } else {
            corners.clone()
        };
        ensure_ccw(&mut win_corners);
        let roof_h_in = roof_h - shell_t;
        if min_dist_to_loop(apex_2d, &win_corners) > shell_t + 1.5 && roof_h_in >= 1.5 {
            if let Some(inner_corners) = compute_roof_inner_loop(&win_corners, apex_2d, shell_t) {
                let nc_w = win_corners.len();
                let all_valid_and_parallel = inner_corners.len() == nc_w
                    && (0..nc_w).all(|i| {
                        let p_a = win_corners[i];
                        let p_b = win_corners[(i + 1) % nc_w];
                        let len = p_a.distance(p_b);
                        if len < 1.0 {
                            return false;
                        }
                        let e_dir = (p_b - p_a) / len;
                        let e_in = Vec2::new(-e_dir.y, e_dir.x);
                        let v0 = (inner_corners[i] - p_a).dot(e_in);
                        let v1 = (inner_corners[(i + 1) % nc_w] - p_a).dot(e_in);
                        v0 >= 0.8 && (v0 - v1).abs() <= 0.15
                    });
                if all_valid_and_parallel {
                    let win_by_edge = collect_roof_windows_by_edge(obj, &win_corners, sq_mm);
                    let mut perim_s = Vec::with_capacity(nc_w + 1);
                    perim_s.push(0.0_f32);
                    let mut cum = 0.0_f32;
                    let mut mean_r = 0.0_f32;
                    let mut mean_r_in = 0.0_f32;
                    for i in 0..nc_w {
                        cum += win_corners[i].distance(win_corners[(i + 1) % nc_w]);
                        perim_s.push(cum);
                        mean_r += win_corners[i].distance(apex_2d);
                        mean_r_in += inner_corners[i].distance(apex_2d);
                    }
                    mean_r = (mean_r / nc_w as f32).max(0.5);
                    mean_r_in = (mean_r_in / nc_w as f32).max(0.5);
                    let total_perim = cum.max(1.0);
                    let arc_table = MeridianArcTable::new(mean_r, roof_h);
                    let outer_area = total_perim * arc_table.total_arc * 0.65;
                    let outer_step = roof_effective_step_mm(step_mm, outer_area, geometry_only);
                    let n_rows = if geometry_only {
                        ((arc_table.total_arc / outer_step).ceil() as usize).clamp(8, 20)
                    } else {
                        roof_edge_segs(arc_table.total_arc, outer_step, 12, 2048)
                    };
                    let phi_rows = arc_table.build_phi_rows(n_rows);

                    let inner_arc = MeridianArcTable::new(mean_r_in, roof_h_in);
                    let inner_step = step_mm.max(4.0);
                    let n_rows_in = if geometry_only {
                        8
                    } else {
                        roof_edge_segs(inner_arc.total_arc, inner_step, 8, 24)
                    };
                    let phi_rows_in = inner_arc.build_phi_rows(n_rows_in);

                    let mut zero_merid = vec![false; nc_w];
                    for i in 0..nc_w {
                        if !win_by_edge[i].is_empty() {
                            zero_merid[i] = true;
                            zero_merid[(i + 1) % nc_w] = true;
                        }
                    }

                    let (dir_rad, r_rad, arcs_rad) = if smooth_dome {
                        let mut dir_r = Vec::with_capacity(nc_w);
                        let mut r_r = Vec::with_capacity(nc_w);
                        let mut arcs_r = Vec::with_capacity(nc_w);
                        for &p in &win_corners {
                            let d = p - apex_2d;
                            let r = d.length().max(0.5);
                            dir_r.push(d / r);
                            r_r.push(r);
                            let t = MeridianArcTable::new(r, roof_h);
                            let mut s_vec = Vec::with_capacity(phi_rows.len());
                            for &phi in &phi_rows {
                                let idx = ((phi / std::f32::consts::FRAC_PI_2)
                                    * (t.cum_s.len() - 1) as f32)
                                    .round()
                                    .clamp(0.0, (t.cum_s.len() - 1) as f32)
                                    as usize;
                                s_vec.push(t.cum_s[idx]);
                            }
                            arcs_r.push(s_vec);
                        }
                        (dir_r, r_r, arcs_r)
                    } else {
                        (Vec::new(), Vec::new(), Vec::new())
                    };

                    let mut outer_bot_edges = Vec::new();
                    let mut inner_bot_edges = Vec::new();
                    for i in 0..nc_w {
                        let i_next = (i + 1) % nc_w;
                        let p_a = win_corners[i];
                        let p_b = win_corners[i_next];
                        let q_a = inner_corners[i];
                        let q_b = inner_corners[i_next];
                        let edge_len = p_a.distance(p_b);
                        let e_dir = (p_b - p_a) / edge_len;
                        let e_in = Vec2::new(-e_dir.y, e_dir.x);
                        let v_in = (q_a - p_a).dot(e_in);

                        if !win_by_edge[i].is_empty() {
                            emit_dome_roof_face_with_dormers(
                                out,
                                p_a,
                                p_b,
                                q_a,
                                q_b,
                                apex_2d,
                                z_eave,
                                roof_h,
                                roof_h_in,
                                &phi_rows,
                                &phi_rows_in,
                                &win_by_edge[i],
                                outer_step,
                                inner_step,
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                roof_hm,
                                roof_tile_mm,
                                roof_relief_mm,
                                roof_mat_id,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                        } else {
                            let u_in_0 = (q_a - p_a).dot(e_dir);
                            let u_in_1 = (q_b - p_a).dot(e_dir);
                            emit_roof_vertical_wall_with_windows(
                                out,
                                p_a,
                                e_dir,
                                e_in,
                                v_in,
                                &[
                                    (0.0, Vec3::new(p_a.x, p_a.y, z_eave)),
                                    (edge_len, Vec3::new(p_b.x, p_b.y, z_eave)),
                                ],
                                &[
                                    (u_in_0, Vec3::new(q_a.x, q_a.y, z_eave)),
                                    (u_in_1, Vec3::new(q_b.x, q_b.y, z_eave)),
                                ],
                                &[],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            let n_b_in = canonical_seam_segs(
                                Vec3::new(q_b.x, q_b.y, z_eave),
                                Vec3::new(q_a.x, q_a.y, z_eave),
                                step_mm,
                            );
                            emit_dome_roof_facet(
                                out,
                                q_b,
                                q_a,
                                apex_2d,
                                z_eave,
                                roof_h_in,
                                n_b_in,
                                &phi_rows_in,
                                inner_step,
                                None,
                                roof_hm,
                                roof_tile_mm,
                                0.0,
                                0.0,
                                obj_id,
                            );
                            let n_b = canonical_seam_segs(
                                Vec3::new(p_a.x, p_a.y, z_eave),
                                Vec3::new(p_b.x, p_b.y, z_eave),
                                step_mm,
                            );
                            if smooth_dome {
                                let seam = SmoothDomeSeam {
                                    dir_left: dir_rad[i],
                                    dir_right: dir_rad[i_next],
                                    r_left: r_rad[i],
                                    r_right: r_rad[i_next],
                                    arc_left: &arcs_rad[i],
                                    arc_right: &arcs_rad[i_next],
                                    az_left: perim_s[i] / total_perim,
                                    az_right_interp: perim_s[i + 1] / total_perim,
                                    az_right_exact: if i_next == 0 {
                                        0.0
                                    } else {
                                        perim_s[i + 1] / total_perim
                                    },
                                    base_circum_mm: total_perim,
                                    roof_tex: obj.roof.texture,
                                    arc_table: &arc_table,
                                    zero_left: zero_merid[i],
                                    zero_right: zero_merid[i_next],
                                };
                                emit_dome_roof_facet(
                                    out,
                                    p_a,
                                    p_b,
                                    apex_2d,
                                    z_eave,
                                    roof_h,
                                    n_b,
                                    &phi_rows,
                                    outer_step,
                                    Some(&seam),
                                    roof_hm,
                                    roof_tile_mm,
                                    roof_relief_mm,
                                    roof_mat_id,
                                    obj_id,
                                );
                            } else {
                                emit_dome_roof_facet(
                                    out,
                                    p_a,
                                    p_b,
                                    apex_2d,
                                    z_eave,
                                    roof_h,
                                    n_b,
                                    &phi_rows,
                                    outer_step,
                                    None,
                                    roof_hm,
                                    roof_tile_mm,
                                    roof_relief_mm,
                                    roof_mat_id,
                                    obj_id,
                                );
                            }
                        }
                    }
                    emit_hollow_roof_bottom_cap(
                        out,
                        &outer_bot_edges,
                        &inner_bot_edges,
                        bottom_pin_holes,
                        z_eave,
                        obj_id,
                    );

                    if obj.roof.stone_struts {
                        let rim_pts: Vec<Vec2> = if smooth_dome {
                            let n_struts = obj.roof.circle_strut_count.clamp(4, 16) as usize;
                            sample_closed_loop_evenly(&win_corners, n_struts)
                        } else {
                            win_corners.clone()
                        };
                        let curves: Vec<Vec<(Vec3, Vec3)>> = rim_pts
                            .into_iter()
                            .map(|p| {
                                let delta = p - apex_2d;
                                let r = delta.length().max(0.5);
                                let dir2 = delta / r;
                                let n_pts = ((MeridianArcTable::new(r, roof_h).total_arc / 4.0)
                                    .ceil() as usize)
                                    .clamp(24, 96);
                                (0..=n_pts)
                                    .map(|k| {
                                        let phi = (k as f32 / n_pts as f32)
                                            * std::f32::consts::FRAC_PI_2;
                                        let c = phi.cos();
                                        let s = phi.sin();
                                        let p2 = apex_2d + delta * c;
                                        let pos = Vec3::new(p2.x, p2.y, z_eave + roof_h * s);
                                        let n = Vec3::new(
                                            dir2.x * roof_h * c,
                                            dir2.y * roof_h * c,
                                            r * s,
                                        )
                                        .normalize_or(Vec3::Z);
                                        (pos, n)
                                    })
                                    .collect()
                            })
                            .collect();
                        emit_curved_stone_strut_blocks(
                            out,
                            &curves,
                            obj.roof.strut_width_mm,
                            obj_seed,
                            obj_id,
                        );
                        emit_apex_capstone(out, apex_2d, z_apex, obj.roof.strut_width_mm, obj_id);
                    }
                    return;
                }
            }
        }
    }

    let nc = corners.len();
    let mut perim_s = Vec::with_capacity(nc + 1);
    perim_s.push(0.0_f32);
    let mut cum = 0.0_f32;
    let mut mean_r = 0.0_f32;
    for i in 0..nc {
        cum += corners[i].distance(corners[(i + 1) % nc]);
        perim_s.push(cum);
        mean_r += corners[i].distance(apex_2d);
    }
    mean_r = (mean_r / nc as f32).max(0.5);
    let total_perim = cum.max(1.0);
    let arc_table = MeridianArcTable::new(mean_r, roof_h);
    let outer_area = total_perim * arc_table.total_arc * 0.65;
    let outer_step = roof_effective_step_mm(step_mm, outer_area, geometry_only);
    let n_rows = if geometry_only {
        ((arc_table.total_arc / outer_step).ceil() as usize).clamp(8, 20)
    } else {
        roof_edge_segs(arc_table.total_arc, outer_step, 12, 2048)
    };
    let phi_rows = arc_table.build_phi_rows(n_rows);

    let min_seg = if smooth_dome { 1 } else { 2 };
    let max_seg = if circle_r_mm.is_some() { 128 } else { 2048 };
    let mut edges = Vec::with_capacity(nc);
    let mut n_bases = Vec::with_capacity(nc);
    for i in 0..nc {
        let a = corners[i];
        let b = corners[(i + 1) % nc];
        let n_b = roof_edge_segs(a.distance(b), outer_step, min_seg, max_seg);
        n_bases.push(n_b);
        edges.push((a, b, n_b, z_eave, z_eave));
    }
    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);

    let min_run = min_dist_to_loop(apex_2d, &corners);
    let roof_h_in = roof_h - shell_t;
    let inner_opt = if min_run > shell_t + 1.5 && roof_h_in >= 1.5 {
        if let Some(r_mm) = circle_r_mm {
            let r_in = (r_mm - shell_t).max(0.8);
            Some(
                (0..nc)
                    .map(|k| {
                        let ang = (k as f32) * (std::f32::consts::TAU / nc as f32);
                        apex_2d + Vec2::new(ang.cos() * r_in, ang.sin() * r_in)
                    })
                    .collect(),
            )
        } else {
            compute_roof_inner_loop(&corners, apex_2d, shell_t)
        }
    } else {
        None
    };

    if let Some(inner_corners) = inner_opt {
        let mc = inner_corners.len();
        let inner_step = step_mm.max(4.0);
        let mut inner_edges = Vec::with_capacity(mc);
        let mut n_bases_in = Vec::with_capacity(mc);
        let mut mean_r_in = 0.0_f32;
        for i in 0..mc {
            let a = inner_corners[i];
            let b = inner_corners[(i + 1) % mc];
            let n_b = roof_edge_segs(a.distance(b), inner_step, min_seg, 32);
            n_bases_in.push(n_b);
            inner_edges.push((a, b, n_b, z_eave, z_eave));
            mean_r_in += a.distance(apex_2d);
        }
        mean_r_in = (mean_r_in / mc as f32).max(0.5);
        let inner_arc = MeridianArcTable::new(mean_r_in, roof_h_in);
        let n_rows_in = if geometry_only {
            8
        } else {
            roof_edge_segs(inner_arc.total_arc, inner_step, 8, 24)
        };
        let phi_rows_in = inner_arc.build_phi_rows(n_rows_in);

        let (inner_sl, inner_heights) = build_explicit_subdivided_loop(&inner_edges);
        let outer_bot: Vec<(Vec2, Vec2, usize)> =
            edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
        let inner_bot: Vec<(Vec2, Vec2, usize)> =
            inner_edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
        emit_hollow_roof_bottom_cap(
            out,
            &outer_bot,
            &inner_bot,
            bottom_pin_holes,
            z_eave,
            obj_id,
        );
        emit_inner_wall_strip_with_heights(out, &inner_sl, &inner_heights, obj_id);

        for i in 0..mc {
            emit_dome_roof_facet(
                out,
                inner_corners[(i + 1) % mc],
                inner_corners[i],
                apex_2d,
                z_eave,
                roof_h_in,
                n_bases_in[i],
                &phi_rows_in,
                inner_step,
                None,
                roof_hm,
                roof_tile_mm,
                0.0,
                0.0,
                obj_id,
            );
        }
    } else if circle_r_mm.is_some() {
        emit_convex_bottom_cap(out, apex_2d, &sl.pts, obj_id);
    } else {
        let fp = Footprint2D {
            outer_ccw: corners.clone(),
            holes_cw: Vec::new(),
            warning: None,
        };
        let loop_range = [(0usize, sl.pts.len())];
        let sub_arr = [SubdividedLoop {
            pts: sl.pts.clone(),
            arc_s: sl.arc_s.clone(),
            disp_n: sl.disp_n.clone(),
            subdiv_chains: sl.subdiv_chains.clone(),
        }];
        let (bot_verts, bot_tris) =
            tessellate_footprint_coarse(&fp, &sl.pts, &loop_range, &sub_arr);
        let bot_base = out.vertices.len() as u32;
        for &p in &bot_verts {
            out.vertices.push(MeshVertex {
                position: [p.x, p.y, 0.0],
                normal: [0.0, 0.0, -1.0],
                material_id: 1.0,
                object_id: obj_id,
            });
        }
        for &[a, b, c] in &bot_tris {
            out.indices.extend_from_slice(&[
                bot_base + a as u32,
                bot_base + c as u32,
                bot_base + b as u32,
            ]);
        }
    }

    emit_wall_strip_with_heights(
        out,
        &sl,
        0.0,
        &local_heights,
        z_eave,
        z_eave,
        wall_t,
        step_mm,
        wall_hm,
        eff_tex,
        wall_tile_mm,
        wall_relief_mm,
        door_zones,
        obj_id,
        z_floor_offset,
    );

    if smooth_dome {
        let mut dir_rad = Vec::with_capacity(nc);
        let mut r_rad = Vec::with_capacity(nc);
        let mut arcs_rad = Vec::with_capacity(nc);
        for &p in &corners {
            let d = p - apex_2d;
            let r = d.length().max(0.5);
            dir_rad.push(d / r);
            r_rad.push(r);
            let t = MeridianArcTable::new(r, roof_h);
            let mut s_vec = Vec::with_capacity(phi_rows.len());
            for &phi in &phi_rows {
                let idx = ((phi / std::f32::consts::FRAC_PI_2) * (t.cum_s.len() - 1) as f32)
                    .round()
                    .clamp(0.0, (t.cum_s.len() - 1) as f32) as usize;
                s_vec.push(t.cum_s[idx]);
            }
            arcs_rad.push(s_vec);
        }
        for i in 0..nc {
            let i_next = (i + 1) % nc;
            let seam = SmoothDomeSeam {
                dir_left: dir_rad[i],
                dir_right: dir_rad[i_next],
                r_left: r_rad[i],
                r_right: r_rad[i_next],
                arc_left: &arcs_rad[i],
                arc_right: &arcs_rad[i_next],
                az_left: perim_s[i] / total_perim,
                az_right_interp: perim_s[i + 1] / total_perim,
                az_right_exact: if i_next == 0 {
                    0.0
                } else {
                    perim_s[i + 1] / total_perim
                },
                base_circum_mm: total_perim,
                roof_tex: obj.roof.texture,
                arc_table: &arc_table,
                zero_left: false,
                zero_right: false,
            };
            emit_dome_roof_facet(
                out,
                corners[i],
                corners[i_next],
                apex_2d,
                z_eave,
                roof_h,
                n_bases[i],
                &phi_rows,
                outer_step,
                Some(&seam),
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj_id,
            );
        }
    } else {
        for i in 0..nc {
            emit_dome_roof_facet(
                out,
                corners[i],
                corners[(i + 1) % nc],
                apex_2d,
                z_eave,
                roof_h,
                n_bases[i],
                &phi_rows,
                outer_step,
                None,
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj_id,
            );
        }
    }

    if obj.roof.stone_struts {
        let rim_pts: Vec<Vec2> = if smooth_dome {
            let n_struts = obj.roof.circle_strut_count.clamp(4, 16) as usize;
            sample_closed_loop_evenly(&corners, n_struts)
        } else {
            corners.clone()
        };
        let curves: Vec<Vec<(Vec3, Vec3)>> = rim_pts
            .into_iter()
            .map(|p| {
                let delta = p - apex_2d;
                let r = delta.length().max(0.5);
                let dir2 = delta / r;
                let n_pts = ((MeridianArcTable::new(r, roof_h).total_arc / 4.0).ceil() as usize)
                    .clamp(24, 96);
                (0..=n_pts)
                    .map(|k| {
                        let phi = (k as f32 / n_pts as f32) * std::f32::consts::FRAC_PI_2;
                        let c = phi.cos();
                        let s = phi.sin();
                        let p2 = apex_2d + delta * c;
                        let pos = Vec3::new(p2.x, p2.y, z_eave + roof_h * s);
                        let n = Vec3::new(dir2.x * roof_h * c, dir2.y * roof_h * c, r * s)
                            .normalize_or(Vec3::Z);
                        (pos, n)
                    })
                    .collect()
            })
            .collect();
        emit_curved_stone_strut_blocks(out, &curves, obj.roof.strut_width_mm, obj_seed, obj_id);
        emit_apex_capstone(out, apex_2d, z_apex, obj.roof.strut_width_mm, obj_id);
    }
}

#[allow(clippy::too_many_arguments)]
fn append_roof_mesh(
    out: &mut WallMesh,
    obj: &VectorObject,
    scene: &SceneConfig,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    door_zones: &[DoorExclusionZone],
    bottom_pin_holes: &[ResolvedPinHole],
    roof_hm_cache: &mut HashMap<RoofTexture, Heightmap>,
    z_floor_offset: f32,
    geometry_only: bool,
) {
    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let shell_t = obj.roof.wall_thickness_mm.clamp(1.2, 12.0);
    let wall_t = shell_t;
    let step_mm = if geometry_only {
        16.0
    } else {
        eff_tex.mesh_step_mm.clamp(0.3, 12.0)
    };
    let wall_tile_mm = (eff_tex.tile_size_in * 25.4).max(2.0);
    let wall_relief_mm = eff_tex.relief_depth_mm.max(0.0);
    let obj_id = obj.id as f32;
    let obj_seed = (obj.id as u32).wrapping_mul(2_654_435_761);
    let has_windows = !obj.windows.is_empty();

    let z_eave = obj.roof.eave_height_mm.max(0.8);
    let roof_h = obj.roof.roof_height_mm.clamp(2.0, crate::model::MAX_ROOF_HEIGHT_MM);
    let z_apex = z_eave + roof_h;

    let roof_tile_mm = (obj.roof.tile_size_in * 25.4).max(2.0);
    let roof_relief_mm = if geometry_only {
        0.0
    } else {
        obj.roof.relief_depth_mm.clamp(0.0, 4.0)
    };
    let roof_mat_id = match obj.roof.texture {
        RoofTexture::Shingles => 8.0,
        RoofTexture::Stone => 9.0,
        RoofTexture::Wood => 10.0,
    };
    let roof_hm = roof_hm_cache.entry(obj.roof.texture).or_insert_with(|| {
        if geometry_only {
            Heightmap::from_raw_luma(2, 2, vec![0.0; 4])
        } else {
            Heightmap::from_roof_texture(obj.roof.texture)
        }
    });

    match &obj.kind {
        ShapeKind::Circle {
            center,
            radius,
            segments,
        } => {
            let c_mm = Vec2::from_array(*center) * sq_mm;
            let r_mm = (radius.abs() * sq_mm).max(2.0);
            let n_wedges = (*segments).clamp(12, 36) as usize;
            let corners: Vec<Vec2> = (0..n_wedges)
                .map(|k| {
                    let ang = (k as f32) * (std::f32::consts::TAU / n_wedges as f32);
                    c_mm + Vec2::new(ang.cos() * r_mm, ang.sin() * r_mm)
                })
                .collect();

            if obj.roof.poly_style == PolyRoofStyle::Dome {
                emit_dome_roof_body(
                    out,
                    &corners,
                    c_mm,
                    true,
                    Some(r_mm),
                    z_eave,
                    roof_h,
                    wall_t,
                    step_mm,
                    wall_hm,
                    eff_tex,
                    wall_tile_mm,
                    wall_relief_mm,
                    door_zones,
                    bottom_pin_holes,
                    roof_hm,
                    roof_tile_mm,
                    roof_relief_mm,
                    roof_mat_id,
                    obj,
                    scene,
                    obj_seed,
                    obj_id,
                    z_floor_offset,
                    geometry_only,
                );
                return;
            }

            if has_windows {
                let corners_w = prepare_circle_roof_corners_with_windows(
                    c_mm, r_mm, n_wedges, obj, sq_mm, shell_t,
                );
                let min_run = min_dist_to_loop(c_mm, &corners_w);
                let max_run = corners_w
                    .iter()
                    .map(|p| c_mm.distance(*p))
                    .fold(min_run, f32::max);
                if let (Some(inner_corners), Some((z_eave_in, z_apex_in))) = (
                    compute_roof_inner_loop(&corners_w, c_mm, shell_t),
                    roof_inner_heights_multi_slope(z_eave, roof_h, min_run, max_run, shell_t),
                ) {
                    if inner_corners.len() == corners_w.len() {
                        emit_polygon_roof_with_windows_impl(
                            out,
                            &corners_w,
                            &inner_corners,
                            c_mm,
                            z_eave,
                            z_apex,
                            z_eave_in,
                            z_apex_in,
                            sq_mm,
                            step_mm,
                            wall_hm,
                            eff_tex,
                            wall_tile_mm,
                            wall_relief_mm,
                            door_zones,
                            bottom_pin_holes,
                            roof_hm,
                            roof_tile_mm,
                            roof_relief_mm,
                            roof_mat_id,
                            obj,
                            scene,
                            obj_id,
                            z_floor_offset,
                        );
                        if obj.roof.stone_struts {
                            let n_struts = obj.roof.circle_strut_count.clamp(4, 16) as usize;
                            let apex3 = Vec3::new(c_mm.x, c_mm.y, z_apex);
                            let mut struts = Vec::with_capacity(n_struts);
                            for k in 0..n_struts {
                                let ang = (k as f32) * (std::f32::consts::TAU / n_struts as f32);
                                let dir2 = Vec2::new(ang.cos(), ang.sin());
                                let p_rim = c_mm + dir2 * r_mm;
                                let n_out = Vec3::new(dir2.x * roof_h, dir2.y * roof_h, r_mm).normalize();
                                struts.push((Vec3::new(p_rim.x, p_rim.y, z_eave), apex3, n_out));
                            }
                            emit_stone_strut_blocks(out, &struts, obj.roof.strut_width_mm, obj_seed, obj_id);
                            emit_apex_capstone(out, c_mm, z_apex, obj.roof.strut_width_mm, obj_id);
                        }
                        return;
                    }
                }
            }

            let slope_len = (r_mm * r_mm + roof_h * roof_h).sqrt();
            let total_area = std::f32::consts::PI * r_mm * slope_len;
            let outer_step = roof_effective_step_mm(step_mm, total_area, geometry_only);
            let chord = corners[0].distance(corners[1]);
            let n_base = roof_edge_segs(chord, outer_step, 1, 128);
            let edges: Vec<(Vec2, Vec2, usize, f32, f32)> = (0..n_wedges)
                .map(|k| (corners[k], corners[(k + 1) % n_wedges], n_base, z_eave, z_eave))
                .collect();
            let (sl, local_heights) = build_explicit_subdivided_loop(&edges);

            let hollow_cfg = roof_inner_heights_multi_slope(z_eave, roof_h, r_mm, r_mm, shell_t);
            if let Some((z_eave_in, z_apex_in)) = hollow_cfg {
                let r_in = (r_mm - shell_t).max(0.8);
                let inner_corners: Vec<Vec2> = (0..n_wedges)
                    .map(|k| {
                        let ang = (k as f32) * (std::f32::consts::TAU / n_wedges as f32);
                        c_mm + Vec2::new(ang.cos() * r_in, ang.sin() * r_in)
                    })
                    .collect();
                let inner_step = step_mm.max(4.0);
                let chord_in = inner_corners[0].distance(inner_corners[1]);
                let n_base_in = roof_edge_segs(chord_in, inner_step, 1, 16);
                let inner_edges: Vec<(Vec2, Vec2, usize, f32, f32)> = (0..n_wedges)
                    .map(|k| (inner_corners[k], inner_corners[(k + 1) % n_wedges], n_base_in, z_eave_in, z_eave_in))
                    .collect();
                let (inner_sl, inner_heights) = build_explicit_subdivided_loop(&inner_edges);
                let outer_bot: Vec<(Vec2, Vec2, usize)> =
                    edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                let inner_bot: Vec<(Vec2, Vec2, usize)> =
                    inner_edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                emit_hollow_roof_bottom_cap(
                    out,
                    &outer_bot,
                    &inner_bot,
                    bottom_pin_holes,
                    z_eave.min(z_eave_in),
                    obj_id,
                );
                emit_inner_wall_strip_with_heights(out, &inner_sl, &inner_heights, obj_id);

                let slope_in = r_in.hypot(z_apex_in - z_eave_in);
                let n_rows_in = roof_edge_segs(slope_in, inner_step, 4, 32);
                for k in 0..n_wedges {
                    let k_next = (k + 1) % n_wedges;
                    emit_triangular_roof_facet(
                        out,
                        inner_corners[k_next],
                        inner_corners[k],
                        c_mm,
                        z_eave_in,
                        z_apex_in,
                        n_base_in,
                        n_rows_in,
                        inner_step,
                        None,
                        roof_hm,
                        roof_tile_mm,
                        0.0,
                        0.0,
                        obj_id,
                    );
                }
            } else {
                emit_convex_bottom_cap(out, c_mm, &sl.pts, obj_id);
            }

            emit_wall_strip_with_heights(
                out,
                &sl,
                0.0,
                &local_heights,
                z_eave,
                z_eave,
                wall_t,
                step_mm,
                wall_hm,
                eff_tex,
                wall_tile_mm,
                wall_relief_mm,
                door_zones,
                obj_id,
                z_floor_offset,
            );

            let n_rows = roof_edge_segs(slope_len, outer_step, 4, 2048);
            let circum_mm = std::f32::consts::TAU * r_mm;

            for k in 0..n_wedges {
                let k_next = (k + 1) % n_wedges;
                let r_a = (corners[k] - c_mm).normalize_or(Vec2::X);
                let r_b = (corners[k_next] - c_mm).normalize_or(Vec2::X);
                let n_left = Vec3::new(r_a.x * roof_h, r_a.y * roof_h, r_mm).normalize();
                let n_right = Vec3::new(r_b.x * roof_h, r_b.y * roof_h, r_mm).normalize();
                let az_left = k as f32 / n_wedges as f32;
                let az_right_interp = (k + 1) as f32 / n_wedges as f32;
                let az_right_exact = if k_next == 0 { 0.0 } else { az_right_interp };
                emit_triangular_roof_facet(
                    out,
                    corners[k],
                    corners[k_next],
                    c_mm,
                    z_eave,
                    z_apex,
                    n_base,
                    n_rows,
                    outer_step,
                    Some(SmoothRadialSeam {
                        n_left,
                        n_right,
                        slope_left: slope_len,
                        slope_right: slope_len,
                        az_left,
                        az_right_interp,
                        az_right_exact,
                        base_circum_mm: circum_mm,
                        roof_tex: obj.roof.texture,
                    }),
                    roof_hm,
                    roof_tile_mm,
                    roof_relief_mm,
                    roof_mat_id,
                    obj_id,
                );
            }

            if obj.roof.stone_struts {
                let n_struts = obj.roof.circle_strut_count.clamp(4, 16) as usize;
                let apex3 = Vec3::new(c_mm.x, c_mm.y, z_apex);
                let mut struts = Vec::with_capacity(n_struts);
                for k in 0..n_struts {
                    let ang = (k as f32) * (std::f32::consts::TAU / n_struts as f32);
                    let dir2 = Vec2::new(ang.cos(), ang.sin());
                    let p_rim = c_mm + dir2 * r_mm;
                    let n_out = Vec3::new(dir2.x * roof_h, dir2.y * roof_h, r_mm).normalize();
                    struts.push((Vec3::new(p_rim.x, p_rim.y, z_eave), apex3, n_out));
                }
                emit_stone_strut_blocks(out, &struts, obj.roof.strut_width_mm, obj_seed, obj_id);
                emit_apex_capstone(out, c_mm, z_apex, obj.roof.strut_width_mm, obj_id);
            }
        }
        ShapeKind::Polygon {
            points,
            regular_info,
            ..
        } => {
            let mut corners: Vec<Vec2> = if let Some(info) = regular_info {
                info.compute_points()
                    .into_iter()
                    .map(|p| Vec2::from_array(p) * sq_mm)
                    .collect()
            } else {
                points
                    .iter()
                    .copied()
                    .map(|p| Vec2::from_array(p) * sq_mm)
                    .collect()
            };
            let reg_center = regular_info.as_ref().map(|i| Vec2::from_array(i.center) * sq_mm);
            emit_polygon_roof(
                out,
                &mut corners,
                reg_center,
                false,
                z_eave,
                z_apex,
                roof_h,
                wall_t,
                step_mm,
                wall_hm,
                eff_tex,
                wall_tile_mm,
                wall_relief_mm,
                door_zones,
                bottom_pin_holes,
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj,
                scene,
                obj_seed,
                obj_id,
                z_floor_offset,
                geometry_only,
            );
        }
        ShapeKind::StraightPolyline {
            points,
            closed: true,
        } => {
            let mut corners: Vec<Vec2> = points
                .iter()
                .copied()
                .map(|p| Vec2::from_array(p) * sq_mm)
                .collect();
            emit_polygon_roof(
                out,
                &mut corners,
                None,
                false,
                z_eave,
                z_apex,
                roof_h,
                wall_t,
                step_mm,
                wall_hm,
                eff_tex,
                wall_tile_mm,
                wall_relief_mm,
                door_zones,
                bottom_pin_holes,
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj,
                scene,
                obj_seed,
                obj_id,
                z_floor_offset,
                geometry_only,
            );
        }
        ShapeKind::Rectangle {
            min,
            max,
            rotation_rad,
        } => {
            let (c0, e_u, e_v, w_mm, d_mm) =
                rect_roof_frame_mm(*min, *max, *rotation_rad, obj.roof.orientation, sq_mm);
            let c1 = c0 + e_u * w_mm;
            let c2 = c1 + e_v * d_mm;
            let c3 = c0 + e_v * d_mm;
            let center = c0 + e_u * (0.5 * w_mm) + e_v * (0.5 * d_mm);
            let outer_corners = [c0, c1, c2, c3];
            let can_hollow_rect = w_mm > 2.0 * shell_t + 3.0 && d_mm > 2.0 * shell_t + 3.0;
            let q0 = c0 + e_u * shell_t + e_v * shell_t;
            let q1 = c1 - e_u * shell_t + e_v * shell_t;
            let q2 = c2 - e_u * shell_t - e_v * shell_t;
            let q3 = c3 + e_u * shell_t - e_v * shell_t;
            let inner_rect = [q0, q1, q2, q3];
            let win_by_edge = if has_windows {
                collect_roof_windows_by_edge(obj, &outer_corners, sq_mm)
            } else {
                Vec::new()
            };

            match obj.roof.rect_style {
                RectRoofStyle::Pyramidal => {
                    let min_run = 0.5 * w_mm.min(d_mm);
                    let max_run = 0.5 * w_mm.max(d_mm);
                    let hollow_heights = if can_hollow_rect {
                        roof_inner_heights_multi_slope(z_eave, roof_h, min_run, max_run, shell_t)
                    } else {
                        None
                    };

                    if has_windows {
                        if let Some((z_eave_in, z_apex_in)) = hollow_heights {
                            emit_polygon_roof_with_windows_impl(
                                out,
                                &outer_corners,
                                &inner_rect,
                                center,
                                z_eave,
                                z_apex,
                                z_eave_in,
                                z_apex_in,
                                sq_mm,
                                step_mm,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                bottom_pin_holes,
                                roof_hm,
                                roof_tile_mm,
                                roof_relief_mm,
                                roof_mat_id,
                                obj,
                                scene,
                                obj_id,
                                z_floor_offset,
                            );
                            if obj.roof.stone_struts {
                                let apex3 = Vec3::new(center.x, center.y, z_apex);
                                let struts: Vec<(Vec3, Vec3, Vec3)> = outer_corners
                                    .iter()
                                    .map(|&p| {
                                        let out2 = (p - center).normalize_or(Vec2::X);
                                        (
                                            Vec3::new(p.x, p.y, z_eave),
                                            apex3,
                                            Vec3::new(out2.x, out2.y, 1.0).normalize(),
                                        )
                                    })
                                    .collect();
                                emit_stone_strut_blocks(
                                    out,
                                    &struts,
                                    obj.roof.strut_width_mm,
                                    obj_seed,
                                    obj_id,
                                );
                                emit_apex_capstone(
                                    out,
                                    center,
                                    z_apex,
                                    obj.roof.strut_width_mm,
                                    obj_id,
                                );
                            }
                            return;
                        }
                    }

                    let max_hip = ((0.5 * w_mm).hypot(0.5 * d_mm)).hypot(roof_h);
                    let total_area = w_mm * (0.5 * d_mm).hypot(roof_h) + d_mm * (0.5 * w_mm).hypot(roof_h);
                    let outer_step = roof_effective_step_mm(step_mm, total_area, geometry_only);
                    let n_u = roof_edge_segs(w_mm, outer_step, 2, 2048);
                    let n_v = roof_edge_segs(d_mm, outer_step, 2, 2048);
                    let n_rows = roof_edge_segs(max_hip, outer_step, 4, 2048);
                    let edges = [
                        (c0, c1, n_u, z_eave, z_eave),
                        (c1, c2, n_v, z_eave, z_eave),
                        (c2, c3, n_u, z_eave, z_eave),
                        (c3, c0, n_v, z_eave, z_eave),
                    ];
                    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);

                    if let Some((z_eave_in, z_apex_in)) = hollow_heights {
                        let w_in = w_mm - 2.0 * shell_t;
                        let d_in = d_mm - 2.0 * shell_t;
                        let inner_step = step_mm.max(4.0);
                        let n_u_in = roof_edge_segs(w_in, inner_step, 2, 32);
                        let n_v_in = roof_edge_segs(d_in, inner_step, 2, 32);
                        let n_bases_in = [n_u_in, n_v_in, n_u_in, n_v_in];
                        let n_rows_in = roof_edge_segs(
                            (0.5 * w_in).hypot(0.5 * d_in).hypot(z_apex_in - z_eave_in),
                            inner_step,
                            4,
                            32,
                        );
                        let inner_edges = [
                            (q0, q1, n_u_in, z_eave_in, z_eave_in),
                            (q1, q2, n_v_in, z_eave_in, z_eave_in),
                            (q2, q3, n_u_in, z_eave_in, z_eave_in),
                            (q3, q0, n_v_in, z_eave_in, z_eave_in),
                        ];
                        let (inner_sl, inner_heights) =
                            build_explicit_subdivided_loop(&inner_edges);
                        let outer_bot: Vec<(Vec2, Vec2, usize)> =
                            edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                        let inner_bot: Vec<(Vec2, Vec2, usize)> =
                            inner_edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                        emit_hollow_roof_bottom_cap(
                            out,
                            &outer_bot,
                            &inner_bot,
                            bottom_pin_holes,
                            z_eave.min(z_eave_in),
                            obj_id,
                        );
                        emit_inner_wall_strip_with_heights(out, &inner_sl, &inner_heights, obj_id);
                        for i in 0..4 {
                            emit_triangular_roof_facet(
                                out,
                                inner_rect[(i + 1) % 4],
                                inner_rect[i],
                                center,
                                z_eave_in,
                                z_apex_in,
                                n_bases_in[i],
                                n_rows_in,
                                inner_step,
                                None,
                                roof_hm,
                                roof_tile_mm,
                                0.0,
                                0.0,
                                obj_id,
                            );
                        }
                    } else {
                        emit_convex_bottom_cap(out, center, &sl.pts, obj_id);
                    }

                    emit_wall_strip_with_heights(
                        out,
                        &sl,
                        0.0,
                        &local_heights,
                        z_eave,
                        z_eave,
                        wall_t,
                        step_mm,
                        wall_hm,
                        eff_tex,
                        wall_tile_mm,
                        wall_relief_mm,
                        door_zones,
                        obj_id,
                        z_floor_offset,
                    );

                    let n_bases = [n_u, n_v, n_u, n_v];
                    for i in 0..4 {
                        emit_triangular_roof_facet(
                            out,
                            outer_corners[i],
                            outer_corners[(i + 1) % 4],
                            center,
                            z_eave,
                            z_apex,
                            n_bases[i],
                            n_rows,
                            outer_step,
                            None,
                            roof_hm,
                            roof_tile_mm,
                            roof_relief_mm,
                            roof_mat_id,
                            obj_id,
                        );
                    }

                    if obj.roof.stone_struts {
                        let apex3 = Vec3::new(center.x, center.y, z_apex);
                        let struts: Vec<(Vec3, Vec3, Vec3)> = outer_corners
                            .iter()
                            .map(|&p| {
                                let out2 = (p - center).normalize_or(Vec2::X);
                                (
                                    Vec3::new(p.x, p.y, z_eave),
                                    apex3,
                                    Vec3::new(out2.x, out2.y, 1.0).normalize(),
                                )
                            })
                            .collect();
                        emit_stone_strut_blocks(
                            out,
                            &struts,
                            obj.roof.strut_width_mm,
                            obj_seed,
                            obj_id,
                        );
                        emit_apex_capstone(out, center, z_apex, obj.roof.strut_width_mm, obj_id);
                    }
                }
                RectRoofStyle::Gable => {
                    let m_w = c0 + e_v * (0.5 * d_mm);
                    let m_e = c1 + e_v * (0.5 * d_mm);
                    let hollow_heights = if can_hollow_rect {
                        roof_inner_heights_multi_slope(
                            z_eave,
                            roof_h,
                            0.5 * d_mm,
                            0.5 * d_mm,
                            shell_t,
                        )
                    } else {
                        None
                    };

                    if has_windows {
                        if let Some((z_eave_in, z_apex_in)) = hollow_heights {
                            let v_top = 0.5 * d_mm;
                            let c0_3 = Vec3::new(c0.x, c0.y, z_eave);
                            let c1_3 = Vec3::new(c1.x, c1.y, z_eave);
                            let c2_3 = Vec3::new(c2.x, c2.y, z_eave);
                            let c3_3 = Vec3::new(c3.x, c3.y, z_eave);
                            let r0_3 = Vec3::new(m_w.x, m_w.y, z_apex);
                            let r1_3 = Vec3::new(m_e.x, m_e.y, z_apex);
                            let rm_w = m_w + e_u * shell_t;
                            let rm_e = m_e - e_u * shell_t;
                            let q0_3 = Vec3::new(q0.x, q0.y, z_eave_in);
                            let q1_3 = Vec3::new(q1.x, q1.y, z_eave_in);
                            let q2_3 = Vec3::new(q2.x, q2.y, z_eave_in);
                            let q3_3 = Vec3::new(q3.x, q3.y, z_eave_in);
                            let rm0_3 = Vec3::new(rm_w.x, rm_w.y, z_apex_in);
                            let rm1_3 = Vec3::new(rm_e.x, rm_e.y, z_apex_in);
                            let mut outer_bot_edges = Vec::new();
                            let mut inner_bot_edges = Vec::new();

                            emit_sloped_roof_face_with_dormers(
                                out,
                                c0,
                                c1,
                                q0,
                                q1,
                                RoofSlopeShape::Quad {
                                    v_out_max: v_top,
                                    u_in_0: shell_t,
                                    u_in_1: w_mm - shell_t,
                                    v_in_max: v_top,
                                    top_out_l3: r0_3,
                                    top_out_r3: r1_3,
                                    top_in_l3: rm0_3,
                                    top_in_r3: rm1_3,
                                },
                                z_eave,
                                z_apex,
                                z_eave_in,
                                z_apex_in,
                                &win_by_edge[0],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                roof_hm,
                                roof_tile_mm,
                                roof_relief_mm,
                                roof_mat_id,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_roof_vertical_wall_with_windows(
                                out,
                                c1,
                                e_v,
                                -e_u,
                                shell_t,
                                &[(0.0, c1_3), (v_top, r1_3), (d_mm, c2_3)],
                                &[(shell_t, q1_3), (v_top, rm1_3), (d_mm - shell_t, q2_3)],
                                &win_by_edge[1],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_sloped_roof_face_with_dormers(
                                out,
                                c2,
                                c3,
                                q2,
                                q3,
                                RoofSlopeShape::Quad {
                                    v_out_max: v_top,
                                    u_in_0: shell_t,
                                    u_in_1: w_mm - shell_t,
                                    v_in_max: v_top,
                                    top_out_l3: r1_3,
                                    top_out_r3: r0_3,
                                    top_in_l3: rm1_3,
                                    top_in_r3: rm0_3,
                                },
                                z_eave,
                                z_apex,
                                z_eave_in,
                                z_apex_in,
                                &win_by_edge[2],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                roof_hm,
                                roof_tile_mm,
                                roof_relief_mm,
                                roof_mat_id,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_roof_vertical_wall_with_windows(
                                out,
                                c3,
                                -e_v,
                                e_u,
                                shell_t,
                                &[(0.0, c3_3), (v_top, r0_3), (d_mm, c0_3)],
                                &[(shell_t, q3_3), (v_top, rm0_3), (d_mm - shell_t, q0_3)],
                                &win_by_edge[3],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_hollow_roof_bottom_cap(
                                out,
                                &outer_bot_edges,
                                &inner_bot_edges,
                                bottom_pin_holes,
                                z_eave.min(z_eave_in),
                                obj_id,
                            );

                            if obj.roof.stone_struts {
                                let south_n = Vec3::new(-e_v.x, -e_v.y, 1.0).normalize();
                                let north_n = Vec3::new(e_v.x, e_v.y, 1.0).normalize();
                                let struts = [
                                    (r0_3, r1_3, Vec3::Z),
                                    (c0_3, r0_3, south_n),
                                    (c3_3, r0_3, north_n),
                                    (c1_3, r1_3, south_n),
                                    (c2_3, r1_3, north_n),
                                ];
                                emit_stone_strut_blocks(
                                    out,
                                    &struts,
                                    obj.roof.strut_width_mm,
                                    obj_seed,
                                    obj_id,
                                );
                            }
                            return;
                        }
                    }

                    let slope_len = (0.5 * d_mm).hypot(roof_h);
                    let outer_step = roof_effective_step_mm(
                        step_mm,
                        2.0 * w_mm * slope_len,
                        geometry_only,
                    );
                    let n_u = roof_edge_segs(w_mm, outer_step, 2, 2048);
                    let n_slope = roof_edge_segs(slope_len, outer_step, 4, 2048);

                    let edges = [
                        (c0, c1, n_u, z_eave, z_eave),
                        (c1, m_e, n_slope, z_eave, z_apex),
                        (m_e, c2, n_slope, z_apex, z_eave),
                        (c2, c3, n_u, z_eave, z_eave),
                        (c3, m_w, n_slope, z_eave, z_apex),
                        (m_w, c0, n_slope, z_apex, z_eave),
                    ];
                    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);

                    if let Some((z_eave_in, z_apex_in)) = hollow_heights {
                        let rm_w = m_w + e_u * shell_t;
                        let rm_e = m_e - e_u * shell_t;
                        let inner_step = step_mm.max(4.0);
                        let n_u_in = roof_edge_segs(w_mm - 2.0 * shell_t, inner_step, 2, 32);
                        let slope_len_in =
                            (0.5 * d_mm - shell_t).hypot(z_apex_in - z_eave_in);
                        let n_slope_in = roof_edge_segs(slope_len_in, inner_step, 4, 32);
                        let inner_edges = [
                            (q0, q1, n_u_in, z_eave_in, z_eave_in),
                            (q1, rm_e, n_slope_in, z_eave_in, z_apex_in),
                            (rm_e, q2, n_slope_in, z_apex_in, z_eave_in),
                            (q2, q3, n_u_in, z_eave_in, z_eave_in),
                            (q3, rm_w, n_slope_in, z_eave_in, z_apex_in),
                            (rm_w, q0, n_slope_in, z_apex_in, z_eave_in),
                        ];
                        let (inner_sl, inner_heights) =
                            build_explicit_subdivided_loop(&inner_edges);
                        let outer_bot: Vec<(Vec2, Vec2, usize)> =
                            edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                        let inner_bot: Vec<(Vec2, Vec2, usize)> =
                            inner_edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                        emit_hollow_roof_bottom_cap(
                            out,
                            &outer_bot,
                            &inner_bot,
                            bottom_pin_holes,
                            z_eave.min(z_eave_in),
                            obj_id,
                        );
                        emit_inner_wall_strip_with_heights(out, &inner_sl, &inner_heights, obj_id);

                        let q0_3 = Vec3::new(q0.x, q0.y, z_eave_in);
                        let q1_3 = Vec3::new(q1.x, q1.y, z_eave_in);
                        let q2_3 = Vec3::new(q2.x, q2.y, z_eave_in);
                        let q3_3 = Vec3::new(q3.x, q3.y, z_eave_in);
                        let rm0_3 = Vec3::new(rm_w.x, rm_w.y, z_apex_in);
                        let rm1_3 = Vec3::new(rm_e.x, rm_e.y, z_apex_in);
                        emit_roof_quad_facet(
                            out, q1_3, q0_3, rm0_3, rm1_3, n_u_in, n_slope_in, roof_hm,
                            roof_tile_mm, 0.0, 0.0, obj_id,
                        );
                        emit_roof_quad_facet(
                            out, q3_3, q2_3, rm1_3, rm0_3, n_u_in, n_slope_in, roof_hm,
                            roof_tile_mm, 0.0, 0.0, obj_id,
                        );
                    } else {
                        emit_convex_bottom_cap(out, center, &sl.pts, obj_id);
                    }

                    emit_wall_strip_with_heights(
                        out,
                        &sl,
                        0.0,
                        &local_heights,
                        z_apex,
                        z_apex,
                        wall_t,
                        step_mm,
                        wall_hm,
                        eff_tex,
                        wall_tile_mm,
                        wall_relief_mm,
                        door_zones,
                        obj_id,
                        z_floor_offset,
                    );

                    let c0_3 = Vec3::new(c0.x, c0.y, z_eave);
                    let c1_3 = Vec3::new(c1.x, c1.y, z_eave);
                    let c2_3 = Vec3::new(c2.x, c2.y, z_eave);
                    let c3_3 = Vec3::new(c3.x, c3.y, z_eave);
                    let r0_3 = Vec3::new(m_w.x, m_w.y, z_apex);
                    let r1_3 = Vec3::new(m_e.x, m_e.y, z_apex);

                    emit_roof_quad_facet(
                        out, c0_3, c1_3, r1_3, r0_3, n_u, n_slope, roof_hm, roof_tile_mm,
                        roof_relief_mm, roof_mat_id, obj_id,
                    );
                    emit_roof_quad_facet(
                        out, c2_3, c3_3, r0_3, r1_3, n_u, n_slope, roof_hm, roof_tile_mm,
                        roof_relief_mm, roof_mat_id, obj_id,
                    );

                    if obj.roof.stone_struts {
                        let south_n = Vec3::new(-e_v.x, -e_v.y, 1.0).normalize();
                        let north_n = Vec3::new(e_v.x, e_v.y, 1.0).normalize();
                        let struts = [
                            (r0_3, r1_3, Vec3::Z),
                            (c0_3, r0_3, south_n),
                            (c3_3, r0_3, north_n),
                            (c1_3, r1_3, south_n),
                            (c2_3, r1_3, north_n),
                        ];
                        emit_stone_strut_blocks(
                            out,
                            &struts,
                            obj.roof.strut_width_mm,
                            obj_seed,
                            obj_id,
                        );
                    }
                }
                RectRoofStyle::Gambrel => {
                    let z_knee = z_eave + 0.66 * roof_h;
                    let k0_s = c0 + e_v * (0.22 * d_mm);
                    let k1_s = c1 + e_v * (0.22 * d_mm);
                    let k0_n = c0 + e_v * (0.78 * d_mm);
                    let k1_n = c1 + e_v * (0.78 * d_mm);
                    let m_w = c0 + e_v * (0.50 * d_mm);
                    let m_e = c1 + e_v * (0.50 * d_mm);
                    let hollow_prof = if can_hollow_rect {
                        gambrel_inner_profile(d_mm, z_eave, z_knee, z_apex, shell_t)
                    } else {
                        None
                    };

                    if has_windows {
                        if let Some((v_knee_in, z_eave_in, z_knee_in, z_apex_in)) = hollow_prof {
                            let mut outer_bot_edges = Vec::new();
                            let mut inner_bot_edges = Vec::new();
                            let roof_dense = if roof_relief_mm > 0.01 {
                                Some(step_mm)
                            } else {
                                None
                            };
                            let c0_3 = Vec3::new(c0.x, c0.y, z_eave);
                            let c1_3 = Vec3::new(c1.x, c1.y, z_eave);
                            let c2_3 = Vec3::new(c2.x, c2.y, z_eave);
                            let c3_3 = Vec3::new(c3.x, c3.y, z_eave);
                            let ks0_3 = Vec3::new(k0_s.x, k0_s.y, z_knee);
                            let ks1_3 = Vec3::new(k1_s.x, k1_s.y, z_knee);
                            let kn0_3 = Vec3::new(k0_n.x, k0_n.y, z_knee);
                            let kn1_3 = Vec3::new(k1_n.x, k1_n.y, z_knee);
                            let r0_3 = Vec3::new(m_w.x, m_w.y, z_apex);
                            let r1_3 = Vec3::new(m_e.x, m_e.y, z_apex);
                            let ki0_s = c0 + e_u * shell_t + e_v * v_knee_in;
                            let ki1_s = c1 - e_u * shell_t + e_v * v_knee_in;
                            let ki0_n = c0 + e_u * shell_t + e_v * (d_mm - v_knee_in);
                            let ki1_n = c1 - e_u * shell_t + e_v * (d_mm - v_knee_in);
                            let rm_w = m_w + e_u * shell_t;
                            let rm_e = m_e - e_u * shell_t;
                            let qi0_3 = Vec3::new(q0.x, q0.y, z_eave_in);
                            let qi1_3 = Vec3::new(q1.x, q1.y, z_eave_in);
                            let qi2_3 = Vec3::new(q2.x, q2.y, z_eave_in);
                            let qi3_3 = Vec3::new(q3.x, q3.y, z_eave_in);
                            let kis0_3 = Vec3::new(ki0_s.x, ki0_s.y, z_knee_in);
                            let kis1_3 = Vec3::new(ki1_s.x, ki1_s.y, z_knee_in);
                            let kin0_3 = Vec3::new(ki0_n.x, ki0_n.y, z_knee_in);
                            let kin1_3 = Vec3::new(ki1_n.x, ki1_n.y, z_knee_in);
                            let rm0_3 = Vec3::new(rm_w.x, rm_w.y, z_apex_in);
                            let rm1_3 = Vec3::new(rm_e.x, rm_e.y, z_apex_in);

                            emit_sloped_roof_face_with_dormers(
                                out,
                                c0,
                                c1,
                                q0,
                                q1,
                                RoofSlopeShape::Quad {
                                    v_out_max: 0.22 * d_mm,
                                    u_in_0: shell_t,
                                    u_in_1: w_mm - shell_t,
                                    v_in_max: v_knee_in,
                                    top_out_l3: ks0_3,
                                    top_out_r3: ks1_3,
                                    top_in_l3: kis0_3,
                                    top_in_r3: kis1_3,
                                },
                                z_eave,
                                z_knee,
                                z_eave_in,
                                z_knee_in,
                                &win_by_edge[0],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                roof_hm,
                                roof_tile_mm,
                                roof_relief_mm,
                                roof_mat_id,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_roof_vertical_wall_with_windows(
                                out,
                                c1,
                                e_v,
                                -e_u,
                                shell_t,
                                &[
                                    (0.0, c1_3),
                                    (0.22 * d_mm, ks1_3),
                                    (0.50 * d_mm, r1_3),
                                    (0.78 * d_mm, kn1_3),
                                    (d_mm, c2_3),
                                ],
                                &[
                                    (shell_t, qi1_3),
                                    (v_knee_in, kis1_3),
                                    (0.50 * d_mm, rm1_3),
                                    (d_mm - v_knee_in, kin1_3),
                                    (d_mm - shell_t, qi2_3),
                                ],
                                &win_by_edge[1],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_sloped_roof_face_with_dormers(
                                out,
                                c2,
                                c3,
                                q2,
                                q3,
                                RoofSlopeShape::Quad {
                                    v_out_max: 0.22 * d_mm,
                                    u_in_0: shell_t,
                                    u_in_1: w_mm - shell_t,
                                    v_in_max: v_knee_in,
                                    top_out_l3: kn1_3,
                                    top_out_r3: kn0_3,
                                    top_in_l3: kin1_3,
                                    top_in_r3: kin0_3,
                                },
                                z_eave,
                                z_knee,
                                z_eave_in,
                                z_knee_in,
                                &win_by_edge[2],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                roof_hm,
                                roof_tile_mm,
                                roof_relief_mm,
                                roof_mat_id,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_roof_vertical_wall_with_windows(
                                out,
                                c3,
                                -e_v,
                                e_u,
                                shell_t,
                                &[
                                    (0.0, c3_3),
                                    (0.22 * d_mm, kn0_3),
                                    (0.50 * d_mm, r0_3),
                                    (0.78 * d_mm, ks0_3),
                                    (d_mm, c0_3),
                                ],
                                &[
                                    (shell_t, qi3_3),
                                    (v_knee_in, kin0_3),
                                    (0.50 * d_mm, rm0_3),
                                    (d_mm - v_knee_in, kis0_3),
                                    (d_mm - shell_t, qi0_3),
                                ],
                                &win_by_edge[3],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_hollow_roof_bottom_cap(
                                out,
                                &outer_bot_edges,
                                &inner_bot_edges,
                                bottom_pin_holes,
                                z_eave.min(z_eave_in),
                                obj_id,
                            );

                            // Upper gambrel roof slopes (outer & inner) sharing canonical knee & ridge seams
                            let emit_upper_quad = |out: &mut WallMesh,
                                                   p0: Vec3,
                                                   p1: Vec3,
                                                   p2: Vec3,
                                                   p3: Vec3,
                                                   dense: Option<f32>,
                                                   mat: f32| {
                                let u_dir3 = (p1 - p0).normalize_or(Vec3::X);
                                let v_vec = p3 - p0;
                                let u_len = p0.distance(p1).max(0.5);
                                let v_len = v_vec.dot(v_vec.normalize_or(Vec3::Y)).max(0.5);
                                let v_dir3 = v_vec / v_len;
                                let lift_q = |p: Vec2| p0 + u_dir3 * p.x + v_dir3 * p.y;
                                let n_f = (p1 - p0).cross(p3 - p0).normalize_or(Vec3::Z);
                                let pts2 = [
                                    Vec2::new(0.0, 0.0),
                                    Vec2::new(u_len, 0.0),
                                    Vec2::new(u_len, v_len),
                                    Vec2::new(0.0, v_len),
                                ];
                                let pts3 = [p0, p1, p2, p3];
                                let edges: Vec<(Vec2, Vec2, Vec3, Vec3, usize)> = (0..4)
                                    .map(|k| {
                                        (
                                            pts2[k],
                                            pts2[(k + 1) % 4],
                                            pts3[k],
                                            pts3[(k + 1) % 4],
                                            canonical_seam_segs(pts3[k], pts3[(k + 1) % 4], step_mm),
                                        )
                                    })
                                    .collect();
                                emit_planar_panel_3d(
                                    out,
                                    &edges,
                                    &[],
                                    lift_q,
                                    n_f,
                                    dense,
                                    |p2, _, min_d| {
                                        if let Some(cs) = dense {
                                            eval_roof_panel_disp(
                                                p2.x,
                                                p2.y,
                                                min_d,
                                                roof_hm,
                                                roof_tile_mm,
                                                roof_relief_mm,
                                                cs,
                                            )
                                        } else {
                                            0.0
                                        }
                                    },
                                    mat,
                                    obj_id,
                                );
                            };

                            emit_upper_quad(out, ks0_3, ks1_3, r1_3, r0_3, roof_dense, roof_mat_id);
                            emit_upper_quad(out, kn1_3, kn0_3, r0_3, r1_3, roof_dense, roof_mat_id);
                            emit_upper_quad(out, kis1_3, kis0_3, rm0_3, rm1_3, None, 0.0);
                            emit_upper_quad(out, kin0_3, kin1_3, rm1_3, rm0_3, None, 0.0);

                            if obj.roof.stone_struts {
                                let south_n = Vec3::new(-e_v.x, -e_v.y, 1.0).normalize();
                                let north_n = Vec3::new(e_v.x, e_v.y, 1.0).normalize();
                                let struts = [
                                    (r0_3, r1_3, Vec3::Z),
                                    (ks0_3, ks1_3, south_n),
                                    (kn0_3, kn1_3, north_n),
                                    (c0_3, ks0_3, south_n),
                                    (ks0_3, r0_3, south_n),
                                    (c1_3, ks1_3, south_n),
                                    (ks1_3, r1_3, south_n),
                                    (c3_3, kn0_3, north_n),
                                    (kn0_3, r0_3, north_n),
                                    (c2_3, kn1_3, north_n),
                                    (kn1_3, r1_3, north_n),
                                ];
                                emit_stone_strut_blocks(
                                    out,
                                    &struts,
                                    obj.roof.strut_width_mm,
                                    obj_seed,
                                    obj_id,
                                );
                            }
                            return;
                        }
                    }

                    let low_len = (0.22 * d_mm).hypot(0.66 * roof_h);
                    let up_len = (0.28 * d_mm).hypot(0.34 * roof_h);
                    let outer_step = roof_effective_step_mm(
                        step_mm,
                        2.0 * w_mm * (low_len + up_len),
                        geometry_only,
                    );
                    let n_u = roof_edge_segs(w_mm, outer_step, 2, 2048);
                    let n_low = roof_edge_segs(low_len, outer_step, 2, 2048);
                    let n_up = roof_edge_segs(up_len, outer_step, 2, 2048);

                    let edges = [
                        (c0, c1, n_u, z_eave, z_eave),
                        (c1, k1_s, n_low, z_eave, z_knee),
                        (k1_s, m_e, n_up, z_knee, z_apex),
                        (m_e, k1_n, n_up, z_apex, z_knee),
                        (k1_n, c2, n_low, z_knee, z_eave),
                        (c2, c3, n_u, z_eave, z_eave),
                        (c3, k0_n, n_low, z_eave, z_knee),
                        (k0_n, m_w, n_up, z_knee, z_apex),
                        (m_w, k0_s, n_up, z_apex, z_knee),
                        (k0_s, c0, n_low, z_knee, z_eave),
                    ];
                    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);

                    if let Some((v_knee_in, z_eave_in, z_knee_in, z_apex_in)) = hollow_prof {
                        let ki0_s = c0 + e_u * shell_t + e_v * v_knee_in;
                        let ki1_s = c1 - e_u * shell_t + e_v * v_knee_in;
                        let ki0_n = c0 + e_u * shell_t + e_v * (d_mm - v_knee_in);
                        let ki1_n = c1 - e_u * shell_t + e_v * (d_mm - v_knee_in);
                        let rm_w = m_w + e_u * shell_t;
                        let rm_e = m_e - e_u * shell_t;

                        let inner_step = step_mm.max(4.0);
                        let n_u_in = roof_edge_segs(w_mm - 2.0 * shell_t, inner_step, 2, 32);
                        let low_in_len = (v_knee_in - shell_t).hypot(z_knee_in - z_eave_in);
                        let up_in_len = (0.50 * d_mm - v_knee_in).hypot(z_apex_in - z_knee_in);
                        let n_low_in = roof_edge_segs(low_in_len, inner_step, 2, 32);
                        let n_up_in = roof_edge_segs(up_in_len, inner_step, 2, 32);

                        let inner_edges = [
                            (q0, q1, n_u_in, z_eave_in, z_eave_in),
                            (q1, ki1_s, n_low_in, z_eave_in, z_knee_in),
                            (ki1_s, rm_e, n_up_in, z_knee_in, z_apex_in),
                            (rm_e, ki1_n, n_up_in, z_apex_in, z_knee_in),
                            (ki1_n, q2, n_low_in, z_knee_in, z_eave_in),
                            (q2, q3, n_u_in, z_eave_in, z_eave_in),
                            (q3, ki0_n, n_low_in, z_eave_in, z_knee_in),
                            (ki0_n, rm_w, n_up_in, z_knee_in, z_apex_in),
                            (rm_w, ki0_s, n_up_in, z_apex_in, z_knee_in),
                            (ki0_s, q0, n_low_in, z_knee_in, z_eave_in),
                        ];
                        let (inner_sl, inner_heights) =
                            build_explicit_subdivided_loop(&inner_edges);
                        let outer_bot: Vec<(Vec2, Vec2, usize)> =
                            edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                        let inner_bot: Vec<(Vec2, Vec2, usize)> =
                            inner_edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                        emit_hollow_roof_bottom_cap(
                            out,
                            &outer_bot,
                            &inner_bot,
                            bottom_pin_holes,
                            z_eave.min(z_eave_in),
                            obj_id,
                        );
                        emit_inner_wall_strip_with_heights(out, &inner_sl, &inner_heights, obj_id);

                        let qi0_3 = Vec3::new(q0.x, q0.y, z_eave_in);
                        let qi1_3 = Vec3::new(q1.x, q1.y, z_eave_in);
                        let qi2_3 = Vec3::new(q2.x, q2.y, z_eave_in);
                        let qi3_3 = Vec3::new(q3.x, q3.y, z_eave_in);
                        let kis0_3 = Vec3::new(ki0_s.x, ki0_s.y, z_knee_in);
                        let kis1_3 = Vec3::new(ki1_s.x, ki1_s.y, z_knee_in);
                        let kin0_3 = Vec3::new(ki0_n.x, ki0_n.y, z_knee_in);
                        let kin1_3 = Vec3::new(ki1_n.x, ki1_n.y, z_knee_in);
                        let rm0_3 = Vec3::new(rm_w.x, rm_w.y, z_apex_in);
                        let rm1_3 = Vec3::new(rm_e.x, rm_e.y, z_apex_in);

                        emit_roof_quad_facet(
                            out, qi1_3, qi0_3, kis0_3, kis1_3, n_u_in, n_low_in, roof_hm,
                            roof_tile_mm, 0.0, 0.0, obj_id,
                        );
                        emit_roof_quad_facet(
                            out, kis1_3, kis0_3, rm0_3, rm1_3, n_u_in, n_up_in, roof_hm,
                            roof_tile_mm, 0.0, 0.0, obj_id,
                        );
                        emit_roof_quad_facet(
                            out, qi3_3, qi2_3, kin1_3, kin0_3, n_u_in, n_low_in, roof_hm,
                            roof_tile_mm, 0.0, 0.0, obj_id,
                        );
                        emit_roof_quad_facet(
                            out, kin0_3, kin1_3, rm1_3, rm0_3, n_u_in, n_up_in, roof_hm,
                            roof_tile_mm, 0.0, 0.0, obj_id,
                        );
                    } else {
                        emit_convex_bottom_cap(out, center, &sl.pts, obj_id);
                    }

                    emit_wall_strip_with_heights(
                        out,
                        &sl,
                        0.0,
                        &local_heights,
                        z_apex,
                        z_apex,
                        wall_t,
                        step_mm,
                        wall_hm,
                        eff_tex,
                        wall_tile_mm,
                        wall_relief_mm,
                        door_zones,
                        obj_id,
                        z_floor_offset,
                    );

                    let c0_3 = Vec3::new(c0.x, c0.y, z_eave);
                    let c1_3 = Vec3::new(c1.x, c1.y, z_eave);
                    let c2_3 = Vec3::new(c2.x, c2.y, z_eave);
                    let c3_3 = Vec3::new(c3.x, c3.y, z_eave);
                    let ks0_3 = Vec3::new(k0_s.x, k0_s.y, z_knee);
                    let ks1_3 = Vec3::new(k1_s.x, k1_s.y, z_knee);
                    let kn0_3 = Vec3::new(k0_n.x, k0_n.y, z_knee);
                    let kn1_3 = Vec3::new(k1_n.x, k1_n.y, z_knee);
                    let r0_3 = Vec3::new(m_w.x, m_w.y, z_apex);
                    let r1_3 = Vec3::new(m_e.x, m_e.y, z_apex);

                    emit_roof_quad_facet(
                        out, c0_3, c1_3, ks1_3, ks0_3, n_u, n_low, roof_hm, roof_tile_mm,
                        roof_relief_mm, roof_mat_id, obj_id,
                    );
                    emit_roof_quad_facet(
                        out, ks0_3, ks1_3, r1_3, r0_3, n_u, n_up, roof_hm, roof_tile_mm,
                        roof_relief_mm, roof_mat_id, obj_id,
                    );
                    emit_roof_quad_facet(
                        out, c2_3, c3_3, kn0_3, kn1_3, n_u, n_low, roof_hm, roof_tile_mm,
                        roof_relief_mm, roof_mat_id, obj_id,
                    );
                    emit_roof_quad_facet(
                        out, kn1_3, kn0_3, r0_3, r1_3, n_u, n_up, roof_hm, roof_tile_mm,
                        roof_relief_mm, roof_mat_id, obj_id,
                    );

                    if obj.roof.stone_struts {
                        let south_n = Vec3::new(-e_v.x, -e_v.y, 1.0).normalize();
                        let north_n = Vec3::new(e_v.x, e_v.y, 1.0).normalize();
                        let struts = [
                            (r0_3, r1_3, Vec3::Z),
                            (ks0_3, ks1_3, south_n),
                            (kn0_3, kn1_3, north_n),
                            (c0_3, ks0_3, south_n),
                            (ks0_3, r0_3, south_n),
                            (c1_3, ks1_3, south_n),
                            (ks1_3, r1_3, south_n),
                            (c3_3, kn0_3, north_n),
                            (kn0_3, r0_3, north_n),
                            (c2_3, kn1_3, north_n),
                            (kn1_3, r1_3, north_n),
                        ];
                        emit_stone_strut_blocks(
                            out,
                            &struts,
                            obj.roof.strut_width_mm,
                            obj_seed,
                            obj_id,
                        );
                    }
                }
                RectRoofStyle::Shed => {
                    let hollow_heights = if can_hollow_rect {
                        shed_inner_heights(d_mm, z_eave, z_apex, shell_t)
                    } else {
                        None
                    };

                    if has_windows {
                        if let Some((z_low_in, z_high_in)) = hollow_heights {
                            let c0_3 = Vec3::new(c0.x, c0.y, z_eave);
                            let c1_3 = Vec3::new(c1.x, c1.y, z_eave);
                            let c2_3 = Vec3::new(c2.x, c2.y, z_apex);
                            let c3_3 = Vec3::new(c3.x, c3.y, z_apex);
                            let q0_3 = Vec3::new(q0.x, q0.y, z_low_in);
                            let q1_3 = Vec3::new(q1.x, q1.y, z_low_in);
                            let q2_3 = Vec3::new(q2.x, q2.y, z_high_in);
                            let q3_3 = Vec3::new(q3.x, q3.y, z_high_in);
                            let mut outer_bot_edges = Vec::new();
                            let mut inner_bot_edges = Vec::new();

                            emit_sloped_roof_face_with_dormers(
                                out,
                                c0,
                                c1,
                                q0,
                                q1,
                                RoofSlopeShape::Quad {
                                    v_out_max: d_mm,
                                    u_in_0: shell_t,
                                    u_in_1: w_mm - shell_t,
                                    v_in_max: d_mm - shell_t,
                                    top_out_l3: c3_3,
                                    top_out_r3: c2_3,
                                    top_in_l3: q3_3,
                                    top_in_r3: q2_3,
                                },
                                z_eave,
                                z_apex,
                                z_low_in,
                                z_high_in,
                                &win_by_edge[0],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                roof_hm,
                                roof_tile_mm,
                                roof_relief_mm,
                                roof_mat_id,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_roof_vertical_wall_with_windows(
                                out,
                                c1,
                                e_v,
                                -e_u,
                                shell_t,
                                &[(0.0, c1_3), (d_mm, c2_3)],
                                &[(shell_t, q1_3), (d_mm - shell_t, q2_3)],
                                &win_by_edge[1],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_roof_vertical_wall_with_windows(
                                out,
                                c2,
                                -e_u,
                                -e_v,
                                shell_t,
                                &[(0.0, c2_3), (w_mm, c3_3)],
                                &[(shell_t, q2_3), (w_mm - shell_t, q3_3)],
                                &win_by_edge[2],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_roof_vertical_wall_with_windows(
                                out,
                                c3,
                                -e_v,
                                e_u,
                                shell_t,
                                &[(0.0, c3_3), (d_mm, c0_3)],
                                &[(shell_t, q3_3), (d_mm - shell_t, q0_3)],
                                &win_by_edge[3],
                                step_mm,
                                scene,
                                obj,
                                wall_hm,
                                eff_tex,
                                wall_tile_mm,
                                wall_relief_mm,
                                door_zones,
                                obj_id,
                                z_floor_offset,
                                &mut outer_bot_edges,
                                &mut inner_bot_edges,
                            );
                            emit_hollow_roof_bottom_cap(
                                out,
                                &outer_bot_edges,
                                &inner_bot_edges,
                                bottom_pin_holes,
                                z_eave.min(z_low_in),
                                obj_id,
                            );

                            if obj.roof.stone_struts {
                                let up_slope =
                                    Vec3::new(-e_v.x * roof_h, -e_v.y * roof_h, d_mm).normalize();
                                let struts = [
                                    (c3_3, c2_3, Vec3::Z),
                                    (c0_3, c3_3, up_slope),
                                    (c1_3, c2_3, up_slope),
                                ];
                                emit_stone_strut_blocks(
                                    out,
                                    &struts,
                                    obj.roof.strut_width_mm,
                                    obj_seed,
                                    obj_id,
                                );
                            }
                            return;
                        }
                    }

                    let slope_len = d_mm.hypot(roof_h);
                    let outer_step =
                        roof_effective_step_mm(step_mm, w_mm * slope_len, geometry_only);
                    let n_u = roof_edge_segs(w_mm, outer_step, 2, 2048);
                    let n_v = roof_edge_segs(slope_len, outer_step, 4, 2048);

                    let edges = [
                        (c0, c1, n_u, z_eave, z_eave),
                        (c1, c2, n_v, z_eave, z_apex),
                        (c2, c3, n_u, z_apex, z_apex),
                        (c3, c0, n_v, z_apex, z_eave),
                    ];
                    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);

                    if let Some((z_low_in, z_high_in)) = hollow_heights {
                        let inner_step = step_mm.max(4.0);
                        let n_u_in = roof_edge_segs(w_mm - 2.0 * shell_t, inner_step, 2, 32);
                        let n_v_in = roof_edge_segs(
                            (d_mm - 2.0 * shell_t).hypot(z_high_in - z_low_in),
                            inner_step,
                            4,
                            32,
                        );
                        let inner_edges = [
                            (q0, q1, n_u_in, z_low_in, z_low_in),
                            (q1, q2, n_v_in, z_low_in, z_high_in),
                            (q2, q3, n_u_in, z_high_in, z_high_in),
                            (q3, q0, n_v_in, z_high_in, z_low_in),
                        ];
                        let (inner_sl, inner_heights) =
                            build_explicit_subdivided_loop(&inner_edges);
                        let outer_bot: Vec<(Vec2, Vec2, usize)> =
                            edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                        let inner_bot: Vec<(Vec2, Vec2, usize)> =
                            inner_edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
                        emit_hollow_roof_bottom_cap(
                            out,
                            &outer_bot,
                            &inner_bot,
                            bottom_pin_holes,
                            z_eave.min(z_low_in),
                            obj_id,
                        );
                        emit_inner_wall_strip_with_heights(out, &inner_sl, &inner_heights, obj_id);

                        let q0_3 = Vec3::new(q0.x, q0.y, z_low_in);
                        let q1_3 = Vec3::new(q1.x, q1.y, z_low_in);
                        let q2_3 = Vec3::new(q2.x, q2.y, z_high_in);
                        let q3_3 = Vec3::new(q3.x, q3.y, z_high_in);
                        emit_roof_quad_facet(
                            out, q1_3, q0_3, q3_3, q2_3, n_u_in, n_v_in, roof_hm, roof_tile_mm,
                            0.0, 0.0, obj_id,
                        );
                    } else {
                        emit_convex_bottom_cap(out, center, &sl.pts, obj_id);
                    }

                    emit_wall_strip_with_heights(
                        out,
                        &sl,
                        0.0,
                        &local_heights,
                        z_apex,
                        z_apex,
                        wall_t,
                        step_mm,
                        wall_hm,
                        eff_tex,
                        wall_tile_mm,
                        wall_relief_mm,
                        door_zones,
                        obj_id,
                        z_floor_offset,
                    );

                    let c0_3 = Vec3::new(c0.x, c0.y, z_eave);
                    let c1_3 = Vec3::new(c1.x, c1.y, z_eave);
                    let c2_3 = Vec3::new(c2.x, c2.y, z_apex);
                    let c3_3 = Vec3::new(c3.x, c3.y, z_apex);
                    emit_roof_quad_facet(
                        out, c0_3, c1_3, c2_3, c3_3, n_u, n_v, roof_hm, roof_tile_mm,
                        roof_relief_mm, roof_mat_id, obj_id,
                    );

                    if obj.roof.stone_struts {
                        let up_slope = Vec3::new(-e_v.x * roof_h, -e_v.y * roof_h, d_mm).normalize();
                        let struts = [
                            (c3_3, c2_3, Vec3::Z),
                            (c0_3, c3_3, up_slope),
                            (c1_3, c2_3, up_slope),
                        ];
                        emit_stone_strut_blocks(
                            out,
                            &struts,
                            obj.roof.strut_width_mm,
                            obj_seed,
                            obj_id,
                        );
                    }
                }
            }
        }
        ShapeKind::FreehandSquiggle { closed: true, .. } => {
            let (mut corners, _, _) = shape_centerline_points_mm(&obj.kind, sq_mm);
            untangle_self_intersections(&mut corners);
            corners = clean_consecutive_dups(&corners, true, 0.35);
            emit_polygon_roof(
                out,
                &mut corners,
                None,
                true,
                z_eave,
                z_apex,
                roof_h,
                wall_t,
                step_mm,
                wall_hm,
                eff_tex,
                wall_tile_mm,
                wall_relief_mm,
                door_zones,
                bottom_pin_holes,
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj,
                scene,
                obj_seed,
                obj_id,
                z_floor_offset,
                geometry_only,
            );
        }
        ShapeKind::StraightPolyline { closed: false, .. }
        | ShapeKind::FreehandSquiggle { closed: false, .. } => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_polygon_roof(
    out: &mut WallMesh,
    corners: &mut Vec<Vec2>,
    explicit_apex_2d: Option<Vec2>,
    smooth_organic: bool,
    z_eave: f32,
    z_apex: f32,
    roof_h: f32,
    wall_t: f32,
    step_mm: f32,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    wall_tile_mm: f32,
    wall_relief_mm: f32,
    door_zones: &[DoorExclusionZone],
    bottom_pin_holes: &[ResolvedPinHole],
    roof_hm: &Heightmap,
    roof_tile_mm: f32,
    roof_relief_mm: f32,
    roof_mat_id: f32,
    obj: &VectorObject,
    scene: &SceneConfig,
    obj_seed: u32,
    obj_id: f32,
    z_floor_offset: f32,
    geometry_only: bool,
) {
    if corners.len() < 3 || signed_area(corners).abs() < 1.0 {
        return;
    }
    ensure_ccw(corners);
    let apex_2d = explicit_apex_2d.unwrap_or_else(|| compute_polygon_apex_2d(corners));
    if obj.roof.poly_style == PolyRoofStyle::Dome {
        emit_dome_roof_body(
            out,
            corners,
            apex_2d,
            smooth_organic,
            None,
            z_eave,
            roof_h,
            wall_t,
            step_mm,
            wall_hm,
            eff_tex,
            wall_tile_mm,
            wall_relief_mm,
            door_zones,
            bottom_pin_holes,
            roof_hm,
            roof_tile_mm,
            roof_relief_mm,
            roof_mat_id,
            obj,
            scene,
            obj_seed,
            obj_id,
            z_floor_offset,
            geometry_only,
        );
        return;
    }
    let shell_t = obj.roof.wall_thickness_mm.clamp(1.2, 12.0);
    let sq_mm = scene.grid.square_size_mm().max(1.0);

    if !obj.windows.is_empty() {
        if smooth_organic {
            *corners = prepare_freehand_roof_corners_with_windows(
                corners.clone(),
                apex_2d,
                obj,
                sq_mm,
                shell_t,
            );
        }
        let min_run = min_dist_to_loop(apex_2d, corners);
        let max_run = corners.iter().map(|p| apex_2d.distance(*p)).fold(min_run, f32::max);
        if let (Some(inner_corners), Some((z_eave_in, z_apex_in))) = (
            compute_roof_inner_loop(corners, apex_2d, shell_t),
            roof_inner_heights_multi_slope(z_eave, roof_h, min_run, max_run, shell_t),
        ) {
            if inner_corners.len() == corners.len() {
                emit_polygon_roof_with_windows_impl(
                    out,
                    corners,
                    &inner_corners,
                    apex_2d,
                    z_eave,
                    z_apex,
                    z_eave_in,
                    z_apex_in,
                    sq_mm,
                    step_mm,
                    wall_hm,
                    eff_tex,
                    wall_tile_mm,
                    wall_relief_mm,
                    door_zones,
                    bottom_pin_holes,
                    roof_hm,
                    roof_tile_mm,
                    roof_relief_mm,
                    roof_mat_id,
                    obj,
                    scene,
                    obj_id,
                    z_floor_offset,
                );
                if obj.roof.stone_struts {
                    let apex3 = Vec3::new(apex_2d.x, apex_2d.y, z_apex);
                    if smooth_organic {
                        let n_struts = obj.roof.circle_strut_count.clamp(4, 16) as usize;
                        let rim_pts = sample_closed_loop_evenly(corners, n_struts);
                        let struts: Vec<(Vec3, Vec3, Vec3)> = rim_pts
                            .into_iter()
                            .map(|p| {
                                let delta = p - apex_2d;
                                let dist = delta.length().max(0.5);
                                let dir2 = delta / dist;
                                let n_out = Vec3::new(dir2.x * roof_h, dir2.y * roof_h, dist).normalize();
                                (Vec3::new(p.x, p.y, z_eave), apex3, n_out)
                            })
                            .collect();
                        emit_stone_strut_blocks(out, &struts, obj.roof.strut_width_mm, obj_seed, obj_id);
                    } else {
                        let struts: Vec<(Vec3, Vec3, Vec3)> = corners
                            .iter()
                            .map(|&p| {
                                let out2 = (p - apex_2d).normalize_or(Vec2::X);
                                let hint = Vec3::new(out2.x, out2.y, 1.0).normalize();
                                (Vec3::new(p.x, p.y, z_eave), apex3, hint)
                            })
                            .collect();
                        emit_stone_strut_blocks(out, &struts, obj.roof.strut_width_mm, obj_seed, obj_id);
                    }
                    emit_apex_capstone(out, apex_2d, z_apex, obj.roof.strut_width_mm, obj_id);
                }
                return;
            }
        }
    }

    let nc = corners.len();
    let mut cum = 0.0_f32;
    let mut max_slope_len = 2.0_f32;
    let mut perim_s = Vec::with_capacity(nc + 1);
    perim_s.push(0.0_f32);
    for i in 0..nc {
        let a = corners[i];
        let b = corners[(i + 1) % nc];
        cum += a.distance(b);
        perim_s.push(cum);
        let r_dist = a.distance(apex_2d);
        max_slope_len = max_slope_len.max(r_dist.hypot(roof_h));
    }
    let total_outer_area = 0.5 * cum * max_slope_len;
    let outer_step = roof_effective_step_mm(step_mm, total_outer_area, geometry_only);

    let mut edges = Vec::with_capacity(nc);
    let mut n_bases = Vec::with_capacity(nc);
    let min_seg = if smooth_organic { 1 } else { 2 };
    for i in 0..nc {
        let a = corners[i];
        let b = corners[(i + 1) % nc];
        let edge_len = a.distance(b);
        let n_b = roof_edge_segs(edge_len, outer_step, min_seg, 2048);
        n_bases.push(n_b);
        edges.push((a, b, n_b, z_eave, z_eave));
    }
    let n_rows = roof_edge_segs(max_slope_len, outer_step, 4, 2048);
    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);

    let min_run = min_dist_to_loop(apex_2d, corners);
    let max_run = corners.iter().map(|p| apex_2d.distance(*p)).fold(min_run, f32::max);
    let inner_opt = compute_roof_inner_loop(corners, apex_2d, shell_t);
    let heights_opt = roof_inner_heights_multi_slope(z_eave, roof_h, min_run, max_run, shell_t);

    if let (Some(inner_corners), Some((z_eave_in, z_apex_in))) = (inner_opt, heights_opt) {
        let mc = inner_corners.len();
        let inner_step = step_mm.max(4.0);
        let mut inner_edges = Vec::with_capacity(mc);
        let mut n_bases_in = Vec::with_capacity(mc);
        let mut max_slope_in = 2.0_f32;
        for i in 0..mc {
            let a = inner_corners[i];
            let b = inner_corners[(i + 1) % mc];
            let n_b = roof_edge_segs(a.distance(b), inner_step, min_seg, 32);
            n_bases_in.push(n_b);
            inner_edges.push((a, b, n_b, z_eave_in, z_eave_in));
            max_slope_in = max_slope_in.max(a.distance(apex_2d).hypot(z_apex_in - z_eave_in));
        }
        let n_rows_in = roof_edge_segs(max_slope_in, inner_step, 4, 32);
        let (inner_sl, inner_heights) = build_explicit_subdivided_loop(&inner_edges);
        let outer_bot: Vec<(Vec2, Vec2, usize)> =
            edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
        let inner_bot: Vec<(Vec2, Vec2, usize)> =
            inner_edges.iter().map(|&(a, b, n, _, _)| (a, b, n)).collect();
        emit_hollow_roof_bottom_cap(
            out,
            &outer_bot,
            &inner_bot,
            bottom_pin_holes,
            z_eave.min(z_eave_in),
            obj_id,
        );
        emit_inner_wall_strip_with_heights(out, &inner_sl, &inner_heights, obj_id);

        for i in 0..mc {
            emit_triangular_roof_facet(
                out,
                inner_corners[(i + 1) % mc],
                inner_corners[i],
                apex_2d,
                z_eave_in,
                z_apex_in,
                n_bases_in[i],
                n_rows_in,
                inner_step,
                None,
                roof_hm,
                roof_tile_mm,
                0.0,
                0.0,
                obj_id,
            );
        }
    } else {
        // Fallback solid Lyon CDT bottom cap when loop is too small/narrow to hollow
        let fp = Footprint2D {
            outer_ccw: corners.clone(),
            holes_cw: Vec::new(),
            warning: None,
        };
        let loop_range = [(0usize, sl.pts.len())];
        let sub_arr = [SubdividedLoop {
            pts: sl.pts.clone(),
            arc_s: sl.arc_s.clone(),
            disp_n: sl.disp_n.clone(),
            subdiv_chains: sl.subdiv_chains.clone(),
        }];
        let (bot_verts, bot_tris) =
            tessellate_footprint_coarse(&fp, &sl.pts, &loop_range, &sub_arr);
        let bot_base = out.vertices.len() as u32;
        for &p in &bot_verts {
            out.vertices.push(MeshVertex {
                position: [p.x, p.y, 0.0],
                normal: [0.0, 0.0, -1.0],
                material_id: 1.0,
                object_id: obj_id,
            });
        }
        for &[a, b, c] in &bot_tris {
            out.indices.extend_from_slice(&[
                bot_base + a as u32,
                bot_base + c as u32,
                bot_base + b as u32,
            ]);
        }
    }

    emit_wall_strip_with_heights(
        out,
        &sl,
        0.0,
        &local_heights,
        z_eave,
        z_eave,
        wall_t,
        step_mm,
        wall_hm,
        eff_tex,
        wall_tile_mm,
        wall_relief_mm,
        door_zones,
        obj_id,
        z_floor_offset,
    );

    if smooth_organic {
        let total_perim = cum.max(1.0);
        let mut n_rad = Vec::with_capacity(nc);
        let mut slope_rad = Vec::with_capacity(nc);
        for &p in corners.iter() {
            let delta = p - apex_2d;
            let dist = delta.length().max(0.5);
            let dir2 = delta / dist;
            n_rad.push(Vec3::new(dir2.x * roof_h, dir2.y * roof_h, dist).normalize());
            slope_rad.push(dist.hypot(roof_h));
        }

        for i in 0..nc {
            let i_next = (i + 1) % nc;
            let az_left = perim_s[i] / total_perim;
            let az_right_interp = perim_s[i + 1] / total_perim;
            let az_right_exact = if i_next == 0 { 0.0 } else { az_right_interp };
            emit_triangular_roof_facet(
                out,
                corners[i],
                corners[i_next],
                apex_2d,
                z_eave,
                z_apex,
                n_bases[i],
                n_rows,
                outer_step,
                Some(SmoothRadialSeam {
                    n_left: n_rad[i],
                    n_right: n_rad[i_next],
                    slope_left: slope_rad[i],
                    slope_right: slope_rad[i_next],
                    az_left,
                    az_right_interp,
                    az_right_exact,
                    base_circum_mm: total_perim,
                    roof_tex: obj.roof.texture,
                }),
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj_id,
            );
        }

        if obj.roof.stone_struts {
            let n_struts = obj.roof.circle_strut_count.clamp(4, 16) as usize;
            let rim_pts = sample_closed_loop_evenly(corners, n_struts);
            let apex3 = Vec3::new(apex_2d.x, apex_2d.y, z_apex);
            let struts: Vec<(Vec3, Vec3, Vec3)> = rim_pts
                .into_iter()
                .map(|p| {
                    let delta = p - apex_2d;
                    let dist = delta.length().max(0.5);
                    let dir2 = delta / dist;
                    let n_out = Vec3::new(dir2.x * roof_h, dir2.y * roof_h, dist).normalize();
                    (Vec3::new(p.x, p.y, z_eave), apex3, n_out)
                })
                .collect();
            emit_stone_strut_blocks(out, &struts, obj.roof.strut_width_mm, obj_seed, obj_id);
            emit_apex_capstone(out, apex_2d, z_apex, obj.roof.strut_width_mm, obj_id);
        }
    } else {
        for i in 0..nc {
            emit_triangular_roof_facet(
                out,
                corners[i],
                corners[(i + 1) % nc],
                apex_2d,
                z_eave,
                z_apex,
                n_bases[i],
                n_rows,
                outer_step,
                None,
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj_id,
            );
        }

        if obj.roof.stone_struts {
            let apex3 = Vec3::new(apex_2d.x, apex_2d.y, z_apex);
            let struts: Vec<(Vec3, Vec3, Vec3)> = corners
                .iter()
                .map(|&p| {
                    let out2 = (p - apex_2d).normalize_or(Vec2::X);
                    let hint = Vec3::new(out2.x, out2.y, 1.0).normalize();
                    (Vec3::new(p.x, p.y, z_eave), apex3, hint)
                })
                .collect();
            emit_stone_strut_blocks(out, &struts, obj.roof.strut_width_mm, obj_seed, obj_id);
            emit_apex_capstone(out, apex_2d, z_apex, obj.roof.strut_width_mm, obj_id);
        }
    }
}

fn circle_16_2d(center: Vec2, along: Vec2, perp: Vec2, r: f32) -> Vec<Vec2> {
    let n = 16usize;
    (0..n)
        .map(|k| {
            let ang = (k as f32) * (std::f32::consts::TAU / n as f32);
            center + along * (ang.cos() * r) + perp * (ang.sin() * r)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn append_wall_columns(
    out: &mut WallMesh,
    obj: &VectorObject,
    scene: &SceneConfig,
    global_hm: Option<&Heightmap>,
    wall_hm_cache: &mut HashMap<(PresetTexture, i32, bool, u32), Heightmap>,
    eff_tex: &TextureConfig,
    z_floor_offset: f32,
) {
    if !obj.supports_columns() || obj.columns.is_empty() {
        return;
    }
    let verts_mm = object_column_vertices_mm(&obj.kind, &scene.grid);
    if verts_mm.is_empty() {
        return;
    }

    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let wall_full_h = obj.effective_height_mm(scene).max(2.0);
    let (top_style, jagged_amp_mm, jagged_freq, _, _) = obj.effective_top_config(scene);
    let obj_seed = (obj.id as u32).wrapping_mul(2_654_435_761);
    let obj_id = obj.id as f32;
    let relief_mm = scene.wall.detail_relief_mm.clamp(0.0, 3.0);
    let step_mm = eff_tex.mesh_step_mm.clamp(0.85, 8.0);

    for col in &obj.columns {
        let Some(&(center, along)) = verts_mm.get(col.vertex_idx) else {
            continue;
        };
        let perp = Vec2::new(-along.y, along.x);

        let default_h = if obj.is_roof() {
            let z_eave = obj.roof.eave_height_mm.max(0.8);
            let roof_h = obj.roof.roof_height_mm.clamp(2.0, crate::model::MAX_ROOF_HEIGHT_MM);
            if let ShapeKind::Rectangle {
                min,
                max,
                rotation_rad,
            } = obj.kind
            {
                if obj.roof.rect_style == RectRoofStyle::Shed {
                    let (c0, e_u, e_v, w_mm, d_mm) =
                        rect_roof_frame_mm(min, max, rotation_rad, obj.roof.orientation, sq_mm);
                    let c2 = c0 + e_u * w_mm + e_v * d_mm;
                    let c3 = c0 + e_v * d_mm;
                    if center.distance(c2) < 1.0 || center.distance(c3) < 1.0 {
                        z_eave + roof_h
                    } else {
                        z_eave
                    }
                } else {
                    z_eave
                }
            } else {
                z_eave
            }
        } else {
            effective_rim_height(
                center,
                wall_full_h,
                top_style,
                jagged_amp_mm,
                jagged_freq,
                obj_seed,
            )
        };

        let height_mm = col.custom_height_mm.unwrap_or(default_h).max(2.5);
        let r = (col.size_mm * 0.5).clamp(2.0, 25.0);
        let ch = (r * 0.20).clamp(0.25, 1.4);
        let mat_id = match col.material {
            ColumnMaterial::Stone => 3.0,
            ColumnMaterial::Wood => 2.0,
        };

        let mut rings_2d: Vec<(f32, Vec<Vec2>)> = match (col.shape, col.material) {
            (ColumnShape::Cylinder, ColumnMaterial::Stone) => {
                let z0 = 0.0;
                let z1 = (height_mm * 0.09).clamp(0.7, 4.5);
                let z2 = z1 + 0.3;
                let z3 = z2 + (height_mm * 0.035).clamp(0.3, 1.8);
                let z4 = z3 + 0.3;
                let z5 = (height_mm * 0.84).max(z4 + 0.6);
                let z6 = z5 + (height_mm * 0.05).clamp(0.35, 2.4);
                let z7 = z6 + 0.3;
                let z8 = (height_mm + 0.8).max(z7 + 0.4);
                let z9 = z8 + 0.45;
                vec![
                    (z0, circle_16_2d(center, along, perp, r * 1.15)),
                    (z1, circle_16_2d(center, along, perp, r * 1.15)),
                    (z2, fluted_circle_16_2d(center, along, perp, r * 1.06, r * 1.06)),
                    (z3, fluted_circle_16_2d(center, along, perp, r * 0.96, r * 0.96)),
                    (z4, fluted_circle_16_2d(center, along, perp, r * 0.92, r * 0.83)),
                    (z5, fluted_circle_16_2d(center, along, perp, r * 0.84, r * 0.76)),
                    (z6, fluted_circle_16_2d(center, along, perp, r * 1.04, r * 1.04)),
                    (z7, circle_16_2d(center, along, perp, r * 1.16)),
                    (z8, circle_16_2d(center, along, perp, r * 1.16)),
                    (z9, circle_16_2d(center, along, perp, r * 1.04)),
                ]
            }
            (ColumnShape::Cylinder, ColumnMaterial::Wood) => {
                let z0 = 0.0;
                let z1 = (height_mm * 0.08).clamp(0.6, 3.8);
                let z2 = z1 + 0.35;
                let z3 = (height_mm * 0.86).max(z2 + 0.6);
                let z4 = z3 + 0.35;
                let z5 = (height_mm + 0.7).max(z4 + 0.4);
                let z6 = z5 + 0.4;
                vec![
                    (z0, circle_16_2d(center, along, perp, r * 1.12)),
                    (z1, circle_16_2d(center, along, perp, r * 1.12)),
                    (z2, circle_16_2d(center, along, perp, r * 0.94)),
                    (z3, circle_16_2d(center, along, perp, r * 0.90)),
                    (z4, circle_16_2d(center, along, perp, r * 1.10)),
                    (z5, circle_16_2d(center, along, perp, r * 1.10)),
                    (z6, circle_16_2d(center, along, perp, r * 0.98)),
                ]
            }
            (ColumnShape::Square, ColumnMaterial::Stone) => {
                let z0 = 0.0;
                let z_plinth = (height_mm * 0.10).clamp(0.7, 4.6);
                let z_shaft_top = (height_mm * 0.87).max(z_plinth + 1.0);
                let span = z_shaft_top - z_plinth;
                let mut v = vec![
                    (z0, chamfered_rect_2d(center, along, perp, r * 1.16, r * 1.16, ch)),
                    (z_plinth, chamfered_rect_2d(center, along, perp, r * 1.16, r * 1.16, ch)),
                ];
                if span >= 7.0 {
                    let courses = 4usize;
                    let step = span / courses as f32;
                    let dz_b = (step * 0.14).clamp(0.18, 0.45);
                    for c in 0..courses {
                        let za = z_plinth + step * c as f32;
                        let zb = z_plinth + step * (c + 1) as f32;
                        let sc = if c % 2 == 0 { 1.02 } else { 0.91 };
                        v.push((
                            za + dz_b,
                            chamfered_rect_2d(center, along, perp, r * sc, r * sc, ch * 0.85),
                        ));
                        v.push((
                            zb - dz_b,
                            chamfered_rect_2d(center, along, perp, r * sc, r * sc, ch * 0.85),
                        ));
                        if c + 1 < courses {
                            v.push((
                                zb,
                                chamfered_rect_2d(
                                    center,
                                    along,
                                    perp,
                                    r * 0.86,
                                    r * 0.86,
                                    ch * 0.75,
                                ),
                            ));
                        }
                    }
                } else {
                    v.push((
                        z_plinth + 0.35,
                        chamfered_rect_2d(center, along, perp, r * 0.96, r * 0.96, ch),
                    ));
                    v.push((
                        z_shaft_top - 0.35,
                        chamfered_rect_2d(center, along, perp, r * 0.94, r * 0.94, ch),
                    ));
                }
                let z_cap = (height_mm + 0.8).max(z_shaft_top + 0.5);
                v.push((
                    z_shaft_top + 0.25,
                    chamfered_rect_2d(center, along, perp, r * 1.15, r * 1.15, ch),
                ));
                v.push((
                    z_cap,
                    chamfered_rect_2d(center, along, perp, r * 1.15, r * 1.15, ch),
                ));
                v.push((
                    z_cap + 0.45,
                    chamfered_rect_2d(center, along, perp, r * 1.03, r * 1.03, ch),
                ));
                v
            }
            (ColumnShape::Square, ColumnMaterial::Wood) => {
                let z0 = 0.0;
                let z1 = (height_mm * 0.09).clamp(0.6, 4.0);
                let z2 = z1 + 0.3;
                let z3 = (height_mm * 0.88).max(z2 + 0.6);
                let z4 = z3 + 0.3;
                let z5 = (height_mm + 0.75).max(z4 + 0.4);
                let z6 = z5 + 0.4;
                vec![
                    (z0, chamfered_rect_2d(center, along, perp, r * 1.12, r * 1.12, ch)),
                    (z1, chamfered_rect_2d(center, along, perp, r * 1.12, r * 1.12, ch)),
                    (z2, chamfered_rect_2d(center, along, perp, r * 0.95, r * 0.95, ch * 0.75)),
                    (z3, chamfered_rect_2d(center, along, perp, r * 0.93, r * 0.93, ch * 0.75)),
                    (z4, chamfered_rect_2d(center, along, perp, r * 1.10, r * 1.10, ch)),
                    (z5, chamfered_rect_2d(center, along, perp, r * 1.10, r * 1.10, ch)),
                    (z6, chamfered_rect_2d(center, along, perp, r * 0.98, r * 0.98, ch)),
                ]
            }
        };

        // Guarantee strictly monotonic Z spacing across every ring on arbitrary short walls
        for idx in 1..rings_2d.len() {
            if rings_2d[idx].0 < rings_2d[idx - 1].0 + 0.05 {
                rings_2d[idx].0 = rings_2d[idx - 1].0 + 0.05;
            }
        }
        let rings_3d = rings_2d_to_3d(&rings_2d);
        let smooth = col.shape == ColumnShape::Cylinder && col.material == ColumnMaterial::Wood;
        let tex_mode = obj.effective_column_texture(col, scene);
        let detail_hm = resolve_detail_heightmap(
            tex_mode,
            eff_tex,
            &scene.texture,
            global_hm,
            wall_hm_cache,
        );
        let apply_grime = tex_mode == DetailTextureMode::MatchWall
            && eff_tex.grime_enabled
            && eff_tex.grime_depth_mm > 0.01;
        emit_textured_closed_tube(
            out,
            &rings_3d,
            mat_id,
            obj_id,
            smooth,
            detail_hm,
            eff_tex,
            apply_grime,
            relief_mm,
            step_mm,
            z_floor_offset,
        );
    }
}
