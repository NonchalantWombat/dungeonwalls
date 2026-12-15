use std::collections::{HashMap, HashSet};

use glam::{Vec2, Vec3};
use lyon_path::geom::euclid::Point2D;
use lyon_path::Path;
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers,
};

use crate::geometry_2d::{
    build_castellation_footprints_mm, build_floor_footprints_for_scene_mm,
    build_shape_footprints_with_thickness, build_window_spans_with_thickness,
    clean_consecutive_dups, collect_wall_priority_footprints, compute_door_jambs_mm,
    compute_polygon_apex_2d, compute_rock_placements, dist_point_to_segment, ensure_ccw,
    object_column_vertices_mm, point_in_polygon, rect_roof_frame_mm, sample_closed_loop_evenly,
    shape_centerline_points_mm, signed_area, untangle_self_intersections, Footprint2D,
    RockPlacement,
};
use crate::heightmap::Heightmap;
use crate::model::{
    ColumnMaterial, ColumnShape, DoorFrameStyle, FloorTexture, PresetTexture, RectRoofStyle,
    RoofTexture, SceneConfig, ShapeKind, TextureConfig, TopStyle, VectorObject, WindowFrameStyle,
    WindowShape,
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

#[derive(Debug, Clone, Default)]
pub struct WallMesh {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub warnings: Vec<String>,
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

pub fn build_scene_mesh(scene: &SceneConfig, heightmap: Option<&Heightmap>) -> WallMesh {
    build_filtered_scene_mesh(scene, heightmap, None, false)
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
    build_filtered_scene_mesh(scene, heightmap, Some(floor_level), ground_to_zero)
}

fn build_filtered_scene_mesh(
    scene: &SceneConfig,
    heightmap: Option<&Heightmap>,
    floor_filter: Option<u32>,
    ground_to_zero: bool,
) -> WallMesh {
    let mut out = WallMesh::default();

    let mut door_zones: Vec<DoorExclusionZone> = Vec::new();
    let mut max_relief_mm = 0.0_f32;
    for obj in &scene.objects {
        if scene.is_object_active_in_scene(obj) {
            collect_object_door_zones(&mut door_zones, obj, scene);
            if !obj.is_rocks() {
                let eff_tex = obj.effective_texture_config(scene);
                if eff_tex.preset != PresetTexture::None {
                    max_relief_mm = max_relief_mm.max(eff_tex.relief_depth_mm.max(0.0));
                }
            }
        }
    }

    let mut wall_hm_cache: HashMap<(PresetTexture, i32, bool, u32), Heightmap> = HashMap::new();
    let mut floor_hm_cache: HashMap<PresetTexture, Heightmap> = HashMap::new();
    let mut roof_hm_cache: HashMap<RoofTexture, Heightmap> = HashMap::new();
    let wall_margin_mm = 0.45 + max_relief_mm * 0.65;
    for obj in &scene.objects {
        if !scene.is_object_active_in_scene(obj)
            || floor_filter.is_some_and(|lvl| obj.floor_level != lvl)
        {
            continue;
        }
        append_object_mesh(
            &mut out,
            obj,
            scene,
            heightmap,
            &mut wall_hm_cache,
            &door_zones,
            &mut floor_hm_cache,
            &mut roof_hm_cache,
            wall_margin_mm,
        );
    }

    if ground_to_zero {
        if let Some(lvl) = floor_filter {
            let z_offset = scene.floor_base_z_mm(lvl);
            if z_offset > 0.0 {
                for v in &mut out.vertices {
                    v.position[2] -= z_offset;
                }
            }
        }
    }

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
        &mut floor_hm_cache,
        &mut roof_hm_cache,
        wall_margin_mm,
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
    floor_hm_cache: &mut HashMap<PresetTexture, Heightmap>,
    roof_hm_cache: &mut HashMap<RoofTexture, Heightmap>,
    wall_margin_mm: f32,
) {
    let z_floor_offset = scene.floor_base_z_mm(obj.floor_level);
    let start_vert = out.vertices.len();

    if obj.is_rocks() {
        append_rock_cluster_mesh(out, obj, scene, wall_margin_mm);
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
        append_stairs_mesh(out, obj, scene);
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
            roof_hm_cache,
            z_floor_offset,
        );
        append_wall_columns(out, obj, scene);
        if z_floor_offset > 0.0 {
            for v in &mut out.vertices[start_vert..] {
                v.position[2] += z_floor_offset;
            }
        }
        return;
    }

    let wall_body_top_cfg = if top_cfg.0 == TopStyle::Castellation {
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
            0.0,
            wall_full_h,
            wall_full_h,
            wall_body_top_cfg.0,
            eff_tex.texture_top,
            z_floor_offset,
        );
    }

    append_door_frames(out, obj, scene);
    append_window_sections_and_frames(
        out,
        obj,
        scene,
        eff_hm,
        &eff_tex,
        wall_body_top_cfg,
        door_zones,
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
                z_merlon_base,
                z_merlon_top,
                z_merlon_top,
                TopStyle::Flat,
                eff_tex.texture_top,
                z_floor_offset,
            );
        }
    }
    append_floor_mesh(out, obj, scene, floor_hm_cache);
    append_wall_columns(out, obj, scene);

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
    let step_mm = texture.mesh_step_mm.clamp(0.2, 4.0);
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
        TopStyle::Flat | TopStyle::Domed | TopStyle::Castellation => base_height_mm,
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

    // 1. Bottom Cap (always flat on z_base; keep minimal coarse triangulation)
    let (bot_verts, bot_tris) =
        tessellate_footprint_coarse(fp, &cap_verts, &loop_ranges, sub_loops);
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

    // 2. Top Cap
    let z_top_clamped = z_top_base.max(z_base + 0.8);
    let has_base_hm = heightmap.is_some() && relief_mm > 0.01;
    let apply_tex =
        allow_texture_top && texture.texture_top && (has_base_hm || texture.has_grime_effect(has_base_hm));
    let needs_top_grid = apply_tex || top_style != TopStyle::Flat;

    if !needs_top_grid {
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
        TopStyle::Flat | TopStyle::Castellation => {}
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

fn tessellate_footprint_coarse(
    fp: &Footprint2D,
    boundary_verts: &[Vec2],
    loop_ranges: &[(usize, usize)],
    sub_loops: &[SubdividedLoop],
) -> (Vec<Vec2>, Vec<[usize; 3]>) {
    let mut verts = boundary_verts.to_vec();
    let mut path_builder = Path::builder();
    add_contour_to_path(&mut path_builder, &fp.outer_ccw);
    for hole in &fp.holes_cw {
        add_contour_to_path(&mut path_builder, hole);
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

    let mut chains: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for (&(base, _), sl) in loop_ranges.iter().zip(sub_loops.iter()) {
        for (a, b, mids) in &sl.subdiv_chains {
            let fwd: Vec<usize> = mids.iter().map(|m| base + *m).collect();
            chains.push((base + *a, base + *b, fwd));
        }
    }
    restore_subdivided_edges(&chains, &mut tris);
    eliminate_collinear_slivers(&verts, &mut tris, &HashSet::new());
    (verts, tris)
}

fn floor_grid_step(bbox_w: f32, bbox_h: f32, step_mm: f32, square_mm: f32) -> f32 {
    let raw_step = step_mm.max(((bbox_w * bbox_h) / 90_000.0).sqrt());
    let divs = (square_mm / raw_step).round().max(6.0);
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
        smoothstep(0.0, self.fade_mm, dist)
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
        let style = obj.effective_door_frame(door, scene);
        if style == DoorFrameStyle::None {
            continue;
        }
        let include_lintel = obj.effective_door_lintel(door, scene);
        let center_a = jamb.left_pos + jamb.left_into_wall * (half_w * 0.72);
        let center_b = jamb.right_pos + jamb.right_into_wall * (half_w * 0.72);

        let along_a = jamb.left_into_wall.normalize_or(Vec2::X);
        out.push(DoorExclusionZone {
            center: center_a,
            along: along_a,
            perp: Vec2::new(-along_a.y, along_a.x),
            half_along: half_w * 1.25,
            half_perp: half_d * 1.30,
            z_min: z_off,
            z_max: z_off + base_height_mm + 4.0,
            fade_mm: 1.8,
        });

        let along_b = jamb.right_into_wall.normalize_or(Vec2::X);
        out.push(DoorExclusionZone {
            center: center_b,
            along: along_b,
            perp: Vec2::new(-along_b.y, along_b.x),
            half_along: half_w * 1.25,
            half_perp: half_d * 1.30,
            z_min: z_off,
            z_max: z_off + base_height_mm + 4.0,
            fade_mm: 1.8,
        });

        let span_cc = center_b.distance(center_a);
        if include_lintel && span_cc > 2.0 {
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
            let h_lvl = ha_raw.max(hb_raw);
            let (ext, haunch) = match style {
                DoorFrameStyle::None => (0.0, 0.0),
                DoorFrameStyle::WoodenPillars => {
                    (half_w * 1.40, (h_lvl * 0.15).clamp(4.0, 8.5))
                }
                DoorFrameStyle::StoneColumns => {
                    (half_w * 0.58, (h_lvl * 0.22).clamp(5.0, 11.0))
                }
                DoorFrameStyle::StonePilasters => {
                    (half_w * 0.72, (h_lvl * 0.16).clamp(4.2, 8.8) + 1.0)
                }
                DoorFrameStyle::CavePillars => {
                    (half_w * 0.62, (h_lvl * 0.24).clamp(5.0, 11.5) + 1.2)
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
                z_max: z_off + base_height_mm + 6.0,
                fade_mm: 1.8,
            });
        }
    }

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
        let (sill_z, head_z) = window_vertical_bounds(win.sill_height_mm, win.height_mm, min_rim_h);
        let forward = delta / span;
        out.push(DoorExclusionZone {
            center: ws.left_pos.lerp(ws.right_pos, 0.5),
            along: forward,
            perp: Vec2::new(-forward.y, forward.x),
            half_along: 0.5 * span + trim_w * 1.60,
            half_perp: frame_hd * 1.35,
            z_min: (z_off + sill_z - trim_w - 0.8).max(z_off),
            z_max: z_off + head_z + trim_w * 1.45 + 1.0,
            fade_mm: 1.6,
        });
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
    top_cfg: (TopStyle, f32, f32, f32, f32),
    door_zones: &[DoorExclusionZone],
    z_floor_offset: f32,
) {
    let wall_full_h = obj.effective_height_mm(scene).max(4.5);
    let wall_t = obj.effective_thickness_mm(scene).max(1.0);
    let spans = build_window_spans_with_thickness(obj, &scene.grid, wall_t);
    if spans.is_empty() {
        return;
    }
    let (top_style, jagged_amp_mm, jagged_freq, _dome_h, _dome_r) = top_cfg;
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
        let (sill_z, head_z) = window_vertical_bounds(win.sill_height_mm, win.height_mm, min_rim_h);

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
            emit_window_frame(
                out,
                ws.left_pos,
                ws.right_pos,
                sill_z,
                head_z,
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

    let step_mm = texture.mesh_step_mm.clamp(0.2, 4.0);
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
fn emit_window_frame(
    out: &mut WallMesh,
    left_pos: Vec2,
    right_pos: Vec2,
    sill_z: f32,
    head_z: f32,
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
            let head_zb = head_z - trim_w * 0.45;
            let head_zt = (head_z + trim_w * 0.90).max(head_zb + 1.0);
            emit_h_bar(
                out,
                -0.5 * span - trim_w * 1.35,
                0.5 * span + trim_w * 1.35,
                head_zb,
                head_zt,
                frame_hd * 1.10,
                frame_mat,
            );

            let jamb_z1 = (head_z - trim_w * 0.25).max(jamb_z0 + 1.0);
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

                arch_rings.push(build_arch_ring(center_k, n_out_k, hz_k));
            }
            emit_closed_tube(out, &arch_rings, frame_mat, obj_id, false);

            // Proud stone keystone on stone/dungeon arched windows
            if matches!(style, WindowFrameStyle::StoneFrame | WindowFrameStyle::DungeonBars)
                && matches!(shape, WindowShape::PointedArch | WindowShape::RoundArch)
            {
                let key_hw = trim_w * 0.65;
                let key_z0 = (head_z + rad_off - trim_w * 0.75).max(sill_z + 0.5);
                let key_z1 = key_z0 + trim_w * 1.50;
                emit_v_post(out, 0.0, key_z0, key_z1, key_hw, frame_hd * 1.22, frame_mat);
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

fn append_door_frames(out: &mut WallMesh, obj: &VectorObject, scene: &SceneConfig) {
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

    let (half_w, half_d) = door_frame_half_dims(wall_t);

    for (door_idx, jamb) in jambs {
        let door = &obj.doors[door_idx];
        let style = obj.effective_door_frame(door, scene);
        if style == DoorFrameStyle::None {
            continue;
        }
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
        let (h_a, h_b) = if include_lintel {
            let h = ha_raw.max(hb_raw);
            (h, h)
        } else {
            (ha_raw, hb_raw)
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
        );

        if include_lintel && center_b.distance(center_a) > 2.0 {
            emit_door_lintel(
                out,
                center_a,
                center_b,
                h_a,
                half_w,
                half_d,
                style,
                door_seed_base ^ 0x9E37_79B9,
                mat_id,
                obj_id_attr,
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
) {
    let along = along_raw.normalize_or(Vec2::X);
    let perp = Vec2::new(-along.y, along.x);
    let ch = (half_w.min(half_d) * 0.24).clamp(0.4, 1.4);

    let rings_2d: Vec<(f32, Vec<Vec2>)> = match style {
        DoorFrameStyle::None => return,
        DoorFrameStyle::WoodenPillars => {
            let z0 = 0.0_f32;
            let z1 = (height_mm * 0.10).clamp(0.8, 5.0);
            let z2 = z1 + (height_mm * 0.025).clamp(0.25, 0.8);
            let z3 = (height_mm * 0.88).max(z2 + 1.0);
            let z4 = z3 + (height_mm * 0.025).clamp(0.25, 0.8);
            let z5 = (height_mm + 1.2).max(z4 + 0.6);
            let z6 = z5 + 0.6;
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
            let z1 = (height_mm * 0.09).clamp(0.8, 4.5);
            let z2 = z1 + 0.35;
            let z3 = z2 + (height_mm * 0.035).clamp(0.4, 1.8);
            let z4 = z3 + (height_mm * 0.03).clamp(0.35, 1.4);
            let z5 = (height_mm * 0.82).max(z4 + 0.8);
            let z6 = z5 + (height_mm * 0.06).clamp(0.4, 2.5);
            let z7 = z6 + 0.35;
            let z8 = (height_mm + 1.2).max(z7 + 0.6);
            let z9 = z8 + 0.6;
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
            let z_plinth = (height_mm * 0.10).clamp(0.8, 5.0);
            let z_shaft_top = (height_mm * 0.89).max(z_plinth + 2.0);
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
                    z_plinth + 0.35,
                    chamfered_rect_2d(center, along, perp, half_w, half_d, ch),
                ));
                v.push((
                    z_shaft_top - 0.35,
                    chamfered_rect_2d(center, along, perp, half_w * 0.96, half_d * 0.96, ch),
                ));
            }
            let z_cap = (height_mm + 1.2).max(z_shaft_top + 0.6);
            let z_crown = z_cap + 0.6;
            v.push((
                z_shaft_top + 0.25,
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
            let top_z = height_mm + 1.4;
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
    emit_closed_tube(out, &rings_3d, material_id, obj_id, false);
}

#[allow(clippy::too_many_arguments)]
fn emit_door_lintel(
    out: &mut WallMesh,
    center_a: Vec2,
    center_b: Vec2,
    h_mm: f32,
    half_w: f32,
    half_d: f32,
    style: DoorFrameStyle,
    seed: u32,
    material_id: f32,
    obj_id: f32,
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
            let beam_h = (h_mm * 0.15).clamp(4.0, 8.5);
            let z_bot = (h_mm - beam_h).max(1.5);
            let z_top = (h_mm + 1.45).max(z_bot + 2.0);
            let hd = half_d * 1.06;
            rings.push(make_ring(s0, z_bot + 0.5, z_top - 0.5, hd * 0.90, 0.5));
            rings.push(make_ring(s1, z_bot, z_top, hd, 0.65));
            rings.push(make_ring(s2, z_bot, z_top, hd, 0.65));
            rings.push(make_ring(s3, z_bot + 0.5, z_top - 0.5, hd * 0.90, 0.5));
        }
        DoorFrameStyle::StoneColumns => {
            let ext = half_w * 0.58;
            let s_min = -0.5 * span_cc - ext;
            let s_max = 0.5 * span_cc + ext;
            let stations = 10usize;
            let haunch = (h_mm * 0.22).clamp(5.0, 11.0);
            let arch_rise = (span_cc * 0.16).min(haunch * 0.58);
            let hd = half_d * 0.94;
            for k in 0..=stations {
                let f = k as f32 / stations as f32;
                let s = s_min + (s_max - s_min) * f;
                let t_arch = ((s + 0.5 * span_cc) / span_cc).clamp(0.0, 1.0);
                let curve = (t_arch * std::f32::consts::PI).sin();
                let z_bot = (h_mm - haunch + arch_rise * curve).max(1.5);
                let z_top = (h_mm + 1.45 + 1.25 * curve).max(z_bot + 2.0);
                rings.push(make_ring(s, z_bot, z_top, hd, 0.65));
            }
        }
        DoorFrameStyle::StonePilasters => {
            let ext = half_w * 0.72;
            let s_min = -0.5 * span_cc - ext;
            let s_max = 0.5 * span_cc + ext;
            let haunch = (h_mm * 0.16).clamp(4.2, 8.8);
            let ks = (span_cc * 0.11).clamp(2.2, 5.5);
            let stops: [(f32, f32, f32, f32); 8] = [
                (s_min, h_mm - haunch, h_mm + 1.45, half_d * 1.02),
                (s_min + 0.5, h_mm - haunch, h_mm + 1.45, half_d * 1.02),
                (-ks - 0.4, h_mm - haunch + 0.6, h_mm + 1.45, half_d * 1.02),
                (-ks, h_mm - haunch - 0.9, h_mm + 3.25, half_d * 1.14),
                (ks, h_mm - haunch - 0.9, h_mm + 3.25, half_d * 1.14),
                (ks + 0.4, h_mm - haunch + 0.6, h_mm + 1.45, half_d * 1.02),
                (s_max - 0.5, h_mm - haunch, h_mm + 1.45, half_d * 1.02),
                (s_max, h_mm - haunch, h_mm + 1.45, half_d * 1.02),
            ];
            for &(s, zb, zt, hd) in &stops {
                rings.push(make_ring(s, zb.max(1.5), zt.max(zb + 2.0), hd, 0.7));
            }
        }
        DoorFrameStyle::CavePillars => {
            let ext = half_w * 0.62;
            let s_min = -0.5 * span_cc - ext;
            let s_max = 0.5 * span_cc + ext;
            let stations = 10usize;
            let haunch = (h_mm * 0.24).clamp(5.0, 11.5);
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
                let z_bot = (h_mm - haunch + arch_rise * curve + (n1 - 0.5) * 2.2).max(1.5);
                let z_top = (h_mm + 1.55 + 1.4 * curve + (n2 - 0.5) * 1.8).max(z_bot + 2.2);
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
                }
                rings.push(ring);
            }
        }
    }

    emit_closed_tube(out, &rings, material_id, obj_id, false);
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
    let obj_id = obj.id as f32;
    let mat_id = match floor.texture {
        FloorTexture::WoodPlanks => 6.0,
        _ => 5.0,
    };

    let has_tex = floor.texture != FloorTexture::None && floor.relief_depth_mm > 0.01;
    let needs_grid = has_tex || floor.show_grid;
    let step_mm = scene.texture.mesh_step_mm.clamp(0.45, 2.5);

    for fp in &fps {
        append_single_floor_footprint_mesh(
            out,
            fp,
            &floor,
            floor_h,
            square_mm,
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
        if floor.show_grid {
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
    let actual_step = if floor.show_grid {
        floor_grid_step(bbox_w, bbox_h, step_mm, square_mm)
    } else {
        step_mm.max(((bbox_w * bbox_h) / 120_000.0).sqrt())
    };
    let eff_half_w = (floor.grid_width_mm * 0.5)
        .clamp(0.3, 3.0)
        .max(actual_step * 0.85);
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
            let rx = p.x.rem_euclid(square_mm);
            let ry = p.y.rem_euclid(square_mm);
            let d_grid = rx.min(square_mm - rx).min(ry.min(square_mm - ry));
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
) {
    if !obj.is_rocks() {
        return;
    }
    let blockers = collect_wall_priority_footprints(scene, obj.id);
    let rocks = compute_rock_placements(obj, &scene.grid, &blockers, wall_margin_mm);
    if rocks.is_empty() {
        return;
    }

    let templates = [
        build_unit_icosphere(1),
        build_unit_icosphere(2),
        build_unit_icosphere(3),
    ];
    let obj_id = obj.id as f32;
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
                hm.sample_tiled(u_coord, v_coord) * relief_mm * taper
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

#[derive(Clone, Copy)]
struct SmoothRadialSeam {
    n_left: Vec3,
    n_right: Vec3,
    slope_left: f32,
    slope_right: f32,
    u_left: f32,
    u_right_interp: f32,
    u_right_exact: f32,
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
    smooth_seam: Option<SmoothRadialSeam>,
    hm: &Heightmap,
    tile_mm: f32,
    relief_mm: f32,
    mat_id: f32,
    obj_id: f32,
) {
    let nb = n_base.max(1);
    let nr = n_rows.max(2);

    let p00 = Vec3::new(p_a.x, p_a.y, z_eave);
    let p10 = Vec3::new(p_b.x, p_b.y, z_eave);
    let p_apex = Vec3::new(apex_2d.x, apex_2d.y, z_apex);
    let n_face = (p10 - p00).cross(p_apex - p00).normalize_or_zero();

    let eave_len = p_a.distance(p_b).max(0.5);
    let eave_mid = p_a.lerp(p_b, 0.5);
    let slope_vec = Vec3::new(
        apex_2d.x - eave_mid.x,
        apex_2d.y - eave_mid.y,
        z_apex - z_eave,
    );
    let slope_len = slope_vec.length().max(0.5);
    let eave_dir = (p_b - p_a).normalize_or_zero();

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
        let seg_r = if r == 0 {
            nb
        } else {
            ((nb as f32 * (1.0 - frac)).round() as usize).max(1)
        };
        let z = z_eave + (z_apex - z_eave) * frac;
        let left_2d = p_a.lerp(apex_2d, frac);
        let right_2d = p_b.lerp(apex_2d, frac);
        let row_len = left_2d.distance(right_2d);
        let dv_mm = (frac * slope_len).min((1.0 - frac) * slope_len);

        let mut row_pts = Vec::with_capacity(seg_r + 1);
        for c in 0..=seg_r {
            let ct = c as f32 / seg_r as f32;
            let base_p = if r == 0 {
                canonical_seg_lerp3(p00, p10, c, seg_r)
            } else {
                let p2 = if c == 0 {
                    left_2d
                } else if c == seg_r {
                    right_2d
                } else {
                    left_2d.lerp(right_2d, ct)
                };
                Vec3::new(p2.x, p2.y, z)
            };
            let p2 = Vec2::new(base_p.x, base_p.y);

            let disp_vec = if let Some(ss) = smooth_seam {
                let (n_dir, slope, u_coord) = if c == 0 {
                    (ss.n_left, ss.slope_left, ss.u_left)
                } else if c == seg_r {
                    (ss.n_right, ss.slope_right, ss.u_right_exact)
                } else {
                    (
                        ss.n_left.lerp(ss.n_right, ct).normalize_or_zero(),
                        ss.slope_left + (ss.slope_right - ss.slope_left) * ct,
                        ss.u_left + (ss.u_right_interp - ss.u_left) * ct,
                    )
                };
                let smooth_dv_mm = (frac * slope).min((1.0 - frac) * slope);
                let taper = if r == 0 || r >= nr - 1 {
                    0.0
                } else {
                    smoothstep(0.0, 1.2, smooth_dv_mm)
                };
                if taper > 0.0 && relief_mm > 0.01 {
                    let v_coord = (frac * slope) / tile_mm;
                    n_dir * (hm.sample_tiled(u_coord, v_coord) * relief_mm * taper)
                } else {
                    Vec3::ZERO
                }
            } else {
                let du_mm = (ct * row_len).min((1.0 - ct) * row_len);
                let taper = if r == 0 || c == 0 || c == seg_r {
                    0.0
                } else {
                    smoothstep(0.0, 1.2, dv_mm) * smoothstep(0.0, 1.2, du_mm)
                };
                if taper > 0.0 && relief_mm > 0.01 {
                    let along = (p2 - p_a).dot(eave_dir);
                    let u_coord = (along + 0.5 * eave_len) / tile_mm;
                    let v_coord = (frac * slope_len) / tile_mm;
                    n_face * (hm.sample_tiled(u_coord, v_coord) * relief_mm * taper)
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

        let n_blocks = (len / block_target).round().clamp(2.0, 28.0) as usize;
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

#[allow(clippy::too_many_arguments)]
fn append_roof_mesh(
    out: &mut WallMesh,
    obj: &VectorObject,
    scene: &SceneConfig,
    wall_hm: Option<&Heightmap>,
    eff_tex: &TextureConfig,
    door_zones: &[DoorExclusionZone],
    roof_hm_cache: &mut HashMap<RoofTexture, Heightmap>,
    z_floor_offset: f32,
) {
    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let wall_t = obj.effective_thickness_mm(scene).max(1.0);
    let step_mm = eff_tex.mesh_step_mm.clamp(0.3, 4.0);
    let wall_tile_mm = (eff_tex.tile_size_in * 25.4).max(2.0);
    let wall_relief_mm = eff_tex.relief_depth_mm.max(0.0);
    let obj_id = obj.id as f32;
    let obj_seed = (obj.id as u32).wrapping_mul(2_654_435_761);

    let z_eave = obj.roof.eave_height_mm.max(0.8);
    let roof_h = obj.roof.roof_height_mm.clamp(2.0, 120.0);
    let z_apex = z_eave + roof_h;

    let roof_tile_mm = (obj.roof.tile_size_in * 25.4).max(2.0);
    let roof_relief_mm = obj.roof.relief_depth_mm.clamp(0.0, 4.0);
    let roof_mat_id = match obj.roof.texture {
        RoofTexture::Shingles => 8.0,
        RoofTexture::Stone => 9.0,
        RoofTexture::Wood => 10.0,
    };
    let roof_hm = roof_hm_cache
        .entry(obj.roof.texture)
        .or_insert_with(|| Heightmap::from_roof_texture(obj.roof.texture));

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

            let chord = corners[0].distance(corners[1]);
            let n_base = ((chord / step_mm).ceil() as usize).clamp(1, 16);
            let edges: Vec<(Vec2, Vec2, usize, f32, f32)> = (0..n_wedges)
                .map(|k| (corners[k], corners[(k + 1) % n_wedges], n_base, z_eave, z_eave))
                .collect();
            let (sl, local_heights) = build_explicit_subdivided_loop(&edges);
            emit_convex_bottom_cap(out, c_mm, &sl.pts, obj_id);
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

            let slope_len = (r_mm * r_mm + roof_h * roof_h).sqrt();
            let n_rows = ((slope_len / step_mm).ceil() as usize).clamp(4, 96);
            let round_divs = ((std::f32::consts::TAU * r_mm) / roof_tile_mm).round().max(1.0);

            for k in 0..n_wedges {
                let k_next = (k + 1) % n_wedges;
                let r_a = (corners[k] - c_mm).normalize_or(Vec2::X);
                let r_b = (corners[k_next] - c_mm).normalize_or(Vec2::X);
                let n_left = Vec3::new(r_a.x * roof_h, r_a.y * roof_h, r_mm).normalize();
                let n_right = Vec3::new(r_b.x * roof_h, r_b.y * roof_h, r_mm).normalize();
                let u_left = (k as f32 / n_wedges as f32) * round_divs;
                let u_right_interp = ((k + 1) as f32 / n_wedges as f32) * round_divs;
                let u_right_exact = if k_next == 0 { 0.0 } else { u_right_interp };
                emit_triangular_roof_facet(
                    out,
                    corners[k],
                    corners[k_next],
                    c_mm,
                    z_eave,
                    z_apex,
                    n_base,
                    n_rows,
                    Some(SmoothRadialSeam {
                        n_left,
                        n_right,
                        slope_left: slope_len,
                        slope_right: slope_len,
                        u_left,
                        u_right_interp,
                        u_right_exact,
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
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj,
                obj_seed,
                obj_id,
                z_floor_offset,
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
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj,
                obj_seed,
                obj_id,
                z_floor_offset,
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

            match obj.roof.rect_style {
                RectRoofStyle::Pyramidal => {
                    let n_u = ((w_mm / step_mm).ceil() as usize).clamp(2, 120);
                    let n_v = ((d_mm / step_mm).ceil() as usize).clamp(2, 120);
                    let max_hip = ((0.5 * w_mm).hypot(0.5 * d_mm)).hypot(roof_h);
                    let n_rows = ((max_hip / step_mm).ceil() as usize).clamp(4, 120);
                    let edges = [
                        (c0, c1, n_u, z_eave, z_eave),
                        (c1, c2, n_v, z_eave, z_eave),
                        (c2, c3, n_u, z_eave, z_eave),
                        (c3, c0, n_v, z_eave, z_eave),
                    ];
                    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);
                    emit_convex_bottom_cap(out, center, &sl.pts, obj_id);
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

                    let corners = [c0, c1, c2, c3];
                    let n_bases = [n_u, n_v, n_u, n_v];
                    for i in 0..4 {
                        emit_triangular_roof_facet(
                            out,
                            corners[i],
                            corners[(i + 1) % 4],
                            center,
                            z_eave,
                            z_apex,
                            n_bases[i],
                            n_rows,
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
                        let struts: Vec<(Vec3, Vec3, Vec3)> = corners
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
                    let slope_len = (0.5 * d_mm).hypot(roof_h);
                    let n_u = ((w_mm / step_mm).ceil() as usize).clamp(2, 120);
                    let n_slope = ((slope_len / step_mm).ceil() as usize).clamp(4, 120);

                    let edges = [
                        (c0, c1, n_u, z_eave, z_eave),
                        (c1, m_e, n_slope, z_eave, z_apex),
                        (m_e, c2, n_slope, z_apex, z_eave),
                        (c2, c3, n_u, z_eave, z_eave),
                        (c3, m_w, n_slope, z_eave, z_apex),
                        (m_w, c0, n_slope, z_apex, z_eave),
                    ];
                    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);
                    emit_convex_bottom_cap(out, center, &sl.pts, obj_id);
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

                    let low_len = (0.22 * d_mm).hypot(0.66 * roof_h);
                    let up_len = (0.28 * d_mm).hypot(0.34 * roof_h);
                    let n_u = ((w_mm / step_mm).ceil() as usize).clamp(2, 120);
                    let n_low = ((low_len / step_mm).ceil() as usize).clamp(2, 80);
                    let n_up = ((up_len / step_mm).ceil() as usize).clamp(2, 80);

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
                    emit_convex_bottom_cap(out, center, &sl.pts, obj_id);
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

                    // South lower + South upper
                    emit_roof_quad_facet(
                        out, c0_3, c1_3, ks1_3, ks0_3, n_u, n_low, roof_hm, roof_tile_mm,
                        roof_relief_mm, roof_mat_id, obj_id,
                    );
                    emit_roof_quad_facet(
                        out, ks0_3, ks1_3, r1_3, r0_3, n_u, n_up, roof_hm, roof_tile_mm,
                        roof_relief_mm, roof_mat_id, obj_id,
                    );
                    // North lower + North upper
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
                    let slope_len = d_mm.hypot(roof_h);
                    let n_u = ((w_mm / step_mm).ceil() as usize).clamp(2, 120);
                    let n_v = ((slope_len / step_mm).ceil() as usize).clamp(4, 120);

                    let edges = [
                        (c0, c1, n_u, z_eave, z_eave),
                        (c1, c2, n_v, z_eave, z_apex),
                        (c2, c3, n_u, z_apex, z_apex),
                        (c3, c0, n_v, z_apex, z_eave),
                    ];
                    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);
                    emit_convex_bottom_cap(out, center, &sl.pts, obj_id);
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
                roof_hm,
                roof_tile_mm,
                roof_relief_mm,
                roof_mat_id,
                obj,
                obj_seed,
                obj_id,
                z_floor_offset,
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
    roof_hm: &Heightmap,
    roof_tile_mm: f32,
    roof_relief_mm: f32,
    roof_mat_id: f32,
    obj: &VectorObject,
    obj_seed: u32,
    obj_id: f32,
    z_floor_offset: f32,
) {
    if corners.len() < 3 || signed_area(corners).abs() < 1.0 {
        return;
    }
    ensure_ccw(corners);
    let apex_2d = explicit_apex_2d.unwrap_or_else(|| compute_polygon_apex_2d(corners));

    let nc = corners.len();
    let mut edges = Vec::with_capacity(nc);
    let mut n_bases = Vec::with_capacity(nc);
    let mut perim_s = Vec::with_capacity(nc + 1);
    perim_s.push(0.0_f32);
    let mut cum = 0.0_f32;
    let mut max_slope_len = 2.0_f32;

    for i in 0..nc {
        let a = corners[i];
        let b = corners[(i + 1) % nc];
        let edge_len = a.distance(b);
        cum += edge_len;
        perim_s.push(cum);
        let min_seg = if smooth_organic { 1 } else { 2 };
        let n_b = ((edge_len / step_mm).ceil() as usize).clamp(min_seg, 96);
        n_bases.push(n_b);
        edges.push((a, b, n_b, z_eave, z_eave));
        let r_dist = a.distance(apex_2d);
        max_slope_len = max_slope_len.max(r_dist.hypot(roof_h));
    }
    let n_rows = ((max_slope_len / step_mm).ceil() as usize).clamp(4, 96);
    let (sl, local_heights) = build_explicit_subdivided_loop(&edges);

    // Use Lyon CDT bottom cap so even concave polygons/freehand loops stay watertight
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
    let (bot_verts, bot_tris) = tessellate_footprint_coarse(&fp, &sl.pts, &loop_range, &sub_arr);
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
        let round_divs = (total_perim / roof_tile_mm).round().max(1.0);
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
            let u_left = (perim_s[i] / total_perim) * round_divs;
            let u_right_interp = (perim_s[i + 1] / total_perim) * round_divs;
            let u_right_exact = if i_next == 0 { 0.0 } else { u_right_interp };
            emit_triangular_roof_facet(
                out,
                corners[i],
                corners[i_next],
                apex_2d,
                z_eave,
                z_apex,
                n_bases[i],
                n_rows,
                Some(SmoothRadialSeam {
                    n_left: n_rad[i],
                    n_right: n_rad[i_next],
                    slope_left: slope_rad[i],
                    slope_right: slope_rad[i_next],
                    u_left,
                    u_right_interp,
                    u_right_exact,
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

fn append_wall_columns(out: &mut WallMesh, obj: &VectorObject, scene: &SceneConfig) {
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

    for col in &obj.columns {
        let Some(&(center, along)) = verts_mm.get(col.vertex_idx) else {
            continue;
        };
        let perp = Vec2::new(-along.y, along.x);

        let default_h = if obj.is_roof() {
            let z_eave = obj.roof.eave_height_mm.max(0.8);
            let roof_h = obj.roof.roof_height_mm.clamp(2.0, 120.0);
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
                    (z0, square_16_2d(center, along, perp, r * 1.15, r * 1.15)),
                    (z1, square_16_2d(center, along, perp, r * 1.15, r * 1.15)),
                    (z2, fluted_circle_16_2d(center, along, perp, r * 1.06, r * 1.06)),
                    (z3, fluted_circle_16_2d(center, along, perp, r * 0.96, r * 0.96)),
                    (z4, fluted_circle_16_2d(center, along, perp, r * 0.92, r * 0.83)),
                    (z5, fluted_circle_16_2d(center, along, perp, r * 0.84, r * 0.76)),
                    (z6, fluted_circle_16_2d(center, along, perp, r * 1.04, r * 1.04)),
                    (z7, square_16_2d(center, along, perp, r * 1.16, r * 1.16)),
                    (z8, square_16_2d(center, along, perp, r * 1.16, r * 1.16)),
                    (z9, square_16_2d(center, along, perp, r * 1.04, r * 1.04)),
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
        emit_closed_tube(out, &rings_3d, mat_id, obj_id, smooth);
    }
}
