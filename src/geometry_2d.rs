use std::collections::{HashMap, HashSet};

use glam::{DVec2, Vec2};

use crate::model::{
    DoorFrameStyle, FillMode, GridConfig, GridType, SceneConfig, ShapeKind, VectorObject,
    WallConfig,
};

#[derive(Debug, Clone)]
pub struct Footprint2D {
    pub outer_ccw: Vec<Vec2>,
    pub holes_cw: Vec<Vec<Vec2>>,
    pub warning: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct DoorJambPlacement {
    pub door_id: u64,
    pub left_pos: Vec2,
    pub left_into_wall: Vec2,
    pub right_pos: Vec2,
    pub right_into_wall: Vec2,
}

#[derive(Debug, Clone)]
pub struct WindowSpan2D {
    pub window_idx: usize,
    pub window_id: u64,
    pub footprint: Footprint2D,
    pub left_pos: Vec2,
    pub right_pos: Vec2,
}

#[derive(Debug, Clone, Copy)]
pub struct RockPlacement {
    pub center: Vec2,
    pub rx: f32,
    pub ry: f32,
    pub height_mm: f32,
    pub rot_rad: f32,
    pub seed: u32,
}

pub fn point_in_footprint(p: Vec2, fp: &Footprint2D) -> bool {
    if !point_in_polygon(p, &fp.outer_ccw) {
        return false;
    }
    !fp.holes_cw.iter().any(|h| point_in_polygon(p, h))
}

pub fn min_dist_to_footprint(p: Vec2, fp: &Footprint2D) -> f32 {
    let mut best = min_dist_to_loop(p, &fp.outer_ccw);
    for h in &fp.holes_cw {
        best = best.min(min_dist_to_loop(p, h));
    }
    best
}

pub fn collect_wall_priority_footprints(
    scene: &SceneConfig,
    exclude_obj_id: u64,
) -> Vec<Footprint2D> {
    let target_floor = scene
        .objects
        .iter()
        .find(|o| o.id == exclude_obj_id)
        .map(|o| o.floor_level)
        .unwrap_or(0);
    let mut out = Vec::new();
    for other in &scene.objects {
        if !scene.is_object_active_in_scene(other)
            || other.id == exclude_obj_id
            || other.is_rocks()
            || other.is_standalone_floor()
        {
            continue;
        }
        if other.floor_level != target_floor && !scene.object_reaches_floor(other, target_floor) {
            continue;
        }
        if other.is_roof() || other.is_connector() {
            let sq_mm = scene.grid.square_size_mm().max(1.0);
            let (mut pts, _, _) = shape_centerline_points_mm(&other.kind, sq_mm);
            if pts.len() >= 3 && signed_area(&pts).abs() > 0.5 {
                ensure_ccw(&mut pts);
                out.push(Footprint2D {
                    outer_ccw: pts,
                    holes_cw: Vec::new(),
                    warning: None,
                });
            }
            continue;
        }
        let wall_t = other.effective_thickness_mm(scene).max(1.0);
        out.extend(build_shape_footprints_with_thickness(other, &scene.grid, wall_t));
        for ws in build_window_spans_with_thickness(other, &scene.grid, wall_t) {
            out.push(ws.footprint);
        }

        let half_w = (wall_t * 0.56).clamp(2.8, 7.5);
        let half_d = wall_t * 0.5 + (wall_t * 0.28).clamp(1.6, 4.5);
        for (door_idx, jamb) in compute_door_jambs_mm(other, &scene.grid) {
            let door = &other.doors[door_idx];
            if other.effective_door_frame(door, scene) == DoorFrameStyle::None {
                continue;
            }
            for (pos, into) in [
                (jamb.left_pos, jamb.left_into_wall),
                (jamb.right_pos, jamb.right_into_wall),
            ] {
                let c = pos + into * (half_w * 0.72);
                let along = into.normalize_or(Vec2::X);
                let perp = Vec2::new(-along.y, along.x);
                let hw = half_w * 1.2;
                let hd = half_d * 1.2;
                let outer_ccw = vec![
                    c - along * hw - perp * hd,
                    c + along * hw - perp * hd,
                    c + along * hw + perp * hd,
                    c - along * hw + perp * hd,
                ];
                out.push(Footprint2D {
                    outer_ccw,
                    holes_cw: Vec::new(),
                    warning: None,
                });
            }
        }
    }
    out
}

pub fn compute_rock_placements(
    obj: &VectorObject,
    grid: &GridConfig,
    blockers: &[Footprint2D],
    wall_margin_mm: f32,
) -> Vec<RockPlacement> {
    if !obj.is_rocks() {
        return Vec::new();
    }
    let square_mm = grid.square_size_mm();
    let (raw_pts, closed_flag, _) = shape_centerline_points_mm(&obj.kind, square_mm);
    let mut poly = clean_consecutive_dups(&raw_pts, closed_flag, 0.05);
    let area = signed_area(&poly).abs();
    if !closed_flag || poly.len() < 3 || area <= 1.0 {
        return Vec::new();
    }
    ensure_ccw(&mut poly);

    let mut holes_mm: Vec<Vec<Vec2>> = shape_holes_mm(&obj.kind, square_mm)
        .into_iter()
        .map(|h| clean_consecutive_dups(&h, true, 0.05))
        .filter(|h| h.len() >= 3 && signed_area(h).abs() > 1.0)
        .collect();
    for h in &mut holes_mm {
        ensure_ccw(h);
    }
    let hole_area: f32 = holes_mm.iter().map(|h| signed_area(h).abs()).sum();
    let area = (area - hole_area).max(1.0);

    let mut bmin = Vec2::splat(f32::MAX);
    let mut bmax = Vec2::splat(f32::MIN);
    for &p in &poly {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let bw = (bmax.x - bmin.x).max(1.0);
    let bh = (bmax.y - bmin.y).max(1.0);

    let min_r = obj.rocks.min_size_mm.clamp(2.0, 25.0);
    let max_r = obj.rocks.max_size_mm.max(min_r + 0.5).clamp(3.0, 50.0);
    let max_h = obj.rocks.max_height_mm.clamp(3.0, 120.0);
    let density = obj.rocks.density.clamp(0.15, 1.0);

    let min_edge_with_holes = |p: Vec2| -> f32 {
        let mut d = min_dist_to_loop(p, &poly);
        for h in &holes_mm {
            d = d.min(min_dist_to_loop(p, h));
        }
        d
    };

    let mut max_edge_d = min_r.max(4.0);
    for iy in 1..=10 {
        for ix in 1..=10 {
            let p = Vec2::new(
                bmin.x + bw * (ix as f32 / 11.0),
                bmin.y + bh * (iy as f32 / 11.0),
            );
            if point_in_polygon(p, &poly) && !holes_mm.iter().any(|h| point_in_polygon(p, h)) {
                max_edge_d = max_edge_d.max(min_edge_with_holes(p));
            }
        }
    }

    let mut rng_state = (obj.id as u32)
        .wrapping_mul(1_664_525)
        .wrapping_add(1_013_904_223)
        ^ obj.rocks.seed.wrapping_mul(2_654_435_761)
        ^ 0x9E37_79B9;
    let mut next_f32 = || -> f32 {
        rng_state = rng_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((rng_state >> 8) as f32) / 16_777_216.0
    };

    let clearance_from_blockers = |p: Vec2| -> f32 {
        if blockers.is_empty() {
            return f32::MAX;
        }
        let mut best = f32::MAX;
        for fp in blockers {
            if point_in_footprint(p, fp) {
                return -1.0;
            }
            best = best.min(min_dist_to_footprint(p, fp));
        }
        best
    };

    let mut placed: Vec<RockPlacement> = Vec::with_capacity(96);
    let cap_total = 160usize;

    let hero_r_lo = min_r.max(max_r * 0.62);
    let med_r_lo = min_r.max(max_r * 0.38);
    let med_r_hi = (max_r * 0.74).max(med_r_lo + 0.3);
    let small_r_hi = (min_r + (max_r - min_r) * 0.42).max(min_r + 0.3);

    let tiers: [(f32, f32, f32, f32, f32, usize, f32, f32, f32); 3] = [
        (
            hero_r_lo,
            max_r,
            0.68,
            1.0,
            0.56,
            ((area * density) / (std::f32::consts::PI * (0.8 * max_r).powi(2)) * 0.45)
                .round()
                .clamp(3.0, 36.0) as usize,
            0.0,
            0.45,
            1.12,
        ),
        (
            med_r_lo,
            med_r_hi,
            0.42,
            0.78,
            0.42,
            ((area * density) / (std::f32::consts::PI * (0.55 * max_r).powi(2)) * 0.55)
                .round()
                .clamp(5.0, 56.0) as usize,
            0.78,
            0.45,
            1.12,
        ),
        (
            min_r,
            small_r_hi,
            0.22,
            0.52,
            0.34,
            ((area * density) / (std::f32::consts::PI * min_r.powi(2)) * 0.45)
                .round()
                .clamp(6.0, 72.0) as usize,
            0.85,
            0.50,
            1.25,
        ),
    ];

    for (r_lo, r_hi, h_lo, h_hi, min_space, target_count, cluster_prob, sat_lo, sat_hi) in tiers {
        let mut added = 0usize;
        let max_attempts = target_count * 14;
        for _ in 0..max_attempts {
            if placed.len() >= cap_total || added >= target_count {
                break;
            }
            let r_raw = r_lo + (r_hi - r_lo) * next_f32();
            let c = if !placed.is_empty() && next_f32() < cluster_prob {
                let anchor_idx = (next_f32() * placed.len() as f32) as usize % placed.len();
                let anchor = placed[anchor_idx];
                let ang = next_f32() * std::f32::consts::TAU;
                let dist = (sat_lo + (sat_hi - sat_lo) * next_f32()) * (anchor.rx + r_raw);
                anchor.center + Vec2::new(ang.cos() * dist, ang.sin() * dist)
            } else {
                Vec2::new(bmin.x + bw * next_f32(), bmin.y + bh * next_f32())
            };

            if !point_in_polygon(c, &poly) || holes_mm.iter().any(|h| point_in_polygon(c, h)) {
                continue;
            }

            let clear = clearance_from_blockers(c) - wall_margin_mm;
            if clear <= 1.6 {
                continue;
            }

            let edge_d = min_edge_with_holes(c);
            let pile_factor = 0.45 + 0.55 * (edge_d / max_edge_d).clamp(0.0, 1.0).sqrt();

            let mut rx = r_raw;
            let mut ry = r_raw * (0.48 + 0.47 * next_f32());
            let mut height_mm = max_h * (h_lo + (h_hi - h_lo) * next_f32()) * pile_factor;

            let max_bound_r = edge_d + min_r * 0.55;
            if rx > max_bound_r {
                let s = (max_bound_r / rx).clamp(0.2, 1.0);
                rx *= s;
                ry *= s;
                height_mm *= s.clamp(0.5, 1.0);
            }

            if rx * 1.22 > clear {
                let s = clear / (rx * 1.22);
                rx *= s;
                ry *= s;
                height_mm *= s.clamp(0.45, 1.0);
            }

            if ry < 1.3 || rx < 1.5 || height_mm < 2.0 {
                continue;
            }

            let too_close = placed
                .iter()
                .any(|o| c.distance_squared(o.center) < (min_space * (rx + o.rx)).powi(2));
            if too_close {
                continue;
            }

            let rot_rad = next_f32() * std::f32::consts::TAU;
            let rock_seed = ((next_f32() * 16_777_216.0) as u32)
                ^ (placed.len() as u32).wrapping_mul(7919)
                ^ obj.rocks.seed;
            placed.push(RockPlacement {
                center: c,
                rx,
                ry,
                height_mm,
                rot_rad,
                seed: rock_seed,
            });
            added += 1;
        }
    }

    placed
}

pub fn snap_scalar(v: f32, increment: f32) -> f32 {
    if increment <= 0.0 {
        v
    } else {
        (v / increment).round() * increment
    }
}

pub fn snap_point(p: Vec2, increment: f32) -> Vec2 {
    if increment <= 0.0 {
        p
    } else {
        Vec2::new(snap_scalar(p.x, increment), snap_scalar(p.y, increment))
    }
}

const INV_SQRT_3: f32 = 0.577_350_26;
const HALF_SQRT_3: f32 = 0.866_025_4;

/// Origin of hex `(0, 0)` so the hex grid's first cell is tangent to `x = 0` and `y = 0`.
/// `cell` is the flat-to-flat hex spacing (1.0 in grid units or `square_size_mm()` in mm).
pub fn hex_origin(cell: f32, grid_type: GridType) -> Vec2 {
    match grid_type {
        GridType::HexPointyTop => Vec2::new(0.5 * cell, cell * INV_SQRT_3),
        GridType::HexFlatTop => Vec2::new(cell * INV_SQRT_3, 0.5 * cell),
        GridType::Square => Vec2::ZERO,
    }
}

pub fn hex_axial_to_world(q: i32, r: i32, cell: f32, origin: Vec2, grid_type: GridType) -> Vec2 {
    match grid_type {
        GridType::HexPointyTop => {
            origin + Vec2::new(cell * (q as f32 + 0.5 * r as f32), cell * HALF_SQRT_3 * r as f32)
        }
        GridType::HexFlatTop => {
            origin + Vec2::new(cell * HALF_SQRT_3 * q as f32, cell * (r as f32 + 0.5 * q as f32))
        }
        GridType::Square => origin + Vec2::new(q as f32 * cell, r as f32 * cell),
    }
}

fn cube_round(qf: f32, rf: f32) -> (i32, i32) {
    let sf = -qf - rf;
    let mut qi = qf.round();
    let mut ri = rf.round();
    let si = sf.round();

    let q_diff = (qi - qf).abs();
    let r_diff = (ri - rf).abs();
    let s_diff = (si - sf).abs();

    if q_diff > r_diff && q_diff > s_diff {
        qi = -ri - si;
    } else if r_diff > s_diff {
        ri = -qi - si;
    }
    (qi as i32, ri as i32)
}

pub fn world_to_hex_axial(p: Vec2, cell: f32, origin: Vec2, grid_type: GridType) -> (i32, i32) {
    let rel = (p - origin) / cell.max(1e-6);
    match grid_type {
        GridType::HexPointyTop => {
            let rf = rel.y * (2.0 * INV_SQRT_3);
            let qf = rel.x - rel.y * INV_SQRT_3;
            cube_round(qf, rf)
        }
        GridType::HexFlatTop => {
            let qf = rel.x * (2.0 * INV_SQRT_3);
            let rf = rel.y - rel.x * INV_SQRT_3;
            cube_round(qf, rf)
        }
        GridType::Square => (rel.x.round() as i32, rel.y.round() as i32),
    }
}

pub fn hex_corners(center: Vec2, cell: f32, grid_type: GridType) -> [Vec2; 6] {
    let r_out = cell * INV_SQRT_3;
    let start_ang = if grid_type == GridType::HexPointyTop {
        std::f32::consts::FRAC_PI_6
    } else {
        0.0
    };
    let mut out = [Vec2::ZERO; 6];
    for (k, slot) in out.iter_mut().enumerate() {
        let ang = start_ang + (k as f32) * std::f32::consts::FRAC_PI_3;
        *slot = center + Vec2::new(ang.cos() * r_out, ang.sin() * r_out);
    }
    out
}

pub fn snap_point_for_grid(p: Vec2, grid: &GridConfig) -> Vec2 {
    if grid.snap_increment <= 0.0 {
        return p;
    }
    if grid.grid_type == GridType::Square {
        return snap_point(p, grid.snap_increment);
    }
    let origin = hex_origin(1.0, grid.grid_type);
    let (q, r) = world_to_hex_axial(p, 1.0, origin, grid.grid_type);
    let c = hex_axial_to_world(q, r, 1.0, origin, grid.grid_type);
    let corners = hex_corners(c, 1.0, grid.grid_type);

    let mut best = c;
    let mut best_d2 = p.distance_squared(c);
    let mut consider = |cand: Vec2| {
        let d2 = p.distance_squared(cand);
        if d2 < best_d2 {
            best_d2 = d2;
            best = cand;
        }
    };

    for &cn in &corners {
        consider(cn);
    }
    if grid.snap_increment <= 0.75 {
        for i in 0..6 {
            let a = corners[i];
            let b = corners[(i + 1) % 6];
            let mid = 0.5 * (a + b);
            consider(mid);
            if grid.snap_increment <= 0.35 {
                consider(a.lerp(b, 0.25));
                consider(a.lerp(b, 0.75));
                consider(0.5 * (c + a));
                consider(0.5 * (c + mid));
            }
        }
    }
    best
}

pub fn snap_delta_for_grid(delta: Vec2, grid: &GridConfig) -> Vec2 {
    if grid.snap_increment <= 0.0 {
        return delta;
    }
    if grid.grid_type == GridType::Square {
        return snap_point(delta, grid.snap_increment);
    }
    let (q, r) = world_to_hex_axial(delta, grid.snap_increment, Vec2::ZERO, grid.grid_type);
    hex_axial_to_world(q, r, grid.snap_increment, Vec2::ZERO, grid.grid_type)
}

/// Exact distance from `p` to the nearest grid line (in mm) for Square or Hex grids.
pub fn grid_edge_distance_mm(p: Vec2, cell_mm: f32, grid_type: GridType) -> f32 {
    match grid_type {
        GridType::Square => {
            let rx = p.x.rem_euclid(cell_mm);
            let ry = p.y.rem_euclid(cell_mm);
            rx.min(cell_mm - rx).min(ry.min(cell_mm - ry))
        }
        GridType::HexPointyTop | GridType::HexFlatTop => {
            let origin = hex_origin(cell_mm, grid_type);
            let (q, r) = world_to_hex_axial(p, cell_mm, origin, grid_type);
            let c = hex_axial_to_world(q, r, cell_mm, origin, grid_type);
            let d = p - c;
            let (h0, h1, h2) = if grid_type == GridType::HexPointyTop {
                (
                    d.x.abs(),
                    (0.5 * d.x + HALF_SQRT_3 * d.y).abs(),
                    (-0.5 * d.x + HALF_SQRT_3 * d.y).abs(),
                )
            } else {
                (
                    d.y.abs(),
                    (HALF_SQRT_3 * d.x + 0.5 * d.y).abs(),
                    (HALF_SQRT_3 * d.x - 0.5 * d.y).abs(),
                )
            };
            (0.5 * cell_mm - h0.max(h1).max(h2)).max(0.0)
        }
    }
}

/// Liang-Barsky clip of segment `a -> b` against axis-aligned rectangle `[min_x, max_x] x [min_y, max_y]`.
pub fn clip_segment_to_rect(
    a: Vec2,
    b: Vec2,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
) -> Option<(Vec2, Vec2)> {
    let d = b - a;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;

    let checks = [
        (-d.x, a.x - min_x),
        (d.x, max_x - a.x),
        (-d.y, a.y - min_y),
        (d.y, max_y - a.y),
    ];
    for (p, q) in checks {
        if p.abs() < 1e-8 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    if t1 <= t0 + 1e-6 {
        return None;
    }
    Some((a + d * t0, a + d * t1))
}

fn hex_axial_bounds(
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    cell: f32,
    origin: Vec2,
    grid_type: GridType,
    pad: f32,
) -> (i32, i32, i32, i32) {
    let rect_corners = [
        Vec2::new(min_x - pad, min_y - pad),
        Vec2::new(max_x + pad, min_y - pad),
        Vec2::new(max_x + pad, max_y + pad),
        Vec2::new(min_x - pad, max_y + pad),
    ];
    let mut q_min = i32::MAX;
    let mut q_max = i32::MIN;
    let mut r_min = i32::MAX;
    let mut r_max = i32::MIN;
    for rc in rect_corners {
        let (q, r) = world_to_hex_axial(rc, cell, origin, grid_type);
        q_min = q_min.min(q);
        q_max = q_max.max(q);
        r_min = r_min.min(r);
        r_max = r_max.max(r);
    }
    (q_min - 2, q_max + 2, r_min - 2, r_max + 2)
}

/// Returns deduplicated hex grid line segments clipped strictly to `[min_x, max_x] x [min_y, max_y]`.
/// Emitting only edges 0, 1, and 2 per axial cell guarantees every interior edge appears exactly once.
pub fn build_hex_grid_segments(
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    cell: f32,
    grid_type: GridType,
) -> Vec<(Vec2, Vec2)> {
    if !grid_type.is_hex() || cell <= 1e-4 || max_x <= min_x || max_y <= min_y {
        return Vec::new();
    }
    let origin = hex_origin(cell, grid_type);
    let r_out = cell * INV_SQRT_3;
    let (q0, q1, r0, r1) = hex_axial_bounds(
        min_x,
        min_y,
        max_x,
        max_y,
        cell,
        origin,
        grid_type,
        r_out * 2.0,
    );
    let mut segs = Vec::new();
    for r in r0..=r1 {
        for q in q0..=q1 {
            let c = hex_axial_to_world(q, r, cell, origin, grid_type);
            let corners = hex_corners(c, cell, grid_type);
            for k in 0..3 {
                if let Some(clipped) = clip_segment_to_rect(
                    corners[k],
                    corners[k + 1],
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                ) {
                    segs.push(clipped);
                }
            }
        }
    }
    segs
}

/// Returns hex cell centers strictly inside `[min_x, max_x] x [min_y, max_y]`.
pub fn build_hex_grid_centers(
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    cell: f32,
    grid_type: GridType,
) -> Vec<Vec2> {
    if !grid_type.is_hex() || cell <= 1e-4 || max_x <= min_x || max_y <= min_y {
        return Vec::new();
    }
    let origin = hex_origin(cell, grid_type);
    let r_out = cell * INV_SQRT_3;
    let (q0, q1, r0, r1) = hex_axial_bounds(
        min_x,
        min_y,
        max_x,
        max_y,
        cell,
        origin,
        grid_type,
        r_out,
    );
    let mut centers = Vec::new();
    for r in r0..=r1 {
        for q in q0..=q1 {
            let c = hex_axial_to_world(q, r, cell, origin, grid_type);
            if c.x >= min_x && c.x <= max_x && c.y >= min_y && c.y <= max_y {
                centers.push(c);
            }
        }
    }
    centers
}

pub fn signed_area(pts: &[Vec2]) -> f32 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}

pub fn ensure_ccw(pts: &mut Vec<Vec2>) {
    if signed_area(pts) < 0.0 {
        pts.reverse();
    }
}

pub fn clean_consecutive_dups(pts: &[Vec2], closed: bool, eps: f32) -> Vec<Vec2> {
    let eps_sq = eps * eps;
    let mut out: Vec<Vec2> = Vec::with_capacity(pts.len());
    for &p in pts {
        if out.last().map_or(true, |last| last.distance_squared(p) > eps_sq) {
            out.push(p);
        }
    }
    if closed && out.len() >= 2 {
        while out.len() >= 2 && out.first().unwrap().distance_squared(*out.last().unwrap()) <= eps_sq
        {
            out.pop();
        }
    }
    out
}

pub fn rdp_simplify(pts: &[Vec2], epsilon: f32) -> Vec<Vec2> {
    if pts.len() < 3 || epsilon <= 0.0 {
        return pts.to_vec();
    }
    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;
    rdp_recurse(pts, 0, pts.len() - 1, epsilon, &mut keep);
    pts.iter()
        .enumerate()
        .filter_map(|(i, &p)| if keep[i] { Some(p) } else { None })
        .collect()
}

fn rdp_recurse(pts: &[Vec2], start: usize, end: usize, eps: f32, keep: &mut [bool]) {
    if end <= start + 1 {
        return;
    }
    let a = pts[start];
    let b = pts[end];
    let mut max_d = -1.0_f32;
    let mut max_i = start;
    for (i, &p) in pts.iter().enumerate().take(end).skip(start + 1) {
        let d = dist_point_to_segment(p, a, b);
        if d > max_d {
            max_d = d;
            max_i = i;
        }
    }
    if max_d > eps {
        keep[max_i] = true;
        rdp_recurse(pts, start, max_i, eps, keep);
        rdp_recurse(pts, max_i, end, eps, keep);
    }
}

pub fn chaikin_smooth(pts: &[Vec2], closed: bool, passes: u32) -> Vec<Vec2> {
    if pts.len() < 3 || passes == 0 {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    for _ in 0..passes.min(5) {
        let n = cur.len();
        if n < 3 {
            break;
        }
        let mut next = Vec::with_capacity(n * 2);
        if closed {
            for i in 0..n {
                let p0 = cur[i];
                let p1 = cur[(i + 1) % n];
                next.push(p0.lerp(p1, 0.25));
                next.push(p0.lerp(p1, 0.75));
            }
        } else {
            next.push(cur[0]);
            for i in 0..(n - 1) {
                let p0 = cur[i];
                let p1 = cur[i + 1];
                if i > 0 {
                    next.push(p0.lerp(p1, 0.25));
                }
                if i + 1 < n - 1 {
                    next.push(p0.lerp(p1, 0.75));
                }
            }
            next.push(cur[n - 1]);
        }
        cur = next;
    }
    cur
}

pub fn shape_centerline_points_grid(kind: &ShapeKind) -> (Vec<Vec2>, bool, bool) {
    match kind {
        ShapeKind::StraightPolyline { points, closed } => {
            let pts = points.iter().map(|&p| Vec2::from_array(p)).collect();
            (pts, *closed, false)
        }
        ShapeKind::FreehandSquiggle {
            points,
            closed,
            smooth_passes,
            ..
        } => {
            let raw: Vec<Vec2> = points.iter().map(|&p| Vec2::from_array(p)).collect();
            let smoothed = chaikin_smooth(&raw, *closed, *smooth_passes);
            (smoothed, *closed, true)
        }
        ShapeKind::Rectangle {
            min,
            max,
            rotation_rad,
        } => (
            rect_corners_grid(*min, *max, *rotation_rad).to_vec(),
            true,
            false,
        ),
        ShapeKind::Circle {
            center,
            radius,
            segments,
        } => {
            let c = Vec2::from_array(*center);
            let r = radius.abs().max(0.05);
            let segs = (*segments).clamp(8, 128) as usize;
            let pts = (0..segs)
                .map(|i| {
                    let ang = (i as f32) * (std::f32::consts::TAU / segs as f32);
                    c + Vec2::new(ang.cos() * r, ang.sin() * r)
                })
                .collect();
            (pts, true, false)
        }
        ShapeKind::Polygon {
            points,
            regular_info,
            ..
        } => {
            let raw = if let Some(info) = regular_info {
                info.compute_points()
            } else {
                points.clone()
            };
            let pts = raw.iter().map(|&p| Vec2::from_array(p)).collect();
            (pts, true, false)
        }
    }
}

pub fn shape_holes_grid(kind: &ShapeKind) -> Vec<Vec<Vec2>> {
    match kind {
        ShapeKind::Polygon { holes, .. } => holes
            .iter()
            .map(|h| h.iter().map(|&p| Vec2::from_array(p)).collect())
            .collect(),
        _ => Vec::new(),
    }
}

pub fn shape_holes_mm(kind: &ShapeKind, square_mm: f32) -> Vec<Vec<Vec2>> {
    shape_holes_grid(kind)
        .into_iter()
        .map(|mut h| {
            for p in &mut h {
                *p *= square_mm;
            }
            h
        })
        .collect()
}

pub fn shape_centerline_points_mm(kind: &ShapeKind, square_mm: f32) -> (Vec<Vec2>, bool, bool) {
    let (mut pts, closed, is_freehand) = shape_centerline_points_grid(kind);
    for p in &mut pts {
        *p *= square_mm;
    }
    (pts, closed, is_freehand)
}

pub fn snap_polygon_angle(angle_rad: f32, sides: u32) -> f32 {
    let s = sides.max(3) as f32;
    let step = if sides % 2 == 1 {
        std::f32::consts::PI / (2.0 * s)
    } else if sides == 4 || sides == 6 {
        std::f32::consts::PI / 12.0
    } else {
        std::f32::consts::PI / s
    };
    (angle_rad / step).round() * step
}

fn centerline_cum_lengths(pts: &[Vec2], closed: bool) -> Vec<f32> {
    let n = pts.len();
    if n < 2 {
        return vec![0.0];
    }
    let seg_count = if closed { n } else { n - 1 };
    let mut cum = Vec::with_capacity(seg_count + 1);
    cum.push(0.0);
    let mut acc = 0.0_f32;
    for i in 0..seg_count {
        acc += pts[i].distance(pts[(i + 1) % n]);
        cum.push(acc);
    }
    cum
}

pub fn sample_centerline_at_t(pts: &[Vec2], closed: bool, t: f32) -> Option<(Vec2, Vec2)> {
    let n = pts.len();
    if n < 2 {
        return None;
    }
    let cum = centerline_cum_lengths(pts, closed);
    let total = *cum.last().unwrap_or(&0.0);
    if total <= 1e-6 {
        return None;
    }
    let seg_count = cum.len() - 1;
    let target_s = t.clamp(0.0, 1.0) * total;

    for i in 0..seg_count {
        let s0 = cum[i];
        let s1 = cum[i + 1];
        let seg_len = s1 - s0;
        if seg_len <= 1e-6 {
            continue;
        }
        if target_s <= s1 + 1e-5 || i == seg_count - 1 {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let u = ((target_s - s0) / seg_len).clamp(0.0, 1.0);
            let pos = a.lerp(b, u);
            let tan = (b - a).normalize_or_zero();
            return Some((pos, tan));
        }
    }
    None
}

pub fn project_point_onto_centerline(
    pt_grid: Vec2,
    kind: &ShapeKind,
    snap_increment: f32,
) -> Option<(f32, Vec2, Vec2, f32)> {
    let (t, pos, tan, dist, _) =
        project_point_onto_centerline_with_midpoint(pt_grid, kind, snap_increment, false, 0.0)?;
    Some((t, pos, tan, dist))
}

pub fn project_point_onto_centerline_with_midpoint(
    pt_grid: Vec2,
    kind: &ShapeKind,
    snap_increment: f32,
    midpoint_snap: bool,
    midpoint_tol_grid: f32,
) -> Option<(f32, Vec2, Vec2, f32, bool)> {
    let (pts, closed, _) = shape_centerline_points_grid(kind);
    let n = pts.len();
    if n < 2 {
        return None;
    }
    let cum = centerline_cum_lengths(&pts, closed);
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len <= 1e-5 {
        return None;
    }
    let seg_count = cum.len() - 1;

    let mut best_dist = f32::MAX;
    let mut best_i = 0usize;
    let mut best_u = 0.0_f32;
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let ab = b - a;
        let len_sq = ab.length_squared();
        if len_sq < 1e-10 {
            continue;
        }
        let u = ((pt_grid - a).dot(ab) / len_sq).clamp(0.0, 1.0);
        let proj = a + ab * u;
        let d = pt_grid.distance(proj);
        if d < best_dist {
            best_dist = d;
            best_i = i;
            best_u = u;
        }
    }
    if best_dist == f32::MAX {
        return None;
    }

    let a = pts[best_i];
    let b = pts[(best_i + 1) % n];
    let seg_start_s = cum[best_i];
    let seg_len = cum[best_i + 1] - seg_start_s;
    let s_raw = seg_start_s + best_u * seg_len;
    let mut s = s_raw;
    let mut snapped_to_midpoint = false;

    let supports_seg_midpoint =
        !matches!(kind, ShapeKind::Circle { .. } | ShapeKind::FreehandSquiggle { .. });
    if midpoint_snap && supports_seg_midpoint && seg_len >= 0.25 && midpoint_tol_grid > 0.0 {
        let mid_s = seg_start_s + 0.5 * seg_len;
        let eff_tol = midpoint_tol_grid.min(seg_len * 0.30);
        if (s_raw - mid_s).abs() <= eff_tol {
            s = mid_s;
            snapped_to_midpoint = true;
        }
    }

    if !snapped_to_midpoint && snap_increment > 0.0 {
        if (b.y - a.y).abs() < 1e-4 {
            let x_min = a.x.min(b.x);
            let x_max = a.x.max(b.x);
            let sx = snap_scalar(a.x + (b.x - a.x) * best_u, snap_increment).clamp(x_min, x_max);
            s = seg_start_s + (sx - a.x).abs();
        } else if (b.x - a.x).abs() < 1e-4 {
            let y_min = a.y.min(b.y);
            let y_max = a.y.max(b.y);
            let sy = snap_scalar(a.y + (b.y - a.y) * best_u, snap_increment).clamp(y_min, y_max);
            s = seg_start_s + (sy - a.y).abs();
        } else {
            s = snap_scalar(s, snap_increment).clamp(0.0, total_len);
        }
    }

    let t_norm = if closed && (total_len - s).abs() < 1e-5 {
        0.0
    } else {
        (s / total_len).clamp(0.0, 1.0)
    };
    let (pos, tan) = sample_centerline_at_t(&pts, closed, t_norm)?;
    Some((t_norm, pos, tan, best_dist, snapped_to_midpoint))
}

fn eval_centerline_at_s(pts: &[Vec2], cum: &[f32], s: f32) -> (usize, Vec2) {
    let n = pts.len();
    let seg_count = cum.len() - 1;
    let s_clamped = s.clamp(0.0, cum[seg_count]);
    for i in 0..seg_count {
        let s0 = cum[i];
        let s1 = cum[i + 1];
        let seg_len = s1 - s0;
        if seg_len <= 1e-7 {
            continue;
        }
        if s_clamped <= s1 + 1e-6 || i == seg_count - 1 {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let u = ((s_clamped - s0) / seg_len).clamp(0.0, 1.0);
            return (i, a.lerp(b, u));
        }
    }
    (0, pts[0])
}

fn extract_centerline_span(
    pts: &[Vec2],
    cum: &[f32],
    s0: f32,
    s1: f32,
    eps_dup: f32,
) -> Vec<Vec2> {
    let n = pts.len();
    let (i0, p0) = eval_centerline_at_s(pts, cum, s0);
    let (i1, p1) = eval_centerline_at_s(pts, cum, s1);
    let mut out = vec![p0];
    for seg_end_idx in (i0 + 1)..=i1 {
        let p = pts[seg_end_idx % n];
        if out.last().map_or(true, |last| last.distance(p) > eps_dup) {
            out.push(p);
        }
    }
    if out.last().map_or(true, |last| last.distance(p1) > eps_dup) {
        out.push(p1);
    }
    out
}

pub struct SplitChain2D {
    pub pts: Vec<Vec2>,
    pub cut_start: bool,
    pub cut_end: bool,
}

pub fn split_centerline_by_openings(
    pts: &[Vec2],
    closed: bool,
    openings: &[(f32, f32)],
    unit_scale: f32,
) -> Vec<Vec<Vec2>> {
    split_centerline_by_openings_with_caps(pts, closed, openings, unit_scale)
        .into_iter()
        .map(|c| c.pts)
        .collect()
}

pub fn split_centerline_by_openings_with_caps(
    pts: &[Vec2],
    closed: bool,
    openings: &[(f32, f32)],
    unit_scale: f32,
) -> Vec<SplitChain2D> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let cum = centerline_cum_lengths(pts, closed);
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len <= 1e-5 {
        return Vec::new();
    }
    if openings.is_empty() {
        if closed {
            let mut full = pts.to_vec();
            full.push(pts[0]);
            return vec![SplitChain2D {
                pts: full,
                cut_start: false,
                cut_end: false,
            }];
        } else {
            return vec![SplitChain2D {
                pts: pts.to_vec(),
                cut_start: false,
                cut_end: false,
            }];
        }
    }

    let min_span = 0.05 * unit_scale.max(0.01);
    let eps_dup = 1e-4 * unit_scale.max(0.01);
    let mut cutouts: Vec<(f32, f32)> = Vec::new();

    for &(t_pos, width_squares) in openings {
        let s_c = t_pos.clamp(0.0, 1.0) * total_len;
        let h = 0.5 * width_squares.max(0.05) * unit_scale;
        if closed {
            if 2.0 * h >= total_len - eps_dup {
                cutouts.push((0.0, total_len));
            } else {
                let a = s_c - h;
                let b = s_c + h;
                if a < 0.0 {
                    cutouts.push((0.0, b));
                    cutouts.push((total_len + a, total_len));
                } else if b > total_len {
                    cutouts.push((a, total_len));
                    cutouts.push((0.0, b - total_len));
                } else {
                    cutouts.push((a, b));
                }
            }
        } else {
            let a = (s_c - h).max(0.0);
            let b = (s_c + h).min(total_len);
            if b - a > eps_dup {
                cutouts.push((a, b));
            }
        }
    }

    cutouts.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut merged: Vec<(f32, f32)> = Vec::new();
    for (a, b) in cutouts {
        if let Some(last) = merged.last_mut() {
            if a <= last.1 + eps_dup {
                last.1 = last.1.max(b);
                continue;
            }
        }
        merged.push((a, b));
    }

    let has_cuts = !merged.is_empty();
    let mut spans: Vec<(f32, f32)> = Vec::new();
    let mut cursor = 0.0_f32;
    for (c0, c1) in merged {
        if c0 - cursor > eps_dup {
            spans.push((cursor, c0));
        }
        cursor = cursor.max(c1);
    }
    if total_len - cursor > eps_dup {
        spans.push((cursor, total_len));
    }

    let joins_seam = closed
        && spans.len() >= 2
        && spans[0].0 <= eps_dup
        && spans.last().unwrap().1 >= total_len - eps_dup;

    let mut result: Vec<SplitChain2D> = Vec::with_capacity(spans.len());
    if joins_seam {
        let first_span = spans[0];
        let last_span = spans[spans.len() - 1];
        let combined_len = (last_span.1 - last_span.0) + (first_span.1 - first_span.0);
        if combined_len >= min_span {
            let mut joined = extract_centerline_span(pts, &cum, last_span.0, last_span.1, eps_dup);
            let head = extract_centerline_span(pts, &cum, first_span.0, first_span.1, eps_dup);
            let skip = joined
                .last()
                .zip(head.first())
                .map_or(false, |(a, b)| a.distance(*b) <= eps_dup);
            let start_i = if skip { 1 } else { 0 };
            joined.extend_from_slice(&head[start_i..]);
            if joined.len() >= 2 {
                result.push(SplitChain2D {
                    pts: joined,
                    cut_start: true,
                    cut_end: true,
                });
            }
        }
        for &(s0, s1) in &spans[1..(spans.len() - 1)] {
            if s1 - s0 >= min_span {
                let seg = extract_centerline_span(pts, &cum, s0, s1, eps_dup);
                if seg.len() >= 2 {
                    result.push(SplitChain2D {
                        pts: seg,
                        cut_start: true,
                        cut_end: true,
                    });
                }
            }
        }
    } else {
        for &(s0, s1) in &spans {
            if s1 - s0 >= min_span {
                let seg = extract_centerline_span(pts, &cum, s0, s1, eps_dup);
                if seg.len() >= 2 {
                    let (cut_start, cut_end) = if closed {
                        (has_cuts, has_cuts)
                    } else {
                        (s0 > eps_dup, s1 < total_len - eps_dup)
                    };
                    result.push(SplitChain2D {
                        pts: seg,
                        cut_start,
                        cut_end,
                    });
                }
            }
        }
    }

    result
}

#[allow(dead_code)]
pub fn build_window_spans_mm(
    obj: &VectorObject,
    grid: &GridConfig,
    wall: &WallConfig,
) -> Vec<WindowSpan2D> {
    let thickness = obj.custom_thickness_mm.unwrap_or(wall.thickness_mm);
    build_window_spans_with_thickness(obj, grid, thickness)
}

pub fn build_window_spans_with_thickness(
    obj: &VectorObject,
    grid: &GridConfig,
    thickness_mm: f32,
) -> Vec<WindowSpan2D> {
    if !obj.supports_doors() || obj.windows.is_empty() {
        return Vec::new();
    }
    let square_mm = grid.square_size_mm();
    let thickness = thickness_mm.max(0.5);
    let half_t_win = (thickness * 0.5 - 0.03).max(0.2);

    let (raw_pts, closed_flag, is_freehand) = shape_centerline_points_mm(&obj.kind, square_mm);
    let pts = clean_consecutive_dups(&raw_pts, closed_flag, 0.05);
    let n = pts.len();
    if n < 2 {
        return Vec::new();
    }
    let enclosed = closed_flag && n >= 3 && signed_area(&pts).abs() > 1.0;
    let cum = centerline_cum_lengths(&pts, enclosed);
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len <= 1e-4 {
        return Vec::new();
    }

    // Collect merged door cutouts so windows overlapping a doorway are skipped
    let mut door_cutouts: Vec<(f32, f32)> = Vec::new();
    for d in &obj.doors {
        let s_c = d.t.clamp(0.0, 1.0) * total_len;
        let h = 0.5 * d.width_squares.max(0.05) * square_mm;
        if enclosed {
            if 2.0 * h >= total_len - 0.1 {
                door_cutouts.push((0.0, total_len));
            } else if s_c - h < 0.0 {
                door_cutouts.push((0.0, s_c + h));
                door_cutouts.push((total_len + s_c - h, total_len));
            } else if s_c + h > total_len {
                door_cutouts.push((s_c - h, total_len));
                door_cutouts.push((0.0, s_c + h - total_len));
            } else {
                door_cutouts.push((s_c - h, s_c + h));
            }
        } else {
            let a = (s_c - h).max(0.0);
            let b = (s_c + h).min(total_len);
            if b > a {
                door_cutouts.push((a, b));
            }
        }
    }

    let eps_dup = 1e-4 * square_mm.max(1.0);
    let overlap = 0.45_f32;
    let mut out = Vec::with_capacity(obj.windows.len());

    for (window_idx, w) in obj.windows.iter().enumerate() {
        let s_c = w.t.clamp(0.0, 1.0) * total_len;
        if door_cutouts.iter().any(|&(a, b)| s_c >= a && s_c <= b) {
            continue;
        }
        let h = 0.5 * w.width_squares.max(0.05) * square_mm;
        let (s_left, s_right, s0, s1) = if enclosed {
            if 2.0 * (h + overlap) >= total_len - 1.0 {
                continue;
            }
            let sl = (s_c - h).rem_euclid(total_len);
            let sr = (s_c + h).rem_euclid(total_len);
            (
                sl,
                sr,
                (sl - overlap).rem_euclid(total_len),
                (sr + overlap).rem_euclid(total_len),
            )
        } else {
            let sl = (s_c - h).max(0.0);
            let sr = (s_c + h).min(total_len);
            if sr - sl < 1.0 {
                continue;
            }
            (sl, sr, (sl - overlap).max(0.0), (sr + overlap).min(total_len))
        };

        let (_seg_l, left_pos) = eval_centerline_at_s(&pts, &cum, s_left);
        let (_seg_r, right_pos) = eval_centerline_at_s(&pts, &cum, s_right);
        if right_pos.distance_squared(left_pos) < 1.0 {
            continue;
        }

        let chain = if enclosed && s0 > s1 {
            let mut joined = extract_centerline_span(&pts, &cum, s0, total_len, eps_dup);
            let tail = extract_centerline_span(&pts, &cum, 0.0, s1, eps_dup);
            let skip = joined
                .last()
                .zip(tail.first())
                .map_or(false, |(a, b)| a.distance(*b) <= eps_dup);
            let start_i = if skip { 1 } else { 0 };
            joined.extend_from_slice(&tail[start_i..]);
            joined
        } else {
            extract_centerline_span(&pts, &cum, s0, s1, eps_dup)
        };
        if chain.len() < 2 {
            continue;
        }

        let mut outer = if is_freehand {
            offset_open_polyline_rounded_caps(&chain, half_t_win, false, false)
        } else {
            offset_open_polyline_miter(&chain, half_t_win)
        };
        untangle_self_intersections(&mut outer);
        outer = clean_consecutive_dups(&outer, true, 0.05);
        if outer.len() < 3 || signed_area(&outer).abs() < 0.5 {
            continue;
        }
        ensure_ccw(&mut outer);

        out.push(WindowSpan2D {
            window_idx,
            window_id: w.id,
            footprint: Footprint2D {
                outer_ccw: outer,
                holes_cw: Vec::new(),
                warning: None,
            },
            left_pos,
            right_pos,
        });
    }

    out
}

#[derive(Debug, Clone)]
pub struct DoorSpan2D {
    pub door_idx: usize,
    #[allow(dead_code)]
    pub door_id: u64,
    pub footprint: Footprint2D,
    #[allow(dead_code)]
    pub left_pos: Vec2,
    #[allow(dead_code)]
    pub right_pos: Vec2,
}

pub fn build_door_spans_with_thickness(
    obj: &VectorObject,
    grid: &GridConfig,
    thickness_mm: f32,
) -> Vec<DoorSpan2D> {
    if !obj.supports_doors() || obj.doors.is_empty() {
        return Vec::new();
    }
    let square_mm = grid.square_size_mm();
    let thickness = thickness_mm.max(0.5);
    let half_t_door = (thickness * 0.5 - 0.03).max(0.2);

    let (raw_pts, closed_flag, is_freehand) = shape_centerline_points_mm(&obj.kind, square_mm);
    let pts = clean_consecutive_dups(&raw_pts, closed_flag, 0.05);
    let n = pts.len();
    if n < 2 {
        return Vec::new();
    }
    let enclosed = closed_flag && n >= 3 && signed_area(&pts).abs() > 1.0;
    let cum = centerline_cum_lengths(&pts, enclosed);
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len <= 1e-4 {
        return Vec::new();
    }

    let eps_dup = 1e-4 * square_mm.max(1.0);
    let overlap = 0.45_f32;
    let mut out = Vec::with_capacity(obj.doors.len());

    for (door_idx, d) in obj.doors.iter().enumerate() {
        let s_c = d.t.clamp(0.0, 1.0) * total_len;
        let h = 0.5 * d.width_squares.max(0.05) * square_mm;
        let (s_left, s_right, s0, s1) = if enclosed {
            if 2.0 * (h + overlap) >= total_len - 1.0 {
                continue;
            }
            let sl = (s_c - h).rem_euclid(total_len);
            let sr = (s_c + h).rem_euclid(total_len);
            (
                sl,
                sr,
                (sl - overlap).rem_euclid(total_len),
                (sr + overlap).rem_euclid(total_len),
            )
        } else {
            let sl = (s_c - h).max(0.0);
            let sr = (s_c + h).min(total_len);
            if sr - sl < 1.0 {
                continue;
            }
            (sl, sr, (sl - overlap).max(0.0), (sr + overlap).min(total_len))
        };

        let (_seg_l, left_pos) = eval_centerline_at_s(&pts, &cum, s_left);
        let (_seg_r, right_pos) = eval_centerline_at_s(&pts, &cum, s_right);
        if right_pos.distance_squared(left_pos) < 1.0 {
            continue;
        }

        let chain = if enclosed && s0 > s1 {
            let mut joined = extract_centerline_span(&pts, &cum, s0, total_len, eps_dup);
            let tail = extract_centerline_span(&pts, &cum, 0.0, s1, eps_dup);
            let skip = joined
                .last()
                .zip(tail.first())
                .map_or(false, |(a, b)| a.distance(*b) <= eps_dup);
            let start_i = if skip { 1 } else { 0 };
            joined.extend_from_slice(&tail[start_i..]);
            joined
        } else {
            extract_centerline_span(&pts, &cum, s0, s1, eps_dup)
        };
        if chain.len() < 2 {
            continue;
        }

        let mut outer = if is_freehand {
            offset_open_polyline_rounded_caps(&chain, half_t_door, false, false)
        } else {
            offset_open_polyline_miter(&chain, half_t_door)
        };
        untangle_self_intersections(&mut outer);
        outer = clean_consecutive_dups(&outer, true, 0.05);
        if outer.len() < 3 || signed_area(&outer).abs() < 0.5 {
            continue;
        }
        ensure_ccw(&mut outer);

        out.push(DoorSpan2D {
            door_idx,
            door_id: d.id,
            footprint: Footprint2D {
                outer_ccw: outer,
                holes_cw: Vec::new(),
                warning: None,
            },
            left_pos,
            right_pos,
        });
    }

    out
}

pub fn compute_door_jambs_mm(
    obj: &VectorObject,
    grid: &GridConfig,
) -> Vec<(usize, DoorJambPlacement)> {
    if !obj.supports_doors() || obj.doors.is_empty() {
        return Vec::new();
    }
    let square_mm = grid.square_size_mm();
    let (raw_pts, closed_flag, _) = shape_centerline_points_mm(&obj.kind, square_mm);
    let pts = clean_consecutive_dups(&raw_pts, closed_flag, 0.05);
    let n = pts.len();
    if n < 2 {
        return Vec::new();
    }
    let enclosed = closed_flag && n >= 3 && signed_area(&pts).abs() > 1.0;
    let cum = centerline_cum_lengths(&pts, enclosed);
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len <= 1e-4 {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(obj.doors.len());
    for (idx, d) in obj.doors.iter().enumerate() {
        let s_c = d.t.clamp(0.0, 1.0) * total_len;
        let h = 0.5 * d.width_squares.max(0.05) * square_mm;
        let (s_left, s_right) = if enclosed {
            if 2.0 * h >= total_len - 1.0 {
                continue;
            }
            ((s_c - h).rem_euclid(total_len), (s_c + h).rem_euclid(total_len))
        } else {
            let sl = (s_c - h).max(0.0);
            let sr = (s_c + h).min(total_len);
            if sr - sl < 1.0 {
                continue;
            }
            (sl, sr)
        };

        let (seg_l, left_pos) = eval_centerline_at_s(&pts, &cum, s_left);
        let tan_l = (pts[(seg_l + 1) % n] - pts[seg_l]).normalize_or_zero();
        let left_into_wall = -tan_l;

        let (seg_r, right_pos) = eval_centerline_at_s(&pts, &cum, s_right);
        let tan_r = (pts[(seg_r + 1) % n] - pts[seg_r]).normalize_or_zero();
        let right_into_wall = tan_r;

        if left_into_wall.length_squared() < 0.1 || right_into_wall.length_squared() < 0.1 {
            continue;
        }

        out.push((
            idx,
            DoorJambPlacement {
                door_id: d.id,
                left_pos,
                left_into_wall,
                right_pos,
                right_into_wall,
            },
        ));
    }
    out
}

pub fn build_floor_footprint_mm(obj: &VectorObject, grid: &GridConfig) -> Option<Footprint2D> {
    if !obj.has_floor() {
        return None;
    }
    let square_mm = grid.square_size_mm();
    let (raw_pts, closed_flag, _) = shape_centerline_points_mm(&obj.kind, square_mm);
    let mut pts = clean_consecutive_dups(&raw_pts, closed_flag, 0.05);
    if !closed_flag || pts.len() < 3 || signed_area(&pts).abs() <= 1.0 {
        return None;
    }
    ensure_ccw(&mut pts);
    let holes_cw: Vec<Vec<Vec2>> = shape_holes_mm(&obj.kind, square_mm)
        .into_iter()
        .filter_map(|h| {
            let mut ch = clean_consecutive_dups(&h, true, 0.05);
            if ch.len() >= 3 && signed_area(&ch).abs() > 1.0 {
                ensure_ccw(&mut ch);
                ch.reverse();
                Some(ch)
            } else {
                None
            }
        })
        .collect();
    Some(Footprint2D {
        outer_ccw: pts,
        holes_cw,
        warning: None,
    })
}

/// Exact 2D projection of a spiral staircase onto the XY plane in grid units:
/// returns `(outer_ccw, optional_inner_hole_cw)`.
/// - `sweep >= 359.5°` with `r_in > 0` returns a full outer CCW circle and a CW inner-well hole.
/// - `sweep >= 359.5°` with `r_in == 0` returns a full outer CCW disk.
/// - `sweep < 359.5°` returns a single closed CCW sector or annular C-sector polygon.
pub fn spiral_stairs_projection_loops_grid(
    center: [f32; 2],
    radius: f32,
    width_squares: f32,
    start_angle_deg: f32,
    sweep_deg: f32,
    clockwise: bool,
) -> (Vec<Vec2>, Option<Vec<Vec2>>) {
    let c = Vec2::from_array(center);
    let r_out = radius.abs().max(0.2);
    let w = width_squares.clamp(0.15_f32.min(r_out), r_out);
    let r_in_raw = (r_out - w).max(0.0);
    let has_hole = r_in_raw >= 0.07;
    let sweep = sweep_deg.clamp(45.0, 360.0);
    let start_rad = start_angle_deg.to_radians();

    if sweep >= 359.5 {
        let n = 36usize;
        let outer_ccw: Vec<Vec2> = (0..n)
            .map(|k| {
                let ang = start_rad + (k as f32 / n as f32) * std::f32::consts::TAU;
                c + Vec2::new(ang.cos(), ang.sin()) * r_out
            })
            .collect();
        let inner_hole_cw = if has_hole {
            Some(
                (0..n)
                    .map(|k| {
                        let ang = start_rad - (k as f32 / n as f32) * std::f32::consts::TAU;
                        c + Vec2::new(ang.cos(), ang.sin()) * r_in_raw
                    })
                    .collect(),
            )
        } else {
            None
        };
        (outer_ccw, inner_hole_cw)
    } else {
        let sweep_rad = sweep.to_radians();
        let (a_start, a_end) = if clockwise {
            (start_rad - sweep_rad, start_rad)
        } else {
            (start_rad, start_rad + sweep_rad)
        };
        let n_arc = ((sweep / 10.0).ceil() as usize).clamp(8, 36);
        let mut outer_ccw = Vec::with_capacity(if has_hole { 2 * (n_arc + 1) } else { n_arc + 2 });
        if has_hole {
            for k in 0..=n_arc {
                let t = k as f32 / n_arc as f32;
                let ang = a_start + (a_end - a_start) * t;
                outer_ccw.push(c + Vec2::new(ang.cos(), ang.sin()) * r_out);
            }
            for k in 0..=n_arc {
                let t = 1.0 - (k as f32 / n_arc as f32);
                let ang = a_start + (a_end - a_start) * t;
                outer_ccw.push(c + Vec2::new(ang.cos(), ang.sin()) * r_in_raw);
            }
        } else {
            outer_ccw.push(c);
            for k in 0..=n_arc {
                let t = k as f32 / n_arc as f32;
                let ang = a_start + (a_end - a_start) * t;
                outer_ccw.push(c + Vec2::new(ang.cos(), ang.sin()) * r_out);
            }
        }
        (outer_ccw, None)
    }
}

pub fn build_floor_footprints_for_scene_mm(
    obj: &VectorObject,
    scene: &SceneConfig,
) -> Vec<Footprint2D> {
    let Some(base_fp) = build_floor_footprint_mm(obj, &scene.grid) else {
        return Vec::new();
    };
    if obj.floor_level == 0 {
        return vec![base_fp];
    }

    let Some((bmin, bmax)) = obj.kind.grid_aabb_approx() else {
        return vec![base_fp];
    };
    let mut cutters: Vec<Region2D> = Vec::new();
    for other in &scene.objects {
        if !scene.is_object_active_in_scene(other)
            || other.floor_level + 1 != obj.floor_level
            || !other.cuts_upper_floor()
        {
            continue;
        }
        if let Some((cmin, cmax)) = other.kind.grid_aabb_approx() {
            if cmax[0] < bmin[0] - 0.05
                || bmax[0] < cmin[0] - 0.05
                || cmax[1] < bmin[1] - 0.05
                || bmax[1] < cmin[1] - 0.05
            {
                continue;
            }
        }
        if other.is_spiral_stairs() {
            if let ShapeKind::Circle { center, radius, .. } = other.kind {
                let (mut c_outer, opt_hole) = spiral_stairs_projection_loops_grid(
                    center,
                    radius,
                    other.stairs.spiral_width_squares,
                    other.stairs.spiral_start_angle_deg,
                    other.stairs.spiral_sweep_deg,
                    other.stairs.spiral_clockwise,
                );
                if c_outer.len() >= 3 && signed_area(&c_outer).abs() > 1e-5 {
                    ensure_ccw(&mut c_outer);
                    let holes = if let Some(mut h_cw) = opt_hole {
                        ensure_ccw(&mut h_cw);
                        h_cw.reverse();
                        vec![h_cw
                            .into_iter()
                            .map(|p| glam::DVec2::new(p.x as f64, p.y as f64))
                            .collect()]
                    } else {
                        Vec::new()
                    };
                    cutters.push(Region2D {
                        outer: c_outer
                            .into_iter()
                            .map(|p| glam::DVec2::new(p.x as f64, p.y as f64))
                            .collect(),
                        holes,
                    });
                }
            }
            continue;
        }
        let (c_raw, c_closed, _) = shape_centerline_points_grid(&other.kind);
        let mut c_outer = clean_consecutive_dups(&c_raw, c_closed, 1e-4);
        if c_closed && c_outer.len() >= 3 && signed_area(&c_outer).abs() > 1e-5 {
            ensure_ccw(&mut c_outer);
            cutters.push(Region2D {
                outer: c_outer
                    .into_iter()
                    .map(|p| glam::DVec2::new(p.x as f64, p.y as f64))
                    .collect(),
                holes: Vec::new(),
            });
        }
    }

    if cutters.is_empty() {
        return vec![base_fp];
    }

    let (pts, closed_flag, _) = shape_centerline_points_grid(&obj.kind);
    let mut outer = clean_consecutive_dups(&pts, closed_flag, 1e-4);
    if !closed_flag || outer.len() < 3 || signed_area(&outer).abs() <= 1e-5 {
        return vec![base_fp];
    }
    ensure_ccw(&mut outer);
    let holes_f64: Vec<Vec<glam::DVec2>> = shape_holes_grid(&obj.kind)
        .into_iter()
        .filter_map(|h| {
            let mut ch = clean_consecutive_dups(&h, true, 1e-4);
            if ch.len() >= 3 && signed_area(&ch).abs() > 1e-5 {
                ensure_ccw(&mut ch);
                ch.reverse();
                Some(
                    ch.into_iter()
                        .map(|p| glam::DVec2::new(p.x as f64, p.y as f64))
                        .collect(),
                )
            } else {
                None
            }
        })
        .collect();

    let mut regions = Vec::with_capacity(1 + cutters.len());
    regions.push(Region2D {
        outer: outer
            .into_iter()
            .map(|p| glam::DVec2::new(p.x as f64, p.y as f64))
            .collect(),
        holes: holes_f64,
    });
    regions.extend(cutters);

    let results = boolean_regions_2d(&regions, BooleanOp::Subtract);
    let sq_mm = scene.grid.square_size_mm().max(1.0);
    let mut out = Vec::with_capacity(results.len());
    for res in results {
        let outer_scaled: Vec<Vec2> = res
            .outer
            .into_iter()
            .map(|p| Vec2::from_array(p) * sq_mm)
            .collect();
        let mut outer_mm = clean_consecutive_dups(&outer_scaled, true, 0.05);
        if outer_mm.len() < 3 || signed_area(&outer_mm).abs() <= 1.0 {
            continue;
        }
        ensure_ccw(&mut outer_mm);

        let holes_cw: Vec<Vec<Vec2>> = res
            .holes
            .into_iter()
            .filter_map(|h| {
                let h_scaled: Vec<Vec2> =
                    h.into_iter().map(|p| Vec2::from_array(p) * sq_mm).collect();
                let mut ch = clean_consecutive_dups(&h_scaled, true, 0.05);
                if ch.len() >= 3 && signed_area(&ch).abs() > 1.0 {
                    ensure_ccw(&mut ch);
                    ch.reverse();
                    Some(ch)
                } else {
                    None
                }
            })
            .collect();

        out.push(Footprint2D {
            outer_ccw: outer_mm,
            holes_cw,
            warning: None,
        });
    }
    out
}

fn build_hollow_loop_pair(
    loop_ccw: &[Vec2],
    half_t: f32,
    is_freehand: bool,
) -> Option<(Vec<Vec2>, Vec<Vec2>)> {
    let mut outer = offset_closed_loop(loop_ccw, half_t, is_freehand);
    untangle_self_intersections(&mut outer);
    outer = clean_consecutive_dups(&outer, true, 0.05);
    ensure_ccw(&mut outer);
    if outer.len() < 3 || signed_area(&outer).abs() <= 1.0 {
        return None;
    }

    let mut inner_ccw = offset_closed_loop(loop_ccw, -half_t, is_freehand);
    untangle_self_intersections(&mut inner_ccw);
    inner_ccw = clean_consecutive_dups(&inner_ccw, true, 0.05);

    let inner_area = signed_area(&inner_ccw);
    let min_clear = half_t * 0.85;
    let inner_inside_centerline = inner_ccw.iter().enumerate().all(|(i, &p)| {
        let next = inner_ccw[(i + 1) % inner_ccw.len()];
        let mid = p.lerp(next, 0.5);
        point_in_polygon(p, loop_ccw)
            && point_in_polygon(mid, loop_ccw)
            && min_dist_to_loop(p, loop_ccw) >= min_clear
            && min_dist_to_loop(mid, loop_ccw) >= min_clear
    });
    let inner_valid = inner_ccw.len() >= 3
        && inner_area > 1.0
        && !loop_self_intersects(&inner_ccw)
        && inner_inside_centerline;

    if inner_valid {
        Some((outer, inner_ccw))
    } else {
        None
    }
}

fn loop_strictly_inside_loop(inner: &[Vec2], outer: &[Vec2]) -> bool {
    if inner.len() < 3 || outer.len() < 3 {
        return false;
    }
    let min_clear = 0.25_f32;
    for i in 0..inner.len() {
        let a = inner[i];
        let b = inner[(i + 1) % inner.len()];
        let mid = a.lerp(b, 0.5);
        if !point_in_polygon(a, outer)
            || !point_in_polygon(mid, outer)
            || min_dist_to_loop(a, outer) < min_clear
            || min_dist_to_loop(mid, outer) < min_clear
        {
            return false;
        }
        for j in 0..outer.len() {
            let c = outer[j];
            let d = outer[(j + 1) % outer.len()];
            if segments_properly_intersect(a, b, c, d) {
                return false;
            }
        }
    }
    true
}

fn collect_clean_holes_ccw_mm(kind: &ShapeKind, square_mm: f32) -> Vec<Vec<Vec2>> {
    shape_holes_mm(kind, square_mm)
        .into_iter()
        .filter_map(|h| {
            let mut ch = clean_consecutive_dups(&h, true, 0.05);
            if ch.len() >= 3 && signed_area(&ch).abs() > 1.0 {
                ensure_ccw(&mut ch);
                Some(ch)
            } else {
                None
            }
        })
        .collect()
}

#[allow(dead_code)]
pub fn build_shape_footprints(
    obj: &VectorObject,
    grid: &GridConfig,
    wall: &WallConfig,
) -> Vec<Footprint2D> {
    let thickness = obj.custom_thickness_mm.unwrap_or(wall.thickness_mm);
    build_shape_footprints_with_thickness(obj, grid, thickness)
}

pub fn build_shape_footprints_with_thickness(
    obj: &VectorObject,
    grid: &GridConfig,
    thickness_mm: f32,
) -> Vec<Footprint2D> {
    let square_mm = grid.square_size_mm();
    let thickness = thickness_mm.max(0.5);
    let half_t = thickness * 0.5;

    let (raw_pts, closed_flag, is_freehand) = shape_centerline_points_mm(&obj.kind, square_mm);
    let mut pts = clean_consecutive_dups(&raw_pts, closed_flag, 0.05);

    let enclosed = closed_flag && pts.len() >= 3 && signed_area(&pts).abs() > 1.0;

    if obj.supports_doors() && (!obj.doors.is_empty() || !obj.windows.is_empty()) {
        if pts.len() < 2 {
            return Vec::new();
        }
        // Keep unflipped pts ordering so normalized door/window `t` matches 2D centerline projection
        let mut openings: Vec<(f32, f32)> = obj.doors.iter().map(|d| (d.t, d.width_squares)).collect();
        openings.extend(obj.windows.iter().map(|w| (w.t, w.width_squares)));
        let split_chains = split_centerline_by_openings_with_caps(&pts, enclosed, &openings, square_mm);
        let mut out = Vec::with_capacity(split_chains.len());
        for chain in split_chains {
            if chain.pts.len() < 2 {
                continue;
            }
            let mut outer = if is_freehand {
                offset_open_polyline_rounded_caps(
                    &chain.pts,
                    half_t,
                    !chain.cut_start,
                    !chain.cut_end,
                )
            } else {
                offset_open_polyline_miter(&chain.pts, half_t)
            };
            untangle_self_intersections(&mut outer);
            outer = clean_consecutive_dups(&outer, true, 0.05);
            if outer.len() < 3 || signed_area(&outer).abs() < 0.5 {
                continue;
            }
            ensure_ccw(&mut outer);
            out.push(Footprint2D {
                outer_ccw: outer,
                holes_cw: Vec::new(),
                warning: None,
            });
        }
        // Safeguard for tightly curved/hairpin freehand walls: subtract each door negative-space quad
        if is_freehand && !obj.doors.is_empty() && !out.is_empty() {
            let jambs = compute_door_jambs_mm(obj, grid);
            let mut door_voids: Vec<Vec<Vec2>> = Vec::with_capacity(jambs.len());
            for (_door_idx, jamb) in jambs {
                let delta = jamb.right_pos - jamb.left_pos;
                let span = delta.length();
                if span < 1.5 {
                    continue;
                }
                let dir = delta / span;
                let perp = Vec2::new(-dir.y, dir.x);
                let mid = 0.5 * (jamb.left_pos + jamb.right_pos);
                let half_along = (0.5 * span - 0.04).max(0.2);
                let half_perp = half_t * 1.15;
                door_voids.push(vec![
                    mid - dir * half_along - perp * half_perp,
                    mid + dir * half_along - perp * half_perp,
                    mid + dir * half_along + perp * half_perp,
                    mid - dir * half_along + perp * half_perp,
                ]);
            }
            if !door_voids.is_empty() {
                let mut clipped_out: Vec<Footprint2D> = Vec::with_capacity(out.len());
                for fp in out {
                    let mut cur_polys: Vec<(Vec<Vec2>, Vec<Vec<Vec2>>)> =
                        vec![(fp.outer_ccw, fp.holes_cw)];
                    for void_q in &door_voids {
                        let void_region = Region2D {
                            outer: void_q
                                .iter()
                                .map(|p| DVec2::new(p.x as f64, p.y as f64))
                                .collect(),
                            holes: Vec::new(),
                        };
                        let mut next_polys: Vec<(Vec<Vec2>, Vec<Vec<Vec2>>)> =
                            Vec::with_capacity(cur_polys.len());
                        for (outer, holes) in cur_polys {
                            let overlaps = outer.iter().any(|&v| point_in_polygon(v, void_q))
                                || void_q.iter().any(|&v| point_in_polygon(v, &outer))
                                || (0..outer.len()).any(|i| {
                                    let a0 = outer[i];
                                    let a1 = outer[(i + 1) % outer.len()];
                                    (0..4).any(|j| {
                                        segments_properly_intersect(
                                            a0,
                                            a1,
                                            void_q[j],
                                            void_q[(j + 1) % 4],
                                        )
                                    })
                                });
                            if !overlaps {
                                next_polys.push((outer, holes));
                                continue;
                            }
                            let wall_region = Region2D {
                                outer: outer
                                    .iter()
                                    .map(|p| DVec2::new(p.x as f64, p.y as f64))
                                    .collect(),
                                holes: holes
                                    .iter()
                                    .map(|h| {
                                        h.iter()
                                            .map(|p| DVec2::new(p.x as f64, p.y as f64))
                                            .collect()
                                    })
                                    .collect(),
                            };
                            let results = boolean_regions_2d(
                                &[wall_region, void_region.clone()],
                                BooleanOp::Subtract,
                            );
                            for res in results {
                                let mut ro: Vec<Vec2> =
                                    res.outer.into_iter().map(Vec2::from_array).collect();
                                ro = clean_consecutive_dups(&ro, true, 0.05);
                                if ro.len() < 3 || signed_area(&ro).abs() < 0.5 {
                                    continue;
                                }
                                ensure_ccw(&mut ro);
                                let rh: Vec<Vec<Vec2>> = res
                                    .holes
                                    .into_iter()
                                    .filter_map(|h| {
                                        let mut hv: Vec<Vec2> =
                                            h.into_iter().map(Vec2::from_array).collect();
                                        hv = clean_consecutive_dups(&hv, true, 0.05);
                                        if hv.len() >= 3 && signed_area(&hv).abs() >= 0.5 {
                                            ensure_ccw(&mut hv);
                                            hv.reverse();
                                            Some(hv)
                                        } else {
                                            None
                                        }
                                    })
                                    .collect();
                                next_polys.push((ro, rh));
                            }
                        }
                        cur_polys = next_polys;
                    }
                    for (outer_ccw, holes_cw) in cur_polys {
                        clipped_out.push(Footprint2D {
                            outer_ccw,
                            holes_cw,
                            warning: fp.warning.clone(),
                        });
                    }
                }
                out = clipped_out;
            }
        }
        let holes_ccw = collect_clean_holes_ccw_mm(&obj.kind, square_mm);
        for h in holes_ccw {
            if let Some((h_outer, mut h_inner_ccw)) =
                build_hollow_loop_pair(&h, half_t, is_freehand)
            {
                h_inner_ccw.reverse();
                out.push(Footprint2D {
                    outer_ccw: h_outer,
                    holes_cw: vec![h_inner_ccw],
                    warning: None,
                });
            }
        }
        return out;
    }

    if !enclosed {
        if pts.len() < 2 {
            return Vec::new();
        }
        let mut outer = if is_freehand {
            offset_open_polyline_rounded(&pts, half_t)
        } else {
            offset_open_polyline_miter(&pts, half_t)
        };
        untangle_self_intersections(&mut outer);
        outer = clean_consecutive_dups(&outer, true, 0.05);
        if outer.len() < 3 || signed_area(&outer).abs() < 0.5 {
            return Vec::new();
        }
        ensure_ccw(&mut outer);
        return vec![Footprint2D {
            outer_ccw: outer,
            holes_cw: Vec::new(),
            warning: None,
        }];
    }

    ensure_ccw(&mut pts);
    let holes_ccw = collect_clean_holes_ccw_mm(&obj.kind, square_mm);
    let holes_cw: Vec<Vec<Vec2>> = holes_ccw
        .iter()
        .map(|h| {
            let mut cw = h.clone();
            cw.reverse();
            cw
        })
        .collect();

    match obj.fill_mode {
        FillMode::Rocks
        | FillMode::Roof
        | FillMode::Floor
        | FillMode::Stairs
        | FillMode::Ladder => Vec::new(),
        FillMode::Filled => vec![Footprint2D {
            outer_ccw: pts,
            holes_cw,
            warning: None,
        }],
        FillMode::Hollow => {
            if holes_ccw.is_empty() {
                if let Some((outer, mut inner_ccw)) =
                    build_hollow_loop_pair(&pts, half_t, is_freehand)
                {
                    inner_ccw.reverse();
                    vec![Footprint2D {
                        outer_ccw: outer,
                        holes_cw: vec![inner_ccw],
                        warning: None,
                    }]
                } else {
                    let mut outer = offset_closed_loop(&pts, half_t, is_freehand);
                    untangle_self_intersections(&mut outer);
                    outer = clean_consecutive_dups(&outer, true, 0.05);
                    ensure_ccw(&mut outer);
                    vec![Footprint2D {
                        outer_ccw: outer,
                        holes_cw: Vec::new(),
                        warning: Some(format!(
                            "'{}' is too narrow for {:.1} mm hollow walls; rendered as solid.",
                            obj.name, thickness
                        )),
                    }]
                }
            } else {
                let outer_pair = build_hollow_loop_pair(&pts, half_t, is_freehand);
                let mut hole_rings: Vec<Footprint2D> = Vec::with_capacity(holes_ccw.len());
                let mut all_valid = outer_pair.is_some();

                if let Some((_, ref outer_in_ccw)) = outer_pair {
                    for h in &holes_ccw {
                        if let Some((h_outer, mut h_inner_ccw)) =
                            build_hollow_loop_pair(h, half_t, is_freehand)
                        {
                            if loop_strictly_inside_loop(&h_outer, outer_in_ccw) {
                                h_inner_ccw.reverse();
                                hole_rings.push(Footprint2D {
                                    outer_ccw: h_outer,
                                    holes_cw: vec![h_inner_ccw],
                                    warning: None,
                                });
                            } else {
                                all_valid = false;
                                break;
                            }
                        } else {
                            all_valid = false;
                            break;
                        }
                    }
                }

                if all_valid {
                    let (outer, mut outer_in_ccw) = outer_pair.unwrap();
                    outer_in_ccw.reverse();
                    let mut fps = Vec::with_capacity(1 + hole_rings.len());
                    fps.push(Footprint2D {
                        outer_ccw: outer,
                        holes_cw: vec![outer_in_ccw],
                        warning: None,
                    });
                    fps.extend(hole_rings);
                    fps
                } else {
                    vec![Footprint2D {
                        outer_ccw: pts,
                        holes_cw,
                        warning: Some(format!(
                            "'{}' ring is too narrow for {:.1} mm double hollow walls; rendered as a solid ring.",
                            obj.name, thickness
                        )),
                    }]
                }
            }
        }
    }
}

fn append_merlon_footprints_for_chain(
    raw_pts: &[Vec2],
    closed: bool,
    half_t: f32,
    tooth_mm: f32,
    gap_mm: f32,
    out: &mut Vec<Footprint2D>,
) {
    let pts = clean_consecutive_dups(raw_pts, closed, 0.05);
    let min_pts = if closed { 3 } else { 2 };
    if pts.len() < min_pts {
        return;
    }
    let cum = centerline_cum_lengths(&pts, closed);
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len < 1.2 {
        return;
    }

    let tooth = tooth_mm.clamp(1.0, 60.0);
    let gap = gap_mm.clamp(1.0, 60.0);
    let pitch = (tooth + gap).max(2.0);

    let mut spans: Vec<(f32, f32)> = Vec::new();
    if closed {
        let mut count = (total_len / pitch).round() as usize;
        if total_len >= 7.5 {
            count = count.max(3);
        } else {
            count = ((total_len / pitch).floor() as usize).max(2);
        }
        let eff_pitch = total_len / count as f32;
        if eff_pitch >= 1.2 {
            let duty = (tooth / pitch).clamp(0.2, 0.85);
            let eff_tooth = (eff_pitch * duty).min(eff_pitch - 0.45).max(0.5);
            for k in 0..count {
                let s0 = k as f32 * eff_pitch;
                let s1 = (s0 + eff_tooth).min(total_len - 0.25);
                if s1 - s0 >= 0.45 {
                    spans.push((s0, s1));
                }
            }
        }
    } else {
        let n = ((total_len + gap) / pitch).round().max(1.0) as usize;
        if n <= 1 {
            spans.push((0.0, total_len));
        } else {
            let nom = (n as f32 * tooth + (n - 1) as f32 * gap).max(1.0);
            let scale = total_len / nom;
            let mut eff_tooth = (tooth * scale).max(0.5);
            let mut step = (total_len - eff_tooth) / (n - 1) as f32;
            if step - eff_tooth < 0.45 {
                eff_tooth = (step - 0.45).max(0.5);
                step = (total_len - eff_tooth) / (n - 1) as f32;
            }
            if step > eff_tooth + 0.35 && eff_tooth >= 0.45 {
                for k in 0..n {
                    let s0 = (k as f32 * step).min(total_len);
                    let s1 = if k + 1 == n {
                        total_len
                    } else {
                        (s0 + eff_tooth).min(total_len)
                    };
                    if s1 - s0 >= 0.45 {
                        spans.push((s0, s1));
                    }
                }
            } else {
                spans.push((0.0, total_len));
            }
        }
    }

    for (s0, s1) in spans {
        let mut chain = extract_centerline_span(&pts, &cum, s0, s1, 0.02);
        while chain.len() >= 3 && chain[0].distance(chain[1]) < 0.25 {
            chain.remove(0);
        }
        while chain.len() >= 3 && chain[chain.len() - 2].distance(chain[chain.len() - 1]) < 0.25 {
            chain.pop();
        }
        if chain.len() < 2 {
            continue;
        }

        let mut outer = offset_open_polyline_miter(&chain, half_t);
        untangle_self_intersections(&mut outer);
        outer = clean_consecutive_dups(&outer, true, 0.05);

        let valid = outer.len() >= 3
            && signed_area(&outer).abs() >= 0.25
            && !loop_self_intersects(&outer);
        if valid {
            ensure_ccw(&mut outer);
            out.push(Footprint2D {
                outer_ccw: outer,
                holes_cw: Vec::new(),
                warning: None,
            });
        } else if let (Some(&first), Some(&last)) = (chain.first(), chain.last()) {
            if first.distance(last) >= 0.5 {
                let mut fallback = offset_open_polyline_miter(&[first, last], half_t);
                untangle_self_intersections(&mut fallback);
                fallback = clean_consecutive_dups(&fallback, true, 0.05);
                if fallback.len() >= 3
                    && signed_area(&fallback).abs() >= 0.25
                    && !loop_self_intersects(&fallback)
                {
                    ensure_ccw(&mut fallback);
                    out.push(Footprint2D {
                        outer_ccw: fallback,
                        holes_cw: Vec::new(),
                        warning: None,
                    });
                }
            }
        }
    }
}

pub fn build_castellation_footprints_mm(
    obj: &VectorObject,
    grid: &GridConfig,
    thickness_mm: f32,
    tooth_mm: f32,
    gap_mm: f32,
) -> Vec<Footprint2D> {
    if obj.is_rocks() || obj.is_roof() || obj.is_standalone_floor() || obj.is_connector() {
        return Vec::new();
    }
    let square_mm = grid.square_size_mm().max(1.0);
    let thickness = thickness_mm.max(0.5);
    let half_t = thickness * 0.5;
    let half_t_merlon = (half_t - 0.02).max(0.2);

    let (raw_pts, closed_flag, is_freehand) = shape_centerline_points_mm(&obj.kind, square_mm);
    let mut pts = clean_consecutive_dups(&raw_pts, closed_flag, 0.05);
    let enclosed = closed_flag && pts.len() >= 3 && signed_area(&pts).abs() > 1.0;

    let mut out = Vec::new();
    if !enclosed || obj.fill_mode == FillMode::Hollow {
        if obj.supports_doors() && !obj.doors.is_empty() {
            let openings: Vec<(f32, f32)> = obj.doors.iter().map(|d| (d.t, d.width_squares)).collect();
            let split_chains = split_centerline_by_openings(&pts, enclosed, &openings, square_mm);
            for chain in split_chains {
                append_merlon_footprints_for_chain(
                    &chain,
                    false,
                    half_t_merlon,
                    tooth_mm,
                    gap_mm,
                    &mut out,
                );
            }
        } else {
            append_merlon_footprints_for_chain(
                &pts,
                enclosed,
                half_t_merlon,
                tooth_mm,
                gap_mm,
                &mut out,
            );
        }

        if enclosed {
            for h in collect_clean_holes_ccw_mm(&obj.kind, square_mm) {
                append_merlon_footprints_for_chain(
                    &h,
                    true,
                    half_t_merlon,
                    tooth_mm,
                    gap_mm,
                    &mut out,
                );
            }
        }
        return out;
    }

    // Filled enclosed shapes: place castellated parapet just inside the outer perimeter (and outside any interior holes)
    ensure_ccw(&mut pts);
    let mut parapet = offset_closed_loop(&pts, -half_t, is_freehand);
    untangle_self_intersections(&mut parapet);
    parapet = clean_consecutive_dups(&parapet, true, 0.05);
    let mut eff_half_t = half_t_merlon;

    let parapet_valid = parapet.len() >= 3
        && signed_area(&parapet) > 1.0
        && !loop_self_intersects(&parapet)
        && parapet.iter().all(|&p| point_in_polygon(p, &pts));
    if !parapet_valid {
        let half_narrow = half_t * 0.5;
        parapet = offset_closed_loop(&pts, -half_narrow, is_freehand);
        untangle_self_intersections(&mut parapet);
        parapet = clean_consecutive_dups(&parapet, true, 0.05);
        eff_half_t = (half_narrow - 0.02).max(0.2);
    }

    if parapet.len() >= 3 && signed_area(&parapet) > 1.0 && !loop_self_intersects(&parapet) {
        ensure_ccw(&mut parapet);
        append_merlon_footprints_for_chain(&parapet, true, eff_half_t, tooth_mm, gap_mm, &mut out);
    }

    for h in collect_clean_holes_ccw_mm(&obj.kind, square_mm) {
        let mut h_parapet = offset_closed_loop(&h, half_t, is_freehand);
        untangle_self_intersections(&mut h_parapet);
        h_parapet = clean_consecutive_dups(&h_parapet, true, 0.05);
        if h_parapet.len() >= 3
            && signed_area(&h_parapet) > 1.0
            && !loop_self_intersects(&h_parapet)
            && h_parapet.iter().all(|&p| point_in_polygon(p, &pts))
        {
            ensure_ccw(&mut h_parapet);
            append_merlon_footprints_for_chain(
                &h_parapet,
                true,
                half_t_merlon,
                tooth_mm,
                gap_mm,
                &mut out,
            );
        }
    }

    out
}

pub struct RailingFootprints {
    pub slats: Vec<Footprint2D>,
    pub rails: Vec<Footprint2D>,
}

fn append_railing_for_chain(
    raw_pts: &[Vec2],
    closed: bool,
    is_freehand: bool,
    round_start: bool,
    round_end: bool,
    half_slat_d: f32,
    half_rail_w: f32,
    slat_width_mm: f32,
    slat_gap_mm: f32,
    out: &mut RailingFootprints,
) {
    append_merlon_footprints_for_chain(
        raw_pts,
        closed,
        half_slat_d,
        slat_width_mm,
        slat_gap_mm,
        &mut out.slats,
    );

    let mut pts = clean_consecutive_dups(raw_pts, closed, 0.05);
    if !closed {
        if pts.len() < 2 {
            return;
        }
        let mut outer = if is_freehand {
            offset_open_polyline_rounded_caps(&pts, half_rail_w, round_start, round_end)
        } else {
            offset_open_polyline_miter(&pts, half_rail_w)
        };
        untangle_self_intersections(&mut outer);
        outer = clean_consecutive_dups(&outer, true, 0.05);
        if outer.len() >= 3
            && signed_area(&outer).abs() >= 0.25
            && !loop_self_intersects(&outer)
        {
            ensure_ccw(&mut outer);
            out.rails.push(Footprint2D {
                outer_ccw: outer,
                holes_cw: Vec::new(),
                warning: None,
            });
        }
    } else {
        if pts.len() < 3 || signed_area(&pts).abs() <= 1.0 {
            return;
        }
        ensure_ccw(&mut pts);
        if let Some((outer_ccw, mut inner_ccw)) =
            build_hollow_loop_pair(&pts, half_rail_w, is_freehand)
        {
            inner_ccw.reverse();
            out.rails.push(Footprint2D {
                outer_ccw,
                holes_cw: vec![inner_ccw],
                warning: None,
            });
        } else {
            let mut outer = offset_closed_loop(&pts, half_rail_w, is_freehand);
            untangle_self_intersections(&mut outer);
            outer = clean_consecutive_dups(&outer, true, 0.05);
            if outer.len() >= 3
                && signed_area(&outer).abs() >= 0.25
                && !loop_self_intersects(&outer)
            {
                ensure_ccw(&mut outer);
                out.rails.push(Footprint2D {
                    outer_ccw: outer,
                    holes_cw: Vec::new(),
                    warning: None,
                });
            }
        }
    }
}

pub fn build_railing_footprints_mm(
    obj: &VectorObject,
    grid: &GridConfig,
    thickness_mm: f32,
    slat_width_mm: f32,
    slat_gap_mm: f32,
) -> RailingFootprints {
    let mut out = RailingFootprints {
        slats: Vec::new(),
        rails: Vec::new(),
    };
    if obj.is_rocks() || obj.is_roof() || obj.is_standalone_floor() || obj.is_connector() {
        return out;
    }
    let square_mm = grid.square_size_mm().max(1.0);
    let thickness = thickness_mm.max(0.8);
    let half_t = thickness * 0.5;
    let rail_w = (thickness * 0.88)
        .min(7.5)
        .clamp(0.6, (thickness - 0.02).max(0.6));
    let slat_d = (thickness * 0.56)
        .min(4.5)
        .clamp(0.5, (rail_w - 0.35).max(0.5));
    let half_rail_w = rail_w * 0.5;
    let half_slat_d = slat_d * 0.5;

    let (raw_pts, closed_flag, is_freehand) = shape_centerline_points_mm(&obj.kind, square_mm);
    let mut pts = clean_consecutive_dups(&raw_pts, closed_flag, 0.05);
    let enclosed = closed_flag && pts.len() >= 3 && signed_area(&pts).abs() > 1.0;

    if !enclosed || obj.fill_mode == FillMode::Hollow {
        if obj.supports_doors() && !obj.doors.is_empty() {
            let openings: Vec<(f32, f32)> = obj.doors.iter().map(|d| (d.t, d.width_squares)).collect();
            let split_chains =
                split_centerline_by_openings_with_caps(&pts, enclosed, &openings, square_mm);
            for chain in split_chains {
                append_railing_for_chain(
                    &chain.pts,
                    false,
                    is_freehand,
                    !chain.cut_start,
                    !chain.cut_end,
                    half_slat_d,
                    half_rail_w,
                    slat_width_mm,
                    slat_gap_mm,
                    &mut out,
                );
            }
        } else {
            append_railing_for_chain(
                &pts,
                enclosed,
                is_freehand,
                true,
                true,
                half_slat_d,
                half_rail_w,
                slat_width_mm,
                slat_gap_mm,
                &mut out,
            );
        }

        if enclosed {
            for h in collect_clean_holes_ccw_mm(&obj.kind, square_mm) {
                append_railing_for_chain(
                    &h,
                    true,
                    is_freehand,
                    true,
                    true,
                    half_slat_d,
                    half_rail_w,
                    slat_width_mm,
                    slat_gap_mm,
                    &mut out,
                );
            }
        }
        return out;
    }

    // Filled enclosed shapes: place railing balustrade along inset perimeter parapet & any interior holes
    ensure_ccw(&mut pts);
    let mut parapet = offset_closed_loop(&pts, -half_t, is_freehand);
    untangle_self_intersections(&mut parapet);
    parapet = clean_consecutive_dups(&parapet, true, 0.05);
    let mut eff_half_t = (half_t - 0.02).max(0.2);

    let parapet_valid = parapet.len() >= 3
        && signed_area(&parapet) > 1.0
        && !loop_self_intersects(&parapet)
        && parapet.iter().all(|&p| point_in_polygon(p, &pts));
    if !parapet_valid {
        let half_narrow = half_t * 0.5;
        parapet = offset_closed_loop(&pts, -half_narrow, is_freehand);
        untangle_self_intersections(&mut parapet);
        parapet = clean_consecutive_dups(&parapet, true, 0.05);
        eff_half_t = (half_narrow - 0.02).max(0.2);
    }

    let eff_half_rail = half_rail_w.min(eff_half_t.max(0.3));
    let eff_half_slat = half_slat_d.min((eff_half_rail - 0.15).max(0.25));

    if parapet.len() >= 3 && signed_area(&parapet) > 1.0 && !loop_self_intersects(&parapet) {
        ensure_ccw(&mut parapet);
        append_railing_for_chain(
            &parapet,
            true,
            is_freehand,
            true,
            true,
            eff_half_slat,
            eff_half_rail,
            slat_width_mm,
            slat_gap_mm,
            &mut out,
        );
    }

    for h in collect_clean_holes_ccw_mm(&obj.kind, square_mm) {
        let mut h_parapet = offset_closed_loop(&h, half_t, is_freehand);
        untangle_self_intersections(&mut h_parapet);
        h_parapet = clean_consecutive_dups(&h_parapet, true, 0.05);
        if h_parapet.len() >= 3
            && signed_area(&h_parapet) > 1.0
            && !loop_self_intersects(&h_parapet)
            && h_parapet.iter().all(|&p| point_in_polygon(p, &pts))
        {
            ensure_ccw(&mut h_parapet);
            append_railing_for_chain(
                &h_parapet,
                true,
                is_freehand,
                true,
                true,
                half_slat_d,
                half_rail_w,
                slat_width_mm,
                slat_gap_mm,
                &mut out,
            );
        }
    }

    out
}

fn right_normal(dir: Vec2) -> Vec2 {
    Vec2::new(dir.y, -dir.x)
}

fn offset_open_polyline_miter(pts: &[Vec2], half_t: f32) -> Vec<Vec2> {
    let n = pts.len();
    if n < 2 {
        return Vec::new();
    }

    let mut dirs = Vec::with_capacity(n - 1);
    let mut normals = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let d = (pts[i + 1] - pts[i]).normalize_or_zero();
        dirs.push(d);
        normals.push(right_normal(d));
    }

    let mut right_chain: Vec<Vec2> = Vec::with_capacity(n * 2);
    let mut left_chain: Vec<Vec2> = Vec::with_capacity(n * 2);

    // Start cap (flat square endcap)
    right_chain.push(pts[0] + normals[0] * half_t);
    left_chain.push(pts[0] - normals[0] * half_t);

    let miter_limit = half_t * 2.5;
    for i in 1..(n - 1) {
        let n0 = normals[i - 1];
        let n1 = normals[i];
        let p = pts[i];

        append_join_miter_or_bevel(p, n0, n1, half_t, miter_limit, &mut right_chain);
        append_join_miter_or_bevel(p, -n0, -n1, half_t, miter_limit, &mut left_chain);
    }

    // End cap
    right_chain.push(pts[n - 1] + normals[n - 2] * half_t);
    left_chain.push(pts[n - 1] - normals[n - 2] * half_t);

    let mut loop_pts = right_chain;
    left_chain.reverse();
    loop_pts.extend(left_chain);
    loop_pts
}

fn append_join_miter_or_bevel(
    p: Vec2,
    n0: Vec2,
    n1: Vec2,
    half_t: f32,
    miter_limit: f32,
    out: &mut Vec<Vec2>,
) {
    let sum = n0 + n1;
    let sum_len_sq = sum.length_squared();
    if sum_len_sq < 1e-6 {
        out.push(p + n0 * half_t);
        out.push(p + n1 * half_t);
        return;
    }
    let bis = sum / sum_len_sq.sqrt();
    let cos_half = bis.dot(n0).max(1e-4);
    let miter_len = half_t / cos_half;

    if miter_len <= miter_limit {
        out.push(p + bis * miter_len);
    } else {
        // Bevel cut on sharp outer corners, clamped miter on inner corners
        let cross = n0.x * n1.y - n0.y * n1.x;
        if cross.abs() > 1e-4 {
            out.push(p + n0 * half_t);
            out.push(p + n1 * half_t);
        } else {
            out.push(p + bis * miter_limit);
        }
    }
}

fn offset_open_polyline_rounded(pts: &[Vec2], half_t: f32) -> Vec<Vec2> {
    offset_open_polyline_rounded_caps(pts, half_t, true, true)
}

fn offset_open_polyline_rounded_caps(
    pts: &[Vec2],
    half_t: f32,
    round_start: bool,
    round_end: bool,
) -> Vec<Vec2> {
    let n = pts.len();
    if n < 2 {
        return Vec::new();
    }

    let mut normals = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let d = (pts[i + 1] - pts[i]).normalize_or_zero();
        normals.push(right_normal(d));
    }

    let mut right_chain: Vec<Vec2> = Vec::with_capacity(n * 2 + 12);
    let mut left_chain: Vec<Vec2> = Vec::with_capacity(n * 2 + 12);

    right_chain.push(pts[0] + normals[0] * half_t);
    left_chain.push(pts[0] - normals[0] * half_t);

    for i in 1..(n - 1) {
        let p = pts[i];
        let n0 = normals[i - 1];
        let n1 = normals[i];
        append_rounded_join(p, n0, n1, half_t, true, &mut right_chain);
        append_rounded_join(p, -n0, -n1, half_t, false, &mut left_chain);
    }

    right_chain.push(pts[n - 1] + normals[n - 2] * half_t);
    left_chain.push(pts[n - 1] - normals[n - 2] * half_t);

    let mut loop_pts = right_chain;
    let cap_segs = 6usize;
    if round_end {
        // Semicircular endcap at pts[n - 1] from +normals[n-2] around to -normals[n-2]
        let end_p = pts[n - 1];
        let a_start = normals[n - 2].y.atan2(normals[n - 2].x);
        for s in 1..cap_segs {
            let t = s as f32 / cap_segs as f32;
            let ang = a_start + t * std::f32::consts::PI;
            loop_pts.push(end_p + Vec2::new(ang.cos(), ang.sin()) * half_t);
        }
    }

    left_chain.reverse();
    loop_pts.extend(left_chain);

    if round_start {
        // Semicircular startcap at pts[0] from -normals[0] around to +normals[0]
        let start_p = pts[0];
        let a0 = (-normals[0]).y.atan2((-normals[0]).x);
        for s in 1..cap_segs {
            let t = s as f32 / cap_segs as f32;
            let ang = a0 + t * std::f32::consts::PI;
            loop_pts.push(start_p + Vec2::new(ang.cos(), ang.sin()) * half_t);
        }
    }

    loop_pts
}

fn append_rounded_join(
    p: Vec2,
    n0: Vec2,
    n1: Vec2,
    half_t: f32,
    is_right_side: bool,
    out: &mut Vec<Vec2>,
) {
    let cross = n0.x * n1.y - n0.y * n1.x;
    let is_outer = if is_right_side { cross > 0.05 } else { cross < -0.05 };

    if is_outer {
        let a0 = n0.y.atan2(n0.x);
        let mut da = n1.y.atan2(n1.x) - a0;
        while da > std::f32::consts::PI {
            da -= std::f32::consts::TAU;
        }
        while da < -std::f32::consts::PI {
            da += std::f32::consts::TAU;
        }
        let steps = ((da.abs() / (std::f32::consts::PI / 6.0)).ceil() as usize).clamp(1, 6);
        for s in 0..=steps {
            let ang = a0 + da * (s as f32 / steps as f32);
            out.push(p + Vec2::new(ang.cos(), ang.sin()) * half_t);
        }
    } else {
        append_join_miter_or_bevel(p, n0, n1, half_t, half_t * 2.0, out);
    }
}

/// Offsets a CCW closed loop by `offset_mm` (+ = outward, - = inward).
pub fn offset_closed_loop(pts_ccw: &[Vec2], offset_mm: f32, rounded_outer: bool) -> Vec<Vec2> {
    let n = pts_ccw.len();
    if n < 3 {
        return pts_ccw.to_vec();
    }
    let mut normals = Vec::with_capacity(n);
    for i in 0..n {
        let a = pts_ccw[i];
        let b = pts_ccw[(i + 1) % n];
        let d = (b - a).normalize_or_zero();
        normals.push(right_normal(d));
    }

    let mut out = Vec::with_capacity(n * 2);
    let abs_off = offset_mm.abs();
    let miter_limit = abs_off * 2.5;

    for i in 0..n {
        let n0 = normals[(i + n - 1) % n];
        let n1 = normals[i];
        let p = pts_ccw[i];

        if offset_mm >= 0.0 && rounded_outer {
            append_rounded_join(p, n0, n1, offset_mm, true, &mut out);
        } else {
            let sign = if offset_mm >= 0.0 { 1.0 } else { -1.0 };
            append_join_miter_or_bevel(p, n0 * sign, n1 * sign, abs_off, miter_limit, &mut out);
        }
    }
    out
}

pub fn dist_point_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

pub fn point_in_polygon(p: Vec2, poly: &[Vec2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        let intersects = ((pi.y > p.y) != (pj.y > p.y))
            && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y + 1e-12) + pi.x);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn orient_2d(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

pub fn segments_properly_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let o1 = orient_2d(a, b, c);
    let o2 = orient_2d(a, b, d);
    let o3 = orient_2d(c, d, a);
    let o4 = orient_2d(c, d, b);
    (o1 * o2 < -1e-6) && (o3 * o4 < -1e-6)
}

pub fn min_dist_to_loop(p: Vec2, poly: &[Vec2]) -> f32 {
    let n = poly.len();
    let mut best = f32::MAX;
    for i in 0..n {
        let d = dist_point_to_segment(p, poly[i], poly[(i + 1) % n]);
        if d < best {
            best = d;
        }
    }
    best
}

fn segment_intersection_point(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Option<Vec2> {
    let r = b - a;
    let s = d - c;
    let denom = r.x * s.y - r.y * s.x;
    if denom.abs() < 1e-6 {
        return None;
    }
    let ca = c - a;
    let t = (ca.x * s.y - ca.y * s.x) / denom;
    let u = (ca.x * r.y - ca.y * r.x) / denom;
    if t > 1e-4 && t < 1.0 - 1e-4 && u > 1e-4 && u < 1.0 - 1e-4 {
        Some(a + r * t)
    } else {
        None
    }
}

/// Removes local bowtie self-intersections produced when offsetting tight concave bends.
pub fn untangle_self_intersections(pts: &mut Vec<Vec2>) {
    for _ in 0..32 {
        let n = pts.len();
        if n < 4 {
            break;
        }
        let mut cut: Option<(usize, usize, Vec2)> = None;
        'outer: for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let c = pts[j];
                let d = pts[(j + 1) % n];
                if let Some(x) = segment_intersection_point(a, b, c, d) {
                    cut = Some((i, j, x));
                    break 'outer;
                }
            }
        }
        let Some((i, j, x)) = cut else {
            break;
        };

        // Build the two complementary loops split at intersection x
        let mut loop_a = Vec::with_capacity(n);
        loop_a.push(x);
        for k in (i + 1)..=j {
            loop_a.push(pts[k]);
        }

        let mut loop_b = Vec::with_capacity(n);
        loop_b.push(x);
        for k in (j + 1)..n {
            loop_b.push(pts[k]);
        }
        for k in 0..=i {
            loop_b.push(pts[k]);
        }

        // Keep the loop with the larger absolute area (discarding the small bowtie cusp)
        if signed_area(&loop_a).abs() >= signed_area(&loop_b).abs() {
            *pts = loop_a;
        } else {
            *pts = loop_b;
        }
    }
}

pub fn loop_self_intersects(pts: &[Vec2]) -> bool {
    let n = pts.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = pts[j];
            let d = pts[(j + 1) % n];
            if segments_properly_intersect(a, b, c, d) {
                return true;
            }
        }
    }
    false
}

pub fn hit_test_object(pt_grid: Vec2, obj: &VectorObject, tol_grid: f32) -> bool {
    let (pts, closed, _) = shape_centerline_points_grid(&obj.kind);
    if pts.is_empty() {
        return false;
    }
    if pts.len() == 1 {
        return pt_grid.distance(pts[0]) <= tol_grid;
    }
    let seg_count = if closed { pts.len() } else { pts.len() - 1 };
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        if dist_point_to_segment(pt_grid, a, b) <= tol_grid {
            return true;
        }
    }
    let holes = shape_holes_grid(&obj.kind);
    for h in &holes {
        if h.len() >= 2 {
            for i in 0..h.len() {
                if dist_point_to_segment(pt_grid, h[i], h[(i + 1) % h.len()]) <= tol_grid {
                    return true;
                }
            }
        }
    }
    if closed && point_in_polygon(pt_grid, &pts) && !holes.iter().any(|h| point_in_polygon(pt_grid, h))
    {
        return true;
    }
    false
}

pub fn translate_object(obj: &mut VectorObject, delta: Vec2) {
    match &mut obj.kind {
        ShapeKind::StraightPolyline { points, .. } | ShapeKind::FreehandSquiggle { points, .. } => {
            for p in points {
                p[0] += delta.x;
                p[1] += delta.y;
            }
        }
        ShapeKind::Rectangle { min, max, .. } => {
            min[0] += delta.x;
            min[1] += delta.y;
            max[0] += delta.x;
            max[1] += delta.y;
        }
        ShapeKind::Circle { center, .. } => {
            center[0] += delta.x;
            center[1] += delta.y;
        }
        ShapeKind::Polygon {
            points,
            holes,
            regular_info,
        } => {
            for p in &mut *points {
                p[0] += delta.x;
                p[1] += delta.y;
            }
            for hole in holes {
                for p in hole {
                    p[0] += delta.x;
                    p[1] += delta.y;
                }
            }
            if let Some(info) = regular_info {
                info.center[0] += delta.x;
                info.center[1] += delta.y;
                *points = info.compute_points();
            }
        }
    }
}

pub fn object_bounds_grid(obj: &VectorObject) -> Option<(Vec2, Vec2)> {
    let (pts, _, _) = shape_centerline_points_grid(&obj.kind);
    if pts.is_empty() {
        return None;
    }
    let mut min_p = Vec2::splat(f32::MAX);
    let mut max_p = Vec2::splat(f32::MIN);
    for p in pts {
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    Some((min_p, max_p))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanOp {
    Union,
    Subtract,
    Intersect,
}

#[derive(Debug, Clone)]
pub struct BooleanPolyResult {
    pub outer: Vec<[f32; 2]>,
    pub holes: Vec<Vec<[f32; 2]>>,
}

#[derive(Clone)]
struct Region2D {
    outer: Vec<DVec2>,
    holes: Vec<Vec<DVec2>>,
}

fn signed_area_f64(pts: &[DVec2]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}

fn point_in_region_f64(p: DVec2, r: &Region2D) -> bool {
    point_in_polygon_f64(p, &r.outer) && !r.holes.iter().any(|h| point_in_polygon_f64(p, h))
}

fn region_area_f64(r: &Region2D) -> f64 {
    let outer_a = signed_area_f64(&r.outer).abs();
    let hole_a: f64 = r.holes.iter().map(|h| signed_area_f64(h).abs()).sum();
    (outer_a - hole_a).max(0.0)
}

fn boolean_regions_2d(regions: &[Region2D], op: BooleanOp) -> Vec<BooleanPolyResult> {
    if regions.is_empty() {
        return Vec::new();
    }

    let mut all_rings: Vec<&Vec<DVec2>> = Vec::new();
    for r in regions {
        all_rings.push(&r.outer);
        for h in &r.holes {
            all_rings.push(h);
        }
    }

    // 1. Split every ring edge against every edge of every other ring
    let mut raw_segments: Vec<(DVec2, DVec2)> = Vec::new();
    for (ri, ring_a) in all_rings.iter().enumerate() {
        let na = ring_a.len();
        for ia in 0..na {
            let a = ring_a[ia];
            let b = ring_a[(ia + 1) % na];
            let r = b - a;
            let r_len_sq = r.length_squared();
            if r_len_sq < 1e-14 {
                continue;
            }
            let r_len = r_len_sq.sqrt();
            let mut ts: Vec<f64> = vec![0.0, 1.0];

            for (rj, ring_b) in all_rings.iter().enumerate() {
                if ri == rj {
                    continue;
                }
                let nb = ring_b.len();
                for ib in 0..nb {
                    let c = ring_b[ib];
                    let d = ring_b[(ib + 1) % nb];
                    let s = d - c;
                    let denom = r.x * s.y - r.y * s.x;
                    if denom.abs() > 1e-10 {
                        let ca = c - a;
                        let t = (ca.x * s.y - ca.y * s.x) / denom;
                        let u = (ca.x * r.y - ca.y * r.x) / denom;
                        if (-1e-7..=1.0 + 1e-7).contains(&t) && (-1e-7..=1.0 + 1e-7).contains(&u) {
                            ts.push(t.clamp(0.0, 1.0));
                        }
                    } else {
                        let ca = c - a;
                        let perp = (ca.x * r.y - ca.y * r.x).abs() / r_len;
                        if perp <= 1e-6 {
                            let tc = ca.dot(r) / r_len_sq;
                            let td = (d - a).dot(r) / r_len_sq;
                            if (-1e-7..=1.0 + 1e-7).contains(&tc) {
                                ts.push(tc.clamp(0.0, 1.0));
                            }
                            if (-1e-7..=1.0 + 1e-7).contains(&td) {
                                ts.push(td.clamp(0.0, 1.0));
                            }
                        }
                    }
                }
            }

            ts.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let mut dedup_ts: Vec<f64> = Vec::with_capacity(ts.len());
            for t in ts {
                if dedup_ts.last().map_or(true, |&prev| (t - prev) > 1e-6) {
                    dedup_ts.push(t);
                }
            }
            for w in dedup_ts.windows(2) {
                raw_segments.push((a.lerp(b, w[0]), a.lerp(b, w[1])));
            }
        }
    }

    // 2. Weld vertices within 1e-5 grid units and deduplicate undirected elementary edges
    let mut verts: Vec<DVec2> = Vec::new();
    let weld_eps_sq = 1e-5_f64 * 1e-5_f64;
    let mut get_vert = |p: DVec2| -> usize {
        for (idx, &vp) in verts.iter().enumerate() {
            if vp.distance_squared(p) <= weld_eps_sq {
                return idx;
            }
        }
        let idx = verts.len();
        verts.push(p);
        idx
    };

    let mut unique_undirected: HashSet<(usize, usize)> = HashSet::new();
    for (p0, p1) in raw_segments {
        let u = get_vert(p0);
        let v = get_vert(p1);
        if u == v {
            continue;
        }
        let key = if u < v { (u, v) } else { (v, u) };
        unique_undirected.insert(key);
    }

    // 3. Keep directed half-edges with result on LEFT and outside on RIGHT
    let in_result = |p: DVec2| -> bool {
        match op {
            BooleanOp::Union => regions.iter().any(|r| point_in_region_f64(p, r)),
            BooleanOp::Subtract => {
                point_in_region_f64(p, &regions[0])
                    && !regions[1..].iter().any(|r| point_in_region_f64(p, r))
            }
            BooleanOp::Intersect => regions.iter().all(|r| point_in_region_f64(p, r)),
        }
    };

    let mut boundary_edges: HashSet<(usize, usize)> = HashSet::new();
    for (u, v) in unique_undirected {
        let pu = verts[u];
        let pv = verts[v];
        let len = pu.distance(pv);
        if len < 1e-6 {
            continue;
        }
        let t = (pv - pu) / len;
        let left_n = DVec2::new(-t.y, t.x);
        let right_n = DVec2::new(t.y, -t.x);
        let mid = (pu + pv) * 0.5;
        let eps = (1e-4_f64).min(len * 0.15).max(1e-7);

        let in_left = in_result(mid + left_n * eps);
        let in_right = in_result(mid + right_n * eps);

        if in_left && !in_right {
            boundary_edges.insert((u, v));
        } else if !in_left && in_right {
            boundary_edges.insert((v, u));
        }
    }

    // 4. Trace directed half-edges into closed loops (both CCW outers and CW holes)
    let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
    for &(u, v) in &boundary_edges {
        adj.entry(u).or_default().push(v);
    }

    struct OuterContour {
        pts: Vec<[f32; 2]>,
        pts_f64: Vec<DVec2>,
        area: f64,
        holes: Vec<Vec<[f32; 2]>>,
    }
    struct HoleContour {
        pts: Vec<[f32; 2]>,
        pts_f64: Vec<DVec2>,
        sample_solid: DVec2,
        area: f64,
    }

    let mut used: HashSet<(usize, usize)> = HashSet::new();
    let mut outers: Vec<OuterContour> = Vec::new();
    let mut holes: Vec<HoleContour> = Vec::new();

    let mut sorted_edges: Vec<(usize, usize)> = boundary_edges.iter().copied().collect();
    sorted_edges.sort_unstable();

    for (start_u, start_v) in sorted_edges {
        if used.contains(&(start_u, start_v)) {
            continue;
        }
        let mut loop_indices = vec![start_u, start_v];
        used.insert((start_u, start_v));
        let mut prev = start_u;
        let mut cur = start_v;

        for _step in 0..(boundary_edges.len() + 2) {
            if cur == start_u {
                break;
            }
            let Some(cands) = adj.get(&cur) else {
                break;
            };
            let in_dir = (verts[cur] - verts[prev]).normalize_or_zero();
            let back_dir = -in_dir;

            let mut best_next: Option<usize> = None;
            let mut best_ang = f64::MIN;

            for &cand in cands {
                if used.contains(&(cur, cand)) {
                    continue;
                }
                let out_dir = (verts[cand] - verts[cur]).normalize_or_zero();
                let cross = back_dir.x * out_dir.y - back_dir.y * out_dir.x;
                let dot = back_dir.dot(out_dir);
                let mut ang = cross.atan2(dot);
                if ang <= 1e-12 {
                    ang += std::f64::consts::TAU;
                }
                if ang > best_ang {
                    best_ang = ang;
                    best_next = Some(cand);
                }
            }

            let Some(next) = best_next else {
                break;
            };
            used.insert((cur, next));
            if next != start_u {
                loop_indices.push(next);
            }
            prev = cur;
            cur = next;
        }

        if cur == start_u && loop_indices.len() >= 3 {
            let mut pts_f32: Vec<Vec2> = loop_indices
                .into_iter()
                .map(|i| Vec2::new(verts[i].x as f32, verts[i].y as f32))
                .collect();
            pts_f32 = clean_consecutive_dups(&pts_f32, true, 1e-4);
            pts_f32 = clean_collinear_vertices(&pts_f32, 1e-4);
            if pts_f32.len() < 3 {
                continue;
            }
            let pts_f64: Vec<DVec2> = pts_f32
                .iter()
                .map(|p| DVec2::new(p.x as f64, p.y as f64))
                .collect();
            let area = signed_area_f64(&pts_f64);
            if area > 1e-4 {
                outers.push(OuterContour {
                    pts: pts_f32.into_iter().map(|p| p.to_array()).collect(),
                    pts_f64,
                    area,
                    holes: Vec::new(),
                });
            } else if area < -1e-4 {
                // Sample just to the left of the longest CW edge -> strictly inside parent solid
                let mut best_len_sq = -1.0_f64;
                let mut sample = pts_f64[0];
                let hn = pts_f64.len();
                for i in 0..hn {
                    let a = pts_f64[i];
                    let b = pts_f64[(i + 1) % hn];
                    let lsq = a.distance_squared(b);
                    if lsq > best_len_sq {
                        best_len_sq = lsq;
                        let len = lsq.sqrt().max(1e-9);
                        let t = (b - a) / len;
                        let left_n = DVec2::new(-t.y, t.x);
                        let eps = (1e-4_f64).min(len * 0.15).max(1e-7);
                        sample = (a + b) * 0.5 + left_n * eps;
                    }
                }
                holes.push(HoleContour {
                    pts: pts_f32.into_iter().map(|p| p.to_array()).collect(),
                    pts_f64,
                    sample_solid: sample,
                    area: area.abs(),
                });
            }
        }
    }

    outers.sort_by(|a, b| {
        b.area
            .partial_cmp(&a.area)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Pair each CW hole with the smallest-area CCW outer containing it
    for h in holes {
        let mut parent_idx: Option<usize> = None;
        for (oi, outer) in outers.iter().enumerate() {
            if outer.area > h.area && point_in_polygon_f64(h.sample_solid, &outer.pts_f64) {
                match parent_idx {
                    None => parent_idx = Some(oi),
                    Some(prev) if outer.area < outers[prev].area => parent_idx = Some(oi),
                    _ => {}
                }
            }
        }
        if parent_idx.is_none() {
            for (oi, outer) in outers.iter().enumerate() {
                if outer.area > h.area
                    && h.pts_f64
                        .first()
                        .map_or(false, |&p0| point_in_polygon_f64(p0, &outer.pts_f64))
                {
                    match parent_idx {
                        None => parent_idx = Some(oi),
                        Some(prev) if outer.area < outers[prev].area => parent_idx = Some(oi),
                        _ => {}
                    }
                }
            }
        }
        if let Some(oi) = parent_idx {
            outers[oi].holes.push(h.pts);
        }
    }

    outers
        .into_iter()
        .map(|o| BooleanPolyResult {
            outer: o.pts,
            holes: o.holes,
        })
        .collect()
}

pub fn boolean_enclosed_objects(
    objects: &[&VectorObject],
    op: BooleanOp,
) -> Result<Vec<BooleanPolyResult>, String> {
    if objects.len() < 2 {
        return Err("Select at least two enclosed shapes.".into());
    }
    let mut regions: Vec<Region2D> = Vec::with_capacity(objects.len());
    for obj in objects {
        if !obj.kind.is_enclosed() {
            return Err(
                "All selected objects must be enclosed shapes (Rectangle, Circle, Polygon, or closed loop)."
                    .into(),
            );
        }
        let (pts, _, _) = shape_centerline_points_grid(&obj.kind);
        let mut outer = clean_consecutive_dups(&pts, true, 1e-4);
        if outer.len() < 3 || signed_area(&outer).abs() < 1e-5 {
            return Err(format!("'{}' does not have a valid enclosed area.", obj.name));
        }
        ensure_ccw(&mut outer);
        let outer_f64: Vec<DVec2> = outer
            .into_iter()
            .map(|p| DVec2::new(p.x as f64, p.y as f64))
            .collect();
        let holes_f64: Vec<Vec<DVec2>> = shape_holes_grid(&obj.kind)
            .into_iter()
            .filter_map(|h| {
                let mut ch = clean_consecutive_dups(&h, true, 1e-4);
                if ch.len() >= 3 && signed_area(&ch).abs() > 1e-5 {
                    ensure_ccw(&mut ch);
                    ch.reverse();
                    Some(
                        ch.into_iter()
                            .map(|p| DVec2::new(p.x as f64, p.y as f64))
                            .collect(),
                    )
                } else {
                    None
                }
            })
            .collect();
        regions.push(Region2D {
            outer: outer_f64,
            holes: holes_f64,
        });
    }

    let results = boolean_regions_2d(&regions, op);
    match op {
        BooleanOp::Union => {
            if results.is_empty()
                || (results.len() >= objects.len() && results.iter().all(|r| r.holes.is_empty()))
            {
                return Err(
                    "Selected enclosed shapes do not overlap or touch — move them so they overlap before applying Union."
                        .into(),
                );
            }
        }
        BooleanOp::Subtract => {
            if results.is_empty() {
                return Err(
                    "Subtract removed the entire base shape — adjust the shapes or swap the base."
                        .into(),
                );
            }
            let base_area = region_area_f64(&regions[0]);
            let base_holes = regions[0].holes.len();
            let result_area: f64 = results
                .iter()
                .map(|r| {
                    let out: Vec<DVec2> = r
                        .outer
                        .iter()
                        .map(|p| DVec2::new(p[0] as f64, p[1] as f64))
                        .collect();
                    let ha: f64 = r
                        .holes
                        .iter()
                        .map(|h| {
                            let hf: Vec<DVec2> =
                                h.iter().map(|p| DVec2::new(p[0] as f64, p[1] as f64)).collect();
                            signed_area_f64(&hf).abs()
                        })
                        .sum();
                    (signed_area_f64(&out).abs() - ha).max(0.0)
                })
                .sum();
            let total_holes: usize = results.iter().map(|r| r.holes.len()).sum();
            if (base_area - result_area).abs() < 1e-3
                && results.len() == 1
                && total_holes == base_holes
            {
                return Err(
                    "Cutter shapes do not overlap the base shape — move them to overlap before subtracting."
                        .into(),
                );
            }
        }
        BooleanOp::Intersect => {
            if results.is_empty() {
                return Err(
                    "Selected enclosed shapes do not overlap — move them so they intersect."
                        .into(),
                );
            }
        }
    }

    Ok(results)
}

#[allow(dead_code)]
pub fn merge_enclosed_objects(objects: &[&VectorObject]) -> Result<Vec<Vec<[f32; 2]>>, String> {
    Ok(boolean_enclosed_objects(objects, BooleanOp::Union)?
        .into_iter()
        .map(|r| r.outer)
        .collect())
}

pub const ENDPOINT_MATCH_EPS: f32 = 1e-3;

#[derive(Debug, Clone)]
pub struct MergedLineChain {
    pub kind: ShapeKind,
    pub source_indices: Vec<usize>,
}

pub fn merge_open_lines(objects: &[&VectorObject]) -> Result<Vec<MergedLineChain>, String> {
    if objects.len() < 2 {
        return Err("Select at least two open vector lines to merge.".into());
    }

    let eps_sq = ENDPOINT_MATCH_EPS * ENDPOINT_MATCH_EPS;
    let mut nodes: Vec<Vec2> = Vec::new();
    let mut get_node = |p: Vec2| -> usize {
        for (idx, &np) in nodes.iter().enumerate() {
            if np.distance_squared(p) <= eps_sq {
                return idx;
            }
        }
        let idx = nodes.len();
        nodes.push(p);
        idx
    };

    #[derive(Clone, Copy)]
    struct LineStub {
        line_idx: usize,
        is_end: bool,
        dir_out: Vec2,
    }

    let mut node_stubs: Vec<Vec<LineStub>> = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        if !obj.kind.is_open_line() {
            return Err(
                "All selected objects must be open vector lines (Straight Line or Freehand)."
                    .into(),
            );
        }
        let raw_pts: Vec<Vec2> = match &obj.kind {
            ShapeKind::StraightPolyline { points, .. }
            | ShapeKind::FreehandSquiggle { points, .. } => {
                points.iter().map(|&p| Vec2::from_array(p)).collect()
            }
            _ => unreachable!(),
        };

        let start_pt = raw_pts[0];
        let end_pt = raw_pts[raw_pts.len() - 1];
        let start_dir = raw_pts
            .iter()
            .skip(1)
            .find_map(|&p| {
                let d = p - start_pt;
                (d.length_squared() > 1e-10).then(|| d.normalize())
            })
            .unwrap_or(Vec2::ZERO);
        let end_dir = raw_pts
            .iter()
            .rev()
            .skip(1)
            .find_map(|&p| {
                let d = p - end_pt;
                (d.length_squared() > 1e-10).then(|| d.normalize())
            })
            .unwrap_or(Vec2::ZERO);

        let n_start = get_node(start_pt);
        let n_end = get_node(end_pt);
        let needed = n_start.max(n_end) + 1;
        if node_stubs.len() < needed {
            node_stubs.resize_with(needed, Vec::new);
        }
        node_stubs[n_start].push(LineStub {
            line_idx: i,
            is_end: false,
            dir_out: start_dir,
        });
        node_stubs[n_end].push(LineStub {
            line_idx: i,
            is_end: true,
            dir_out: end_dir,
        });
    }

    // Pair stubs at each shared junction node, preferring straightest continuation (dot closest to -1.0)
    let mut partner: HashMap<(usize, bool), (usize, bool)> = HashMap::new();
    for stubs in &node_stubs {
        if stubs.len() < 2 {
            continue;
        }
        let mut cands: Vec<(f32, usize, usize)> = Vec::new();
        for a in 0..stubs.len() {
            for b in (a + 1)..stubs.len() {
                if stubs[a].line_idx != stubs[b].line_idx {
                    let dot = stubs[a].dir_out.dot(stubs[b].dir_out);
                    cands.push((dot, a, b));
                }
            }
        }
        cands.sort_by(|x, y| {
            x.0.partial_cmp(&y.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| x.1.cmp(&y.1))
                .then_with(|| x.2.cmp(&y.2))
        });

        let mut stub_used = vec![false; stubs.len()];
        for (_, a, b) in cands {
            if stub_used[a] || stub_used[b] {
                continue;
            }
            stub_used[a] = true;
            stub_used[b] = true;
            let sa = (stubs[a].line_idx, stubs[a].is_end);
            let sb = (stubs[b].line_idx, stubs[b].is_end);
            partner.insert(sa, sb);
            partner.insert(sb, sa);
        }
    }

    let n = objects.len();
    let mut visited = vec![false; n];
    let mut traced: Vec<Vec<(usize, bool)>> = Vec::new();

    // Pass 1: Open chains (start from any unvisited line with an unpaired endpoint)
    for i in 0..n {
        if visited[i] {
            continue;
        }
        let start_unpaired = !partner.contains_key(&(i, false));
        let end_unpaired = !partner.contains_key(&(i, true));
        if !start_unpaired && !end_unpaired {
            continue;
        }
        let (mut cur_line, mut cur_rev, mut exit_end) = if start_unpaired {
            (i, false, true)
        } else {
            (i, true, false)
        };
        let mut steps = Vec::new();
        loop {
            visited[cur_line] = true;
            steps.push((cur_line, cur_rev));
            let Some(&(next_line, next_enter_end)) = partner.get(&(cur_line, exit_end)) else {
                break;
            };
            if visited[next_line] {
                break;
            }
            cur_line = next_line;
            cur_rev = next_enter_end;
            exit_end = !next_enter_end;
        }
        traced.push(steps);
    }

    // Pass 2: Closed loops
    for i in 0..n {
        if visited[i] {
            continue;
        }
        let mut cur_line = i;
        let mut cur_rev = false;
        let mut exit_end = true;
        let mut steps = Vec::new();
        loop {
            visited[cur_line] = true;
            steps.push((cur_line, cur_rev));
            let Some(&(next_line, next_enter_end)) = partner.get(&(cur_line, exit_end)) else {
                break;
            };
            if visited[next_line] {
                break;
            }
            cur_line = next_line;
            cur_rev = next_enter_end;
            exit_end = !next_enter_end;
        }
        traced.push(steps);
    }

    // Assemble traced steps into MergedLineChain records
    let mut chains: Vec<MergedLineChain> = Vec::with_capacity(traced.len());
    for steps in traced {
        if steps.len() == 1 {
            let idx = steps[0].0;
            chains.push(MergedLineChain {
                kind: objects[idx].kind.clone(),
                source_indices: vec![idx],
            });
            continue;
        }

        let all_straight = steps
            .iter()
            .all(|&(idx, _)| matches!(objects[idx].kind, ShapeKind::StraightPolyline { .. }));
        let all_freehand = steps
            .iter()
            .all(|&(idx, _)| matches!(objects[idx].kind, ShapeKind::FreehandSquiggle { .. }));

        let common_smooth: Option<u32> = if all_freehand {
            let first = match objects[steps[0].0].kind {
                ShapeKind::FreehandSquiggle { smooth_passes, .. } => smooth_passes,
                _ => 0,
            };
            let same = steps.iter().all(|&(idx, _)| {
                matches!(
                    objects[idx].kind,
                    ShapeKind::FreehandSquiggle { smooth_passes, .. } if smooth_passes == first
                )
            });
            same.then_some(first)
        } else {
            None
        };
        let all_snap = all_freehand
            && steps.iter().all(|&(idx, _)| {
                matches!(
                    objects[idx].kind,
                    ShapeKind::FreehandSquiggle { snap_points: true, .. }
                )
            });

        let use_raw = all_straight || (all_freehand && common_smooth.is_some());
        let mut merged_pts: Vec<Vec2> = Vec::new();

        for &(idx, rev) in &steps {
            let mut seg_pts: Vec<Vec2> = if use_raw {
                match &objects[idx].kind {
                    ShapeKind::StraightPolyline { points, .. }
                    | ShapeKind::FreehandSquiggle { points, .. } => {
                        points.iter().map(|&p| Vec2::from_array(p)).collect()
                    }
                    _ => unreachable!(),
                }
            } else {
                shape_centerline_points_grid(&objects[idx].kind).0
            };
            if rev {
                seg_pts.reverse();
            }
            if let Some(&last_p) = merged_pts.last() {
                let skip = seg_pts
                    .first()
                    .map_or(false, |&first_p| last_p.distance_squared(first_p) <= eps_sq);
                let start_i = if skip { 1 } else { 0 };
                merged_pts.extend_from_slice(&seg_pts[start_i..]);
            } else {
                merged_pts.extend_from_slice(&seg_pts);
            }
        }

        merged_pts = clean_consecutive_dups(&merged_pts, false, 1e-5);

        let mut is_closed = false;
        if merged_pts.len() >= 4
            && merged_pts
                .first()
                .unwrap()
                .distance_squared(*merged_pts.last().unwrap())
                <= eps_sq
        {
            let candidate = &merged_pts[..merged_pts.len() - 1];
            if candidate.len() >= 3 && signed_area(candidate).abs() > 1e-4 {
                merged_pts.pop();
                is_closed = true;
            }
        }

        let points: Vec<[f32; 2]> = merged_pts.into_iter().map(|p| p.to_array()).collect();
        let kind = if all_straight {
            ShapeKind::StraightPolyline {
                points,
                closed: is_closed,
            }
        } else if all_freehand {
            if let Some(sp) = common_smooth {
                ShapeKind::FreehandSquiggle {
                    points,
                    closed: is_closed,
                    smooth_passes: sp,
                    snap_points: all_snap,
                }
            } else {
                ShapeKind::FreehandSquiggle {
                    points,
                    closed: is_closed,
                    smooth_passes: 0,
                    snap_points: false,
                }
            }
        } else {
            ShapeKind::StraightPolyline {
                points,
                closed: is_closed,
            }
        };

        chains.push(MergedLineChain {
            kind,
            source_indices: steps.into_iter().map(|(idx, _)| idx).collect(),
        });
    }

    if !chains.iter().any(|c| c.source_indices.len() >= 2) {
        return Err(
            "Selected vector lines do not share any endpoints — move them so endpoints meet before merging."
                .into(),
        );
    }

    Ok(chains)
}

#[allow(dead_code)]
pub fn union_polygons_outer_profiles(polygons: &[Vec<Vec2>]) -> Vec<Vec<Vec2>> {
    let mut regions: Vec<Region2D> = Vec::with_capacity(polygons.len());
    for poly in polygons {
        let mut cleaned = clean_consecutive_dups(poly, true, 1e-4);
        if cleaned.len() < 3 || signed_area(&cleaned).abs() < 1e-5 {
            continue;
        }
        ensure_ccw(&mut cleaned);
        regions.push(Region2D {
            outer: cleaned
                .into_iter()
                .map(|p| DVec2::new(p.x as f64, p.y as f64))
                .collect(),
            holes: Vec::new(),
        });
    }
    boolean_regions_2d(&regions, BooleanOp::Union)
        .into_iter()
        .map(|r| r.outer.into_iter().map(Vec2::from_array).collect())
        .collect()
}

fn point_in_polygon_f64(p: DVec2, poly: &[DVec2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        let intersects = ((pi.y > p.y) != (pj.y > p.y))
            && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y + 1e-18) + pi.x);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn clean_collinear_vertices(pts: &[Vec2], tol: f32) -> Vec<Vec2> {
    let mut cur = pts.to_vec();
    for _ in 0..8 {
        let n = cur.len();
        if n <= 3 {
            break;
        }
        let mut next = Vec::with_capacity(n);
        let mut removed = false;
        for i in 0..n {
            let prev = cur[(i + n - 1) % n];
            let p = cur[i];
            let nxt = cur[(i + 1) % n];
            let d = dist_point_to_segment(p, prev, nxt);
            let forward = (p - prev).dot(nxt - p) > 0.0;
            if d < tol && forward {
                removed = true;
            } else {
                next.push(p);
            }
        }
        cur = next;
        if !removed {
            break;
        }
    }
    cur
}

/// Returns clickable vertex `(position_grid, tangent_along_unit)` pairs for column placement.
pub fn object_column_vertices_grid(kind: &ShapeKind) -> Vec<(Vec2, Vec2)> {
    let tangent_at = |pts: &[Vec2], idx: usize, closed: bool| -> Vec2 {
        let n = pts.len();
        if n < 2 {
            return Vec2::X;
        }
        let d = if idx + 1 < n {
            pts[idx + 1] - pts[idx]
        } else if closed {
            pts[0] - pts[idx]
        } else {
            pts[idx] - pts[idx - 1]
        };
        let len = d.length();
        if len > 1e-4 {
            d / len
        } else {
            Vec2::X
        }
    };

    match kind {
        ShapeKind::Rectangle {
            min,
            max,
            rotation_rad,
        } => {
            let corners = rect_corners_grid(*min, *max, *rotation_rad);
            let along = Vec2::new(rotation_rad.cos(), rotation_rad.sin());
            corners.into_iter().map(|c| (c, along)).collect()
        }
        ShapeKind::Circle { center, radius, .. } => {
            let c = Vec2::from_array(*center);
            let r = radius.abs().max(0.05);
            (0..8)
                .map(|k| {
                    let ang = (k as f32) * (std::f32::consts::TAU / 8.0);
                    let pos = c + Vec2::new(ang.cos() * r, ang.sin() * r);
                    let along = Vec2::new(-ang.sin(), ang.cos()).normalize_or(Vec2::X);
                    (pos, along)
                })
                .collect()
        }
        ShapeKind::Polygon {
            points,
            regular_info,
            ..
        } => {
            let raw: Vec<Vec2> = if let Some(info) = regular_info {
                info.compute_points()
                    .into_iter()
                    .map(Vec2::from_array)
                    .collect()
            } else {
                points.iter().copied().map(Vec2::from_array).collect()
            };
            (0..raw.len())
                .map(|i| (raw[i], tangent_at(&raw, i, true)))
                .collect()
        }
        ShapeKind::StraightPolyline { points, closed }
        | ShapeKind::FreehandSquiggle { points, closed, .. } => {
            let raw: Vec<Vec2> = points.iter().copied().map(Vec2::from_array).collect();
            (0..raw.len())
                .map(|i| (raw[i], tangent_at(&raw, i, *closed)))
                .collect()
        }
    }
}

pub fn object_column_vertices_mm(kind: &ShapeKind, grid: &GridConfig) -> Vec<(Vec2, Vec2)> {
    let sq = grid.square_size_mm().max(1.0);
    object_column_vertices_grid(kind)
        .into_iter()
        .map(|(p, along)| (p * sq, along))
        .collect()
}

/// Computes an interior roof apex in 2D for an arbitrary polygon: area centroid if strictly inside,
/// otherwise the deepest interior grid sample.
pub fn compute_polygon_apex_2d(pts: &[Vec2]) -> Vec2 {
    if pts.len() < 3 {
        return pts.first().copied().unwrap_or(Vec2::ZERO);
    }
    let mut area2 = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut bmin = pts[0];
    let mut bmax = pts[0];
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        bmin = bmin.min(a);
        bmax = bmax.max(a);
        let cr = a.x as f64 * b.y as f64 - b.x as f64 * a.y as f64;
        area2 += cr;
        cx += (a.x as f64 + b.x as f64) * cr;
        cy += (a.y as f64 + b.y as f64) * cr;
    }
    let centroid = if area2.abs() > 1e-4 {
        Vec2::new((cx / (3.0 * area2)) as f32, (cy / (3.0 * area2)) as f32)
    } else {
        bmin.lerp(bmax, 0.5)
    };
    if point_in_polygon(centroid, pts) && min_dist_to_loop(centroid, pts) > 0.25 {
        return centroid;
    }

    let mut best_p = centroid;
    let mut best_d = -1.0_f32;
    for gy in 1..16 {
        let ty = gy as f32 / 16.0;
        let y = bmin.y + (bmax.y - bmin.y) * ty;
        for gx in 1..16 {
            let tx = gx as f32 / 16.0;
            let x = bmin.x + (bmax.x - bmin.x) * tx;
            let p = Vec2::new(x, y);
            if point_in_polygon(p, pts) {
                let d = min_dist_to_loop(p, pts);
                if d > best_d {
                    best_d = d;
                    best_p = p;
                }
            }
        }
    }
    best_p
}

/// Returns the 4 strictly CCW corners in grid coordinates for a possibly rotated rectangle.
pub fn rect_corners_grid(min: [f32; 2], max: [f32; 2], rotation_rad: f32) -> [Vec2; 4] {
    let x0 = min[0].min(max[0]);
    let x1 = min[0].max(max[0]);
    let y0 = min[1].min(max[1]);
    let y1 = min[1].max(max[1]);
    let c = Vec2::new(0.5 * (x0 + x1), 0.5 * (y0 + y1));
    let hx = 0.5 * (x1 - x0);
    let hy = 0.5 * (y1 - y0);
    let (s, cs) = rotation_rad.sin_cos();
    let ux = Vec2::new(cs, s);
    let uy = Vec2::new(-s, cs);
    [
        c - ux * hx - uy * hy,
        c + ux * hx - uy * hy,
        c + ux * hx + uy * hy,
        c - ux * hx + uy * hy,
    ]
}

fn wrap_angle_pi(mut a: f32) -> f32 {
    while a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    while a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

/// Rotates a `Rectangle`, `Polygon`, or `FreehandSquiggle` around `pivot` relative to a starting snapshot.
pub fn rotate_shape_from_snapshot(
    start_shape: &ShapeKind,
    target: &mut ShapeKind,
    pivot: Vec2,
    delta_rad: f32,
) {
    let (s, c) = delta_rad.sin_cos();
    let rot_pt = |p: [f32; 2]| -> [f32; 2] {
        let d = Vec2::from_array(p) - pivot;
        [pivot.x + d.x * c - d.y * s, pivot.y + d.x * s + d.y * c]
    };

    match (start_shape, target) {
        (
            ShapeKind::Rectangle {
                rotation_rad: r0, ..
            },
            ShapeKind::Rectangle { rotation_rad, .. },
        ) => {
            *rotation_rad = wrap_angle_pi(r0 + delta_rad);
        }
        (
            ShapeKind::Polygon {
                regular_info: Some(i0),
                ..
            },
            ShapeKind::Polygon {
                points,
                regular_info: Some(info),
                ..
            },
        ) => {
            *info = i0.clone();
            info.rotation_rad = wrap_angle_pi(i0.rotation_rad + delta_rad);
            *points = info.compute_points();
        }
        (
            ShapeKind::Polygon {
                points: p0,
                holes: h0,
                ..
            },
            ShapeKind::Polygon { points, holes, .. },
        ) => {
            *points = p0.iter().copied().map(rot_pt).collect();
            *holes = h0
                .iter()
                .map(|h| h.iter().copied().map(rot_pt).collect())
                .collect();
        }
        (
            ShapeKind::FreehandSquiggle { points: p0, .. },
            ShapeKind::FreehandSquiggle { points, .. },
        ) => {
            *points = p0.iter().copied().map(rot_pt).collect();
        }
        _ => {}
    }
}

/// Returns `(origin_c0, e_u, e_v, width_u, depth_v)` in mm so corners `c0, c0+e_u*w, c0+e_u*w+e_v*d, c0+e_v*d`
/// are always strictly CCW around the rectangle, respecting `rotation_rad` and `orientation % 4` × 90°.
pub fn rect_roof_frame_mm(
    min: [f32; 2],
    max: [f32; 2],
    rotation_rad: f32,
    orientation: u8,
    sq_mm: f32,
) -> (Vec2, Vec2, Vec2, f32, f32) {
    let x0 = min[0].min(max[0]) * sq_mm;
    let x1 = min[0].max(max[0]) * sq_mm;
    let y0 = min[1].min(max[1]) * sq_mm;
    let y1 = min[1].max(max[1]) * sq_mm;
    let c = Vec2::new(0.5 * (x0 + x1), 0.5 * (y0 + y1));
    let w = (x1 - x0).max(1.0);
    let h = (y1 - y0).max(1.0);
    let (s, cs) = rotation_rad.sin_cos();
    let ux = Vec2::new(cs, s);
    let uy = Vec2::new(-s, cs);
    let (e_u, e_v, width_u, depth_v) = match orientation % 4 {
        0 => (ux, uy, w, h),
        1 => (uy, -ux, h, w),
        2 => (-ux, -uy, w, h),
        _ => (-uy, ux, h, w),
    };
    let origin = c - e_u * (0.5 * width_u) - e_v * (0.5 * depth_v);
    (origin, e_u, e_v, width_u, depth_v)
}

/// Samples `count` evenly spaced points by cumulative arc length along a closed polygon loop.
pub fn sample_closed_loop_evenly(pts: &[Vec2], count: usize) -> Vec<Vec2> {
    let n = pts.len();
    if n < 2 || count == 0 {
        return Vec::new();
    }
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0_f32);
    let mut total = 0.0_f32;
    for i in 0..n {
        total += pts[i].distance(pts[(i + 1) % n]);
        cum.push(total);
    }
    if total <= 1e-4 {
        return vec![pts[0]; count];
    }
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let target = (k as f32 / count as f32) * total;
        let mut seg = 0usize;
        while seg + 1 < n && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let seg_len = (s1 - s0).max(1e-6);
        let t = ((target - s0) / seg_len).clamp(0.0, 1.0);
        out.push(pts[seg].lerp(pts[(seg + 1) % n], t));
    }
    out
}

fn remap_columns_after_broken_loop(obj: &mut VectorObject, n: usize, deleted_idx: usize) {
    if n == 0 || obj.columns.is_empty() {
        return;
    }
    obj.columns.retain(|c| c.vertex_idx < n && c.vertex_idx != deleted_idx);
    for c in &mut obj.columns {
        c.vertex_idx = (c.vertex_idx + n - deleted_idx - 1) % n;
    }
}

fn remap_columns_after_open_delete(obj: &mut VectorObject, deleted_idx: usize) {
    if obj.columns.is_empty() {
        return;
    }
    obj.columns.retain(|c| c.vertex_idx != deleted_idx);
    for c in &mut obj.columns {
        if c.vertex_idx > deleted_idx {
            c.vertex_idx -= 1;
        }
    }
}

/// Deletes `vertex_idx` from `obj`'s 2D contour.
///
/// If the shape is an enclosed/filled loop (`Rectangle`, `Polygon`, closed `StraightPolyline`, or
/// closed `FreehandSquiggle`), deleting a vertex opens the loop at that vertex into an open
/// vector chain and resets `fill_mode` to `Hollow` (clearing any floor component), so the user can
/// reshape and later re-close it by merging lines.
pub fn delete_object_vertex(obj: &mut VectorObject, vertex_idx: usize) -> Result<String, String> {
    let name = obj.name.clone();
    match &mut obj.kind {
        ShapeKind::Polygon {
            points,
            regular_info,
            ..
        } => {
            let pts = if points.len() >= 3 {
                points.clone()
            } else if let Some(info) = regular_info {
                info.compute_points()
            } else {
                return Err(format!("'{name}' has fewer than 3 polygon vertices."));
            };
            let n = pts.len();
            if vertex_idx >= n {
                return Err("Selected vertex is out of range.".into());
            }
            if n < 3 {
                return Err(format!("'{name}' has too few vertices."));
            }
            let open_pts: Vec<[f32; 2]> = (1..n).map(|k| pts[(vertex_idx + k) % n]).collect();
            obj.kind = ShapeKind::StraightPolyline {
                points: open_pts,
                closed: false,
            };
            obj.fill_mode = FillMode::Hollow;
            obj.floor = None;
            remap_columns_after_broken_loop(obj, n, vertex_idx);
            Ok(format!(
                "Deleted vertex #{} of '{name}' — broke enclosed region into an open vector.",
                vertex_idx + 1
            ))
        }
        ShapeKind::Rectangle {
            min,
            max,
            rotation_rad,
        } => {
            if vertex_idx >= 4 {
                return Err("Selected vertex is out of range.".into());
            }
            let corners: Vec<[f32; 2]> = rect_corners_grid(*min, *max, *rotation_rad)
                .into_iter()
                .map(|p| p.to_array())
                .collect();
            let open_pts: Vec<[f32; 2]> = (1..4).map(|k| corners[(vertex_idx + k) % 4]).collect();
            obj.kind = ShapeKind::StraightPolyline {
                points: open_pts,
                closed: false,
            };
            obj.fill_mode = FillMode::Hollow;
            obj.floor = None;
            remap_columns_after_broken_loop(obj, 4, vertex_idx);
            Ok(format!(
                "Deleted corner #{} of '{name}' — broke enclosed region into an open vector.",
                vertex_idx + 1
            ))
        }
        ShapeKind::StraightPolyline { points, closed } => {
            let n = points.len();
            if vertex_idx >= n {
                return Err("Selected vertex is out of range.".into());
            }
            if *closed {
                if n < 3 {
                    return Err(format!("'{name}' has fewer than 3 vertices."));
                }
                let open_pts: Vec<[f32; 2]> =
                    (1..n).map(|k| points[(vertex_idx + k) % n]).collect();
                *points = open_pts;
                *closed = false;
                obj.fill_mode = FillMode::Hollow;
                obj.floor = None;
                remap_columns_after_broken_loop(obj, n, vertex_idx);
                Ok(format!(
                    "Deleted vertex #{} of '{name}' — broke enclosed region into an open vector.",
                    vertex_idx + 1
                ))
            } else {
                if n <= 2 {
                    return Err(
                        "An open vector needs at least 2 vertices; deselect vertex and press Delete to remove the object."
                            .into(),
                    );
                }
                points.remove(vertex_idx);
                remap_columns_after_open_delete(obj, vertex_idx);
                Ok(format!(
                    "Deleted vertex #{} from vector '{name}'.",
                    vertex_idx + 1
                ))
            }
        }
        ShapeKind::FreehandSquiggle { points, closed, .. } => {
            let n = points.len();
            if vertex_idx >= n {
                return Err("Selected vertex is out of range.".into());
            }
            if *closed {
                if n < 3 {
                    return Err(format!("'{name}' has fewer than 3 vertices."));
                }
                let open_pts: Vec<[f32; 2]> =
                    (1..n).map(|k| points[(vertex_idx + k) % n]).collect();
                *points = open_pts;
                *closed = false;
                obj.fill_mode = FillMode::Hollow;
                obj.floor = None;
                remap_columns_after_broken_loop(obj, n, vertex_idx);
                Ok(format!(
                    "Deleted vertex #{} of '{name}' — broke enclosed region into an open freehand vector.",
                    vertex_idx + 1
                ))
            } else {
                if n <= 2 {
                    return Err(
                        "An open vector needs at least 2 vertices; deselect vertex and press Delete to remove the object."
                            .into(),
                    );
                }
                points.remove(vertex_idx);
                remap_columns_after_open_delete(obj, vertex_idx);
                Ok(format!(
                    "Deleted vertex #{} from vector '{name}'.",
                    vertex_idx + 1
                ))
            }
        }
        ShapeKind::Circle { .. } => {
            Err("Circles do not have editable vertices to delete.".into())
        }
    }
}

/// Updates a `ShapeKind::Rectangle`'s width (`length_sq` along local X) and depth
/// (`width_sq` along local Y) while keeping its center and rotation unchanged.
pub fn set_rect_dimensions_centered(
    kind: &mut ShapeKind,
    length_sq: f32,
    width_sq: f32,
) -> bool {
    if let ShapeKind::Rectangle { min, max, .. } = kind {
        let l = length_sq.clamp(0.5, 20.0);
        let w = width_sq.clamp(0.25, 12.0);
        let cx = 0.5 * (min[0] + max[0]);
        let cy = 0.5 * (min[1] + max[1]);
        *min = [cx - 0.5 * l, cy - 0.5 * w];
        *max = [cx + 0.5 * l, cy + 0.5 * w];
        true
    } else {
        false
    }
}
