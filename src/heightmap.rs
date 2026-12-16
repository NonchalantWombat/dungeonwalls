use image::imageops::FilterType;
use image::GenericImageView;

use crate::model::{PresetTexture, RoofTexture};

#[derive(Debug, Clone)]
pub struct ReferenceImageData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl ReferenceImageData {
    pub fn from_image_bytes(bytes: &[u8]) -> Result<Self, String> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed to decode reference image: {e}"))?;
        let (orig_w, orig_h) = img.dimensions();
        if orig_w == 0 || orig_h == 0 {
            return Err("Reference image has zero dimensions".into());
        }

        let resized = if orig_w > 2048 || orig_h > 2048 {
            let scale = 2048.0 / (orig_w.max(orig_h) as f32);
            let nw = ((orig_w as f32 * scale).round() as u32).max(1);
            let nh = ((orig_h as f32 * scale).round() as u32).max(1);
            img.resize_exact(nw, nh, FilterType::Triangle)
        } else {
            img
        };

        let rgba8 = resized.to_rgba8();
        let width = rgba8.width();
        let height = rgba8.height();
        let rgba = rgba8.into_raw();
        Ok(Self {
            width,
            height,
            rgba,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Heightmap {
    pub width: usize,
    pub height: usize,
    pub raw_luma: Vec<f32>,
    pub processed: Vec<f32>,
}

impl Heightmap {
    pub fn from_raw_luma(width: usize, height: usize, raw_luma: Vec<f32>) -> Self {
        let processed = raw_luma.clone();
        Self {
            width: width.max(1),
            height: height.max(1),
            raw_luma,
            processed,
        }
    }

    pub fn from_image_bytes(bytes: &[u8]) -> Result<Self, String> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed to decode image: {e}"))?;
        let (orig_w, orig_h) = img.dimensions();
        if orig_w == 0 || orig_h == 0 {
            return Err("Image has zero dimensions".into());
        }

        let resized = if orig_w > 512 || orig_h > 512 {
            let scale = 512.0 / (orig_w.max(orig_h) as f32);
            let nw = ((orig_w as f32 * scale).round() as u32).max(1);
            let nh = ((orig_h as f32 * scale).round() as u32).max(1);
            img.resize_exact(nw, nh, FilterType::Triangle)
        } else {
            img
        };

        let rgba = resized.to_rgba8();
        let w = rgba.width() as usize;
        let h = rgba.height() as usize;
        let mut raw_luma = Vec::with_capacity(w * h);

        for px in rgba.pixels() {
            let r = px[0] as f32 / 255.0;
            let g = px[1] as f32 / 255.0;
            let b = px[2] as f32 / 255.0;
            let a = px[3] as f32 / 255.0;
            let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) * a;
            raw_luma.push(luma.clamp(0.0, 1.0));
        }

        Ok(Self::from_raw_luma(w, h, raw_luma))
    }

    pub fn from_preset(preset: PresetTexture) -> Option<Self> {
        match preset {
            PresetTexture::None | PresetTexture::Custom => None,
            PresetTexture::StoneBrick => Some(generate_stone_brick(256)),
            PresetTexture::Cobblestone => Some(generate_cobblestone(256)),
            PresetTexture::WoodPlanks => Some(generate_wood_planks(256)),
            PresetTexture::CaveRock => Some(generate_cave_rock(256)),
        }
    }

    pub fn from_roof_texture(tex: RoofTexture) -> Self {
        match tex {
            RoofTexture::Shingles => generate_roof_shingles(256),
            RoofTexture::Stone => generate_roof_stone(256),
            RoofTexture::Wood => generate_wood_planks(256),
        }
    }

    pub fn apply_processing(&mut self, contrast: f32, invert: bool, blur_passes: u32) {
        let len = self.width * self.height;
        if self.raw_luma.len() != len || len == 0 {
            return;
        }
        self.processed.resize(len, 0.0);

        for (dst, &src) in self.processed.iter_mut().zip(self.raw_luma.iter()) {
            let mut v = ((src - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
            if invert {
                v = 1.0 - v;
            }
            *dst = v;
        }

        let w = self.width;
        let h = self.height;
        if blur_passes > 0 && w > 1 && h > 1 {
            let mut tmp = vec![0.0f32; len];
            for _ in 0..blur_passes.min(6) {
                // Horizontal wrap-around 3-tap blur
                for y in 0..h {
                    let row = y * w;
                    for x in 0..w {
                        let xm = if x == 0 { w - 1 } else { x - 1 };
                        let xp = if x + 1 == w { 0 } else { x + 1 };
                        tmp[row + x] = (self.processed[row + xm]
                            + self.processed[row + x]
                            + self.processed[row + xp])
                            / 3.0;
                    }
                }
                // Vertical wrap-around 3-tap blur
                for y in 0..h {
                    let ym = if y == 0 { h - 1 } else { y - 1 };
                    let yp = if y + 1 == h { 0 } else { y + 1 };
                    for x in 0..w {
                        self.processed[y * w + x] =
                            (tmp[ym * w + x] + tmp[y * w + x] + tmp[yp * w + x]) / 3.0;
                    }
                }
            }
        }
    }

    pub fn sample_tiled(&self, u: f32, v: f32) -> f32 {
        if self.width == 0 || self.height == 0 || self.processed.is_empty() {
            return 0.0;
        }
        let u = u.rem_euclid(1.0);
        let v = v.rem_euclid(1.0);

        let fx = u * self.width as f32;
        let fy = v * self.height as f32;

        let x0 = (fx.floor() as usize) % self.width;
        let y0 = (fy.floor() as usize) % self.height;
        let x1 = (x0 + 1) % self.width;
        let y1 = (y0 + 1) % self.height;

        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let p00 = self.processed[y0 * self.width + x0];
        let p10 = self.processed[y0 * self.width + x1];
        let p01 = self.processed[y1 * self.width + x0];
        let p11 = self.processed[y1 * self.width + x1];

        let a = p00 + (p10 - p00) * tx;
        let b = p01 + (p11 - p01) * tx;
        a + (b - a) * ty
    }

    pub fn sample_tiled_filtered(&self, u: f32, v: f32, du_tiles: f32, dv_tiles: f32) -> f32 {
        if du_tiles <= 0.035 && dv_tiles <= 0.035 {
            return self.sample_tiled(u, v);
        }
        let nx = (du_tiles / 0.035).ceil().clamp(1.0, 5.0) as usize;
        let ny = (dv_tiles / 0.035).ceil().clamp(1.0, 5.0) as usize;
        let mut sum = 0.0_f32;
        for iy in 0..ny {
            let oy = ((iy as f32 + 0.5) / ny as f32 - 0.5) * dv_tiles;
            for ix in 0..nx {
                let ox = ((ix as f32 + 0.5) / nx as f32 - 0.5) * du_tiles;
                sum += self.sample_tiled(u + ox, v + oy);
            }
        }
        sum / ((nx * ny) as f32)
    }

    pub fn to_preview_rgba(&self, target_size: usize) -> Vec<u8> {
        let sz = target_size.max(1);
        let mut rgba = Vec::with_capacity(sz * sz * 4);
        for py in 0..sz {
            let v = (py as f32 + 0.5) / sz as f32;
            for px in 0..sz {
                let u = (px as f32 + 0.5) / sz as f32;
                let val = (self.sample_tiled(u, v) * 255.0).round().clamp(0.0, 255.0) as u8;
                rgba.push(val);
                rgba.push(val);
                rgba.push(val);
                rgba.push(255);
            }
        }
        rgba
    }
}

fn hash_2d(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let wx = ix.rem_euclid(period) as u32;
    let wy = iy.rem_euclid(period) as u32;
    let mut h = wx
        .wrapping_mul(374_761_393)
        .wrapping_add(wy.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn periodic_value_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let fx = u.rem_euclid(1.0) * period as f32;
    let fy = v.rem_euclid(1.0) * period as f32;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);

    let v00 = hash_2d(x0, y0, period, seed);
    let v10 = hash_2d(x0 + 1, y0, period, seed);
    let v01 = hash_2d(x0, y0 + 1, period, seed);
    let v11 = hash_2d(x0 + 1, y0 + 1, period, seed);

    let a = v00 + (v10 - v00) * sx;
    let b = v01 + (v11 - v01) * sx;
    a + (b - a) * sy
}

fn periodic_fbm(u: f32, v: f32, base_period: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    let mut period = base_period;
    for oct in 0..octaves {
        sum += periodic_value_noise(u, v, period, seed + oct * 31) * amp;
        norm += amp;
        amp *= 0.5;
        period *= 2;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn generate_stone_brick(size: usize) -> Heightmap {
    let rows = 6.0_f32;
    let cols = 3.0_f32;
    let mortar_y = 0.085_f32;
    let mortar_x = 0.045_f32;
    let mut data = Vec::with_capacity(size * size);

    for py in 0..size {
        let v = (py as f32 + 0.5) / size as f32;
        let row_f = v * rows;
        let row_idx = row_f.floor() as i32;
        let ly = row_f - row_f.floor();

        let stagger = if row_idx.rem_euclid(2) == 1 { 0.5 } else { 0.0 };

        for px in 0..size {
            let u = (px as f32 + 0.5) / size as f32;
            let col_f = (u * cols + stagger).rem_euclid(cols);
            let col_idx = col_f.floor() as i32;
            let lx = col_f - col_f.floor();

            let dx = lx.min(1.0 - lx);
            let dy = ly.min(1.0 - ly);

            let edge_x = smoothstep(mortar_x, mortar_x + 0.055, dx);
            let edge_y = smoothstep(mortar_y, mortar_y + 0.10, dy);
            let bevel = edge_x * edge_y;

            let block_tone = 0.78 + 0.22 * hash_2d(col_idx, row_idx, 64, 17);
            let grain = periodic_fbm(u, v, 16, 3, 91) * 0.20 - 0.08;
            let h = (0.10 + bevel * (0.78 * block_tone + grain)).clamp(0.0, 1.0);
            data.push(h);
        }
    }

    Heightmap::from_raw_luma(size, size, data)
}

fn generate_cobblestone(size: usize) -> Heightmap {
    let cells = 6_i32;
    let mut data = Vec::with_capacity(size * size);

    for py in 0..size {
        let v = (py as f32 + 0.5) / size as f32;
        let gy = v * cells as f32;
        let cy = gy.floor() as i32;

        for px in 0..size {
            let u = (px as f32 + 0.5) / size as f32;
            let gx = u * cells as f32;
            let cx = gx.floor() as i32;

            let mut d1 = 10.0_f32;
            let mut d2 = 10.0_f32;
            let mut best_tone = 0.85_f32;

            for oy in -1..=1 {
                for ox in -1..=1 {
                    let nx = cx + ox;
                    let ny = cy + oy;
                    let jx = 0.18 + 0.64 * hash_2d(nx, ny, cells, 101);
                    let jy = 0.18 + 0.64 * hash_2d(nx, ny, cells, 211);
                    let px_pt = nx as f32 + jx;
                    let py_pt = ny as f32 + jy;
                    let dist = ((gx - px_pt).powi(2) + (gy - py_pt).powi(2)).sqrt();
                    if dist < d1 {
                        d2 = d1;
                        d1 = dist;
                        best_tone = 0.76 + 0.24 * hash_2d(nx, ny, cells, 307);
                    } else if dist < d2 {
                        d2 = dist;
                    }
                }
            }

            let border_dist = d2 - d1;
            let dome = smoothstep(0.06, 0.34, border_dist);
            let grain = periodic_fbm(u, v, 18, 3, 45) * 0.16 - 0.06;
            let h = (0.08 + dome * (0.82 * best_tone + grain)).clamp(0.0, 1.0);
            data.push(h);
        }
    }

    Heightmap::from_raw_luma(size, size, data)
}

fn generate_wood_planks(size: usize) -> Heightmap {
    let planks = 6.0_f32;
    let mut data = Vec::with_capacity(size * size);

    for py in 0..size {
        let v = (py as f32 + 0.5) / size as f32;
        let pf = v * planks;
        let p_idx = pf.floor() as i32;
        let ly = pf - pf.floor();
        let seam_y = smoothstep(0.04, 0.11, ly.min(1.0 - ly));
        let joint_offset = hash_2d(p_idx, 0, 32, 73);

        for px in 0..size {
            let u = (px as f32 + 0.5) / size as f32;
            let lx = (u + joint_offset).rem_euclid(1.0);
            let seam_x = smoothstep(0.012, 0.035, lx.min(1.0 - lx));
            let bevel = seam_x * seam_y;

            // Stretched horizontal wood grain
            let grain_noise = periodic_value_noise(u, v * 5.0, 12, 55 + p_idx as u32);
            let rings = ((ly * 8.0 + grain_noise * 3.0) * std::f32::consts::PI).sin() * 0.5 + 0.5;
            let plank_tone = 0.80 + 0.18 * hash_2d(p_idx, 3, 32, 99);
            let h = (0.12 + bevel * (0.64 * plank_tone + 0.24 * rings)).clamp(0.0, 1.0);
            data.push(h);
        }
    }

    Heightmap::from_raw_luma(size, size, data)
}

fn generate_cave_rock(size: usize) -> Heightmap {
    let mut data = Vec::with_capacity(size * size);

    for py in 0..size {
        let v = (py as f32 + 0.5) / size as f32;
        for px in 0..size {
            let u = (px as f32 + 0.5) / size as f32;
            let n1 = periodic_fbm(u, v, 6, 4, 13);
            let n2 = periodic_fbm(u, v, 10, 3, 67);
            let ridge = 1.0 - (2.0 * n1 - 1.0).abs();
            let h = (0.58 * ridge * ridge + 0.42 * n2).clamp(0.0, 1.0);
            data.push(h);
        }
    }

    Heightmap::from_raw_luma(size, size, data)
}

fn generate_roof_shingles(size: usize) -> Heightmap {
    let rows = 8.0_f32;
    let cols = 8.0_f32;
    let mut data = Vec::with_capacity(size * size);

    for py in 0..size {
        let v = (py as f32 + 0.5) / size as f32;
        let row_f = v * rows;
        let row_idx = row_f.floor() as i32;
        let ly = row_f - row_f.floor();
        let stagger = if row_idx.rem_euclid(2) == 1 { 0.5 } else { 0.0 };

        for px in 0..size {
            let u = (px as f32 + 0.5) / size as f32;
            let col_f = (u * cols + stagger).rem_euclid(cols);
            let col_idx = col_f.floor() as i32;
            let lx = col_f - col_f.floor();

            let dx = lx.min(1.0 - lx);
            let gap_x = smoothstep(0.025, 0.085, dx);
            let lip_bot = smoothstep(0.0, 0.09, ly);
            let tuck_top = 1.0 - 0.56 * smoothstep(0.09, 0.98, ly);
            let shingle_jitter = 0.84 + 0.16 * hash_2d(col_idx, row_idx, 64, 41);
            let grain = periodic_value_noise(u * 4.0, v, 16, 127 + col_idx as u32) * 0.12 - 0.05;
            let base_slope = 0.14 + lip_bot * tuck_top * (0.76 * shingle_jitter + grain);
            let h = (0.10 + gap_x * base_slope).clamp(0.0, 1.0);
            data.push(h);
        }
    }

    Heightmap::from_raw_luma(size, size, data)
}

fn generate_roof_stone(size: usize) -> Heightmap {
    let rows = 6.0_f32;
    let cols = 5.0_f32;
    let mut data = Vec::with_capacity(size * size);

    for py in 0..size {
        let v = (py as f32 + 0.5) / size as f32;
        let row_f = v * rows;
        let row_idx = row_f.floor() as i32;
        let ly = row_f - row_f.floor();
        let stagger = if row_idx.rem_euclid(2) == 1 { 0.5 } else { 0.0 };

        for px in 0..size {
            let u = (px as f32 + 0.5) / size as f32;
            let col_f = (u * cols + stagger).rem_euclid(cols);
            let col_idx = col_f.floor() as i32;
            let lx = col_f - col_f.floor();

            let dx = lx.min(1.0 - lx);
            let dy = ly.min(1.0 - ly);
            let bevel_x = smoothstep(0.035, 0.11, dx);
            let bevel_y = smoothstep(0.02, 0.12, dy);
            let overlap = 1.0 - 0.30 * smoothstep(0.10, 0.96, ly);
            let slab_tone = 0.78 + 0.22 * hash_2d(col_idx, row_idx, 48, 83);
            let rock_grain = periodic_fbm(u, v, 14, 3, 151) * 0.24 - 0.10;
            let h = (0.09 + bevel_x * bevel_y * overlap * (0.76 * slab_tone + rock_grain))
                .clamp(0.0, 1.0);
            data.push(h);
        }
    }

    Heightmap::from_raw_luma(size, size, data)
}

pub fn roof_texture_courses_per_tile(tex: RoofTexture) -> f32 {
    match tex {
        RoofTexture::Shingles => 8.0,
        RoofTexture::Stone => 6.0,
        RoofTexture::Wood => 6.0,
    }
}

/// Evaluates roof surface heightmap relief [0, 1] parameterized by continuous azimuth
/// `azimuth_frac` in `[0, 1)` around a radial/dome ring, vertical slope arc distance
/// `v_mm`, and constant physical circumference `course_circum_mm` at the current course.
/// Quantizing circumferential column count per horizontal course keeps shingle/stone width
/// uniform from eave to apex without pinching or blurring on tall cones or domes.
pub fn sample_roof_texture_course(
    tex: RoofTexture,
    azimuth_frac: f32,
    v_mm: f32,
    course_circum_mm: f32,
    tile_mm: f32,
) -> f32 {
    let az = azimuth_frac.rem_euclid(1.0);
    let tile = tile_mm.max(2.0);
    let v_tiles = v_mm / tile;

    match tex {
        RoofTexture::Shingles => {
            let rows = 8.0_f32;
            let shingle_w = tile / 8.0;
            let n_cols = (course_circum_mm / shingle_w).round().clamp(3.0, 4096.0) as i32;
            let row_f = v_tiles * rows;
            let row_idx = row_f.floor() as i32;
            let ly = row_f - row_f.floor();
            let stagger = if row_idx.rem_euclid(2) == 1 { 0.5 } else { 0.0 };

            let col_f = (az * n_cols as f32 + stagger).rem_euclid(n_cols as f32);
            let col_idx = col_f.floor() as i32;
            let lx = col_f - col_f.floor();

            let dx = lx.min(1.0 - lx);
            let gap_x = smoothstep(0.025, 0.095, dx);
            let lip_bot = smoothstep(0.0, 0.09, ly);
            let tuck_top = 1.0 - 0.56 * smoothstep(0.09, 0.98, ly);
            let shingle_jitter = 0.84 + 0.16 * hash_2d(col_idx, row_idx, n_cols, 41);
            let grain_period = (n_cols * 2).clamp(4, 256);
            let grain = periodic_value_noise(
                az,
                v_tiles,
                grain_period,
                127_u32.wrapping_add(row_idx.rem_euclid(64) as u32),
            ) * 0.12
                - 0.05;
            let base_slope = 0.14 + lip_bot * tuck_top * (0.76 * shingle_jitter + grain);
            (0.10 + gap_x * base_slope).clamp(0.0, 1.0)
        }
        RoofTexture::Stone => {
            let rows = 6.0_f32;
            let slab_w = tile / 5.0;
            let n_cols = (course_circum_mm / slab_w).round().clamp(3.0, 4096.0) as i32;
            let row_f = v_tiles * rows;
            let row_idx = row_f.floor() as i32;
            let ly = row_f - row_f.floor();
            let stagger = if row_idx.rem_euclid(2) == 1 { 0.5 } else { 0.0 };

            let col_f = (az * n_cols as f32 + stagger).rem_euclid(n_cols as f32);
            let col_idx = col_f.floor() as i32;
            let lx = col_f - col_f.floor();

            let dx = lx.min(1.0 - lx);
            let dy = ly.min(1.0 - ly);
            let bevel_x = smoothstep(0.035, 0.11, dx);
            let bevel_y = smoothstep(0.02, 0.12, dy);
            let overlap = 1.0 - 0.30 * smoothstep(0.10, 0.96, ly);
            let slab_tone = 0.78 + 0.22 * hash_2d(col_idx, row_idx, n_cols, 83);
            let rock_grain =
                periodic_fbm(az, v_tiles, (n_cols * 2).clamp(4, 128), 3, 151) * 0.24 - 0.10;
            (0.09 + bevel_x * bevel_y * overlap * (0.76 * slab_tone + rock_grain)).clamp(0.0, 1.0)
        }
        RoofTexture::Wood => {
            let rows = 6.0_f32;
            let n_joints = (course_circum_mm / tile).round().clamp(1.0, 1024.0) as i32;
            let pf = v_tiles * rows;
            let p_idx = pf.floor() as i32;
            let ly = pf - pf.floor();
            let seam_y = smoothstep(0.04, 0.11, ly.min(1.0 - ly));
            let joint_offset = hash_2d(p_idx, 0, 32, 73);

            let lx = (az * n_joints as f32 + joint_offset).rem_euclid(1.0);
            let seam_x = smoothstep(0.012, 0.035, lx.min(1.0 - lx));
            let bevel = seam_x * seam_y;

            let grain_noise = periodic_value_noise(
                az,
                v_tiles * 5.0,
                (n_joints * 12).clamp(8, 256),
                55_u32.wrapping_add(p_idx.rem_euclid(32) as u32),
            );
            let rings = ((ly * 8.0 + grain_noise * 3.0) * std::f32::consts::PI).sin() * 0.5 + 0.5;
            let plank_tone = 0.80 + 0.18 * hash_2d(p_idx, 3, 32, 99);
            (0.12 + bevel * (0.64 * plank_tone + 0.24 * rings)).clamp(0.0, 1.0)
        }
    }
}
