use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use eframe::glow::{self, HasContext};
use glam::{Mat4, Vec3, Vec4};

use crate::geometry_2d::build_hex_grid_segments;
use crate::heightmap::ReferenceImageData;
use crate::mesh_gen::{MeshVertex, WallMesh};
use crate::model::{GridConfig, GridType};
use crate::theme::UiTheme;

#[derive(Debug, Clone, Copy)]
pub struct RefPlaneQuad {
    pub floor_level: u32,
    pub z_mm: f32,
    pub min_mm: [f32; 2],
    pub max_mm: [f32; 2],
    pub opacity: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self::for_grid(203.2, 203.2, 50.8)
    }
}

impl OrbitCamera {
    pub fn for_grid(grid_w_mm: f32, grid_h_mm: f32, wall_h_mm: f32) -> Self {
        let diag = (grid_w_mm * grid_w_mm + grid_h_mm * grid_h_mm).sqrt();
        Self {
            target: Vec3::new(grid_w_mm * 0.5, grid_h_mm * 0.5, wall_h_mm * 0.35),
            yaw: 0.55,
            pitch: 0.62,
            distance: (diag * 1.15).clamp(80.0, 5500.0),
        }
    }

    pub fn eye_position(&self) -> Vec3 {
        let cp = self.pitch.cos();
        self.target
            + Vec3::new(
                self.distance * cp * self.yaw.sin(),
                -self.distance * cp * self.yaw.cos(),
                self.distance * self.pitch.sin(),
            )
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye_position(), self.target, Vec3::Z)
    }

    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh_gl(40.0_f32.to_radians(), aspect.max(0.01), 1.0, 12000.0)
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let eye = self.eye_position();
        let forward = (self.target - eye).normalize_or_zero();
        let right = forward.cross(Vec3::Z).normalize_or_zero();
        let cam_up = right.cross(forward).normalize_or_zero();
        let scale = self.distance * 0.0014;
        self.target -= right * (dx * scale);
        self.target += cam_up * (dy * scale);
    }

    pub fn ndc_ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> (Vec3, Vec3) {
        let inv_vp = (self.projection_matrix(aspect) * self.view_matrix()).inverse();
        let near4 = inv_vp * Vec4::new(ndc_x, ndc_y, -1.0, 1.0);
        let far4 = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near = if near4.w.abs() > 1e-6 {
            near4.truncate() / near4.w
        } else {
            near4.truncate()
        };
        let far = if far4.w.abs() > 1e-6 {
            far4.truncate() / far4.w
        } else {
            far4.truncate()
        };
        (near, (far - near).normalize_or_zero())
    }
}

pub fn pick_object_id(mesh: &WallMesh, ray_origin: Vec3, ray_dir: Vec3) -> Option<u64> {
    let dir = ray_dir.normalize_or_zero();
    if dir.length_squared() < 0.5 || mesh.indices.is_empty() {
        return None;
    }
    let mut best_t = f32::INFINITY;
    let mut best_id: Option<u64> = None;
    for tri in mesh.indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let v0 = Vec3::from_array(mesh.vertices[i0].position);
        let v1 = Vec3::from_array(mesh.vertices[i1].position);
        let v2 = Vec3::from_array(mesh.vertices[i2].position);
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let h = dir.cross(e2);
        let a = e1.dot(h);
        if a.abs() < 1e-6 {
            continue;
        }
        let f = 1.0 / a;
        let s = ray_origin - v0;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = s.cross(e1);
        let v = f * dir.dot(q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = f * e2.dot(q);
        if t > 0.05 && t < best_t {
            let id = mesh.vertices[i0].object_id.round();
            if id >= 0.5 {
                best_t = t;
                best_id = Some(id as u64);
            }
        }
    }
    best_id
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GridVertex {
    pos: [f32; 3],
    color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RefVertex {
    pos: [f32; 3],
    uv: [f32; 2],
}

pub fn build_wireframe_edge_indices(tri_indices: &[u32]) -> Vec<u32> {
    let mut edges: Vec<(u32, u32)> = Vec::with_capacity(tri_indices.len());
    for tri in tri_indices.chunks_exact(3) {
        let a = tri[0];
        let b = tri[1];
        let c = tri[2];
        edges.push(if a <= b { (a, b) } else { (b, a) });
        edges.push(if b <= c { (b, c) } else { (c, b) });
        edges.push(if c <= a { (c, a) } else { (a, c) });
    }
    edges.sort_unstable();
    edges.dedup();
    let mut out = Vec::with_capacity(edges.len() * 2);
    for (u, v) in edges {
        out.push(u);
        out.push(v);
    }
    out
}

pub struct WallGlRenderer {
    mesh_program: glow::Program,
    mesh_vao: glow::VertexArray,
    mesh_vbo: glow::Buffer,
    mesh_ebo: glow::Buffer,
    mesh_wire_ebo: glow::Buffer,
    mesh_index_count: i32,
    mesh_wire_index_count: i32,
    uploaded_mesh_gen: u64,
    uploaded_wire_gen: u64,

    grid_program: glow::Program,
    grid_vao: glow::VertexArray,
    grid_vbo: glow::Buffer,
    grid_vertex_count: i32,
    uploaded_grid_gen: u64,

    ref_program: glow::Program,
    ref_vao: glow::VertexArray,
    ref_vbo: glow::Buffer,
    ref_textures: HashMap<u32, (glow::Texture, u64)>,

    last_upload_error: Option<String>,
}

impl WallGlRenderer {
    pub fn new(gl: &glow::Context) -> Self {
        #[cfg(target_arch = "wasm32")]
        let shader_header = "#version 300 es\nprecision highp float;\n";
        #[cfg(not(target_arch = "wasm32"))]
        let shader_header = "#version 330 core\n";

        let mesh_vert = format!(
            r#"{shader_header}
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in float a_material_id;
layout(location = 3) in float a_object_id;

uniform mat4 u_mvp;
uniform mat4 u_model;

out vec3 v_world_pos;
out vec3 v_normal;
out float v_material_id;
out float v_object_id;

void main() {{
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world_pos = wp.xyz;
    v_normal = mat3(u_model) * a_normal;
    v_material_id = a_material_id;
    v_object_id = a_object_id;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}}
"#
        );

        let mesh_frag = format!(
            r#"{shader_header}
in vec3 v_world_pos;
in vec3 v_normal;
in float v_material_id;
in float v_object_id;

uniform vec3 u_camera_pos;
uniform vec3 u_wall_color;
uniform vec3 u_top_color;
uniform int u_selected_count;
uniform float u_selected_ids[64];
uniform float u_wireframe_tint;
uniform float u_active_floor_z;
uniform float u_lower_opacity;
uniform int u_floor_pass;

out vec4 o_color;

void main() {{
    if (u_floor_pass == 1 && v_world_pos.z < u_active_floor_z - 0.05) {{
        discard;
    }}
    if (u_floor_pass == 2 && v_world_pos.z >= u_active_floor_z - 0.05) {{
        discard;
    }}
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_camera_pos - v_world_pos);

    vec3 base = u_wall_color;
    if (v_material_id > 0.5 && v_material_id < 1.5) {{
        base = u_top_color;
    }} else if (v_material_id >= 1.5 && v_material_id < 2.5) {{
        base = vec3(0.46, 0.31, 0.20);
    }} else if (v_material_id >= 2.5 && v_material_id < 3.5) {{
        base = mix(u_wall_color, vec3(0.76, 0.74, 0.69), 0.45);
    }} else if (v_material_id >= 3.5 && v_material_id < 4.5) {{
        base = vec3(0.18, 0.20, 0.23);
    }} else if (v_material_id >= 4.5 && v_material_id < 5.5) {{
        base = mix(u_wall_color, vec3(0.46, 0.44, 0.41), 0.55);
    }} else if (v_material_id >= 5.5 && v_material_id < 6.5) {{
        base = vec3(0.54, 0.38, 0.24);
    }} else if (v_material_id >= 6.5 && v_material_id < 7.5) {{
        vec3 rock_base = mix(u_wall_color, vec3(0.41, 0.40, 0.38), 0.65);
        vec3 slate_cool = vec3(0.36, 0.41, 0.45);
        vec3 ochre_warm = vec3(0.54, 0.40, 0.30);
        vec3 quartz_pale = vec3(0.64, 0.63, 0.60);
        float patch_n = fract(sin(dot(floor(v_world_pos * 0.22), vec3(12.9898, 78.233, 37.719))) * 43758.5453);
        float wave_a = 0.5 + 0.5 * sin(v_world_pos.x * 0.19 + v_world_pos.z * 0.34 + patch_n * 3.14);
        float wave_b = 0.5 + 0.5 * sin(v_world_pos.y * 0.27 - v_world_pos.z * 0.41 + v_world_pos.x * 0.11);
        float grain = fract(sin(dot(v_world_pos * 0.95, vec3(19.31, 47.17, 61.89))) * 19432.17);
        base = mix(rock_base, slate_cool, smoothstep(0.32, 0.85, wave_a) * 0.45);
        base = mix(base, ochre_warm, smoothstep(0.58, 0.94, wave_b) * 0.42);
        base = mix(base, quartz_pale, smoothstep(0.45, 0.95, N.z) * smoothstep(0.70, 0.98, grain) * 0.28);
        float crevice = mix(0.64, 1.0, smoothstep(0.0, 4.0, v_world_pos.z))
            * mix(0.80, 1.0, smoothstep(-0.35, 0.35, N.z));
        base *= crevice * (0.92 + 0.16 * grain);
    }} else if (v_material_id >= 7.5 && v_material_id < 8.5) {{
        float tile_var = fract(sin(dot(floor(v_world_pos * 0.18), vec3(14.3, 41.7, 29.1))) * 18231.5);
        base = mix(vec3(0.45, 0.28, 0.22), vec3(0.37, 0.25, 0.21), tile_var);
    }} else if (v_material_id >= 8.5 && v_material_id < 9.5) {{
        base = mix(u_wall_color, vec3(0.56, 0.55, 0.52), 0.58);
    }} else if (v_material_id >= 9.5) {{
        base = vec3(0.50, 0.34, 0.21);
    }}

    bool is_sel = false;
    for (int i = 0; i < 64; i++) {{
        if (i < u_selected_count && abs(v_object_id - u_selected_ids[i]) < 0.25) {{
            is_sel = true;
            break;
        }}
    }}
    if (is_sel) {{
        base = mix(base, vec3(0.35, 0.80, 1.0), 0.24);
    }}

    // 3-point studio lighting (Z-up)
    vec3 L1 = normalize(vec3(0.55, -0.45, 0.85));
    vec3 L2 = normalize(vec3(-0.75, 0.65, 0.35));
    vec3 L3 = normalize(vec3(0.15, 0.40, -0.75));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0) * 0.36;
    float diff3 = max(dot(N, L3), 0.0) * 0.16;

    vec3 H1 = normalize(L1 + V);
    float spec = pow(max(dot(N, H1), 0.0), 36.0) * 0.18;

    vec3 color = base * (0.25 + diff1 * 0.78 + diff2 + diff3) + vec3(spec);

    if (u_wireframe_tint > 0.5) {{
        color = is_sel ? vec3(0.45, 0.90, 1.0) : vec3(0.92, 0.96, 1.0);
    }}

    float out_alpha = (u_floor_pass == 2) ? u_lower_opacity : 1.0;
    o_color = vec4(color, out_alpha);
}}
"#
        );

        let grid_vert = format!(
            r#"{shader_header}
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_color;

uniform mat4 u_mvp;
out vec3 v_color;

void main() {{
    v_color = a_color;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}}
"#
        );

        let grid_frag = format!(
            r#"{shader_header}
in vec3 v_color;
out vec4 o_color;

void main() {{
    o_color = vec4(v_color, 1.0);
}}
"#
        );

        let ref_vert = format!(
            r#"{shader_header}
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec2 a_uv;

uniform mat4 u_mvp;
out vec2 v_uv;

void main() {{
    v_uv = a_uv;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}}
"#
        );

        let ref_frag = format!(
            r#"{shader_header}
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_opacity;
out vec4 o_color;

void main() {{
    vec4 c = texture(u_tex, v_uv);
    o_color = vec4(c.rgb, c.a * u_opacity);
}}
"#
        );

        unsafe {
            let mesh_program = link_program(gl, &mesh_vert, &mesh_frag);
            let mesh_vao = gl.create_vertex_array().expect("Cannot create mesh VAO");
            let mesh_vbo = gl.create_buffer().expect("Cannot create mesh VBO");
            let mesh_ebo = gl.create_buffer().expect("Cannot create mesh EBO");
            let mesh_wire_ebo = gl.create_buffer().expect("Cannot create mesh wire EBO");

            gl.bind_vertex_array(Some(mesh_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(mesh_vbo));
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(mesh_ebo));

            let stride = std::mem::size_of::<MeshVertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 1, glow::FLOAT, false, stride, 24);
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_f32(3, 1, glow::FLOAT, false, stride, 28);
            gl.bind_vertex_array(None);

            let grid_program = link_program(gl, &grid_vert, &grid_frag);
            let grid_vao = gl.create_vertex_array().expect("Cannot create grid VAO");
            let grid_vbo = gl.create_buffer().expect("Cannot create grid VBO");

            gl.bind_vertex_array(Some(grid_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(grid_vbo));
            let g_stride = std::mem::size_of::<GridVertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, g_stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, g_stride, 12);
            gl.bind_vertex_array(None);

            let ref_program = link_program(gl, &ref_vert, &ref_frag);
            let ref_vao = gl.create_vertex_array().expect("Cannot create ref VAO");
            let ref_vbo = gl.create_buffer().expect("Cannot create ref VBO");

            gl.bind_vertex_array(Some(ref_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(ref_vbo));
            let r_stride = std::mem::size_of::<RefVertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, r_stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 2, glow::FLOAT, false, r_stride, 12);
            gl.bind_vertex_array(None);

            Self {
                mesh_program,
                mesh_vao,
                mesh_vbo,
                mesh_ebo,
                mesh_wire_ebo,
                mesh_index_count: 0,
                mesh_wire_index_count: 0,
                uploaded_mesh_gen: 0,
                uploaded_wire_gen: 0,
                grid_program,
                grid_vao,
                grid_vbo,
                grid_vertex_count: 0,
                uploaded_grid_gen: 0,
                ref_program,
                ref_vao,
                ref_vbo,
                ref_textures: HashMap::new(),
                last_upload_error: None,
            }
        }
    }

    pub fn last_upload_error(&self) -> Option<&str> {
        self.last_upload_error.as_deref()
    }

    pub fn upload_mesh_if_needed(
        &mut self,
        gl: &glow::Context,
        mesh: &WallMesh,
        generation: u64,
        wireframe: bool,
    ) {
        if self.uploaded_mesh_gen != generation {
            let err = unsafe {
                while gl.get_error() != glow::NO_ERROR {}
                gl.bind_vertex_array(Some(self.mesh_vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.mesh_vbo));
                let v_bytes = std::slice::from_raw_parts(
                    mesh.vertices.as_ptr() as *const u8,
                    mesh.vertices.len() * std::mem::size_of::<MeshVertex>(),
                );
                gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, v_bytes, glow::STATIC_DRAW);

                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.mesh_ebo));
                let i_bytes = std::slice::from_raw_parts(
                    mesh.indices.as_ptr() as *const u8,
                    mesh.indices.len() * std::mem::size_of::<u32>(),
                );
                gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, i_bytes, glow::STATIC_DRAW);

                gl.bind_vertex_array(None);
                gl.get_error()
            };
            if err != glow::NO_ERROR {
                self.mesh_index_count = 0;
                self.last_upload_error = Some(format!(
                    "3D GPU upload failed (GL error 0x{err:04X}) — enable Auto LOD or hide floors."
                ));
            } else {
                self.mesh_index_count = mesh.indices.len() as i32;
                self.last_upload_error = None;
            }
            self.uploaded_mesh_gen = generation;
        }
        if wireframe && self.uploaded_wire_gen != generation {
            let wire_indices = build_wireframe_edge_indices(&mesh.indices);
            let err = unsafe {
                while gl.get_error() != glow::NO_ERROR {}
                gl.bind_vertex_array(None);
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.mesh_wire_ebo));
                let w_bytes = std::slice::from_raw_parts(
                    wire_indices.as_ptr() as *const u8,
                    wire_indices.len() * std::mem::size_of::<u32>(),
                );
                gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, w_bytes, glow::STATIC_DRAW);
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
                gl.get_error()
            };
            if err != glow::NO_ERROR {
                self.mesh_wire_index_count = 0;
            } else {
                self.mesh_wire_index_count = wire_indices.len() as i32;
            }
            self.uploaded_wire_gen = generation;
        }
    }

    pub fn upload_grid_if_needed(
        &mut self,
        gl: &glow::Context,
        grid: &GridConfig,
        generation: u64,
        ui_theme: UiTheme,
        active_floor_z: f32,
    ) {
        if self.uploaded_grid_gen == generation {
            return;
        }
        let sq = grid.square_size_mm();
        let w = grid.width_mm();
        let h = grid.height_mm();
        let mut verts: Vec<GridVertex> = Vec::new();

        let pal = ui_theme.palette();
        let minor_col = pal.grid_3d_minor;
        let major_col = pal.grid_3d_major;
        let border_col = pal.grid_3d_border;

        let elev_major = [
            major_col[0] * 0.5 + border_col[0] * 0.5,
            major_col[1] * 0.5 + border_col[1] * 0.5,
            major_col[2] * 0.5 + border_col[2] * 0.5,
        ];

        match grid.grid_type {
            GridType::Square => {
                let sub_x_max = (grid.width_squares * 4.0 - 1e-3).floor().max(0.0) as i32;
                for i in 1..=sub_x_max {
                    if i % 4 == 0 {
                        continue;
                    }
                    let x = (i as f32 * 0.25) * sq;
                    verts.push(GridVertex {
                        pos: [x, 0.0, 0.0],
                        color: minor_col,
                    });
                    verts.push(GridVertex {
                        pos: [x, h, 0.0],
                        color: minor_col,
                    });
                }
                let sub_y_max = (grid.height_squares * 4.0 - 1e-3).floor().max(0.0) as i32;
                for j in 1..=sub_y_max {
                    if j % 4 == 0 {
                        continue;
                    }
                    let y = (j as f32 * 0.25) * sq;
                    verts.push(GridVertex {
                        pos: [0.0, y, 0.0],
                        color: minor_col,
                    });
                    verts.push(GridVertex {
                        pos: [w, y, 0.0],
                        color: minor_col,
                    });
                }

                let maj_x_max = (grid.width_squares - 1e-3).floor().max(0.0) as i32;
                for i in 1..=maj_x_max {
                    let x = i as f32 * sq;
                    verts.push(GridVertex {
                        pos: [x, 0.0, 0.02],
                        color: major_col,
                    });
                    verts.push(GridVertex {
                        pos: [x, h, 0.02],
                        color: major_col,
                    });
                }
                let maj_y_max = (grid.height_squares - 1e-3).floor().max(0.0) as i32;
                for j in 1..=maj_y_max {
                    let y = j as f32 * sq;
                    verts.push(GridVertex {
                        pos: [0.0, y, 0.02],
                        color: major_col,
                    });
                    verts.push(GridVertex {
                        pos: [w, y, 0.02],
                        color: major_col,
                    });
                }

                // Elevated active-floor guide grid when editing upper stories
                if active_floor_z > 0.1 {
                    let z_up = active_floor_z + 0.04;
                    for i in 1..=maj_x_max {
                        let x = i as f32 * sq;
                        verts.push(GridVertex {
                            pos: [x, 0.0, z_up],
                            color: elev_major,
                        });
                        verts.push(GridVertex {
                            pos: [x, h, z_up],
                            color: elev_major,
                        });
                    }
                    for j in 1..=maj_y_max {
                        let y = j as f32 * sq;
                        verts.push(GridVertex {
                            pos: [0.0, y, z_up],
                            color: elev_major,
                        });
                        verts.push(GridVertex {
                            pos: [w, y, z_up],
                            color: elev_major,
                        });
                    }
                }
            }
            GridType::HexPointyTop | GridType::HexFlatTop => {
                let segs = build_hex_grid_segments(0.0, 0.0, w, h, sq, grid.grid_type);
                for &(a, b) in &segs {
                    verts.push(GridVertex {
                        pos: [a.x, a.y, 0.02],
                        color: major_col,
                    });
                    verts.push(GridVertex {
                        pos: [b.x, b.y, 0.02],
                        color: major_col,
                    });
                }
                if active_floor_z > 0.1 {
                    let z_up = active_floor_z + 0.04;
                    for &(a, b) in &segs {
                        verts.push(GridVertex {
                            pos: [a.x, a.y, z_up],
                            color: elev_major,
                        });
                        verts.push(GridVertex {
                            pos: [b.x, b.y, z_up],
                            color: elev_major,
                        });
                    }
                }
            }
        }

        // Border rectangle slightly above Z=0
        let border_pts = [
            ([0.0, 0.0, 0.04], [w, 0.0, 0.04]),
            ([w, 0.0, 0.04], [w, h, 0.04]),
            ([w, h, 0.04], [0.0, h, 0.04]),
            ([0.0, h, 0.04], [0.0, 0.0, 0.04]),
        ];
        for (a, b) in border_pts {
            verts.push(GridVertex {
                pos: a,
                color: border_col,
            });
            verts.push(GridVertex {
                pos: b,
                color: border_col,
            });
        }

        if active_floor_z > 0.1 {
            let z_up = active_floor_z + 0.04;
            let elev_border = [
                ([0.0, 0.0, z_up], [w, 0.0, z_up]),
                ([w, 0.0, z_up], [w, h, z_up]),
                ([w, h, z_up], [0.0, h, z_up]),
                ([0.0, h, z_up], [0.0, 0.0, z_up]),
            ];
            for (a, b) in elev_border {
                verts.push(GridVertex {
                    pos: a,
                    color: border_col,
                });
                verts.push(GridVertex {
                    pos: b,
                    color: border_col,
                });
            }
        }

        unsafe {
            gl.bind_vertex_array(Some(self.grid_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.grid_vbo));
            let bytes = std::slice::from_raw_parts(
                verts.as_ptr() as *const u8,
                verts.len() * std::mem::size_of::<GridVertex>(),
            );
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes, glow::DYNAMIC_DRAW);
            gl.bind_vertex_array(None);
        }
        self.grid_vertex_count = verts.len() as i32;
        self.uploaded_grid_gen = generation;
    }

    pub fn upload_reference_images_if_needed(
        &mut self,
        gl: &glow::Context,
        images: &[(u32, Arc<ReferenceImageData>, u64)],
    ) {
        let active_floors: HashSet<u32> = images.iter().map(|(f, _, _)| *f).collect();
        let stale_floors: Vec<u32> = self
            .ref_textures
            .keys()
            .copied()
            .filter(|f| !active_floors.contains(f))
            .collect();
        unsafe {
            for f in stale_floors {
                if let Some((tex, _)) = self.ref_textures.remove(&f) {
                    gl.delete_texture(tex);
                }
            }
            for (floor, data, gen) in images {
                if self.ref_textures.get(floor).is_some_and(|&(_, g)| g == *gen) {
                    continue;
                }
                let tex = match self.ref_textures.get(floor) {
                    Some(&(t, _)) => t,
                    None => gl.create_texture().expect("Cannot create reference texture"),
                };
                gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MIN_FILTER,
                    glow::LINEAR as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MAG_FILTER,
                    glow::LINEAR as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_WRAP_S,
                    glow::CLAMP_TO_EDGE as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_WRAP_T,
                    glow::CLAMP_TO_EDGE as i32,
                );
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA8 as i32,
                    data.width as i32,
                    data.height as i32,
                    0,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    Some(&data.rgba),
                );
                gl.bind_texture(glow::TEXTURE_2D, None);
                self.ref_textures.insert(*floor, (tex, *gen));
            }
        }
    }

    unsafe fn draw_ref_quad(&self, gl: &glow::Context, mvp: &Mat4, quad: &RefPlaneQuad) {
        let Some(&(tex, _)) = self.ref_textures.get(&quad.floor_level) else {
            return;
        };
        let z = quad.z_mm;
        let [x0, y0] = quad.min_mm;
        let [x1, y1] = quad.max_mm;
        let verts = [
            RefVertex { pos: [x0, y0, z], uv: [0.0, 1.0] },
            RefVertex { pos: [x1, y0, z], uv: [1.0, 1.0] },
            RefVertex { pos: [x1, y1, z], uv: [1.0, 0.0] },
            RefVertex { pos: [x0, y0, z], uv: [0.0, 1.0] },
            RefVertex { pos: [x1, y1, z], uv: [1.0, 0.0] },
            RefVertex { pos: [x0, y1, z], uv: [0.0, 0.0] },
        ];
        gl.use_program(Some(self.ref_program));
        gl.bind_vertex_array(Some(self.ref_vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.ref_vbo));
        let bytes = std::slice::from_raw_parts(
            verts.as_ptr() as *const u8,
            std::mem::size_of_val(&verts),
        );
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes, glow::DYNAMIC_DRAW);

        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));

        let loc_mvp = gl.get_uniform_location(self.ref_program, "u_mvp");
        let loc_tex = gl.get_uniform_location(self.ref_program, "u_tex");
        let loc_op = gl.get_uniform_location(self.ref_program, "u_opacity");
        gl.uniform_matrix_4_f32_slice(loc_mvp.as_ref(), false, mvp.as_ref());
        gl.uniform_1_i32(loc_tex.as_ref(), 0);
        gl.uniform_1_f32(loc_op.as_ref(), quad.opacity.clamp(0.0, 1.0));

        gl.draw_arrays(glow::TRIANGLES, 0, 6);

        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.bind_vertex_array(None);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &self,
        gl: &glow::Context,
        aspect: f32,
        camera: OrbitCamera,
        wall_color: [f32; 3],
        top_color: [f32; 3],
        selected_ids: &[u64],
        ref_planes: &[RefPlaneQuad],
        wireframe: bool,
        active_floor_z: f32,
        lower_floor_opacity: f32,
    ) {
        let view = camera.view_matrix();
        let proj = camera.projection_matrix(aspect);
        let model = Mat4::IDENTITY;
        let mvp = proj * view * model;
        let eye = camera.eye_position();

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.clear(glow::DEPTH_BUFFER_BIT);

            // Draw ground-floor reference battlemap quad(s) beneath the grid & walls
            let has_ground_refs = ref_planes.iter().any(|q| q.z_mm < 0.0);
            if has_ground_refs {
                gl.enable(glow::BLEND);
                gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
                gl.depth_mask(false);
                for quad in ref_planes.iter().filter(|q| q.z_mm < 0.0) {
                    self.draw_ref_quad(gl, &mvp, quad);
                }
                gl.depth_mask(true);
                gl.disable(glow::BLEND);
            }

            // Draw build plate floor grid
            if self.grid_vertex_count > 0 {
                gl.use_program(Some(self.grid_program));
                gl.bind_vertex_array(Some(self.grid_vao));
                let loc_mvp = gl.get_uniform_location(self.grid_program, "u_mvp");
                gl.uniform_matrix_4_f32_slice(loc_mvp.as_ref(), false, mvp.as_ref());
                gl.draw_arrays(glow::LINES, 0, self.grid_vertex_count);
                gl.bind_vertex_array(None);
            }

            // Draw extruded 3D wall mesh
            if self.mesh_index_count > 0 {
                gl.enable(glow::CULL_FACE);
                gl.cull_face(glow::BACK);

                gl.use_program(Some(self.mesh_program));
                gl.bind_vertex_array(Some(self.mesh_vao));

                let loc_mvp = gl.get_uniform_location(self.mesh_program, "u_mvp");
                let loc_model = gl.get_uniform_location(self.mesh_program, "u_model");
                let loc_cam = gl.get_uniform_location(self.mesh_program, "u_camera_pos");
                let loc_wall = gl.get_uniform_location(self.mesh_program, "u_wall_color");
                let loc_top = gl.get_uniform_location(self.mesh_program, "u_top_color");
                let loc_sel_cnt = gl.get_uniform_location(self.mesh_program, "u_selected_count");
                let loc_sel_ids = gl.get_uniform_location(self.mesh_program, "u_selected_ids");
                let loc_wire = gl.get_uniform_location(self.mesh_program, "u_wireframe_tint");
                let loc_floor_z = gl.get_uniform_location(self.mesh_program, "u_active_floor_z");
                let loc_lower_op = gl.get_uniform_location(self.mesh_program, "u_lower_opacity");
                let loc_floor_pass = gl.get_uniform_location(self.mesh_program, "u_floor_pass");

                gl.uniform_matrix_4_f32_slice(loc_mvp.as_ref(), false, mvp.as_ref());
                gl.uniform_matrix_4_f32_slice(loc_model.as_ref(), false, model.as_ref());
                gl.uniform_3_f32(loc_cam.as_ref(), eye.x, eye.y, eye.z);
                gl.uniform_3_f32(loc_wall.as_ref(), wall_color[0], wall_color[1], wall_color[2]);
                gl.uniform_3_f32(loc_top.as_ref(), top_color[0], top_color[1], top_color[2]);
                gl.uniform_1_f32(loc_floor_z.as_ref(), active_floor_z);
                gl.uniform_1_f32(loc_lower_op.as_ref(), lower_floor_opacity.clamp(0.05, 0.90));

                let mut sel_arr = [-1.0_f32; 64];
                let count = selected_ids.len().min(64);
                for (i, &id) in selected_ids.iter().take(count).enumerate() {
                    sel_arr[i] = id as f32;
                }
                gl.uniform_1_i32(loc_sel_cnt.as_ref(), count as i32);
                gl.uniform_1_f32_slice(loc_sel_ids.as_ref(), &sel_arr);

                let draw_pass = |use_wire: bool, do_depth_prepass: bool| {
                    if use_wire && self.mesh_wire_index_count > 0 {
                        if do_depth_prepass {
                            gl.color_mask(false, false, false, false);
                            gl.enable(glow::POLYGON_OFFSET_FILL);
                            gl.polygon_offset(1.5, 1.5);
                            gl.uniform_1_f32(loc_wire.as_ref(), 0.0);
                            gl.draw_elements(
                                glow::TRIANGLES,
                                self.mesh_index_count,
                                glow::UNSIGNED_INT,
                                0,
                            );
                            gl.disable(glow::POLYGON_OFFSET_FILL);
                            gl.color_mask(true, true, true, true);
                        }
                        gl.depth_func(glow::LEQUAL);
                        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.mesh_wire_ebo));
                        gl.uniform_1_f32(loc_wire.as_ref(), 1.0);
                        gl.draw_elements(
                            glow::LINES,
                            self.mesh_wire_index_count,
                            glow::UNSIGNED_INT,
                            0,
                        );
                        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.mesh_ebo));
                        gl.depth_func(glow::LESS);
                    } else {
                        gl.uniform_1_f32(loc_wire.as_ref(), 0.0);
                        gl.draw_elements(
                            glow::TRIANGLES,
                            self.mesh_index_count,
                            glow::UNSIGNED_INT,
                            0,
                        );
                    }
                };

                if active_floor_z <= 0.1 {
                    gl.uniform_1_i32(loc_floor_pass.as_ref(), 0);
                    draw_pass(wireframe, true);
                } else {
                    // Pass 1: Opaque active floor and tall walls extending upward
                    gl.uniform_1_i32(loc_floor_pass.as_ref(), 1);
                    gl.color_mask(true, true, true, true);
                    gl.depth_mask(true);
                    gl.depth_func(glow::LESS);
                    gl.disable(glow::BLEND);
                    draw_pass(wireframe, true);

                    // Pass 2a: Depth pre-pass for translucent lower floor(s)
                    gl.uniform_1_i32(loc_floor_pass.as_ref(), 2);
                    gl.color_mask(false, false, false, false);
                    gl.depth_mask(true);
                    gl.depth_func(glow::LESS);
                    gl.disable(glow::BLEND);
                    if wireframe {
                        gl.enable(glow::POLYGON_OFFSET_FILL);
                        gl.polygon_offset(1.5, 1.5);
                        draw_pass(false, false);
                        gl.disable(glow::POLYGON_OFFSET_FILL);
                    } else {
                        draw_pass(false, false);
                    }

                    // Pass 2b: Translucent blended pass for lower floor(s)
                    gl.color_mask(true, true, true, true);
                    gl.depth_mask(false);
                    gl.depth_func(glow::LEQUAL);
                    gl.enable(glow::BLEND);
                    gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
                    draw_pass(wireframe, false);

                    gl.depth_mask(true);
                    gl.depth_func(glow::LESS);
                    gl.disable(glow::BLEND);
                }

                gl.bind_vertex_array(None);
                gl.disable(glow::CULL_FACE);
            }

            // Draw elevated upper-floor battlemap reference quads back-to-front relative to camera Z
            let mut upper_refs: Vec<RefPlaneQuad> = ref_planes
                .iter()
                .copied()
                .filter(|q| q.z_mm >= 0.0)
                .collect();
            if !upper_refs.is_empty() {
                upper_refs.sort_by(|a, b| {
                    (b.z_mm - eye.z)
                        .abs()
                        .total_cmp(&(a.z_mm - eye.z).abs())
                });
                gl.enable(glow::BLEND);
                gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
                gl.depth_func(glow::LEQUAL);
                gl.depth_mask(false);
                for quad in &upper_refs {
                    self.draw_ref_quad(gl, &mvp, quad);
                }
                gl.depth_mask(true);
                gl.depth_func(glow::LESS);
                gl.disable(glow::BLEND);
            }

            gl.use_program(None);
            gl.disable(glow::DEPTH_TEST);
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_program(self.mesh_program);
            gl.delete_vertex_array(self.mesh_vao);
            gl.delete_buffer(self.mesh_vbo);
            gl.delete_buffer(self.mesh_ebo);
            gl.delete_buffer(self.mesh_wire_ebo);

            gl.delete_program(self.grid_program);
            gl.delete_vertex_array(self.grid_vao);
            gl.delete_buffer(self.grid_vbo);

            gl.delete_program(self.ref_program);
            gl.delete_vertex_array(self.ref_vao);
            gl.delete_buffer(self.ref_vbo);
            for &(tex, _) in self.ref_textures.values() {
                gl.delete_texture(tex);
            }
        }
    }
}

unsafe fn link_program(gl: &glow::Context, vert_src: &str, frag_src: &str) -> glow::Program {
    let program = gl.create_program().expect("Cannot create GL program");
    let vs = compile_shader(gl, glow::VERTEX_SHADER, vert_src);
    let fs = compile_shader(gl, glow::FRAGMENT_SHADER, frag_src);
    gl.attach_shader(program, vs);
    gl.attach_shader(program, fs);
    gl.link_program(program);
    if !gl.get_program_link_status(program) {
        panic!("Shader link failed: {}", gl.get_program_info_log(program));
    }
    gl.detach_shader(program, vs);
    gl.detach_shader(program, fs);
    gl.delete_shader(vs);
    gl.delete_shader(fs);
    program
}

unsafe fn compile_shader(gl: &glow::Context, shader_type: u32, src: &str) -> glow::Shader {
    let shader = gl.create_shader(shader_type).expect("Cannot create shader");
    gl.shader_source(shader, src);
    gl.compile_shader(shader);
    if !gl.get_shader_compile_status(shader) {
        panic!("Shader compile failed: {}", gl.get_shader_info_log(shader));
    }
    shader
}
