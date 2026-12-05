use glam::Vec3;
use std::fmt::Write as _;

use crate::mesh_gen::WallMesh;

/// Serialize a `WallMesh` to a Binary STL byte vector (millimeter units).
pub fn to_binary_stl(mesh: &WallMesh, header_note: &str) -> Vec<u8> {
    let tri_count = mesh.triangle_count();
    let mut out = Vec::with_capacity(84 + tri_count * 50);

    let mut header = [0u8; 80];
    let note_bytes = header_note.as_bytes();
    let copy_len = note_bytes.len().min(80);
    header[..copy_len].copy_from_slice(&note_bytes[..copy_len]);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tri_count as u32).to_le_bytes());

    for tri in mesh.indices.chunks_exact(3) {
        let p0 = Vec3::from_array(mesh.vertices[tri[0] as usize].position);
        let p1 = Vec3::from_array(mesh.vertices[tri[1] as usize].position);
        let p2 = Vec3::from_array(mesh.vertices[tri[2] as usize].position);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();

        for f in [
            n.x, n.y, n.z, p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z,
        ] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }

    out
}

/// Serialize a `WallMesh` to an ASCII STL string (millimeter units).
pub fn to_ascii_stl(mesh: &WallMesh, solid_name: &str) -> String {
    let mut out = String::with_capacity(mesh.indices.len() * 64);
    let _ = writeln!(out, "solid {solid_name}");

    for tri in mesh.indices.chunks_exact(3) {
        let p0 = Vec3::from_array(mesh.vertices[tri[0] as usize].position);
        let p1 = Vec3::from_array(mesh.vertices[tri[1] as usize].position);
        let p2 = Vec3::from_array(mesh.vertices[tri[2] as usize].position);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();

        let _ = writeln!(out, "  facet normal {:.6} {:.6} {:.6}", n.x, n.y, n.z);
        let _ = writeln!(out, "    outer loop");
        let _ = writeln!(out, "      vertex {:.6} {:.6} {:.6}", p0.x, p0.y, p0.z);
        let _ = writeln!(out, "      vertex {:.6} {:.6} {:.6}", p1.x, p1.y, p1.z);
        let _ = writeln!(out, "      vertex {:.6} {:.6} {:.6}", p2.x, p2.y, p2.z);
        let _ = writeln!(out, "    endloop");
        let _ = writeln!(out, "  endfacet");
    }

    let _ = writeln!(out, "endsolid {solid_name}");
    out
}
