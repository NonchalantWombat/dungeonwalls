use std::io::{Cursor, Write};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::mesh_gen::WallMesh;
use crate::stl::{to_ascii_stl, to_binary_stl};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StlFormat {
    Binary,
    Ascii,
}

impl StlFormat {
    pub fn label(self) -> &'static str {
        match self {
            StlFormat::Binary => "Binary STL (Compact)",
            StlFormat::Ascii => "ASCII STL",
        }
    }
}

pub fn build_scene_zip(
    items: &[(String, WallMesh)],
    format: StlFormat,
    layout_json: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = ZipWriter::new(&mut cursor);
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        for (stem, mesh) in items {
            let safe_stem = sanitize_filename(stem);
            let filename = format!("{safe_stem}.stl");
            zip.start_file(&filename, options)
                .map_err(|e| format!("ZIP entry error for {filename}: {e}"))?;

            match format {
                StlFormat::Binary => {
                    let bytes = to_binary_stl(mesh, &format!("DungeonWalls {safe_stem}"));
                    zip.write_all(&bytes)
                        .map_err(|e| format!("ZIP write error for {filename}: {e}"))?;
                }
                StlFormat::Ascii => {
                    let text = to_ascii_stl(mesh, &safe_stem);
                    zip.write_all(text.as_bytes())
                        .map_err(|e| format!("ZIP write error for {filename}: {e}"))?;
                }
            }
        }

        if let Some(json_bytes) = layout_json {
            zip.start_file("dungeonwalls_layout.json", options)
                .map_err(|e| format!("ZIP entry error for dungeonwalls_layout.json: {e}"))?;
            zip.write_all(json_bytes)
                .map_err(|e| format!("ZIP write error for dungeonwalls_layout.json: {e}"))?;
        }

        zip.finish()
            .map_err(|e| format!("ZIP finalize error: {e}"))?;
    }
    Ok(cursor.into_inner())
}

pub fn sanitize_filename(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() {
            if !out.ends_with('_') {
                out.push('_');
            }
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "wall_piece".to_string()
    } else {
        trimmed.to_string()
    }
}
