mod app;
mod canvas_2d;
mod export_zip;
mod geometry_2d;
mod heightmap;
mod icon;
mod mesh_gen;
mod model;
mod stl;
mod theme;
mod viewport;

use app::DungeonWallsApp;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    env_logger::init();
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1340.0, 840.0])
            .with_min_inner_size([880.0, 580.0])
            .with_title("DungeonWalls v1.2 — 3D Tabletop Dungeon Wall Generator")
            .with_icon(std::sync::Arc::new(icon::create_window_icon())),
        depth_buffer: 24,
        ..Default::default()
    };
    eframe::run_native(
        "DungeonWalls",
        native_options,
        Box::new(|cc| Ok(Box::new(DungeonWallsApp::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast;
    console_error_panic_hook::set_once();

    let web_options = eframe::WebOptions {
        depth_buffer: 24,
        ..Default::default()
    };

    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window()
            .expect("No window")
            .document()
            .expect("No document");

        if let Some(loading) = document.get_element_by_id("loading") {
            loading.remove();
        }

        let canvas = document
            .get_element_by_id("dungeonwalls_canvas")
            .expect("Failed to find #dungeonwalls_canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#dungeonwalls_canvas is not a HtmlCanvasElement");

        let start_result = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(|cc| Ok(Box::new(DungeonWallsApp::new(cc)))),
            )
            .await;

        if let Err(e) = start_result {
            log::error!("Failed to start DungeonWalls web runner: {e:?}");
        }
    });
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{Cursor, Read};
    use glam::Vec2;
    use zip::ZipArchive;

    use crate::canvas_2d::Canvas2DState;
    use crate::export_zip::{build_scene_zip, StlFormat};
    use crate::geometry_2d::{
        boolean_enclosed_objects, build_floor_footprints_for_scene_mm, build_hex_grid_segments,
        build_shape_footprints, compute_rock_placements, delete_object_vertex,
        grid_edge_distance_mm, hex_axial_to_world, hex_corners, hex_origin, hit_test_object,
        merge_enclosed_objects, merge_open_lines, point_in_footprint,
        project_point_onto_centerline_with_midpoint, rect_corners_grid, rotate_shape_from_snapshot,
        set_rect_dimensions_centered, signed_area, snap_delta_for_grid, snap_point,
        snap_point_for_grid, snap_polygon_angle, BooleanOp,
    };
    use crate::heightmap::{Heightmap, ReferenceImageData};
    use crate::mesh_gen::{
        build_floor_mesh, build_scene_mesh, build_scene_mesh_with_options,
        build_single_object_mesh, door_opening_top_z, window_vertical_bounds_for_window,
        MeshBuildOptions, WallMesh, DEFAULT_PREVIEW_VERTEX_BUDGET, MOBILE_PREVIEW_VERTEX_BUDGET,
    };
    use crate::model::{
        BuildPlatePreset, ColumnMaterial, ColumnShape, ConnectorMaterial, DetailTextureMode,
        DoorFrameStyle, DoorSettingsOverride, FillMode, FloorConfig, FloorTexture, GlobalOverrides,
        GridConfig, GridType, GrimeOverride, LadderConfig, LayoutMode, ObjectOverrides,
        PolyRoofStyle, PresetTexture, RailingMaterial, RectRoofStyle, ReferenceImageConfig,
        RegularPolyInfo, RocksConfig, RoofConfig, RoofTexture, SceneConfig, ShapeKind,
        StairsConfig, SurfaceReliefOverride, TopParamsOverride, TopStyle, VectorObject, ViewMode,
        WallColumn, WallConfig, WallDoor, WallPinHole, WallWindow, WindowFrameStyle,
        WindowSettingsOverride, WindowShape, MAX_FLOORS, MAX_GRID_SQUARES, MAX_ROOF_HEIGHT_MM,
    };
    use crate::stl::{to_ascii_stl, to_binary_stl};
    use crate::viewport::{build_wireframe_edge_indices, pick_object_id, OrbitCamera};

    fn assert_watertight_2_manifold(mesh: &WallMesh, label: &str) {
        let q = |p: [f32; 3]| -> (i64, i64, i64) {
            (
                (p[0] as f64 * 1000.0).round() as i64,
                (p[1] as f64 * 1000.0).round() as i64,
                (p[2] as f64 * 1000.0).round() as i64,
            )
        };

        assert!(mesh.triangle_count() > 0, "{label}: empty mesh");
        let mut half_edges: HashMap<((i64, i64, i64), (i64, i64, i64)), usize> = HashMap::new();

        for tri in mesh.indices.chunks_exact(3) {
            let p0 = q(mesh.vertices[tri[0] as usize].position);
            let p1 = q(mesh.vertices[tri[1] as usize].position);
            let p2 = q(mesh.vertices[tri[2] as usize].position);
            let pts = [p0, p1, p2];
            for e in 0..3 {
                let a = pts[e];
                let b = pts[(e + 1) % 3];
                assert_ne!(a, b, "{label}: degenerate triangle edge {a:?}");
                *half_edges.entry((a, b)).or_insert(0) += 1;
            }
        }

        for (&(a, b), &count) in &half_edges {
            assert_eq!(
                count, 1,
                "{label}: duplicate half-edge ({a:?} -> {b:?}) count={count}"
            );
            let rev = half_edges.get(&(b, a)).copied().unwrap_or(0);
            assert_eq!(
                rev, 1,
                "{label}: open/non-manifold edge ({a:?} -> {b:?}) rev={rev}"
            );
        }
    }

    fn assert_single_connected_watertight_shell(mesh: &WallMesh, label: &str) {
        assert_watertight_2_manifold(mesh, label);
        let q = |p: [f32; 3]| -> (i64, i64, i64) {
            (
                (p[0] as f64 * 1000.0).round() as i64,
                (p[1] as f64 * 1000.0).round() as i64,
                (p[2] as f64 * 1000.0).round() as i64,
            )
        };
        let mut adj: HashMap<(i64, i64, i64), Vec<(i64, i64, i64)>> = HashMap::new();
        for tri in mesh.indices.chunks_exact(3) {
            let pts = [
                q(mesh.vertices[tri[0] as usize].position),
                q(mesh.vertices[tri[1] as usize].position),
                q(mesh.vertices[tri[2] as usize].position),
            ];
            for e in 0..3 {
                let a = pts[e];
                let b = pts[(e + 1) % 3];
                adj.entry(a).or_default().push(b);
                adj.entry(b).or_default().push(a);
            }
        }
        let mut visited: std::collections::HashSet<(i64, i64, i64)> =
            std::collections::HashSet::with_capacity(adj.len());
        let mut components = 0usize;
        for &start in adj.keys() {
            if visited.contains(&start) {
                continue;
            }
            components += 1;
            let mut stack = vec![start];
            visited.insert(start);
            while let Some(u) = stack.pop() {
                if let Some(nbrs) = adj.get(&u) {
                    for &v in nbrs {
                        if visited.insert(v) {
                            stack.push(v);
                        }
                    }
                }
            }
        }
        assert_eq!(
            components, 1,
            "{label}: expected 1 unified connected mesh shell, found {components} separate shells"
        );
    }

    #[test]
    fn snap_to_quarter_grid_works() {
        assert_eq!(snap_point(Vec2::new(1.13, 2.62), 0.25), Vec2::new(1.25, 2.5));
        assert_eq!(snap_point(Vec2::new(0.12, -0.38), 0.25), Vec2::new(0.0, -0.5));
        assert_eq!(snap_point(Vec2::new(3.99, 4.01), 0.25), Vec2::new(4.0, 4.0));
        assert_eq!(snap_point(Vec2::new(1.13, 2.62), 0.0), Vec2::new(1.13, 2.62));
    }

    #[test]
    fn straight_vs_freehand_geometry_differs() {
        let mut scene = SceneConfig::empty();
        let pts = vec![[1.0, 1.0], [2.0, 2.0], [3.0, 1.0]];

        let straight = VectorObject {
            id: 1,
            name: "Straight".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: pts.clone(),
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let freehand = VectorObject {
            id: 2,
            name: "Freehand".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::FreehandSquiggle {
                points: pts,
                closed: false,
                smooth_passes: 2,
                snap_points: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        scene.objects.push(straight.clone());
        scene.objects.push(freehand.clone());

        let fp_s = build_shape_footprints(&straight, &scene.grid, &scene.wall)
            .into_iter()
            .next()
            .unwrap();
        let fp_f = build_shape_footprints(&freehand, &scene.grid, &scene.wall)
            .into_iter()
            .next()
            .unwrap();
        assert!(
            fp_f.outer_ccw.len() > fp_s.outer_ccw.len() + 6,
            "Freehand should have smoothed curves + rounded endcaps (freehand={}, straight={})",
            fp_f.outer_ccw.len(),
            fp_s.outer_ccw.len()
        );
    }

    #[test]
    fn hollow_vs_filled_enclosed_shapes_differ() {
        let scene = SceneConfig::empty();
        let rect_hollow = VectorObject {
            id: 1,
            name: "RectH".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let rect_filled = VectorObject {
            fill_mode: FillMode::Filled,
            ..rect_hollow.clone()
        };

        let fp_h = build_shape_footprints(&rect_hollow, &scene.grid, &scene.wall)
            .into_iter()
            .next()
            .unwrap();
        let fp_f = build_shape_footprints(&rect_filled, &scene.grid, &scene.wall)
            .into_iter()
            .next()
            .unwrap();
        assert_eq!(fp_h.holes_cw.len(), 1);
        assert_eq!(fp_f.holes_cw.len(), 0);
        assert!(signed_area(&fp_h.holes_cw[0]) < 0.0, "Hole must be CW");

        let m_h = build_single_object_mesh(&scene, &rect_hollow, None);
        let m_f = build_single_object_mesh(&scene, &rect_filled, None);
        assert!(
            m_h.triangle_count() > m_f.triangle_count(),
            "Hollow rectangle should have inner + outer wall triangles"
        );

        // Too-narrow circle gracefully falls back to solid without crashing
        let tiny_circle = VectorObject {
            id: 2,
            name: "Tiny".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [2.0, 2.0],
                radius: 0.1,
                segments: 16,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let fp_tiny = build_shape_footprints(&tiny_circle, &scene.grid, &scene.wall)
            .into_iter()
            .next()
            .unwrap();
        assert!(fp_tiny.holes_cw.is_empty());
        assert!(fp_tiny.warning.is_some());
    }

    #[test]
    fn all_shapes_and_displaced_textures_are_watertight_2_manifold() {
        let poly_info = RegularPolyInfo {
            center: [5.0, 5.0],
            radius: 1.5,
            sides: 6,
            rotation_rad: 0.0,
        };
        let shapes: Vec<(&str, VectorObject)> = vec![
            (
                "StraightOpen",
                VectorObject {
                    id: 1,
                    name: "StraightOpen".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::StraightPolyline {
                        points: vec![[1.0, 1.0], [3.0, 1.0], [3.0, 3.0]],
                        closed: false,
                    },
                    fill_mode: FillMode::Hollow,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                },
            ),
            (
                "FreehandOpen",
                VectorObject {
                    id: 2,
                    name: "FreehandOpen".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::FreehandSquiggle {
                        points: vec![[1.0, 1.0], [1.6, 1.5], [2.4, 1.2], [3.0, 2.0]],
                        closed: false,
                        smooth_passes: 2,
                        snap_points: false,
                    },
                    fill_mode: FillMode::Hollow,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                },
            ),
            (
                "RectHollow",
                VectorObject {
                    id: 3,
                    name: "RectHollow".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Rectangle {
                        min: [1.0, 1.0],
                        max: [4.0, 3.5],
                        rotation_rad: 0.0,
                    },
                    fill_mode: FillMode::Hollow,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                },
            ),
            (
                "RectFilled",
                VectorObject {
                    id: 4,
                    name: "RectFilled".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Rectangle {
                        min: [1.0, 1.0],
                        max: [4.0, 3.5],
                        rotation_rad: 0.0,
                    },
                    fill_mode: FillMode::Filled,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                },
            ),
            (
                "CircleHollow",
                VectorObject {
                    id: 5,
                    name: "CircleHollow".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Circle {
                        center: [4.0, 4.0],
                        radius: 1.5,
                        segments: 24,
                    },
                    fill_mode: FillMode::Hollow,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                },
            ),
            (
                "CircleFilled",
                VectorObject {
                    id: 6,
                    name: "CircleFilled".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Circle {
                        center: [4.0, 4.0],
                        radius: 1.5,
                        segments: 24,
                    },
                    fill_mode: FillMode::Filled,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                },
            ),
            (
                "HexHollow",
                VectorObject {
                    id: 7,
                    name: "HexHollow".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Polygon {
                        points: poly_info.compute_points(),
                        holes: Vec::new(),
                        regular_info: Some(poly_info.clone()),
                    },
                    fill_mode: FillMode::Hollow,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                },
            ),
            (
                "HexFilled",
                VectorObject {
                    id: 8,
                    name: "HexFilled".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Polygon {
                        points: poly_info.compute_points(),
                        holes: Vec::new(),
                        regular_info: Some(poly_info),
                    },
                    fill_mode: FillMode::Filled,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                },
            ),
        ];

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut flat_scene = SceneConfig::empty();
        flat_scene.texture.preset = PresetTexture::None;
        flat_scene.texture.relief_depth_mm = 0.0;

        let mut textured_scene = SceneConfig::empty();
        textured_scene.texture.preset = PresetTexture::StoneBrick;
        textured_scene.texture.relief_depth_mm = 1.2;
        textured_scene.texture.mesh_step_mm = 2.0;
        textured_scene.texture.texture_top = true;

        for (label, obj) in &shapes {
            let flat = build_single_object_mesh(&flat_scene, obj, None);
            assert_watertight_2_manifold(&flat, &format!("{label}_flat"));

            let disp = build_single_object_mesh(&textured_scene, obj, Some(&hm));
            assert_watertight_2_manifold(&disp, &format!("{label}_textured"));
        }

        // Also check full demo scene watertightness
        let mut demo_scene = SceneConfig::demo_scene();
        demo_scene.texture.mesh_step_mm = 2.0;
        let full = build_scene_mesh(&demo_scene, Some(&hm));
        assert_watertight_2_manifold(&full, "demo_scene_textured");
    }

    #[test]
    fn image_loading_to_heightmap_and_displacement_works() {
        // Synthesize a 32x32 repeating checkerboard PNG in memory
        let mut img = image::RgbaImage::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                let white = ((x / 8) + (y / 8)) % 2 == 0;
                let v = if white { 255u8 } else { 0u8 };
                img.put_pixel(x, y, image::Rgba([v, v, v, 255]));
            }
        }
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .expect("encode png");

        let mut hm = Heightmap::from_image_bytes(&png_bytes).expect("decode png heightmap");
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::Custom;
        scene.texture.relief_depth_mm = 2.0;
        scene.texture.mesh_step_mm = 2.0;
        let wall = VectorObject {
            id: 1,
            name: "TestWall".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let flat = build_single_object_mesh(&scene, &wall, None);
        let disp = build_single_object_mesh(&scene, &wall, Some(&hm));

        let max_y_flat = flat
            .vertices
            .iter()
            .map(|v| v.position[1])
            .fold(f32::MIN, f32::max);
        let max_y_disp = disp
            .vertices
            .iter()
            .map(|v| v.position[1])
            .fold(f32::MIN, f32::max);

        assert!(
            max_y_disp > max_y_flat + 1.5,
            "Displaced wall max Y ({max_y_disp}) should exceed flat wall max Y ({max_y_flat}) by ~2.0 mm"
        );
    }

    #[test]
    fn stl_binary_ascii_and_zip_export_valid() {
        let scene = SceneConfig::demo_scene();
        let mesh = build_scene_mesh(&scene, None);

        let bin = to_binary_stl(&mesh, "DungeonWalls Test");
        assert_eq!(bin.len(), 84 + mesh.triangle_count() * 50);

        let ascii = to_ascii_stl(&mesh, "dungeonwalls_test");
        assert!(ascii.starts_with("solid dungeonwalls_test"));
        assert!(ascii.trim_end().ends_with("endsolid dungeonwalls_test"));

        let items = vec![
            ("piece_1".to_string(), mesh.clone()),
            ("piece_2".to_string(), mesh),
        ];
        let zip_bytes = build_scene_zip(&items, StlFormat::Binary, None).expect("zip export");
        let mut archive = ZipArchive::new(Cursor::new(zip_bytes)).expect("valid zip");
        assert_eq!(archive.len(), 2);
        let mut buf = Vec::new();
        archive
            .by_name("piece_1.stl")
            .unwrap()
            .read_to_end(&mut buf)
            .unwrap();
        assert_eq!(buf.len(), bin.len());

        let layout_bytes = serde_json::to_vec_pretty(&scene).expect("serialize layout");
        let zip_with_layout = build_scene_zip(&items, StlFormat::Binary, Some(&layout_bytes))
            .expect("zip export with layout");
        let mut archive2 = ZipArchive::new(Cursor::new(zip_with_layout)).expect("valid zip 2");
        assert_eq!(archive2.len(), 3);
        let mut json_text = String::new();
        archive2
            .by_name("dungeonwalls_layout.json")
            .expect("layout config entry present")
            .read_to_string(&mut json_text)
            .unwrap();
        let roundtrip: SceneConfig =
            serde_json::from_str(&json_text).expect("bundled layout config deserializes");
        assert_eq!(roundtrip.objects.len(), scene.objects.len());
    }

    #[test]
    fn merge_overlapping_and_adjacent_rectangles_produces_watertight_meshes() {
        // 1. Overlapping rectangles forming an L-shape:
        //    Rect A [1..4, 1..4] (area 9) + Rect B [3..6, 3..6] (area 9) - overlap [3..4, 3..4] (area 1) = 17
        //    Wait: [1..4, 1..4] U [3..6, 1..3] => 3x3 + 3x2 - 1x2 = 9 + 6 - 2 = 13, or [1..4,1..4] U [2..5,2..5] = 9 + 9 - 4 = 14
        let rect_a = VectorObject {
            id: 1,
            name: "RectA".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let rect_b = VectorObject {
            id: 2,
            name: "RectB".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [3.0, 1.0],
                max: [6.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let rect_c = VectorObject {
            id: 3,
            name: "RectC".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [2.0, 2.0],
                max: [5.0, 5.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        // Shared/overlapping edge union: [1..4,1..4] U [3..6,1..4] = [1..6, 1..4] (area 15.0)
        let merged_adj = merge_enclosed_objects(&[&rect_a, &rect_b]).expect("adjacent merge");
        assert_eq!(merged_adj.len(), 1);
        let pts_adj: Vec<Vec2> = merged_adj[0].iter().map(|&p| Vec2::from_array(p)).collect();
        assert!((signed_area(&pts_adj) - 15.0).abs() < 1e-3);

        // Overlapping offset L-shape union: [1..4,1..4] U [2..5,2..5] (area 14.0)
        let merged_l = merge_enclosed_objects(&[&rect_a, &rect_c]).expect("overlapping merge");
        assert_eq!(merged_l.len(), 1);
        let pts_l: Vec<Vec2> = merged_l[0].iter().map(|&p| Vec2::from_array(p)).collect();
        assert!((signed_area(&pts_l) - 14.0).abs() < 1e-3);

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.2;
        scene.texture.mesh_step_mm = 2.0;

        for (lbl, fm) in [("Hollow", FillMode::Hollow), ("Filled", FillMode::Filled)] {
            let obj = VectorObject {
                id: 10,
                name: "MergedL".into(),
                visible: true,
                floor_level: 0,
                kind: ShapeKind::Polygon {
                    points: merged_l[0].clone(),
                    holes: Vec::new(),
                    regular_info: None,
                },
                fill_mode: fm,
                custom_height_mm: None,
                custom_thickness_mm: None,
                custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
            };
            let flat = build_single_object_mesh(&SceneConfig::empty(), &obj, None);
            assert_watertight_2_manifold(&flat, &format!("MergedRect_{lbl}_flat"));
            let disp = build_single_object_mesh(&scene, &obj, Some(&hm));
            assert_watertight_2_manifold(&disp, &format!("MergedRect_{lbl}_textured"));
        }
    }

    #[test]
    fn merge_circle_and_rectangle_produces_watertight_complex_profile() {
        let rect = VectorObject {
            id: 1,
            name: "Keep".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let circle = VectorObject {
            id: 2,
            name: "Tower".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [4.0, 2.5],
                radius: 1.0,
                segments: 24,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let merged = merge_enclosed_objects(&[&rect, &circle]).expect("rect + circle merge");
        assert_eq!(merged.len(), 1);
        let pts: Vec<Vec2> = merged[0].iter().map(|&p| Vec2::from_array(p)).collect();
        let area = signed_area(&pts);
        let expected_approx = 9.0 + 0.5 * std::f32::consts::PI; // ~10.57
        assert!(
            area > 9.5 && area < 9.0 + std::f32::consts::PI,
            "Merged area ({area}) should be ~{expected_approx}"
        );

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);
        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.2;
        scene.texture.mesh_step_mm = 2.0;

        for (lbl, fm) in [("Hollow", FillMode::Hollow), ("Filled", FillMode::Filled)] {
            let obj = VectorObject {
                id: 20,
                name: "MergedKeepTower".into(),
                visible: true,
                floor_level: 0,
                kind: ShapeKind::Polygon {
                    points: merged[0].clone(),
                    holes: Vec::new(),
                    regular_info: None,
                },
                fill_mode: fm,
                custom_height_mm: None,
                custom_thickness_mm: None,
                custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
            };
            let disp = build_single_object_mesh(&scene, &obj, Some(&hm));
            assert_watertight_2_manifold(&disp, &format!("MergedKeepTower_{lbl}_textured"));
        }
    }

    #[test]
    fn merge_disjoint_shapes_returns_error() {
        let a = VectorObject {
            id: 1,
            name: "A".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [0.0, 0.0],
                max: [2.0, 2.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let b = VectorObject {
            id: 2,
            name: "B".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [4.0, 4.0],
                max: [6.0, 6.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert!(merge_enclosed_objects(&[&a, &b]).is_err());
    }

    #[test]
    fn reference_image_decode_and_centered_scaling_works() {
        let mut img = image::RgbaImage::new(64, 32);
        for px in img.pixels_mut() {
            *px = image::Rgba([180, 140, 100, 255]);
        }
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .expect("encode battlemap png");

        let ref_data = ReferenceImageData::from_image_bytes(&png_bytes).expect("decode battlemap");
        assert_eq!(ref_data.width, 64);
        assert_eq!(ref_data.height, 32);

        let grid = GridConfig {
            width_squares: 8.0,
            height_squares: 8.0,
            square_size_in: 1.0,
            snap_increment: 0.25,
            midpoint_snap: true,
            grid_type: GridType::Square,
        };
        let mut cfg = ReferenceImageConfig::default();
        cfg.fit_to_grid(&grid, ref_data.width, ref_data.height);
        assert!((cfg.width_squares - 8.0).abs() < 1e-4);

        let (min_g, max_g) = cfg.world_bounds_grid(&grid, ref_data.width, ref_data.height);
        // 8x8 grid center is (4, 4); 2:1 image of width 8 has height 4 => [0..8] x [2..6]
        assert!((min_g[0] - 0.0).abs() < 1e-4);
        assert!((max_g[0] - 8.0).abs() < 1e-4);
        assert!((min_g[1] - 2.0).abs() < 1e-4);
        assert!((max_g[1] - 6.0).abs() < 1e-4);

        // Scaling & nudging preserves center + offset
        cfg.width_squares = 12.0;
        cfg.offset_x = 1.0;
        cfg.offset_y = -0.5;
        let (min2, max2) = cfg.world_bounds_grid(&grid, ref_data.width, ref_data.height);
        // center = (5.0, 3.5), size = (12.0, 6.0) => [-1.0..11.0] x [0.5..6.5]
        assert!((min2[0] - (-1.0)).abs() < 1e-4);
        assert!((max2[0] - 11.0).abs() < 1e-4);
        assert!((min2[1] - 0.5).abs() < 1e-4);
        assert!((max2[1] - 6.5).abs() < 1e-4);
    }

    #[test]
    fn default_mesh_step_is_0_6_mm() {
        let scene = SceneConfig::empty();
        assert!((scene.texture.mesh_step_mm - 0.6).abs() < 1e-5);

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);
        let wall = VectorObject {
            id: 1,
            name: "FineWall".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.0], [2.5, 1.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let mesh = build_single_object_mesh(&scene, &wall, Some(&hm));
        assert_watertight_2_manifold(&mesh, "default_0_6_mm_wall");
    }

    #[test]
    fn uniform_top_cap_grid_has_no_long_warped_triangles() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.2;
        scene.texture.texture_top = true;
        scene.texture.mesh_step_mm = 2.0;

        // Large 4" x 4" (101.6 x 101.6 mm) filled rectangle
        let slab = VectorObject {
            id: 1,
            name: "BigSlab".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 5.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let mesh = build_single_object_mesh(&scene, &slab, Some(&hm));
        assert_watertight_2_manifold(&mesh, "BigSlab_uniform_top");

        let mut max_top_edge = 0.0_f32;
        let mut top_tri_count = 0usize;
        for tri in mesh.indices.chunks_exact(3) {
            let v0 = mesh.vertices[tri[0] as usize];
            let v1 = mesh.vertices[tri[1] as usize];
            let v2 = mesh.vertices[tri[2] as usize];
            // Top cap vertices have material_id == 1.0 and Z >= height_mm - 0.1
            if (v0.material_id - 1.0).abs() < 0.1 && v0.position[2] > 10.0 {
                top_tri_count += 1;
                let p0 = glam::Vec3::from_array(v0.position);
                let p1 = glam::Vec3::from_array(v1.position);
                let p2 = glam::Vec3::from_array(v2.position);
                let e01 = p0.distance(p1);
                let e12 = p1.distance(p2);
                let e20 = p2.distance(p0);
                max_top_edge = max_top_edge.max(e01).max(e12).max(e20);
            }
        }
        assert!(top_tri_count > 1000, "Expected dense uniform top grid, got {top_tri_count}");
        assert!(
            max_top_edge <= 4.5,
            "Max top-cap triangle edge ({max_top_edge} mm) should be <= 4.5 mm (no warped fan slivers)"
        );
    }

    #[test]
    fn jagged_and_domed_tops_are_watertight_and_shaped_correctly() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.0;
        scene.texture.mesh_step_mm = 2.0;
        scene.wall.jagged_amplitude_mm = 10.0;
        scene.wall.jagged_frequency = 1.2;
        scene.wall.dome_height_mm = 16.0;
        scene.wall.dome_roundness = 0.5;

        // 1. Jagged on StraightLine, Hollow Rectangle, Filled Circle (flat & textured)
        let line = VectorObject {
            id: 1,
            name: "JaggedLine".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.0], [4.0, 1.0], [4.0, 3.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: Some(TopStyle::Jagged), overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let rect_h = VectorObject {
            id: 2,
            name: "JaggedRectH".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: Some(TopStyle::Jagged), overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let circle_f = VectorObject {
            id: 3,
            name: "JaggedCircleF".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 24,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: Some(TopStyle::Jagged), overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        for (lbl, obj) in [("JaggedLine", &line), ("JaggedRectH", &rect_h), ("JaggedCircleF", &circle_f)] {
            let flat = build_single_object_mesh(&scene, obj, None);
            assert_watertight_2_manifold(&flat, &format!("{lbl}_flat"));
            scene.texture.texture_top = true;
            let disp = build_single_object_mesh(&scene, obj, Some(&hm));
            assert_watertight_2_manifold(&disp, &format!("{lbl}_textured"));

            let mut min_top_z = f32::MAX;
            let mut max_top_z = f32::MIN;
            for v in &flat.vertices {
                if v.position[2] > 10.0 {
                    min_top_z = min_top_z.min(v.position[2]);
                    max_top_z = max_top_z.max(v.position[2]);
                }
            }
            assert!(
                (max_top_z - min_top_z) > 2.0,
                "{lbl}: jagged top Z should vary across wall ({min_top_z}..{max_top_z})"
            );
        }

        // 2. Domed on Filled Circle & Filled Rectangle (flat & textured)
        let dome_circle = VectorObject {
            id: 4,
            name: "DomedCircle".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 24,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: Some(TopStyle::Domed), overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let dome_rect = VectorObject {
            id: 5,
            name: "DomedRect".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.5, 4.5],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: Some(TopStyle::Domed), overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        for (lbl, obj) in [("DomedCircle", &dome_circle), ("DomedRect", &dome_rect)] {
            scene.texture.texture_top = false;
            let flat = build_single_object_mesh(&scene, obj, None);
            assert_watertight_2_manifold(&flat, &format!("{lbl}_flat"));

            let max_z = flat
                .vertices
                .iter()
                .map(|v| v.position[2])
                .fold(f32::MIN, f32::max);
            let expected_peak = scene.wall.height_mm + scene.wall.dome_height_mm;
            assert!(
                (max_z - expected_peak).abs() < 1.5,
                "{lbl}: peak Z ({max_z}) should match height+dome ({expected_peak})"
            );

            scene.texture.texture_top = true;
            let disp = build_single_object_mesh(&scene, obj, Some(&hm));
            assert_watertight_2_manifold(&disp, &format!("{lbl}_textured"));
        }

        // 3. Domed on Hollow shape falls back cleanly to Flat
        let hollow_dome = VectorObject {
            id: 6,
            name: "HollowDomeFallback".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: Some(TopStyle::Domed), overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert_eq!(
            hollow_dome.effective_top_style(&scene.wall),
            TopStyle::Flat
        );
    }

    #[test]
    fn jagged_top_does_not_distort_textured_wall_below() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.2;
        scene.texture.mesh_step_mm = 2.0;
        scene.wall.height_mm = 38.1;
        scene.wall.jagged_amplitude_mm = 22.0;
        scene.wall.jagged_frequency = 1.5;

        let make_rect = |top_style| VectorObject {
            id: 1,
            name: "StoneRect".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: Some(top_style),
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let flat_obj = make_rect(TopStyle::Flat);
        let jagged_obj = make_rect(TopStyle::Jagged);

        let flat_mesh = build_single_object_mesh(&scene, &flat_obj, Some(&hm));
        let jagged_mesh = build_single_object_mesh(&scene, &jagged_obj, Some(&hm));

        assert_watertight_2_manifold(&flat_mesh, "stone_rect_flat");
        assert_watertight_2_manifold(&jagged_mesh, "stone_rect_jagged_high_amp");

        // Collect jagged rim Z range from the top cap vertices (material_id == 1.0, z > 1.0)
        let mut min_rim_z = f32::MAX;
        let mut max_rim_z = f32::MIN;
        for v in &jagged_mesh.vertices {
            if (v.material_id - 1.0).abs() < 0.1 && v.position[2] > 1.0 {
                min_rim_z = min_rim_z.min(v.position[2]);
                max_rim_z = max_rim_z.max(v.position[2]);
            }
        }
        assert!(
            (max_rim_z - min_rim_z) > 8.0,
            "Expected pronounced jagged rim range, got {min_rim_z}..{max_rim_z}"
        );

        // Below the lowest jagged valley minus a transition margin, side-wall geometry (material_id == 0.0)
        // must match the Flat wall bit-for-bit (strictly horizontal rows, zero Z-shear or ripple distortion).
        let z_cutoff = min_rim_z - 2.5;
        assert!(z_cutoff > 15.0, "Expected substantial lower wall below cutoff {z_cutoff}");

        let quant_lower = |mesh: &WallMesh| -> std::collections::BTreeSet<(i64, i64, i64)> {
            mesh.vertices
                .iter()
                .filter(|v| v.material_id < 0.5 && v.position[2] < z_cutoff)
                .map(|v| {
                    (
                        (v.position[0] as f64 * 1000.0).round() as i64,
                        (v.position[1] as f64 * 1000.0).round() as i64,
                        (v.position[2] as f64 * 1000.0).round() as i64,
                    )
                })
                .collect()
        };

        let flat_lower = quant_lower(&flat_mesh);
        let jagged_lower = quant_lower(&jagged_mesh);
        assert!(
            !flat_lower.is_empty(),
            "Expected non-empty lower wall vertices below {z_cutoff}"
        );
        assert_eq!(
            flat_lower, jagged_lower,
            "Side-wall vertices below jagged rim must remain undistorted and match Flat wall"
        );

        // Short wall with extreme jagged amplitude (valleys clamping near 2.0mm) must remain watertight
        let mut short_scene = scene.clone();
        short_scene.wall.height_mm = 16.0;
        short_scene.wall.jagged_amplitude_mm = 25.0;
        let short_jagged = build_single_object_mesh(&short_scene, &jagged_obj, Some(&hm));
        assert_watertight_2_manifold(&short_jagged, "stone_rect_short_extreme_jagged");

        // Jagged wall with a window cutout must also remain watertight
        let mut windowed_jagged = make_rect(TopStyle::Jagged);
        windowed_jagged.windows = vec![WallWindow::new(801, 0.15, 1.0, 14.0, 12.0)];
        let win_mesh = build_single_object_mesh(&scene, &windowed_jagged, Some(&hm));
        assert_watertight_2_manifold(&win_mesh, "stone_rect_windowed_jagged");
    }

    #[test]
    fn merge_open_lines_into_continuous_chain_in_arbitrary_order() {
        let l_mid_rev = VectorObject {
            id: 1,
            name: "SegMidRev".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[3.5, 2.0], [2.0, 1.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let l_end = VectorObject {
            id: 2,
            name: "SegEnd".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[3.5, 2.0], [4.5, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let l_start = VectorObject {
            id: 3,
            name: "SegStart".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.0], [2.0, 1.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let chains = merge_open_lines(&[&l_mid_rev, &l_end, &l_start])
            .expect("connected open lines should merge");
        assert_eq!(chains.len(), 1);
        assert_eq!(chains[0].source_indices.len(), 3);
        match &chains[0].kind {
            ShapeKind::StraightPolyline { points, closed } => {
                assert!(!*closed);
                assert_eq!(points.len(), 4, "duplicate junction points must be collapsed");
                for w in points.windows(2) {
                    let dist = Vec2::from_array(w[0]).distance(Vec2::from_array(w[1]));
                    assert!(dist > 0.1, "unexpected duplicate vertex in merged chain");
                }
            }
            other => panic!("expected StraightPolyline, got {other:?}"),
        }

        let scene = SceneConfig::empty();
        let merged_obj = VectorObject {
            id: 10,
            name: "MergedChain".into(),
            visible: true,
            floor_level: 0,
            kind: chains[0].kind.clone(),
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let plain = build_single_object_mesh(&scene, &merged_obj, None);
        assert_watertight_2_manifold(&plain, "merged_open_chain_plain");

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);
        let disp = build_single_object_mesh(&scene, &merged_obj, Some(&hm));
        assert_watertight_2_manifold(&disp, "merged_open_chain_textured");
    }

    #[test]
    fn merge_open_lines_forming_closed_loop_enables_enclosed_modes() {
        let e1 = VectorObject {
            id: 1,
            name: "Bottom".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.0], [3.0, 1.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let e2 = VectorObject {
            id: 2,
            name: "TopRev".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 3.0], [3.0, 3.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let e3 = VectorObject {
            id: 3,
            name: "RightRev".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[3.0, 3.0], [3.0, 1.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let e4 = VectorObject {
            id: 4,
            name: "Left".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.0], [1.0, 3.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let chains =
            merge_open_lines(&[&e1, &e2, &e3, &e4]).expect("4-edge loop should merge cleanly");
        assert_eq!(chains.len(), 1);
        assert_eq!(chains[0].source_indices.len(), 4);
        assert!(chains[0].kind.is_enclosed());
        match &chains[0].kind {
            ShapeKind::StraightPolyline { points, closed } => {
                assert!(*closed);
                assert_eq!(points.len(), 4);
            }
            other => panic!("expected closed StraightPolyline, got {other:?}"),
        }

        let scene = SceneConfig::empty();
        for (lbl, fm) in [("Hollow", FillMode::Hollow), ("Filled", FillMode::Filled)] {
            let obj = VectorObject {
                id: 20,
                name: "ClosedChain".into(),
                visible: true,
                floor_level: 0,
                kind: chains[0].kind.clone(),
                fill_mode: fm,
                custom_height_mm: None,
                custom_thickness_mm: None,
                custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
            };
            let mesh = build_single_object_mesh(&scene, &obj, None);
            assert_watertight_2_manifold(&mesh, &format!("merged_closed_loop_{lbl}"));
        }
    }

    #[test]
    fn merge_open_lines_freehand_mixed_branching_and_disjoint() {
        // 1. Two FreehandSquiggles sharing smooth_passes preserve FreehandSquiggle
        let fh1 = VectorObject {
            id: 1,
            name: "FH1".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::FreehandSquiggle {
                points: vec![[0.5, 1.0], [1.0, 1.4], [1.5, 1.0]],
                closed: false,
                smooth_passes: 2,
                snap_points: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let fh2 = VectorObject {
            id: 2,
            name: "FH2".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::FreehandSquiggle {
                points: vec![[2.5, 1.0], [2.0, 0.6], [1.5, 1.0]],
                closed: false,
                smooth_passes: 2,
                snap_points: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let fh_chains = merge_open_lines(&[&fh1, &fh2]).expect("freehand lines should merge");
        assert_eq!(fh_chains.len(), 1);
        match &fh_chains[0].kind {
            ShapeKind::FreehandSquiggle {
                points,
                closed,
                smooth_passes,
                ..
            } => {
                assert!(!*closed);
                assert_eq!(*smooth_passes, 2);
                assert_eq!(points.len(), 5);
            }
            other => panic!("expected FreehandSquiggle, got {other:?}"),
        }

        // 2. Mixed StraightPolyline + FreehandSquiggle merges and builds watertight 3D mesh
        let st = VectorObject {
            id: 3,
            name: "StraightLead".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[0.0, 1.0], [0.5, 1.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let mixed_chains =
            merge_open_lines(&[&st, &fh1]).expect("mixed straight+freehand lines should merge");
        assert_eq!(mixed_chains.len(), 1);
        let scene = SceneConfig::empty();
        let mixed_obj = VectorObject {
            id: 30,
            name: "MixedChain".into(),
            visible: true,
            floor_level: 0,
            kind: mixed_chains[0].kind.clone(),
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let mixed_mesh = build_single_object_mesh(&scene, &mixed_obj, None);
        assert_watertight_2_manifold(&mixed_mesh, "merged_mixed_straight_freehand");

        // 3. T-junction prefers collinear horizontal pair and leaves vertical stem separate
        let h_left = VectorObject {
            id: 4,
            name: "HLeft".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.0], [2.0, 1.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let h_right = VectorObject {
            id: 5,
            name: "HRight".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[2.0, 1.0], [3.5, 1.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let v_up = VectorObject {
            id: 6,
            name: "VUp".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[2.0, 1.0], [2.0, 3.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let t_chains =
            merge_open_lines(&[&h_left, &v_up, &h_right]).expect("T-junction should pair 2");
        assert_eq!(t_chains.len(), 2);
        let merged_t = t_chains
            .iter()
            .find(|c| c.source_indices.len() == 2)
            .expect("should have one 2-line merged chain");
        assert!(merged_t.source_indices.contains(&0) && merged_t.source_indices.contains(&2));
        let single_t = t_chains
            .iter()
            .find(|c| c.source_indices.len() == 1)
            .expect("vertical branch should remain separate");
        assert_eq!(single_t.source_indices, vec![1]);

        // 4. Disjoint open lines return Err
        let far = VectorObject {
            id: 7,
            name: "Far".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[6.0, 6.0], [7.0, 6.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None, overrides: ObjectOverrides::default(), doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert!(merge_open_lines(&[&h_left, &far]).is_err());
    }

    #[test]
    fn regular_polygon_rotation_snapping_aligns_cleanly() {
        let eps = 1e-4;
        assert!((snap_polygon_angle(0.05, 4) - 0.0).abs() < eps);
        assert!(
            (snap_polygon_angle(std::f32::consts::FRAC_PI_4 + 0.04, 4) - std::f32::consts::FRAC_PI_4)
                .abs()
                < eps
        );
        assert!((snap_polygon_angle(0.06, 6) - 0.0).abs() < eps);
        assert!(
            (snap_polygon_angle(std::f32::consts::FRAC_PI_6 + 0.05, 6) - std::f32::consts::FRAC_PI_6)
                .abs()
                < eps
        );
        assert!(
            (snap_polygon_angle(-std::f32::consts::FRAC_PI_2 + 0.05, 3)
                + std::f32::consts::FRAC_PI_2)
                .abs()
                < eps
        );
        assert!(
            (snap_polygon_angle(std::f32::consts::FRAC_PI_2 + 0.04, 5) - std::f32::consts::FRAC_PI_2)
                .abs()
                < eps
        );
        assert!(
            (snap_polygon_angle(std::f32::consts::FRAC_PI_8 + 0.03, 8) - std::f32::consts::FRAC_PI_8)
                .abs()
                < eps
        );
        assert!(
            (snap_polygon_angle(0.28, 12) - (std::f32::consts::PI / 12.0)).abs() < eps
        );
    }

    #[test]
    fn doors_create_watertight_wall_breaks_on_non_filled_only() {
        let mut scene = SceneConfig::empty();
        scene.texture.mesh_step_mm = 2.0;

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        // 1. Open straight wall with 1 door, widened door, and 2 doors
        let mut wall = VectorObject {
            id: 1,
            name: "StraightWithDoors".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(101, 0.5, 1.0)],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert!(wall.supports_doors());

        let fps_1 = build_shape_footprints(&wall, &scene.grid, &scene.wall);
        assert_eq!(fps_1.len(), 2, "1 door on open wall should produce 2 segments");
        let gap_1 = {
            let max_x0 = fps_1[0].outer_ccw.iter().map(|p| p.x).fold(f32::MIN, f32::max);
            let min_x1 = fps_1[1].outer_ccw.iter().map(|p| p.x).fold(f32::MAX, f32::min);
            min_x1 - max_x0
        };
        assert!(
            (gap_1 - 25.4).abs() < 0.1,
            "1.0 sq door should produce 25.4 mm gap, got {gap_1}"
        );

        let m_plain = build_single_object_mesh(&scene, &wall, None);
        assert_watertight_2_manifold(&m_plain, "straight_1_door_plain");
        let m_disp = build_single_object_mesh(&scene, &wall, Some(&hm));
        assert_watertight_2_manifold(&m_disp, "straight_1_door_textured");

        // Widen door to 2.0 squares => 50.8 mm gap
        wall.doors[0].width_squares = 2.0;
        let fps_wide = build_shape_footprints(&wall, &scene.grid, &scene.wall);
        assert_eq!(fps_wide.len(), 2);
        let gap_wide = {
            let max_x0 = fps_wide[0].outer_ccw.iter().map(|p| p.x).fold(f32::MIN, f32::max);
            let min_x1 = fps_wide[1].outer_ccw.iter().map(|p| p.x).fold(f32::MAX, f32::min);
            min_x1 - max_x0
        };
        assert!(
            (gap_wide - 50.8).abs() < 0.1,
            "2.0 sq door should produce 50.8 mm gap, got {gap_wide}"
        );

        // Two doors on open wall => 3 pieces
        wall.doors = vec![
            WallDoor::new(101, 0.25, 0.5),
            WallDoor::new(102, 0.75, 0.5),
        ];
        let fps_2 = build_shape_footprints(&wall, &scene.grid, &scene.wall);
        assert_eq!(fps_2.len(), 3, "2 doors on open wall should produce 3 segments");
        let m_two = build_single_object_mesh(&scene, &wall, None);
        assert_watertight_2_manifold(&m_two, "straight_2_doors");

        // 2. Hollow rectangle with 1 door and 2 doors + Jagged top
        let mut h_rect = VectorObject {
            id: 2,
            name: "HollowRoomDoors".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(201, 0.125, 1.0)],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert!(h_rect.supports_doors());
        let h_fps_1 = build_shape_footprints(&h_rect, &scene.grid, &scene.wall);
        assert_eq!(h_fps_1.len(), 1);
        assert!(h_fps_1[0].holes_cw.is_empty());
        assert_watertight_2_manifold(&build_single_object_mesh(&scene, &h_rect, None), "hrect_1_door_flat");
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &h_rect, Some(&hm)),
            "hrect_1_door_textured",
        );

        h_rect.custom_top_style = Some(TopStyle::Jagged);
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &h_rect, None),
            "hrect_1_door_jagged",
        );
        h_rect.custom_top_style = None;

        h_rect.doors.push(WallDoor::new(202, 0.625, 1.0));
        let h_fps_2 = build_shape_footprints(&h_rect, &scene.grid, &scene.wall);
        assert_eq!(h_fps_2.len(), 2);
        assert_watertight_2_manifold(&build_single_object_mesh(&scene, &h_rect, None), "hrect_2_doors");

        // 3. Seam-spanning door on a hollow circle keeps 1 continuous C-loop
        let h_circle = VectorObject {
            id: 3,
            name: "CircleSeamDoor".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 32,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(301, 0.0, 1.0)],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let c_fps = build_shape_footprints(&h_circle, &scene.grid, &scene.wall);
        assert_eq!(
            c_fps.len(),
            1,
            "seam-spanning door on hollow circle must stay 1 continuous footprint"
        );
        assert_watertight_2_manifold(&build_single_object_mesh(&scene, &h_circle, None), "hcircle_seam_door");

        // 4. Filled shape ignores doors completely
        let filled_rect = VectorObject {
            id: 4,
            name: "FilledIgnoresDoors".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(401, 0.5, 1.0)],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert!(!filled_rect.supports_doors());
        let f_fps = build_shape_footprints(&filled_rect, &scene.grid, &scene.wall);
        assert_eq!(f_fps.len(), 1);
        assert_eq!(f_fps[0].outer_ccw.len(), 4);
        assert_watertight_2_manifold(&build_single_object_mesh(&scene, &filled_rect, None), "filled_ignores_doors");
    }

    #[test]
    fn curated_ui_themes_roundtrip_and_stay_dark_mode() {
        use std::collections::HashSet;
        use eframe::egui::Color32;

        use crate::theme::UiTheme;

        assert_eq!(UiTheme::default(), UiTheme::AmethystDusk);
        let default_pal = UiTheme::AmethystDusk.palette();
        assert_eq!(default_pal.board_fill, Color32::from_rgb(32, 29, 44));
        assert_eq!(default_pal.line_straight, Color32::from_rgb(168, 148, 242));
        assert_eq!(default_pal.icon_accent, Color32::from_rgb(244, 212, 116));

        let empty_scene = SceneConfig::empty();
        assert_eq!(empty_scene.wall_color, default_pal.default_wall_color);
        assert_eq!(empty_scene.top_color, default_pal.default_top_color);

        let mut keys = HashSet::new();
        let mut swatches = HashSet::new();
        let mut wall_top_pairs = HashSet::new();
        for theme in UiTheme::ALL {
            assert!(keys.insert(theme.storage_key()));
            assert_eq!(UiTheme::from_storage_key(theme.storage_key()), Some(theme));
            assert!(!theme.label().is_empty());

            let pal = theme.palette();
            swatches.insert(pal.swatch.to_array());
            for c in pal.default_wall_color.into_iter().chain(pal.default_top_color) {
                assert!((0.0..=1.0).contains(&c), "{theme:?} color channel out of range: {c}");
            }
            let key_pair = (
                pal.default_wall_color.map(|v| (v * 255.0).round() as u8),
                pal.default_top_color.map(|v| (v * 255.0).round() as u8),
            );
            assert!(
                wall_top_pairs.insert(key_pair),
                "{theme:?} should have distinct default wall/top colors"
            );

            let visuals = theme.build_egui_visuals();
            assert!(visuals.dark_mode);
            let [r, g, b, _] = visuals.panel_fill.to_array();
            let lum = (r as f32 * 0.299 + g as f32 * 0.587 + b as f32 * 0.114) / 255.0;
            assert!(
                lum < 0.22,
                "{:?} panel_fill should stay dark (lum={lum:.3})",
                theme
            );
        }
        assert_eq!(swatches.len(), UiTheme::ALL.len());
    }

    #[test]
    fn view_mode_toggle_supports_2d_3d_and_split() {
        // From 2D: pressing 2D stays 2D; pressing 3D opens Split
        assert!(ViewMode::View2D.shows_2d() && !ViewMode::View2D.shows_3d());
        assert_eq!(ViewMode::View2D.toggle_2d(), ViewMode::View2D);
        assert_eq!(ViewMode::View2D.toggle_3d(), ViewMode::Split);

        // From Split: both panes active; toggling either turns that one off while keeping the other
        assert!(ViewMode::Split.shows_2d() && ViewMode::Split.shows_3d());
        assert_eq!(ViewMode::Split.toggle_2d(), ViewMode::View3D);
        assert_eq!(ViewMode::Split.toggle_3d(), ViewMode::View2D);

        // From 3D: pressing 3D stays 3D; pressing 2D opens Split
        assert!(!ViewMode::View3D.shows_2d() && ViewMode::View3D.shows_3d());
        assert_eq!(ViewMode::View3D.toggle_3d(), ViewMode::View3D);
        assert_eq!(ViewMode::View3D.toggle_2d(), ViewMode::Split);
    }

    #[test]
    fn grime_variation_layer_breaks_tile_regularity_and_stays_watertight() {
        // 1. Legacy JSON without grime_* fields deserializes cleanly with defaults
        let legacy_json = r#"{
            "preset": "StoneBrick",
            "custom_name": null,
            "relief_depth_mm": 1.2,
            "tile_size_in": 1.0,
            "invert": false,
            "contrast": 1.0,
            "blur_passes": 0,
            "texture_top": false,
            "mesh_step_mm": 0.6
        }"#;
        let legacy_tex: crate::model::TextureConfig =
            serde_json::from_str(legacy_json).expect("legacy TextureConfig deserialize");
        assert!(!legacy_tex.grime_enabled);
        assert!(legacy_tex.grime_depth_mm > 0.0);
        assert_eq!(legacy_tex.grime_seed, 1337);

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let wall = VectorObject {
            id: 1,
            name: "LongWall".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        // 2. Compare repeating pattern vs StoneBrick + grime across two tiles (x = 1..2" vs 2..3")
        let mut base_scene = SceneConfig::empty();
        base_scene.texture.preset = PresetTexture::StoneBrick;
        base_scene.texture.tile_size_in = 1.0;
        base_scene.texture.relief_depth_mm = 1.2;
        base_scene.texture.mesh_step_mm = 1.5;

        let base_mesh = build_single_object_mesh(&base_scene, &wall, Some(&hm));
        assert_watertight_2_manifold(&base_mesh, "stone_brick_no_grime");

        // Helper to measure max |y(x + tile_mm, z) - y(x, z)| along the front wall side (material_id == 0)
        let max_tile_delta_y = |mesh: &WallMesh| -> f32 {
            let tile_mm = 25.4_f32;
            let mut max_diff = 0.0_f32;
            for va in &mesh.vertices {
                if va.material_id > 0.5
                    || va.position[2] < 6.0
                    || va.position[2] > 42.0
                    || va.position[0] < 32.0
                    || va.position[0] > 50.0
                {
                    continue;
                }
                if let Some(vb) = mesh.vertices.iter().find(|v| {
                    v.material_id < 0.5
                        && (v.position[0] - (va.position[0] + tile_mm)).abs() < 0.25
                        && (v.position[2] - va.position[2]).abs() < 0.25
                        && (v.position[1] - va.position[1]).abs() < 4.0
                }) {
                    max_diff = max_diff.max((vb.position[1] - va.position[1]).abs());
                }
            }
            max_diff
        };

        // Without grime, repeating tiles at x and x + 25.4mm should match closely
        let base_delta = max_tile_delta_y(&base_mesh);
        assert!(
            base_delta < 0.05,
            "without grime, tiles should repeat closely (got max_delta={base_delta:.4})"
        );

        let mut grime_scene = base_scene.clone();
        grime_scene.texture.grime_enabled = true;
        grime_scene.texture.grime_depth_mm = 0.9;
        grime_scene.texture.grime_wear = 0.5;
        grime_scene.texture.grime_seed = 42;

        let grime_mesh = build_single_object_mesh(&grime_scene, &wall, Some(&hm));
        assert_watertight_2_manifold(&grime_mesh, "stone_brick_with_grime");
        let grime_delta = max_tile_delta_y(&grime_mesh);
        assert!(
            grime_delta > 0.08,
            "with grime enabled, adjacent tiles should diverge (got max_delta={grime_delta:.4})"
        );

        // 3. Changing grime_seed produces distinct geometry
        let mut seed_scene = grime_scene.clone();
        seed_scene.texture.grime_seed = 9999;
        let seed_mesh = build_single_object_mesh(&seed_scene, &wall, Some(&hm));
        assert_watertight_2_manifold(&seed_mesh, "stone_brick_with_grime_seed_9999");
        let max_seed_diff = grime_mesh
            .vertices
            .iter()
            .zip(seed_mesh.vertices.iter())
            .map(|(a, b)| (a.position[1] - b.position[1]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_seed_diff > 0.1,
            "changing grime_seed should alter displacement (got {max_seed_diff:.4})"
        );

        // 4. Standalone grime with PresetTexture::None (heightmap = None) & texture_top = true
        let mut standalone_scene = SceneConfig::empty();
        standalone_scene.texture.preset = PresetTexture::None;
        standalone_scene.texture.mesh_step_mm = 1.5;
        standalone_scene.texture.texture_top = true;
        standalone_scene.texture.grime_enabled = true;
        standalone_scene.texture.grime_depth_mm = 0.85;
        standalone_scene.texture.grime_base_buildup = 0.6;

        let slab = VectorObject {
            id: 2,
            name: "WeatheredSlab".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [3.0, 3.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(), windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let standalone_mesh = build_single_object_mesh(&standalone_scene, &slab, None);
        assert_watertight_2_manifold(&standalone_mesh, "standalone_grime_no_heightmap");
        let top_z_variation = standalone_mesh
            .vertices
            .iter()
            .filter(|v| v.material_id > 0.5 && v.position[2] > 1.0)
            .map(|v| (v.position[2] - standalone_scene.wall.height_mm).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            top_z_variation > 0.05,
            "standalone grime + texture_top should displace interior top vertices (got {top_z_variation:.4})"
        );

        // 5. Hollow room with door + StoneBrick + grime + texture_top stays watertight
        let mut room_scene = grime_scene;
        room_scene.texture.texture_top = true;
        let room = VectorObject {
            id: 3,
            name: "WeatheredRoom".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(1, 0.125, 1.0)],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let room_mesh = build_single_object_mesh(&room_scene, &room, Some(&hm));
        assert_watertight_2_manifold(&room_mesh, "hollow_room_door_grime_watertight");
    }

    #[test]
    fn door_frames_all_styles_and_lintels_are_watertight_and_distinct() {
        // 1. Legacy WallConfig and WallDoor JSON without door_frame_* / custom_* fields deserialize cleanly
        let legacy_wall_json = r#"{
            "thickness_mm": 6.35,
            "height_mm": 50.8,
            "top_style": "Flat",
            "jagged_amplitude_mm": 6.0,
            "jagged_frequency": 1.0,
            "dome_height_mm": 15.0,
            "dome_roundness": 0.5
        }"#;
        let legacy_wall: WallConfig =
            serde_json::from_str(legacy_wall_json).expect("legacy WallConfig deserialize");
        assert_eq!(legacy_wall.door_frame_style, DoorFrameStyle::None);
        assert!(!legacy_wall.door_frame_lintel);

        let legacy_door_json = r#"{ "id": 7, "t": 0.5, "width_squares": 1.0 }"#;
        let legacy_door: WallDoor =
            serde_json::from_str(legacy_door_json).expect("legacy WallDoor deserialize");
        assert_eq!(legacy_door.custom_frame, None);
        assert_eq!(legacy_door.custom_lintel, None);
        assert_eq!(legacy_door.effective_frame(&legacy_wall), DoorFrameStyle::None);
        assert!(!legacy_door.effective_lintel(&legacy_wall));

        let wall = VectorObject {
            id: 1,
            name: "DoorFrameWall".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(11, 0.5, 1.0)],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let h_rect = VectorObject {
            id: 2,
            name: "DoorFrameRoom".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(22, 0.125, 1.0)],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let h_circle = VectorObject {
            id: 3,
            name: "DoorFrameCircle".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 32,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(33, 0.0, 1.0)],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let mut base_scene = SceneConfig::empty();
        base_scene.texture.preset = PresetTexture::None;
        let unframed_mesh = build_single_object_mesh(&base_scene, &wall, None);
        let unframed_tris = unframed_mesh.triangle_count();

        // 2. Test all non-None DoorFrameStyles both without and with lintel across shapes + Jagged top
        for style in DoorFrameStyle::ALL {
            if style == DoorFrameStyle::None {
                continue;
            }
            let expected_mat = match style {
                DoorFrameStyle::WoodenPillars => 2.0_f32,
                _ => 3.0_f32,
            };

            let mut pillars_scene = base_scene.clone();
            pillars_scene.wall.door_frame_style = style;
            pillars_scene.wall.door_frame_lintel = false;

            let m_wall_pillars = build_single_object_mesh(&pillars_scene, &wall, None);
            assert_watertight_2_manifold(&m_wall_pillars, &format!("{}_wall_pillars", style.short_label()));
            assert!(
                m_wall_pillars.triangle_count() > unframed_tris,
                "{:?} pillars should add geometry",
                style
            );
            assert!(
                m_wall_pillars
                    .vertices
                    .iter()
                    .any(|v| (v.material_id - expected_mat).abs() < 0.1),
                "{:?} should emit material_id {}",
                style,
                expected_mat
            );

            let mut lintel_scene = pillars_scene.clone();
            lintel_scene.wall.door_frame_lintel = true;

            let m_wall_lintel = build_single_object_mesh(&lintel_scene, &wall, None);
            assert_watertight_2_manifold(&m_wall_lintel, &format!("{}_wall_lintel", style.short_label()));
            assert!(
                m_wall_lintel.triangle_count() > m_wall_pillars.triangle_count(),
                "{:?} with lintel should emit more triangles than pillars only",
                style
            );

            let m_rect = build_single_object_mesh(&lintel_scene, &h_rect, None);
            assert_watertight_2_manifold(&m_rect, &format!("{}_hrect_lintel", style.short_label()));

            let m_circle = build_single_object_mesh(&lintel_scene, &h_circle, None);
            assert_watertight_2_manifold(&m_circle, &format!("{}_hcircle_lintel", style.short_label()));

            let mut jagged_scene = lintel_scene;
            jagged_scene.wall.top_style = TopStyle::Jagged;
            let m_jagged = build_single_object_mesh(&jagged_scene, &wall, None);
            assert_watertight_2_manifold(&m_jagged, &format!("{}_jagged_lintel", style.short_label()));
        }

        // 3. Per-door custom override works independently of scene default
        let mut custom_wall = wall.clone();
        custom_wall.doors[0].custom_frame = Some(DoorFrameStyle::WoodenPillars);
        custom_wall.doors[0].custom_lintel = Some(true);
        let m_custom = build_single_object_mesh(&base_scene, &custom_wall, None);
        assert_watertight_2_manifold(&m_custom, "per_door_custom_override");
        assert!(m_custom.vertices.iter().any(|v| (v.material_id - 2.0).abs() < 0.1));

        // 4. Filled shapes still emit zero door frames
        let filled_rect = VectorObject {
            id: 4,
            name: "FilledNoDoorFrame".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor {
                id: 44,
                t: 0.5,
                width_squares: 1.0,
                height_pct: 100.0,
                custom_frame: Some(DoorFrameStyle::StoneColumns),
                custom_lintel: Some(true),
                custom_texture: None,
            }],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let mut frame_scene = base_scene;
        frame_scene.wall.door_frame_style = DoorFrameStyle::StoneColumns;
        frame_scene.wall.door_frame_lintel = true;
        let m_filled = build_single_object_mesh(&frame_scene, &filled_rect, None);
        assert_watertight_2_manifold(&m_filled, "filled_ignores_door_frames");
        assert!(!m_filled.vertices.iter().any(|v| v.material_id >= 1.5));
    }

    #[test]
    fn door_frame_suppresses_wall_and_top_texture_underneath_door() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let wall = VectorObject {
            id: 1,
            name: "TexturedDoorWall".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(71, 0.5, 1.0)],
            windows: Vec::new(), floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 3.0;
        scene.texture.texture_top = true;
        scene.texture.mesh_step_mm = 1.0;
        scene.texture.grime_enabled = true;
        scene.texture.grime_depth_mm = 1.2;
        scene.wall.door_frame_lintel = true;

        let half_t = scene.wall.thickness_mm * 0.5;
        let half_w = (scene.wall.thickness_mm * 0.56).clamp(2.8, 7.5);
        let door_mid_x = 3.0 * 25.4;
        let y_mid = 2.0 * 25.4;
        let x_left_jamb = door_mid_x - 0.5 * 25.4;
        let x_right_jamb = door_mid_x + 0.5 * 25.4;
        let center_a_x = x_left_jamb - half_w * 0.72;
        let center_b_x = x_right_jamb + half_w * 0.72;
        let height_mm = scene.wall.height_mm;

        for style in [DoorFrameStyle::WoodenPillars, DoorFrameStyle::StoneColumns] {
            scene.wall.door_frame_style = style;
            let mesh = build_single_object_mesh(&scene, &wall, Some(&hm));
            assert_watertight_2_manifold(
                &mesh,
                &format!("suppressed_texture_{}", style.short_label()),
            );

            let mut far_wall_max_disp = 0.0_f32;
            let mut far_top_max_disp = 0.0_f32;

            for v in &mesh.vertices {
                let x = v.position[0];
                let y = v.position[1];
                let z = v.position[2];

                let near_pillar =
                    (x - center_a_x).abs() <= half_w * 1.15 || (x - center_b_x).abs() <= half_w * 1.15;

                if v.material_id < 0.5 {
                    // Wall side/jamb vertex
                    if near_pillar {
                        if (x - x_left_jamb).abs() > 0.1 && (x - x_right_jamb).abs() > 0.1 {
                            let side_disp = ((y - y_mid).abs() - half_t).abs();
                            assert!(
                                side_disp < 0.01,
                                "{:?}: wall side vertex under pillar should stay flat (x={x:.2}, side_disp={side_disp:.4})",
                                style
                            );
                        } else if x < door_mid_x {
                            assert!(
                                x <= x_left_jamb + 0.01,
                                "{:?}: left jamb should not bulge into door opening (x={x:.2} > {x_left_jamb:.2})",
                                style
                            );
                        } else {
                            assert!(
                                x >= x_right_jamb - 0.01,
                                "{:?}: right jamb should not bulge into door opening (x={x:.2} < {x_right_jamb:.2})",
                                style
                            );
                        }
                    } else if (x - door_mid_x).abs() > 35.0 && z > 10.0 && z < height_mm - 10.0 {
                        far_wall_max_disp =
                            far_wall_max_disp.max(((y - y_mid).abs() - half_t).abs());
                    }
                } else if v.material_id < 1.5 && z > 1.0 {
                    // Top cap vertex
                    if near_pillar {
                        let top_disp = (z - height_mm).abs();
                        assert!(
                            top_disp < 0.01,
                            "{:?}: top cap under pillar should stay flat (x={x:.2}, top_disp={top_disp:.4})",
                            style
                        );
                    } else if (x - door_mid_x).abs() > 35.0 {
                        far_top_max_disp = far_top_max_disp.max((z - height_mm).abs());
                    }
                }
            }

            assert!(
                far_wall_max_disp > 0.8,
                "{:?}: wall away from door should still have full relief ({far_wall_max_disp:.4})",
                style
            );
            assert!(
                far_top_max_disp > 0.3,
                "{:?}: top cap away from door should still have relief ({far_top_max_disp:.4})",
                style
            );
        }
    }

    #[test]
    fn windows_all_styles_cutouts_and_texture_suppression_are_watertight() {
        // 1. Legacy WallConfig and VectorObject JSON deserialize cleanly without window fields
        let legacy_wall_json = r#"{
            "thickness_mm": 6.35,
            "height_mm": 50.8,
            "top_style": "Flat",
            "jagged_amplitude_mm": 6.0,
            "jagged_frequency": 1.0,
            "dome_height_mm": 15.0,
            "dome_roundness": 0.5
        }"#;
        let legacy_wall: WallConfig =
            serde_json::from_str(legacy_wall_json).expect("legacy WallConfig deserialize");
        assert_eq!(legacy_wall.window_frame_style, WindowFrameStyle::WoodenFrame);
        assert_eq!(legacy_wall.window_shape, WindowShape::Square);

        let legacy_obj_json = r#"{
            "id": 9,
            "name": "LegacyObj",
            "visible": true,
            "kind": { "StraightPolyline": { "points": [[1.0, 1.0], [4.0, 1.0]], "closed": false } },
            "fill_mode": "Hollow",
            "custom_height_mm": null,
            "custom_thickness_mm": null
        }"#;
        let legacy_obj: VectorObject =
            serde_json::from_str(legacy_obj_json).expect("legacy VectorObject deserialize");
        assert!(legacy_obj.windows.is_empty());

        let wall = VectorObject {
            id: 1,
            name: "WindowWall".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: vec![WallWindow::new(201, 0.5, 1.0, 18.0, 16.0)],
            floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let mut base_scene = SceneConfig::empty();
        base_scene.texture.preset = PresetTexture::None;

        // 2. Verify open cutout exists vertically between sill (16mm) and head (34mm) when style=None
        base_scene.wall.window_frame_style = WindowFrameStyle::None;
        let open_win_mesh = build_single_object_mesh(&base_scene, &wall, None);
        assert_watertight_2_manifold(&open_win_mesh, "window_open_cutout");

        let mid_x = 3.0 * 25.4;
        let has_wall_at_mid_window_z = open_win_mesh.vertices.iter().any(|v| {
            v.material_id < 0.5
                && (v.position[0] - mid_x).abs() < 6.0
                && v.position[2] > 18.0
                && v.position[2] < 32.0
        });
        assert!(
            !has_wall_at_mid_window_z,
            "window opening should have no wall geometry between sill and head"
        );
        let has_apron_top = open_win_mesh
            .vertices
            .iter()
            .any(|v| (v.position[0] - mid_x).abs() < 14.0 && (v.position[2] - 16.0).abs() < 0.1);
        let has_header_bot = open_win_mesh
            .vertices
            .iter()
            .any(|v| (v.position[0] - mid_x).abs() < 14.0 && (v.position[2] - 34.0).abs() < 0.1);
        assert!(has_apron_top && has_header_bot, "apron sill and upper header should exist");

        // 3. Combined door + window room, seam-spanning circle, and jagged wall across all styles
        let room_door_and_window = VectorObject {
            id: 2,
            name: "RoomDoorAndWindow".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 5.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(301, 0.125, 1.0)],
            windows: vec![WallWindow::new(302, 0.625, 1.0, 18.0, 16.0)],
            floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let circle_seam_win = VectorObject {
            id: 3,
            name: "CircleSeamWindow".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 32,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: vec![WallWindow::new(303, 0.0, 0.75, 16.0, 16.0)],
            floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        for style in WindowFrameStyle::ALL {
            let mut s = base_scene.clone();
            s.wall.window_frame_style = style;

            let m_wall = build_single_object_mesh(&s, &wall, None);
            assert_watertight_2_manifold(&m_wall, &format!("win_wall_{}", style.short_label()));
            match style {
                WindowFrameStyle::WoodenFrame | WindowFrameStyle::WoodenMullions => {
                    assert!(m_wall.vertices.iter().any(|v| (v.material_id - 2.0).abs() < 0.1));
                }
                WindowFrameStyle::StoneFrame => {
                    assert!(m_wall.vertices.iter().any(|v| (v.material_id - 3.0).abs() < 0.1));
                }
                WindowFrameStyle::DungeonBars => {
                    assert!(m_wall.vertices.iter().any(|v| (v.material_id - 3.0).abs() < 0.1));
                    assert!(m_wall.vertices.iter().any(|v| (v.material_id - 4.0).abs() < 0.1));
                }
                WindowFrameStyle::None => {}
            }

            s.wall.door_frame_style = DoorFrameStyle::StoneColumns;
            s.wall.door_frame_lintel = true;
            let m_room = build_single_object_mesh(&s, &room_door_and_window, None);
            assert_watertight_2_manifold(&m_room, &format!("win_room_{}", style.short_label()));

            let m_circle = build_single_object_mesh(&s, &circle_seam_win, None);
            assert_watertight_2_manifold(&m_circle, &format!("win_circle_{}", style.short_label()));

            let mut j = s.clone();
            j.wall.top_style = TopStyle::Jagged;
            let m_jag = build_single_object_mesh(&j, &wall, None);
            assert_watertight_2_manifold(&m_jag, &format!("win_jagged_{}", style.short_label()));
        }

        // 4. Strong brick relief + grime is suppressed right around the window frame while intact far away
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);
        let mut tex_scene = SceneConfig::empty();
        tex_scene.texture.preset = PresetTexture::StoneBrick;
        tex_scene.texture.relief_depth_mm = 3.0;
        tex_scene.texture.mesh_step_mm = 1.0;
        tex_scene.texture.grime_enabled = true;
        tex_scene.texture.grime_depth_mm = 1.0;
        tex_scene.wall.window_frame_style = WindowFrameStyle::WoodenMullions;
        tex_scene.wall.window_texture_suppression_pct = 100.0;

        let tex_mesh = build_single_object_mesh(&tex_scene, &wall, Some(&hm));
        assert_watertight_2_manifold(&tex_mesh, "window_textured_watertight");
        let half_t = tex_scene.wall.thickness_mm * 0.5;
        let y_mid = 2.0 * 25.4;
        let mut far_max_disp = 0.0_f32;
        for v in &tex_mesh.vertices {
            if v.material_id >= 0.5 {
                continue;
            }
            let x = v.position[0];
            let y = v.position[1];
            let z = v.position[2];
            if (x - mid_x).abs() < 12.0 && z > 15.0 && z < 35.0 && (y - y_mid).abs() >= half_t - 0.1 {
                let d = ((y - y_mid).abs() - half_t).abs();
                assert!(
                    d < 0.04,
                    "wall relief beside framed window should be suppressed at 100% (x={x:.2}, z={z:.2}, d={d:.4})"
                );
            } else if (x - mid_x).abs() > 35.0 && z > 10.0 && z < 40.0 {
                far_max_disp = far_max_disp.max(((y - y_mid).abs() - half_t).abs());
            }
        }
        assert!(far_max_disp > 0.8, "far wall should retain texture relief ({far_max_disp:.4})");

        // Verify 0% default allows texture relief right up to the window edge
        tex_scene.wall.window_texture_suppression_pct = 0.0;
        let tex_mesh_0 = build_single_object_mesh(&tex_scene, &wall, Some(&hm));
        assert_watertight_2_manifold(&tex_mesh_0, "window_textured_0pct_suppression");
        let near_max_disp_0 = tex_mesh_0
            .vertices
            .iter()
            .filter(|v| {
                v.material_id < 0.5
                    && (v.position[0] - mid_x).abs() < 12.5
                    && v.position[2] > 16.5
                    && v.position[2] < 33.5
                    && (v.position[1] - y_mid).abs() >= half_t - 0.1
            })
            .map(|v| ((v.position[1] - y_mid).abs() - half_t).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            near_max_disp_0 > 0.25,
            "at 0% suppression, wall relief should extend near window edge ({near_max_disp_0:.4})"
        );

        // 5. Filled shapes ignore windows
        let filled = VectorObject {
            id: 4,
            name: "FilledIgnoresWindows".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: vec![WallWindow::new(401, 0.5, 1.0, 18.0, 16.0)],
            floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let m_filled = build_single_object_mesh(&tex_scene, &filled, Some(&hm));
        assert_watertight_2_manifold(&m_filled, "filled_ignores_windows");
        assert!(!m_filled.vertices.iter().any(|v| v.material_id >= 1.5));
    }

    #[test]
    fn enclosed_floor_component_texture_grid_and_removal_are_watertight() {
        // 1. Legacy VectorObject JSON without "floor" deserializes to floor: None
        let legacy_json = r#"{
            "id": 10,
            "name": "LegacyRoom",
            "visible": true,
            "kind": { "Rectangle": { "min": [1.0, 1.0], "max": [5.0, 5.0] } },
            "fill_mode": "Hollow",
            "custom_height_mm": null,
            "custom_thickness_mm": null
        }"#;
        let legacy_obj: VectorObject =
            serde_json::from_str(legacy_json).expect("legacy VectorObject deserialize");
        assert!(legacy_obj.floor.is_none());

        let mut base_scene = SceneConfig::empty();
        base_scene.texture.preset = PresetTexture::None;

        let room = VectorObject {
            id: 1,
            name: "FlooredRoom".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 5.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(101, 0.125, 1.0)],
            windows: vec![WallWindow::new(102, 0.625, 1.0, 18.0, 16.0)],
            floor: None, rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        // Hollow walls no longer support attached floor components
        assert!(!room.supports_floor());
        assert!(!room.has_floor());
        let mut room_with_legacy_floor = room.clone();
        room_with_legacy_floor.floor = Some(FloorConfig::default());
        assert!(!room_with_legacy_floor.supports_floor());
        assert!(!room_with_legacy_floor.has_floor());
        let legacy_attached_mesh = build_single_object_mesh(&base_scene, &room_with_legacy_floor, None);
        assert_watertight_2_manifold(&legacy_attached_mesh, "hollow_ignores_legacy_attached_floor");
        assert!(
            !legacy_attached_mesh.vertices.iter().any(|v| v.material_id >= 4.5),
            "Hollow walls must not emit attached floor geometry even if legacy floor JSON is present"
        );

        let no_floor_mesh = build_single_object_mesh(&base_scene, &room, None);
        assert_watertight_2_manifold(&no_floor_mesh, "room_without_floor");
        assert!(!no_floor_mesh.vertices.iter().any(|v| v.material_id >= 4.5));

        // 2. Test standalone FillMode::Floor objects across all FloorTexture variants with 1" engraved grid enabled
        let mut floor_obj = room.clone();
        floor_obj.id = 10;
        floor_obj.name = "StandaloneFloor".into();
        floor_obj.fill_mode = FillMode::Floor;
        floor_obj.doors.clear();
        floor_obj.windows.clear();
        assert!(floor_obj.supports_floor());
        assert!(floor_obj.has_floor());

        for ft in FloorTexture::ALL {
            let mut fc = FloorConfig::default();
            fc.texture = ft;
            fc.show_grid = true;
            floor_obj.floor = Some(fc.clone());

            let m = build_single_object_mesh(&base_scene, &floor_obj, None);
            assert_watertight_2_manifold(&m, &format!("standalone_floor_{:?}", ft));
            assert!(m.triangle_count() > 0, "{:?} should add floor geometry", ft);

            let expected_mat = match ft {
                FloorTexture::WoodPlanks => 6.0_f32,
                _ => 5.0_f32,
            };
            assert!(
                m.vertices
                    .iter()
                    .any(|v| (v.material_id - expected_mat).abs() < 0.1),
                "{:?} should emit floor material_id {}",
                ft,
                expected_mat
            );
            assert!(
                m.vertices
                    .iter()
                    .any(|v| (v.material_id - expected_mat).abs() < 0.1 && v.position[2].abs() < 0.01),
                "{:?} floor bottom should rest flush on Z = 0",
                ft
            );

            // Check 1" (25.4mm) engraved grid grooves at interior line x = 2.0" = 50.8mm vs tile center (2.5" = 63.5mm)
            let on_grid_z = m
                .vertices
                .iter()
                .filter(|v| {
                    (v.material_id - expected_mat).abs() < 0.1
                        && v.position[2] > 1.0
                        && (v.position[0] - 50.8).abs() < 0.35
                        && (v.position[1] - 63.5).abs() < 6.0
                })
                .map(|v| v.position[2])
                .fold(f32::MAX, f32::min);
            let center_z = m
                .vertices
                .iter()
                .filter(|v| {
                    (v.material_id - expected_mat).abs() < 0.1
                        && v.position[2] > 1.0
                        && (v.position[0] - 63.5).abs() < 2.0
                        && (v.position[1] - 63.5).abs() < 2.0
                })
                .map(|v| v.position[2])
                .fold(f32::MIN, f32::max);
            assert!(
                center_z - on_grid_z > 0.35,
                "{:?}: 1\" grid groove should sit measurably below tile center (center={center_z:.3}, grid={on_grid_z:.3})",
                ft
            );
        }

        // 3. Standalone circular floor is watertight
        let circular_floor = VectorObject {
            id: 2,
            name: "CircularFloor".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 32,
            },
            fill_mode: FillMode::Floor,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: Some(FloorConfig::default()),
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let circle_mesh = build_single_object_mesh(&base_scene, &circular_floor, None);
        assert_watertight_2_manifold(&circle_mesh, "standalone_circle_floor");

        // 4. Hollow circle ignores attached floor
        let mut hollow_circle = circular_floor;
        hollow_circle.fill_mode = FillMode::Hollow;
        assert!(!hollow_circle.supports_floor());
        let hollow_circle_mesh = build_single_object_mesh(&base_scene, &hollow_circle, None);
        assert_watertight_2_manifold(&hollow_circle_mesh, "hollow_circle_ignores_floor");
        assert!(!hollow_circle_mesh.vertices.iter().any(|v| v.material_id >= 4.5));

        // 5. Filled shape ignores floor component cleanly
        let mut filled_rect = room;
        filled_rect.id = 3;
        filled_rect.fill_mode = FillMode::Filled;
        filled_rect.floor = Some(FloorConfig::default());
        assert!(!filled_rect.supports_floor());
        let m_filled = build_single_object_mesh(&base_scene, &filled_rect, None);
        assert_watertight_2_manifold(&m_filled, "filled_ignores_floor");
        assert!(!m_filled.vertices.iter().any(|v| v.material_id >= 4.5));
    }

    #[test]
    fn rock_clusters_are_watertight_and_yield_priority_to_walls() {
        // 1. Legacy VectorObject JSON without "rocks" deserializes cleanly with defaults
        let legacy_json = r#"{
            "id": 10,
            "name": "LegacyShape",
            "visible": true,
            "kind": { "Rectangle": { "min": [1.0, 1.0], "max": [4.0, 4.0] } },
            "fill_mode": "Hollow",
            "custom_height_mm": null,
            "custom_thickness_mm": null
        }"#;
        let legacy_obj: VectorObject =
            serde_json::from_str(legacy_json).expect("legacy VectorObject deserialize");
        assert!(legacy_obj.rocks.density > 0.0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::None;

        // 2. Standalone Rock Clusters across Rectangle, Circle, and Freehand shapes are watertight,
        //    rest flat on Z=0, emit material_id == 7.0, and respond to seed changes
        let rocks_rect = VectorObject {
            id: 1,
            name: "BoulderPile".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 5.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Rocks,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert!(rocks_rect.is_rocks());
        assert!(!rocks_rect.supports_doors());
        assert!(!rocks_rect.supports_floor());

        let m_rect = build_single_object_mesh(&scene, &rocks_rect, None);
        assert_watertight_2_manifold(&m_rect, "rocks_rect_watertight");
        assert!(
            m_rect.triangle_count() > 800,
            "cleaved rock cluster should emit rich geometric detail, got {} tris",
            m_rect.triangle_count()
        );
        let distinct_rock_normals: std::collections::HashSet<(i32, i32, i32)> = m_rect
            .vertices
            .iter()
            .filter(|v| (v.material_id - 7.0).abs() < 0.1 && v.normal[2] > -0.95)
            .map(|v| {
                (
                    (v.normal[0] * 20.0).round() as i32,
                    (v.normal[1] * 20.0).round() as i32,
                    (v.normal[2] * 20.0).round() as i32,
                )
            })
            .collect();
        assert!(
            distinct_rock_normals.len() > 24,
            "cleaved rock clusters should have varied facet orientations, got {}",
            distinct_rock_normals.len()
        );
        assert!(m_rect.vertices.iter().any(|v| (v.material_id - 7.0).abs() < 0.1));
        assert!(m_rect
            .vertices
            .iter()
            .any(|v| (v.material_id - 7.0).abs() < 0.1 && v.position[2].abs() < 0.001));

        let mut rocks_rect_seed2 = rocks_rect.clone();
        rocks_rect_seed2.rocks.seed = 9876;
        let m_rect2 = build_single_object_mesh(&scene, &rocks_rect_seed2, None);
        assert_watertight_2_manifold(&m_rect2, "rocks_rect_seed2_watertight");
        let diff_exists = m_rect.vertices.len() != m_rect2.vertices.len()
            || m_rect
                .vertices
                .iter()
                .zip(m_rect2.vertices.iter())
                .any(|(a, b)| (a.position[0] - b.position[0]).abs() > 0.1);
        assert!(diff_exists, "changing rocks.seed should change generated rock cluster");

        let rocks_circle = VectorObject {
            id: 2,
            name: "RockCircle".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 24,
            },
            fill_mode: FillMode::Rocks,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &rocks_circle, None),
            "rocks_circle_watertight",
        );

        let rocks_freehand = VectorObject {
            id: 3,
            name: "RockFreehand".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::FreehandSquiggle {
                points: vec![[1.0, 1.0], [3.5, 1.2], [4.0, 3.5], [1.2, 3.2]],
                closed: true,
                smooth_passes: 2,
                snap_points: false,
            },
            fill_mode: FillMode::Rocks,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &rocks_freehand, None),
            "rocks_freehand_watertight",
        );

        // 3. Wall priority: a straight wall bisecting the Rocks rectangle suppresses all overlapping rocks
        let bisecting_wall = VectorObject {
            id: 4,
            name: "BisectingWall".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[0.5, 3.0], [5.5, 3.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let mut wall_scene = scene.clone();
        wall_scene.objects = vec![rocks_rect.clone(), bisecting_wall.clone()];
        let scene_mesh = build_scene_mesh(&wall_scene, None);
        assert_watertight_2_manifold(&scene_mesh, "rocks_with_bisecting_wall");

        let wall_fps = build_shape_footprints(&bisecting_wall, &wall_scene.grid, &wall_scene.wall);
        let wall_y_mid = 3.0 * 25.4;
        let mut has_rock_below = false;
        let mut has_rock_above = false;
        for v in &scene_mesh.vertices {
            if (v.material_id - 7.0).abs() < 0.1 {
                let p2 = Vec2::new(v.position[0], v.position[1]);
                for fp in &wall_fps {
                    assert!(
                        !point_in_footprint(p2, fp),
                        "rock vertex ({:.2}, {:.2}) must not penetrate bisecting wall footprint",
                        p2.x,
                        p2.y
                    );
                }
                if p2.y < wall_y_mid - 6.0 {
                    has_rock_below = true;
                } else if p2.y > wall_y_mid + 6.0 {
                    has_rock_above = true;
                }
            }
        }
        assert!(has_rock_below && has_rock_above, "rocks should populate both sides of the wall");

        // 4. Hollow room overlapping Rocks circle suppresses rocks overlapping its perimeter wall
        let hollow_room = VectorObject {
            id: 5,
            name: "HollowRoom".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let mut room_scene = scene.clone();
        room_scene.objects = vec![rocks_circle.clone(), hollow_room.clone()];
        let room_mesh = build_scene_mesh(&room_scene, None);
        assert_watertight_2_manifold(&room_mesh, "hollow_room_and_overlapping_rocks");
        let room_fps = build_shape_footprints(&hollow_room, &room_scene.grid, &room_scene.wall);
        for v in &room_mesh.vertices {
            if (v.material_id - 7.0).abs() < 0.1 {
                let p2 = Vec2::new(v.position[0], v.position[1]);
                for fp in &room_fps {
                    assert!(
                        !point_in_footprint(p2, fp),
                        "rock vertex ({:.2}, {:.2}) must not penetrate hollow room wall",
                        p2.x,
                        p2.y
                    );
                }
            }
        }

        // 5. Rocks completely covered by a Filled shape emit zero rock vertices
        let filled_cover = VectorObject {
            id: 6,
            name: "FilledCover".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [0.5, 0.5],
                max: [6.0, 6.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let mut covered_scene = scene;
        covered_scene.objects = vec![rocks_rect, filled_cover];
        let covered_mesh = build_scene_mesh(&covered_scene, None);
        assert_watertight_2_manifold(&covered_mesh, "rocks_fully_covered_by_filled");
        assert!(
            !covered_mesh.vertices.iter().any(|v| (v.material_id - 7.0).abs() < 0.1),
            "rocks completely inside a Filled shape should be fully suppressed"
        );
    }

    #[test]
    fn window_shapes_pointed_arch_round_arch_and_triangular_are_watertight() {
        let legacy_win_json = r#"{
            "id": 42,
            "t": 0.5,
            "width_squares": 1.0,
            "height_mm": 18.0,
            "sill_height_mm": 16.0
        }"#;
        let legacy_win: WallWindow =
            serde_json::from_str(legacy_win_json).expect("legacy WallWindow deserialize");
        assert_eq!(legacy_win.custom_shape, None);

        let wall = VectorObject {
            id: 1,
            name: "ShapeWall".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: vec![WallWindow::new(501, 0.5, 1.0, 18.0, 16.0)],
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let room_door_and_window = VectorObject {
            id: 2,
            name: "ShapeRoom".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 5.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new(601, 0.125, 1.0)],
            windows: vec![WallWindow::new(602, 0.625, 1.0, 18.0, 16.0)],
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let circle_seam_win = VectorObject {
            id: 3,
            name: "ShapeCircleSeam".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 32,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: vec![WallWindow::new(701, 0.0, 0.75, 16.0, 16.0)],
            floor: None,
            rocks: RocksConfig::default(), roof: RoofConfig::default(), columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut base_scene = SceneConfig::empty();
        base_scene.texture.preset = PresetTexture::None;

        let mid_x = 3.0 * 25.4;
        let mut open_tri_counts = Vec::new();

        for shape in WindowShape::ALL {
            let mut open_scene = base_scene.clone();
            open_scene.wall.window_frame_style = WindowFrameStyle::None;
            open_scene.wall.window_shape = shape;
            let m_open = build_single_object_mesh(&open_scene, &wall, None);
            assert_watertight_2_manifold(&m_open, &format!("win_open_{}", shape.short_label()));
            open_tri_counts.push((shape, m_open.triangle_count()));

            // Center lower opening stays clear of wall geometry for all shapes
            let center_blocked = m_open.vertices.iter().any(|v| {
                v.material_id < 0.5
                    && (v.position[0] - mid_x).abs() < 3.0
                    && v.position[2] > 18.0
                    && v.position[2] < 22.0
            });
            assert!(
                !center_blocked,
                "{:?}: lower center cutout should remain open",
                shape
            );

            // Upper corner spandrel exists for non-square shapes and is absent for Square
            let has_upper_corner_spandrel = m_open.vertices.iter().any(|v| {
                v.material_id < 0.5
                    && (v.position[0] - mid_x).abs() > 5.0
                    && v.position[2] >= 19.0
                    && v.position[2] <= 33.5
            });
            if shape == WindowShape::Square {
                assert!(
                    !has_upper_corner_spandrel,
                    "Square window should have no spandrel inside upper corners"
                );
            } else {
                assert!(
                    has_upper_corner_spandrel,
                    "{:?} window should emit upper corner spandrel wall geometry",
                    shape
                );
            }

            for style in WindowFrameStyle::ALL {
                let mut s = base_scene.clone();
                s.wall.window_shape = shape;
                s.wall.window_frame_style = style;

                let m_wall = build_single_object_mesh(&s, &wall, None);
                assert_watertight_2_manifold(
                    &m_wall,
                    &format!("win_shape_{}_{}", shape.short_label(), style.short_label()),
                );

                s.wall.door_frame_style = DoorFrameStyle::StoneColumns;
                s.wall.door_frame_lintel = true;
                let m_room = build_single_object_mesh(&s, &room_door_and_window, None);
                assert_watertight_2_manifold(
                    &m_room,
                    &format!("win_room_shape_{}_{}", shape.short_label(), style.short_label()),
                );

                let m_circle = build_single_object_mesh(&s, &circle_seam_win, None);
                assert_watertight_2_manifold(
                    &m_circle,
                    &format!("win_circle_shape_{}_{}", shape.short_label(), style.short_label()),
                );

                let mut j = s.clone();
                j.wall.top_style = TopStyle::Jagged;
                let m_jag = build_single_object_mesh(&j, &wall, None);
                assert_watertight_2_manifold(
                    &m_jag,
                    &format!("win_jagged_shape_{}_{}", shape.short_label(), style.short_label()),
                );
            }

            let mut tex_s = SceneConfig::empty();
            tex_s.texture.preset = PresetTexture::StoneBrick;
            tex_s.texture.relief_depth_mm = 2.4;
            tex_s.texture.mesh_step_mm = 1.2;
            tex_s.texture.grime_enabled = true;
            tex_s.texture.grime_depth_mm = 0.8;
            tex_s.wall.window_shape = shape;
            tex_s.wall.window_frame_style = WindowFrameStyle::StoneFrame;
            let m_tex = build_single_object_mesh(&tex_s, &wall, Some(&hm));
            assert_watertight_2_manifold(&m_tex, &format!("win_tex_shape_{}", shape.short_label()));
        }

        // Verify per-shape open spandrel geometry differs across Square / Arches / Triangular
        assert!(open_tri_counts[0].1 < open_tri_counts[3].1);
        assert!(open_tri_counts[3].1 < open_tri_counts[1].1);

        // Verify per-window custom_shape override produces distinct geometry from Square default
        let mut custom_wall = wall;
        custom_wall.windows[0].custom_shape = Some(WindowShape::Triangular);
        let mut def_scene = base_scene;
        def_scene.wall.window_frame_style = WindowFrameStyle::WoodenFrame;
        def_scene.wall.window_shape = WindowShape::Square;
        let m_custom = build_single_object_mesh(&def_scene, &custom_wall, None);
        assert_watertight_2_manifold(&m_custom, "win_custom_shape_override");
        let has_triangular_corner = m_custom.vertices.iter().any(|v| {
            v.material_id < 0.5
                && (v.position[0] - mid_x).abs() > 5.0
                && v.position[2] >= 19.0
                && v.position[2] <= 33.5
        });
        assert!(has_triangular_corner, "per-window custom_shape override should take effect");
    }

    #[test]
    fn build_plate_presets_and_legacy_integer_grid_deserialize() {
        let legacy_grid_json = r#"{
            "width_squares": 8,
            "height_squares": 8,
            "square_size_in": 1.0,
            "snap_increment": 0.25
        }"#;
        let mut grid: GridConfig =
            serde_json::from_str(legacy_grid_json).expect("legacy integer GridConfig deserialize");
        assert!((grid.width_squares - 8.0).abs() < 1e-4);
        assert!((grid.height_squares - 8.0).abs() < 1e-4);
        assert_eq!(
            BuildPlatePreset::detect(&grid),
            Some(BuildPlatePreset::Default8x8)
        );

        for preset in BuildPlatePreset::ALL {
            grid.apply_build_plate(preset);
            let (exp_w, exp_h) = preset.size_mm();
            assert!(
                (grid.width_mm() - exp_w).abs() < 0.05
                    && (grid.height_mm() - exp_h).abs() < 0.05,
                "{preset:?}: expected {exp_w}x{exp_h} mm, got {:.2}x{:.2}",
                grid.width_mm(),
                grid.height_mm()
            );
            assert_eq!(
                BuildPlatePreset::detect(&grid),
                Some(preset),
                "{preset:?} should round-trip through detect"
            );
            assert!(!preset.label().is_empty() && !preset.short_label().is_empty());
        }

        // Verify key popular printers have expected bed sizes
        assert_eq!(BuildPlatePreset::PrusaMk4s.size_mm(), (250.0, 210.0));
        assert_eq!(BuildPlatePreset::BambuP1s.size_mm(), (256.0, 256.0));
        assert_eq!(BuildPlatePreset::BambuH2c.size_mm(), (330.0, 320.0));

        // Non-preset custom dimensions should return None
        grid.width_squares = 11.25;
        grid.height_squares = 7.5;
        assert_eq!(BuildPlatePreset::detect(&grid), None);
    }

    #[test]
    fn embedded_default_demo_layout_loads_and_is_watertight() {
        let demo = SceneConfig::demo_scene();
        assert!((demo.grid.width_squares - 9.75).abs() < 1e-4);
        assert!((demo.grid.height_squares - 8.25).abs() < 1e-4);
        assert_eq!(demo.texture.preset, PresetTexture::WoodPlanks);
        let names: Vec<&str> = demo.objects.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "Guard Room",
                "Guard Room Floor",
                "Stone Pillar",
                "Wall Line 3",
                "Freehand Wall 4",
                "7-Gon 6"
            ]
        );

        let hm = Heightmap::from_preset(demo.texture.preset);
        let mesh = build_scene_mesh(&demo, hm.as_ref());
        assert_watertight_2_manifold(&mesh, "embedded_default_demo_layout");
        for obj in &demo.objects {
            let expected_id = obj.id as f32;
            assert!(
                mesh.vertices
                    .iter()
                    .any(|v| (v.object_id - expected_id).abs() < 0.1),
                "demo object '{}' should contribute vertices",
                obj.name
            );
        }
    }

    #[test]
    fn ray_picking_selects_individual_3d_objects_and_misses_empty_space() {
        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::None;
        let id_a = scene.add_object(
            "Wall A".into(),
            ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [3.0, 2.0]],
                closed: false,
            },
            FillMode::Hollow,
        );
        let id_b = scene.add_object(
            "Pillar B".into(),
            ShapeKind::Circle {
                center: [6.0, 6.0],
                radius: 0.75,
                segments: 24,
            },
            FillMode::Filled,
        );

        let mesh = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&mesh, "ray_pick_scene");

        let cam = OrbitCamera::for_grid(
            scene.grid.width_mm(),
            scene.grid.height_mm(),
            scene.wall.height_mm,
        );
        let aspect = 1.6_f32;
        let vp = cam.projection_matrix(aspect) * cam.view_matrix();

        for (target_id, world_pt) in [
            (id_a, glam::Vec3::new(2.0 * 25.4, 2.0 * 25.4, 25.0)),
            (id_b, glam::Vec3::new(6.0 * 25.4, 6.0 * 25.4, 25.0)),
        ] {
            let clip = vp * world_pt.extend(1.0);
            assert!(clip.w > 0.0);
            let ndc = clip.truncate() / clip.w;
            let (origin, dir) = cam.ndc_ray(ndc.x, ndc.y, aspect);
            assert_eq!(
                pick_object_id(&mesh, origin, dir),
                Some(target_id),
                "ray through object {target_id} center should hit that exact object"
            );
        }

        // Far outside corner of the grid/sky should return None
        let (sky_origin, sky_dir) = cam.ndc_ray(0.98, 0.98, aspect);
        assert_eq!(pick_object_id(&mesh, sky_origin, sky_dir), None);
    }

    #[test]
    fn per_object_overrides_and_global_override_locks_work_watertight() {
        let mut scene = SceneConfig::empty();
        scene.wall.thickness_mm = 6.0;
        scene.wall.height_mm = 40.0;
        scene.wall.top_style = TopStyle::Flat;
        scene.wall.door_frame_style = DoorFrameStyle::None;
        scene.wall.window_frame_style = WindowFrameStyle::None;
        scene.wall.window_shape = WindowShape::Square;
        scene.texture.preset = PresetTexture::None;
        scene.texture.mesh_step_mm = 1.5;
        scene.texture.grime_enabled = false;

        let id_a = scene.add_object(
            "Global Wall A".into(),
            ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.5], [5.0, 1.5]],
                closed: false,
            },
            FillMode::Hollow,
        );
        let id_b = scene.add_object(
            "Custom Wall B".into(),
            ShapeKind::StraightPolyline {
                points: vec![[1.0, 5.5], [5.0, 5.5]],
                closed: false,
            },
            FillMode::Hollow,
        );

        for obj in &mut scene.objects {
            obj.doors.push(WallDoor::new(900 + obj.id, 0.25, 0.75));
            obj.windows
                .push(WallWindow::new(950 + obj.id, 0.75, 0.75, 16.0, 12.0));
        }

        // Customize Wall B across every override category
        {
            let wall_b = scene.objects.iter_mut().find(|o| o.id == id_b).unwrap();
            wall_b.custom_thickness_mm = Some(12.0);
            wall_b.custom_height_mm = Some(70.0);
            wall_b.custom_top_style = Some(TopStyle::Jagged);
            wall_b.overrides = ObjectOverrides {
                top_params: Some(TopParamsOverride {
                    jagged_amplitude_mm: 9.0,
                    jagged_frequency: 1.4,
                    castellation_height_mm: 7.0,
                    castellation_tooth_mm: 8.0,
                    castellation_gap_mm: 6.0,
                    railing_height_mm: 12.0,
                    railing_slat_width_mm: 2.2,
                    railing_slat_gap_mm: 4.5,
                    railing_rail_height_mm: 2.4,
                    railing_material: RailingMaterial::Wood,
                    dome_height_mm: 12.0,
                    dome_roundness: 0.5,
                }),
                relief: Some(SurfaceReliefOverride {
                    preset: PresetTexture::Cobblestone,
                    relief_depth_mm: 2.0,
                    tile_size_in: 1.0,
                    invert: false,
                    contrast: 1.0,
                    blur_passes: 0,
                    texture_top: false,
                }),
                grime: Some(GrimeOverride {
                    enabled: true,
                    depth_mm: 1.0,
                    scale_mm: 14.0,
                    roughness: 0.6,
                    wear: 0.4,
                    base_buildup: 0.5,
                    seed: 77,
                }),
                doors: Some(DoorSettingsOverride {
                    frame_style: DoorFrameStyle::StoneColumns,
                    lintel: true,
                }),
                windows: Some(WindowSettingsOverride {
                    frame_style: WindowFrameStyle::StoneFrame,
                    shape: WindowShape::PointedArch,
                    texture_suppression_pct: 0.0,
                }),
            };
        }

        let mesh_custom = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&mesh_custom, "per_object_custom_scene");

        let max_z_for = |mesh: &WallMesh, id: u64| -> f32 {
            let fid = id as f32;
            mesh.vertices
                .iter()
                .filter(|v| (v.object_id - fid).abs() < 0.1)
                .map(|v| v.position[2])
                .fold(0.0_f32, f32::max)
        };
        let has_mat = |mesh: &WallMesh, id: u64, mat: f32| -> bool {
            let fid = id as f32;
            mesh.vertices
                .iter()
                .any(|v| (v.object_id - fid).abs() < 0.1 && (v.material_id - mat).abs() < 0.1)
        };
        let tri_count_for = |mesh: &WallMesh, id: u64| -> usize {
            let fid = id as f32;
            mesh.indices
                .chunks_exact(3)
                .filter(|t| (mesh.vertices[t[0] as usize].object_id - fid).abs() < 0.1)
                .count()
        };

        let za = max_z_for(&mesh_custom, id_a);
        let zb = max_z_for(&mesh_custom, id_b);
        assert!((za - 40.0).abs() < 0.2, "Wall A should use global height 40, got {za}");
        assert!(zb > 62.0, "Wall B should use overridden ~70mm height + jagged, got {zb}");
        assert!(!has_mat(&mesh_custom, id_a, 3.0), "Wall A has no stone frames");
        assert!(has_mat(&mesh_custom, id_b, 3.0), "Wall B has stone door/window frames");
        assert!(
            tri_count_for(&mesh_custom, id_b) > tri_count_for(&mesh_custom, id_a) * 4,
            "Wall B textured+grime+jagged+arched should have far more triangles than plain Wall A"
        );

        // Now turn ON all global override locks and confirm Wall B matches Wall A's global behavior
        scene.global_overrides = GlobalOverrides {
            thickness: true,
            height: true,
            top_style: true,
            relief: true,
            grime: true,
            doors: true,
            windows: true,
        };
        let mesh_locked = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&mesh_locked, "per_object_globally_locked");

        let zb_locked = max_z_for(&mesh_locked, id_b);
        assert!(
            (zb_locked - 40.0).abs() < 0.2,
            "With global locks on, Wall B should match global 40mm height, got {zb_locked}"
        );
        assert!(
            !has_mat(&mesh_locked, id_b, 3.0),
            "With global door/window lock on, Wall B should drop its stone frames"
        );
        assert_eq!(
            tri_count_for(&mesh_locked, id_a),
            tri_count_for(&mesh_locked, id_b),
            "With all global locks on, symmetric Wall A and Wall B should emit matching triangle counts"
        );
    }

    #[test]
    fn multi_story_floors_stacking_extrusion_and_rock_priority_are_watertight() {
        let legacy_scene_json = serde_json::to_string(&SceneConfig::empty()).unwrap();
        let legacy_stripped: serde_json::Value = serde_json::from_str(&legacy_scene_json).unwrap();
        assert!(legacy_stripped.get("floors").is_some());

        let legacy_minimal = r#"{
            "grid": { "width_squares": 8, "height_squares": 8, "square_size_in": 1.0, "snap_increment": 0.25 },
            "wall": { "thickness_mm": 6.35, "height_mm": 50.8 },
            "texture": {
                "preset": "None",
                "custom_name": null,
                "relief_depth_mm": 0.0,
                "tile_size_in": 1.0,
                "invert": false,
                "contrast": 1.0,
                "blur_passes": 0,
                "texture_top": false,
                "mesh_step_mm": 0.6
            },
            "objects": [{
                "id": 1,
                "name": "Legacy",
                "visible": true,
                "kind": { "Rectangle": { "min": [1.0, 1.0], "max": [3.0, 3.0] } },
                "fill_mode": "Hollow",
                "custom_height_mm": null,
                "custom_thickness_mm": null
            }],
            "next_id": 2,
            "wall_color": [0.5, 0.5, 0.5],
            "top_color": [0.4, 0.4, 0.4]
        }"#;
        let leg: SceneConfig =
            serde_json::from_str(legacy_minimal).expect("legacy scene without floors");
        assert!(!leg.floors.enabled);
        assert_eq!(leg.floors.count, 1);
        assert_eq!(leg.floors.active_floor, 0);
        assert!((leg.floors.lower_floor_opacity - 0.25).abs() < 1e-4);
        assert_eq!(leg.objects[0].floor_level, 0);

        // Multi-story 2-floor scene
        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::None;
        scene.wall.height_mm = 50.8;
        scene.global_overrides.height = false;

        // Floor 1 room + Floor 1 tall watchtower reaching into Floor 2
        scene.floors.enabled = false;
        let room_f1_id = scene.add_object(
            "Room F1".into(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [3.5, 3.5],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );
        let tower_f1_id = scene.add_object(
            "Tall Tower F1".into(),
            ShapeKind::Circle {
                center: [5.5, 2.5],
                radius: 0.75,
                segments: 24,
            },
            FillMode::Filled,
        );
        scene
            .objects
            .iter_mut()
            .find(|o| o.id == tower_f1_id)
            .unwrap()
            .custom_height_mm = Some(95.0);

        // Enable Floor 2 and add an identically stacked room + overlapping Floor 2 rocks
        scene.floors.enabled = true;
        scene.floors.count = 2;
        scene.floors.active_floor = 1;
        let room_f2_id = scene.add_object(
            "Room F2".into(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [3.5, 3.5],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );
        let rocks_f2_id = scene.add_object(
            "Rubble F2".into(),
            ShapeKind::Rectangle {
                min: [4.25, 1.25],
                max: [6.75, 3.75],
                rotation_rad: 0.0,
            },
            FillMode::Rocks,
        );

        assert_eq!(
            scene.objects.iter().find(|o| o.id == room_f2_id).unwrap().floor_level,
            1
        );
        let room_f1 = scene.objects.iter().find(|o| o.id == room_f1_id).unwrap();
        let tower_f1 = scene.objects.iter().find(|o| o.id == tower_f1_id).unwrap();
        assert!(!scene.object_reaches_floor(room_f1, 1));
        assert!(scene.object_reaches_floor(tower_f1, 1));

        let mesh = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&mesh, "multi_story_2_floors");

        let base_f2 = scene.floor_base_z_mm(1);
        let mut f2_min_z = f32::MAX;
        let mut f2_max_z = f32::MIN;
        for v in &mesh.vertices {
            if (v.object_id - room_f2_id as f32).abs() < 0.1 {
                f2_min_z = f2_min_z.min(v.position[2]);
                f2_max_z = f2_max_z.max(v.position[2]);
            }
        }
        assert!(
            (f2_min_z - base_f2).abs() < 0.05 && (f2_max_z - (base_f2 + 50.8)).abs() < 0.05,
            "Floor 2 room Z should span [{base_f2}, {}], got [{f2_min_z}, {f2_max_z}]",
            base_f2 + 50.8
        );

        let tower_max_z = mesh
            .vertices
            .iter()
            .filter(|v| (v.object_id - tower_f1_id as f32).abs() < 0.1)
            .map(|v| v.position[2])
            .fold(0.0_f32, f32::max);
        assert!(
            (tower_max_z - 95.0).abs() < 0.05,
            "Tall Floor 1 tower should extrude to 95mm, got {tower_max_z}"
        );

        // Floor 2 rocks should yield priority to the extruded Floor 1 watchtower
        let tower_c = glam::Vec2::new(5.5 * 25.4, 2.5 * 25.4);
        let rocks_inside_tower = mesh.vertices.iter().any(|v| {
            (v.object_id - rocks_f2_id as f32).abs() < 0.1
                && glam::Vec2::new(v.position[0], v.position[1]).distance(tower_c)
                    < (0.75 * 25.4 - 0.1)
        });
        assert!(
            !rocks_inside_tower,
            "Floor 2 rocks should be suppressed inside extruded Floor 1 watchtower"
        );
        assert!(
            mesh.vertices
                .iter()
                .any(|v| (v.object_id - rocks_f2_id as f32).abs() < 0.1 && v.position[2] >= base_f2 - 0.01),
            "Floor 2 rocks outside watchtower should sit on Floor 2 elevation"
        );

        // Turning floors off excludes Floor 2 objects cleanly
        scene.floors.enabled = false;
        let single_mesh = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&single_mesh, "multi_story_disabled");
        assert!(
            !single_mesh
                .vertices
                .iter()
                .any(|v| (v.object_id - room_f2_id as f32).abs() < 0.1),
            "Disabling floors should hide Floor 2 geometry"
        );
    }

    #[test]
    fn roof_mode_all_shapes_styles_textures_and_stone_struts_are_watertight() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.0;
        scene.texture.mesh_step_mm = 2.0;

        // 1. Legacy VectorObject JSON without roof/columns deserializes cleanly
        let legacy_json = r#"{
            "id": 99,
            "name": "LegacyWall",
            "visible": true,
            "kind": { "Rectangle": { "min": [1.0, 1.0], "max": [3.0, 3.0] } },
            "fill_mode": "Hollow"
        }"#;
        let legacy_obj: VectorObject = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy_obj.roof.rect_style, RectRoofStyle::Pyramidal);
        assert!(legacy_obj.columns.is_empty());

        // 2. Circle roof across all textures + stone struts on/off
        for rt in RoofTexture::ALL {
            for struts in [false, true] {
                let mut circle_roof = VectorObject {
                    id: 1,
                    name: "TowerRoof".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Circle {
                        center: [4.0, 4.0],
                        radius: 1.5,
                        segments: 24,
                    },
                    fill_mode: FillMode::Roof,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None,
                    overrides: ObjectOverrides::default(),
                    doors: Vec::new(),
                    windows: Vec::new(),
                    floor: None,
                    rocks: RocksConfig::default(),
                    roof: RoofConfig::default(),
                    columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                };
                circle_roof.roof.texture = rt;
                circle_roof.roof.roof_height_mm = 26.0;
                circle_roof.roof.eave_height_mm = 3.0;
                circle_roof.roof.stone_struts = struts;
                circle_roof.roof.circle_strut_count = 8;

                let m = build_single_object_mesh(&scene, &circle_roof, Some(&hm));
                assert_watertight_2_manifold(
                    &m,
                    &format!("circle_roof_{}_{}", rt.label(), struts),
                );
                let expected_mat = match rt {
                    RoofTexture::Shingles => 8.0_f32,
                    RoofTexture::Stone => 9.0_f32,
                    RoofTexture::Wood => 10.0_f32,
                };
                assert!(
                    m.vertices.iter().any(|v| (v.material_id - expected_mat).abs() < 0.1),
                    "Expected roof material {expected_mat}"
                );
                let max_z = m.vertices.iter().map(|v| v.position[2]).fold(0.0_f32, f32::max);
                assert!(max_z >= 28.5, "Circle roof apex should reach ~29mm, got {max_z}");
                if struts {
                    assert!(
                        m.vertices.iter().any(|v| (v.material_id - 3.0).abs() < 0.1),
                        "Circle roof stone struts should emit stone accent vertices"
                    );
                }
            }
        }

        // 3. Regular & concave L-shaped Polygon roofs with stone struts
        let reg_poly = VectorObject {
            id: 2,
            name: "HexRoof".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Polygon {
                points: vec![],
                holes: Vec::new(),
                regular_info: Some(RegularPolyInfo {
                    center: [4.0, 4.0],
                    radius: 1.5,
                    sides: 6,
                    rotation_rad: 0.0,
                }),
            },
            fill_mode: FillMode::Roof,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig {
                stone_struts: true,
                texture: RoofTexture::Stone,
                ..RoofConfig::default()
            },
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert_watertight_2_manifold(&build_single_object_mesh(&scene, &reg_poly, Some(&hm)), "hex_roof");

        let concave_poly = VectorObject {
            id: 3,
            name: "ConcaveRoof".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Polygon {
                points: vec![
                    [1.0, 1.0],
                    [5.0, 1.0],
                    [5.0, 2.5],
                    [2.5, 2.5],
                    [2.5, 5.0],
                    [1.0, 5.0],
                ],
                holes: Vec::new(),
                regular_info: None,
            },
            fill_mode: FillMode::Roof,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig {
                stone_struts: true,
                texture: RoofTexture::Shingles,
                ..RoofConfig::default()
            },
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &concave_poly, Some(&hm)),
            "concave_polygon_roof",
        );

        // 4. Rectangle roof across all 4 styles & orientations with textured walls rising into gables
        for style in RectRoofStyle::ALL {
            for ori in 0..4u8 {
                let mut rect_roof = VectorObject {
                    id: 4,
                    name: "RectRoof".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Rectangle {
                        min: [1.0, 1.0],
                        max: [5.0, 4.0],
                        rotation_rad: 0.0,
                    },
                    fill_mode: FillMode::Roof,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None,
                    overrides: ObjectOverrides::default(),
                    doors: Vec::new(),
                    windows: Vec::new(),
                    floor: None,
                    rocks: RocksConfig::default(),
                    roof: RoofConfig {
                        rect_style: style,
                        orientation: ori,
                        texture: RoofTexture::Shingles,
                        roof_height_mm: 28.0,
                        eave_height_mm: 3.0,
                        stone_struts: true,
                        ..RoofConfig::default()
                    },
                    columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
                };
                let m = build_single_object_mesh(&scene, &rect_roof, Some(&hm));
                assert_watertight_2_manifold(
                    &m,
                    &format!("rect_roof_{}_ori{ori}", style.label()),
                );

                // Vertical flat faces extend all the way up to the roof ridge on Gable/Gambrel/Shed
                if style != RectRoofStyle::Pyramidal {
                    let max_wall_z = m
                        .vertices
                        .iter()
                        .filter(|v| v.material_id < 0.5)
                        .map(|v| v.position[2])
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_wall_z > 30.0,
                        "{} ori={ori}: vertical wall should extend up to roof (~31mm), got {max_wall_z}",
                        style.label()
                    );
                }

                // Toggling stone struts off removes material_id == 3.0 accent blocks
                rect_roof.roof.stone_struts = false;
                let m_no_struts = build_single_object_mesh(&scene, &rect_roof, Some(&hm));
                assert_watertight_2_manifold(
                    &m_no_struts,
                    &format!("rect_roof_{}_ori{ori}_no_struts", style.label()),
                );
                assert!(m.triangle_count() > m_no_struts.triangle_count());
                assert!(!m_no_struts.vertices.iter().any(|v| (v.material_id - 3.0).abs() < 0.1));
            }
        }
    }

    #[test]
    fn wall_vertex_columns_all_shapes_and_materials_are_watertight() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.0;
        scene.texture.mesh_step_mm = 2.0;

        for (ci, shape) in ColumnShape::ALL.into_iter().enumerate() {
            for (mi, material) in ColumnMaterial::ALL.into_iter().enumerate() {
                let mut wall = VectorObject {
                    id: 10 + (ci * 2 + mi) as u64,
                    name: "ColWall".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Rectangle {
                        min: [1.0, 1.0],
                        max: [5.0, 4.0],
                        rotation_rad: 0.0,
                    },
                    fill_mode: FillMode::Hollow,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None,
                    overrides: ObjectOverrides::default(),
                    doors: Vec::new(),
                    windows: Vec::new(),
                    floor: None,
                    rocks: RocksConfig::default(),
                    roof: RoofConfig::default(),
                    columns: vec![
                        WallColumn::new(100, 0, shape, material, 12.0),
                        WallColumn {
                            id: 101,
                            vertex_idx: 2,
                            shape,
                            material,
                            size_mm: 14.0,
                            custom_height_mm: Some(50.0),
                            custom_texture: None,
                        },
                    ],
                    pin_holes: Vec::new(),
                    stairs: StairsConfig::default(),
                    ladder: LadderConfig::default(),
                };
                let mesh = build_single_object_mesh(&scene, &wall, Some(&hm));
                assert_watertight_2_manifold(
                    &mesh,
                    &format!("col_{}_{}", shape.label(), material.label()),
                );
                let expected_mat = match material {
                    ColumnMaterial::Stone => 3.0_f32,
                    ColumnMaterial::Wood => 2.0_f32,
                };
                assert!(
                    mesh.vertices
                        .iter()
                        .any(|v| (v.material_id - expected_mat).abs() < 0.1),
                    "Expected column material {expected_mat}"
                );
                let max_z = mesh
                    .vertices
                    .iter()
                    .filter(|v| (v.material_id - expected_mat).abs() < 0.1)
                    .map(|v| v.position[2])
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_z >= 50.5,
                    "Custom-height column should reach >= 50.5mm, got {max_z}"
                );

                // Also verify column on open polyline and Circle roof corner
                wall.kind = ShapeKind::StraightPolyline {
                    points: vec![[1.0, 2.0], [4.0, 2.0], [4.0, 5.0]],
                    closed: false,
                };
                wall.columns = vec![WallColumn::new(102, 1, shape, material, 11.0)];
                let line_mesh = build_single_object_mesh(&scene, &wall, None);
                assert_watertight_2_manifold(
                    &line_mesh,
                    &format!("line_col_{}_{}", shape.label(), material.label()),
                );
                if shape == ColumnShape::Cylinder {
                    let center = Vec2::new(4.0, 2.0) * scene.grid.square_size_mm();
                    let col_max_z = line_mesh
                        .vertices
                        .iter()
                        .filter(|v| (v.material_id - expected_mat).abs() < 0.1)
                        .map(|v| v.position[2])
                        .fold(0.0_f32, f32::max);
                    for (ring_name, z_match) in [("bottom", 0.0_f32), ("top", col_max_z)] {
                        let radii: Vec<f32> = line_mesh
                            .vertices
                            .iter()
                            .filter(|v| {
                                (v.material_id - expected_mat).abs() < 0.1
                                    && (v.position[2] - z_match).abs() <= 0.05
                            })
                            .map(|v| Vec2::new(v.position[0], v.position[1]).distance(center))
                            .filter(|&rad| rad > 0.5)
                            .collect();
                        assert!(!radii.is_empty(), "Missing {ring_name} ring on cylinder column");
                        let r_min = radii.iter().copied().fold(f32::MAX, f32::min);
                        let r_max = radii.iter().copied().fold(0.0_f32, f32::max);
                        assert!(
                            r_max - r_min < 0.05,
                            "Cylinder {} {ring_name} ring should be circular (min={r_min:.3}, max={r_max:.3})",
                            material.label()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn freehand_roof_mode_is_watertight_across_textures_and_struts() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.0;
        scene.texture.mesh_step_mm = 2.0;

        // Open Freehand does not support Roof mode
        let open_fh = VectorObject {
            id: 200,
            name: "OpenFreehand".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::FreehandSquiggle {
                points: vec![[1.0, 1.0], [2.5, 1.8], [4.0, 1.0]],
                closed: false,
                smooth_passes: 2,
                snap_points: false,
            },
            fill_mode: FillMode::Roof,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert!(!open_fh.supports_roof());
        assert!(!open_fh.is_roof());

        // Organic closed Freehand loop (bean/kidney outline) across all textures & struts
        let make_freehand_roof = |id: u64, pts: Vec<[f32; 2]>| VectorObject {
            id,
            name: "FreehandRoof".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::FreehandSquiggle {
                points: pts,
                closed: true,
                smooth_passes: 2,
                snap_points: false,
            },
            fill_mode: FillMode::Roof,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        let organic_pts = vec![
            [1.2, 2.0],
            [2.2, 1.2],
            [3.8, 1.4],
            [4.8, 2.3],
            [4.5, 3.8],
            [3.2, 3.3],
            [2.0, 4.1],
            [1.0, 3.2],
        ];
        for rt in RoofTexture::ALL {
            let mut fh_no_struts = make_freehand_roof(201, organic_pts.clone());
            assert!(fh_no_struts.supports_roof());
            assert!(fh_no_struts.is_roof());
            fh_no_struts.roof.texture = rt;
            fh_no_struts.roof.roof_height_mm = 26.0;
            fh_no_struts.roof.eave_height_mm = 3.0;
            fh_no_struts.roof.stone_struts = false;

            let m_plain = build_single_object_mesh(&scene, &fh_no_struts, Some(&hm));
            assert_watertight_2_manifold(&m_plain, &format!("freehand_roof_{}_plain", rt.label()));
            let max_z = m_plain.vertices.iter().map(|v| v.position[2]).fold(0.0_f32, f32::max);
            assert!(max_z >= 28.5, "Freehand roof apex should reach ~29mm, got {max_z}");
            assert!(!m_plain.vertices.iter().any(|v| (v.material_id - 3.0).abs() < 0.1));

            let mut fh_struts = fh_no_struts.clone();
            fh_struts.roof.stone_struts = true;
            fh_struts.roof.circle_strut_count = 7;
            let m_struts = build_single_object_mesh(&scene, &fh_struts, Some(&hm));
            assert_watertight_2_manifold(&m_struts, &format!("freehand_roof_{}_struts", rt.label()));
            assert!(m_struts.triangle_count() > m_plain.triangle_count());
            assert!(m_struts.vertices.iter().any(|v| (v.material_id - 3.0).abs() < 0.1));
        }

        // Closed StraightPolyline also supports Roof mode cleanly
        let closed_poly_line = VectorObject {
            id: 202,
            name: "ClosedPolylineRoof".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.0], [4.0, 1.0], [3.5, 4.0], [1.5, 3.8]],
                closed: true,
            },
            fill_mode: FillMode::Roof,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig {
                stone_struts: true,
                ..RoofConfig::default()
            },
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert!(closed_poly_line.is_roof());
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &closed_poly_line, Some(&hm)),
            "closed_polyline_roof",
        );
    }

    #[test]
    fn rotate_rectangle_polygon_and_freehand_produces_watertight_meshes() {
        // 1. Legacy Rectangle JSON without rotation_rad deserializes to 0.0
        let legacy_rect: ShapeKind =
            serde_json::from_str(r#"{ "Rectangle": { "min": [1.0, 1.0], "max": [4.0, 3.0] } }"#)
                .unwrap();
        match legacy_rect {
            ShapeKind::Rectangle { rotation_rad, .. } => assert_eq!(rotation_rad, 0.0),
            other => panic!("unexpected shape: {other:?}"),
        }

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.0;
        scene.texture.mesh_step_mm = 2.0;

        // 2. Rotate Rectangle (Hollow + Gable Roof with columns/struts)
        let rect_start = ShapeKind::Rectangle {
            min: [1.0, 1.5],
            max: [5.0, 3.5],
            rotation_rad: 0.0,
        };
        let mut rect_kind = rect_start.clone();
        let rect_pivot = Vec2::new(3.0, 2.5);
        let ang_37 = 37.0_f32.to_radians();
        rotate_shape_from_snapshot(&rect_start, &mut rect_kind, rect_pivot, ang_37);
        match &rect_kind {
            ShapeKind::Rectangle {
                min,
                max,
                rotation_rad,
            } => {
                assert!((*rotation_rad - ang_37).abs() < 1e-4);
                let corners = rect_corners_grid(*min, *max, *rotation_rad);
                // Side lengths stay preserved (4.0 and 2.0) and rotated cleanly around pivot
                assert!((corners[0].distance(corners[1]) - 4.0).abs() < 1e-3);
                assert!((corners[1].distance(corners[2]) - 2.0).abs() < 1e-3);
                assert!((corners[0] - Vec2::new(1.0, 1.5)).length() > 0.5);
            }
            _ => panic!("expected rotated Rectangle"),
        }

        let mut rot_rect_wall = VectorObject {
            id: 301,
            name: "RotatedWallRect".into(),
            visible: true,
            floor_level: 0,
            kind: rect_kind.clone(),
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: vec![
                WallColumn::new(311, 0, ColumnShape::Square, ColumnMaterial::Stone, 12.0),
                WallColumn::new(312, 2, ColumnShape::Cylinder, ColumnMaterial::Wood, 11.0),
            ],
            pin_holes: Vec::new(),
            stairs: StairsConfig::default(),
            ladder: LadderConfig::default(),
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &rot_rect_wall, Some(&hm)),
            "rotated_rect_wall_with_columns",
        );

        rot_rect_wall.fill_mode = FillMode::Roof;
        rot_rect_wall.roof.rect_style = RectRoofStyle::Gable;
        rot_rect_wall.roof.stone_struts = true;
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &rot_rect_wall, Some(&hm)),
            "rotated_rect_gable_roof",
        );

        // 3. Rotate Free Polygon & Regular Polygon & FreehandSquiggle
        let poly_start = ShapeKind::Polygon {
            points: vec![[1.0, 1.0], [4.0, 1.0], [3.5, 3.0], [1.2, 2.8]],
            holes: Vec::new(),
            regular_info: None,
        };
        let mut poly_rot = poly_start.clone();
        rotate_shape_from_snapshot(&poly_start, &mut poly_rot, Vec2::new(2.5, 2.0), 45.0_f32.to_radians());
        let poly_obj = VectorObject {
            id: 302,
            name: "RotatedFreePoly".into(),
            visible: true,
            floor_level: 0,
            kind: poly_rot,
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert_watertight_2_manifold(&build_single_object_mesh(&scene, &poly_obj, None), "rotated_free_poly");

        let reg_start = ShapeKind::Polygon {
            points: Vec::new(),
            holes: Vec::new(),
            regular_info: Some(RegularPolyInfo {
                center: [4.0, 4.0],
                radius: 1.5,
                sides: 6,
                rotation_rad: 0.0,
            }),
        };
        let mut reg_rot = reg_start.clone();
        rotate_shape_from_snapshot(&reg_start, &mut reg_rot, Vec2::new(4.0, 4.0), 30.0_f32.to_radians());
        match &reg_rot {
            ShapeKind::Polygon {
                points,
                regular_info: Some(info),
                ..
            } => {
                assert!((info.rotation_rad - 30.0_f32.to_radians()).abs() < 1e-4);
                assert_eq!(points.len(), 6);
            }
            _ => panic!("expected rotated regular polygon"),
        }

        let fh_start = ShapeKind::FreehandSquiggle {
            points: vec![[1.5, 2.0], [2.5, 1.2], [4.0, 2.0], [3.0, 3.5], [1.8, 3.1]],
            closed: true,
            smooth_passes: 2,
            snap_points: false,
        };
        let mut fh_rot = fh_start.clone();
        rotate_shape_from_snapshot(&fh_start, &mut fh_rot, Vec2::new(2.75, 2.35), -52.0_f32.to_radians());
        let fh_obj = VectorObject {
            id: 303,
            name: "RotatedFreehandRoof".into(),
            visible: true,
            floor_level: 0,
            kind: fh_rot,
            fill_mode: FillMode::Roof,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig {
                stone_struts: true,
                ..RoofConfig::default()
            },
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &fh_obj, Some(&hm)),
            "rotated_freehand_roof",
        );
    }

    #[test]
    fn boolean_union_subtract_torus_and_intersect_lens_are_watertight() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);
        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.0;
        scene.texture.mesh_step_mm = 2.0;

        let make_circle = |id: u64, cx: f32, cy: f32, r: f32| VectorObject {
            id,
            name: format!("C{id}"),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Circle {
                center: [cx, cy],
                radius: r,
                segments: 24,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };

        // 1. Subtract concentric inner circle from outer circle -> Torus / Donut with 1 hole
        let outer_c = make_circle(1, 4.0, 4.0, 2.5);
        let inner_c = make_circle(2, 4.0, 4.0, 1.1);
        let torus_res = boolean_enclosed_objects(&[&outer_c, &inner_c], BooleanOp::Subtract)
            .expect("torus subtract");
        assert_eq!(torus_res.len(), 1);
        assert_eq!(torus_res[0].holes.len(), 1, "torus must have 1 interior hole");

        let mut torus_obj = VectorObject {
            id: 10,
            name: "Torus".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Polygon {
                points: torus_res[0].outer.clone(),
                holes: torus_res[0].holes.clone(),
                regular_info: None,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        assert!(!torus_obj.supports_roof());
        assert!(hit_test_object(Vec2::new(5.8, 4.0), &torus_obj, 0.1));
        assert!(!hit_test_object(Vec2::new(4.0, 4.0), &torus_obj, 0.1));

        // Verify Filled, Hollow, Floor, and Rocks on Torus are all watertight
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &torus_obj, Some(&hm)),
            "torus_filled_textured",
        );

        torus_obj.fill_mode = FillMode::Hollow;
        let m_torus_hollow = build_single_object_mesh(&scene, &torus_obj, Some(&hm));
        assert_watertight_2_manifold(&m_torus_hollow, "torus_hollow_textured");
        assert!(!m_torus_hollow.vertices.iter().any(|v| v.material_id >= 4.5));

        torus_obj.fill_mode = FillMode::Floor;
        torus_obj.floor = Some(FloorConfig::default());
        let m_torus_floor = build_single_object_mesh(&scene, &torus_obj, Some(&hm));
        assert_watertight_2_manifold(&m_torus_floor, "torus_standalone_floor");
        assert!(m_torus_floor.vertices.iter().any(|v| v.material_id >= 4.5));

        torus_obj.floor = None;
        torus_obj.fill_mode = FillMode::Rocks;
        let rocks = compute_rock_placements(&torus_obj, &scene.grid, &[], 0.35);
        assert!(!rocks.is_empty(), "torus rock fill should place rocks");
        let sq = scene.grid.square_size_mm();
        let center_mm = Vec2::new(4.0 * sq, 4.0 * sq);
        for rk in &rocks {
            assert!(
                rk.center.distance(center_mm) > 1.05 * sq,
                "no rock should spawn inside the torus center hole"
            );
        }
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &torus_obj, Some(&hm)),
            "torus_rocks",
        );

        // Chained boolean: subtract a rectangle cutting through the torus
        torus_obj.fill_mode = FillMode::Filled;
        let slot = VectorObject {
            id: 11,
            name: "Slot".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [3.6, 4.0],
                max: [4.4, 7.2],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let c_res = boolean_enclosed_objects(&[&torus_obj, &slot], BooleanOp::Subtract)
            .expect("split torus subtract");
        assert_eq!(c_res.len(), 1);
        assert_eq!(c_res[0].holes.len(), 0, "slotted ring opens hole to exterior");
        let c_obj = VectorObject {
            kind: ShapeKind::Polygon {
                points: c_res[0].outer.clone(),
                holes: c_res[0].holes.clone(),
                regular_info: None,
            },
            ..torus_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &c_obj, Some(&hm)),
            "torus_slotted_c",
        );

        // 2. Intersect two overlapping circles -> Lens / Ellipse shape
        let c_left = make_circle(21, 3.0, 4.0, 2.0);
        let c_right = make_circle(22, 5.0, 4.0, 2.0);
        let lens_res = boolean_enclosed_objects(&[&c_left, &c_right], BooleanOp::Intersect)
            .expect("circle intersection lens");
        assert_eq!(lens_res.len(), 1);
        assert!(lens_res[0].holes.is_empty());
        for &[x, y] in &lens_res[0].outer {
            assert!(Vec2::new(x, y).distance(Vec2::new(3.0, 4.0)) <= 2.05);
            assert!(Vec2::new(x, y).distance(Vec2::new(5.0, 4.0)) <= 2.05);
        }
        let mut lens_obj = VectorObject {
            id: 23,
            name: "Lens".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Polygon {
                points: lens_res[0].outer.clone(),
                holes: Vec::new(),
                regular_info: None,
            },
            fill_mode: FillMode::Filled,
            ..torus_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &lens_obj, Some(&hm)),
            "lens_filled",
        );
        lens_obj.fill_mode = FillMode::Hollow;
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &lens_obj, Some(&hm)),
            "lens_hollow",
        );

        // 3. Union 4 overlapping bars forming an enclosed courtyard -> Union preserving hole
        let make_rect = |id: u64, x0: f32, y0: f32, x1: f32, y1: f32| VectorObject {
            id,
            name: format!("R{id}"),
            kind: ShapeKind::Rectangle {
                min: [x0, y0],
                max: [x1, y1],
                rotation_rad: 0.0,
            },
            ..torus_obj.clone()
        };
        let b1 = make_rect(31, 1.0, 1.0, 6.0, 2.0);
        let b2 = make_rect(32, 1.0, 5.0, 6.0, 6.0);
        let b3 = make_rect(33, 1.0, 1.0, 2.0, 6.0);
        let b4 = make_rect(34, 5.0, 1.0, 6.0, 6.0);
        let courtyard = boolean_enclosed_objects(&[&b1, &b2, &b3, &b4], BooleanOp::Union)
            .expect("union courtyard hole");
        assert_eq!(courtyard.len(), 1);
        assert_eq!(courtyard[0].holes.len(), 1, "courtyard union must preserve center hole");
        let cy_obj = VectorObject {
            id: 35,
            name: "Courtyard".into(),
            kind: ShapeKind::Polygon {
                points: courtyard[0].outer.clone(),
                holes: courtyard[0].holes.clone(),
                regular_info: None,
            },
            fill_mode: FillMode::Filled,
            ..torus_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &cy_obj, Some(&hm)),
            "courtyard_union_hole",
        );

        // 4. Disjoint errors
        let d1 = make_circle(41, 1.0, 1.0, 0.8);
        let d2 = make_circle(42, 6.0, 6.0, 0.8);
        assert!(boolean_enclosed_objects(&[&d1, &d2], BooleanOp::Subtract).is_err());
        assert!(boolean_enclosed_objects(&[&d1, &d2], BooleanOp::Intersect).is_err());

        // 5. Legacy JSON deserialization without "holes" field
        let legacy_json = r#"{"Polygon":{"points":[[0.0,0.0],[2.0,0.0],[2.0,2.0]],"regular_info":null}}"#;
        let legacy_kind: ShapeKind = serde_json::from_str(legacy_json).expect("legacy polygon json");
        match legacy_kind {
            ShapeKind::Polygon { holes, .. } => assert!(holes.is_empty()),
            _ => panic!("expected Polygon"),
        }
    }

    #[test]
    fn visibility_toggle_keeps_object_on_active_floors_but_excludes_from_mesh() {
        let mut scene = SceneConfig::empty();
        let id = scene.add_object(
            "Room".into(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );
        scene.objects[0].visible = false;

        let obj = scene.objects.iter().find(|o| o.id == id).unwrap();
        assert!(
            scene.is_object_on_active_floors(obj),
            "Object Browser must still show hidden object so user can toggle it back on"
        );
        assert!(
            !scene.is_object_active_in_scene(obj),
            "Hidden object must be inactive in 2D/3D/export"
        );
        let hidden_mesh = build_scene_mesh(&scene, None);
        assert_eq!(hidden_mesh.triangle_count(), 0);

        scene.objects[0].visible = true;
        let shown_mesh = build_scene_mesh(&scene, None);
        assert!(shown_mesh.triangle_count() > 0);
        assert_watertight_2_manifold(&shown_mesh, "visibility_restored");
    }

    #[test]
    fn castellation_top_style_all_shapes_and_textures_are_watertight() {
        let mut flat_scene = SceneConfig::empty();
        flat_scene.texture.preset = PresetTexture::None;
        flat_scene.texture.relief_depth_mm = 0.0;
        flat_scene.wall.height_mm = 30.0;
        flat_scene.wall.thickness_mm = 6.35;
        flat_scene.wall.top_style = TopStyle::Castellation;
        flat_scene.wall.castellation_height_mm = 7.0;
        flat_scene.wall.castellation_tooth_mm = 8.0;
        flat_scene.wall.castellation_gap_mm = 6.0;

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);
        let mut tex_scene = flat_scene.clone();
        tex_scene.texture.preset = PresetTexture::StoneBrick;
        tex_scene.texture.relief_depth_mm = 1.2;
        tex_scene.texture.mesh_step_mm = 2.0;

        // 1. Open StraightPolyline: verify square-wave deck at 30.0mm and merlon tops at 37.0mm
        let line_obj = VectorObject {
            id: 501,
            name: "BattlementLine".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [6.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(), pin_holes: Vec::new(), stairs: StairsConfig::default(), ladder: LadderConfig::default(),
        };
        let line_flat = build_single_object_mesh(&flat_scene, &line_obj, None);
        assert_watertight_2_manifold(&line_flat, "castellation_line_flat");
        let max_z = line_flat
            .vertices
            .iter()
            .map(|v| v.position[2])
            .fold(0.0_f32, f32::max);
        assert!(
            (max_z - 37.0).abs() < 0.05,
            "merlon top should reach wall_h + cast_h (37.0 mm), got {max_z}"
        );
        let has_embrasure_deck = line_flat
            .vertices
            .iter()
            .any(|v| (v.position[2] - 30.0).abs() < 0.05);
        assert!(
            has_embrasure_deck,
            "wall deck between merlons should stay at wall_h (30.0 mm)"
        );
        let line_tex = build_single_object_mesh(&tex_scene, &line_obj, Some(&hm));
        assert_watertight_2_manifold(&line_tex, "castellation_line_textured");

        // 2. Open FreehandSquiggle curve
        let freehand_obj = VectorObject {
            id: 502,
            name: "CastellatedCurve".into(),
            kind: ShapeKind::FreehandSquiggle {
                points: vec![[1.0, 4.0], [2.5, 4.8], [4.2, 3.6], [6.0, 4.4]],
                closed: false,
                smooth_passes: 2,
                snap_points: false,
            },
            ..line_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&flat_scene, &freehand_obj, None),
            "castellation_freehand_flat",
        );
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &freehand_obj, Some(&hm)),
            "castellation_freehand_textured",
        );

        // 3. Hollow Rectangle with Door AND Window
        let rect_hollow = VectorObject {
            id: 503,
            name: "Gatehouse".into(),
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 5.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            doors: vec![WallDoor {
                id: 601,
                t: 0.12,
                width_squares: 1.0,
                height_pct: 100.0,
                custom_frame: None,
                custom_lintel: None,
                custom_texture: None,
            }],
            windows: vec![WallWindow {
                id: 602,
                t: 0.62,
                width_squares: 0.8,
                height_mm: 10.0,
                sill_height_mm: 10.0,
                height_pct: None,
                custom_frame: None,
                custom_shape: None,
            }],
            ..line_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&flat_scene, &rect_hollow, None),
            "castellation_rect_hollow_door_window_flat",
        );
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &rect_hollow, Some(&hm)),
            "castellation_rect_hollow_door_window_textured",
        );

        // 4. Hollow Circle Tower
        let circle_hollow = VectorObject {
            id: 504,
            name: "RoundTower".into(),
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.6,
                segments: 24,
            },
            fill_mode: FillMode::Hollow,
            ..line_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &circle_hollow, Some(&hm)),
            "castellation_circle_hollow_textured",
        );

        // 5. Filled Rectangle Keep & Filled Circle Tower with perimeter battlements
        let rect_filled = VectorObject {
            id: 505,
            name: "KeepBattlements".into(),
            kind: ShapeKind::Rectangle {
                min: [1.5, 1.5],
                max: [4.5, 4.5],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            ..line_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &rect_filled, Some(&hm)),
            "castellation_rect_filled_textured",
        );

        let circle_filled = VectorObject {
            id: 506,
            name: "SolidTowerBattlements".into(),
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.8,
                segments: 24,
            },
            fill_mode: FillMode::Filled,
            ..line_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &circle_filled, Some(&hm)),
            "castellation_circle_filled_textured",
        );

        // 6. Per-object TopParamsOverride & legacy JSON deserialization without castellation fields
        let mut ov_scene = flat_scene.clone();
        ov_scene.global_overrides.top_style = false;
        let mut custom_line = line_obj.clone();
        custom_line.custom_top_style = Some(TopStyle::Castellation);
        custom_line.overrides.top_params = Some(TopParamsOverride {
            jagged_amplitude_mm: 6.0,
            jagged_frequency: 1.0,
            castellation_height_mm: 12.0,
            castellation_tooth_mm: 10.0,
            castellation_gap_mm: 5.0,
            railing_height_mm: 12.0,
            railing_slat_width_mm: 2.2,
            railing_slat_gap_mm: 4.5,
            railing_rail_height_mm: 2.4,
            railing_material: RailingMaterial::Wood,
            dome_height_mm: 15.0,
            dome_roundness: 0.5,
        });
        let custom_mesh = build_single_object_mesh(&ov_scene, &custom_line, None);
        assert_watertight_2_manifold(&custom_mesh, "castellation_per_object_override");
        let custom_max_z = custom_mesh
            .vertices
            .iter()
            .map(|v| v.position[2])
            .fold(0.0_f32, f32::max);
        assert!(
            (custom_max_z - 42.0).abs() < 0.05,
            "per-object castellation override should reach 42.0 mm, got {custom_max_z}"
        );

        let legacy_wall_json = r#"{"thickness_mm":6.35,"height_mm":50.8,"top_style":"Flat"}"#;
        let legacy_wall: WallConfig =
            serde_json::from_str(legacy_wall_json).expect("legacy WallConfig json");
        assert_eq!(legacy_wall.castellation_height_mm, 7.0);
        assert_eq!(legacy_wall.castellation_tooth_mm, 8.0);
        assert_eq!(legacy_wall.castellation_gap_mm, 6.0);
        assert_eq!(legacy_wall.railing_height_mm, 12.0);
        assert_eq!(legacy_wall.railing_slat_width_mm, 2.2);
        assert_eq!(legacy_wall.railing_slat_gap_mm, 4.5);
        assert_eq!(legacy_wall.railing_rail_height_mm, 2.4);
        assert_eq!(legacy_wall.railing_material, RailingMaterial::Wood);
    }

    #[test]
    fn railing_top_style_all_shapes_materials_and_overrides_are_watertight() {
        let mut flat_scene = SceneConfig::empty();
        flat_scene.texture.preset = PresetTexture::None;
        flat_scene.texture.relief_depth_mm = 0.0;
        flat_scene.wall.height_mm = 30.0;
        flat_scene.wall.thickness_mm = 6.35;
        flat_scene.wall.top_style = TopStyle::Railing;
        flat_scene.wall.railing_height_mm = 12.0;
        flat_scene.wall.railing_slat_width_mm = 2.2;
        flat_scene.wall.railing_slat_gap_mm = 5.0;
        flat_scene.wall.railing_rail_height_mm = 2.4;
        flat_scene.wall.railing_material = RailingMaterial::Wood;

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);
        let mut tex_scene = flat_scene.clone();
        tex_scene.texture.preset = PresetTexture::StoneBrick;
        tex_scene.texture.relief_depth_mm = 1.2;
        tex_scene.texture.mesh_step_mm = 2.0;

        // 1. Open StraightPolyline: verify handrail top at 42mm, deck at 30mm, open gaps between slats & continuous rail
        let line_obj = VectorObject {
            id: 701,
            name: "BalustradeLine".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [6.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(),
            pin_holes: Vec::new(),
            stairs: StairsConfig::default(),
            ladder: LadderConfig::default(),
        };
        assert!(!line_obj.pin_holes_top_eligible(&flat_scene));

        let line_flat = build_single_object_mesh(&flat_scene, &line_obj, None);
        assert_watertight_2_manifold(&line_flat, "railing_line_flat");
        let max_z = line_flat
            .vertices
            .iter()
            .map(|v| v.position[2])
            .fold(0.0_f32, f32::max);
        assert!(
            (max_z - 42.0).abs() < 0.05,
            "handrail top should reach wall_h + railing_h (42.0 mm), got {max_z}"
        );
        assert!(
            line_flat
                .vertices
                .iter()
                .any(|v| (v.position[2] - 30.0).abs() < 0.05),
            "wall deck beneath slats should remain at wall_h (30.0 mm)"
        );

        // Sweep horizontal rays across Y=2.0" (50.8mm) at slat mid-height Z=34.5mm and handrail height Z=40.8mm
        let y_mid = 2.0 * 25.4;
        let mut saw_slat_hit = false;
        let mut saw_gap_x: Option<f32> = None;
        for step in 0..80 {
            let x = 35.0 + (step as f32) * 1.1;
            let slat_hits = ray_triangle_hit_count(
                &line_flat,
                glam::Vec3::new(x, y_mid - 20.0, 34.5),
                glam::Vec3::Y,
                40.0,
            );
            if slat_hits >= 2 {
                saw_slat_hit = true;
            } else if slat_hits == 0 {
                saw_gap_x.get_or_insert(x);
            }
        }
        assert!(saw_slat_hit, "railing should have solid slats at Z=34.5mm");
        let gap_x = saw_gap_x.expect("railing should have open gaps between slats at Z=34.5mm");
        let rail_hits_above_gap = ray_triangle_hit_count(
            &line_flat,
            glam::Vec3::new(gap_x, y_mid - 20.0, 40.8),
            glam::Vec3::Y,
            40.0,
        );
        assert!(
            rail_hits_above_gap >= 2,
            "continuous handrail at Z=40.8mm must span across slat gap at x={gap_x:.2}"
        );

        let line_tex = build_single_object_mesh(&tex_scene, &line_obj, Some(&hm));
        assert_watertight_2_manifold(&line_tex, "railing_line_textured");

        // 2. Open FreehandSquiggle curve
        let freehand_obj = VectorObject {
            id: 702,
            name: "BalustradeCurve".into(),
            kind: ShapeKind::FreehandSquiggle {
                points: vec![[1.0, 4.0], [2.5, 4.8], [4.2, 3.6], [6.0, 4.4]],
                closed: false,
                smooth_passes: 2,
                snap_points: false,
            },
            ..line_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&flat_scene, &freehand_obj, None),
            "railing_freehand_flat",
        );
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &freehand_obj, Some(&hm)),
            "railing_freehand_textured",
        );

        // 3. Hollow Rectangle with Door AND Window: doorway stops railing at door break
        let rect_hollow = VectorObject {
            id: 703,
            name: "BalconyRoom".into(),
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 5.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Hollow,
            doors: vec![WallDoor {
                id: 801,
                t: 0.125,
                width_squares: 1.0,
                height_pct: 100.0,
                custom_frame: None,
                custom_lintel: None,
                custom_texture: None,
            }],
            windows: vec![WallWindow {
                id: 802,
                t: 0.625,
                width_squares: 0.8,
                height_mm: 10.0,
                sill_height_mm: 10.0,
                height_pct: None,
                custom_frame: None,
                custom_shape: None,
            }],
            ..line_obj.clone()
        };
        let rect_door_mesh = build_single_object_mesh(&flat_scene, &rect_hollow, None);
        assert_watertight_2_manifold(&rect_door_mesh, "railing_rect_hollow_door_window_flat");
        let door_mid_x = 3.0 * 25.4;
        let door_y = 1.0 * 25.4;
        let hits_at_door_rail = ray_triangle_hit_count(
            &rect_door_mesh,
            glam::Vec3::new(door_mid_x, door_y - 20.0, 40.8),
            glam::Vec3::Y,
            40.0,
        );
        assert_eq!(
            hits_at_door_rail, 0,
            "railing handrail must break cleanly at doorway"
        );
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &rect_hollow, Some(&hm)),
            "railing_rect_hollow_door_window_textured",
        );

        // 4. Hollow Circle Tower
        let circle_hollow = VectorObject {
            id: 704,
            name: "BalconyCircle".into(),
            kind: ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.6,
                segments: 24,
            },
            fill_mode: FillMode::Hollow,
            ..line_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &circle_hollow, Some(&hm)),
            "railing_circle_hollow_textured",
        );

        // 5. Filled Rectangle Keep & Filled Circle Platform with perimeter railing
        let rect_filled = VectorObject {
            id: 705,
            name: "PlatformRect".into(),
            kind: ShapeKind::Rectangle {
                min: [1.5, 1.5],
                max: [4.5, 4.5],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Filled,
            ..line_obj.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &rect_filled, Some(&hm)),
            "railing_rect_filled_textured",
        );
        let circle_filled = VectorObject {
            id: 706,
            name: "PlatformCircle".into(),
            fill_mode: FillMode::Filled,
            ..circle_hollow.clone()
        };
        assert_watertight_2_manifold(
            &build_single_object_mesh(&tex_scene, &circle_filled, Some(&hm)),
            "railing_circle_filled_textured",
        );

        // 6. All RailingMaterial variants emit expected material_ids and stay watertight
        for (rm, expected_mat) in [
            (RailingMaterial::Wall, 1.0_f32),
            (RailingMaterial::Wood, 2.0_f32),
            (RailingMaterial::Stone, 3.0_f32),
            (RailingMaterial::Iron, 4.0_f32),
        ] {
            let mut s = flat_scene.clone();
            s.wall.railing_material = rm;
            let m = build_single_object_mesh(&s, &line_obj, None);
            assert_watertight_2_manifold(&m, &format!("railing_mat_{}", rm.label()));
            assert!(
                m.vertices
                    .iter()
                    .any(|v| v.position[2] > 35.0 && (v.material_id - expected_mat).abs() < 0.1),
                "RailingMaterial::{:?} should emit material_id {expected_mat} on railing geometry",
                rm
            );
        }

        // 7. Per-object TopParamsOverride works accurately
        let mut ov_scene = flat_scene.clone();
        ov_scene.global_overrides.top_style = false;
        let mut custom_line = line_obj.clone();
        custom_line.custom_top_style = Some(TopStyle::Railing);
        custom_line.overrides.top_params = Some(TopParamsOverride {
            jagged_amplitude_mm: 6.0,
            jagged_frequency: 1.0,
            castellation_height_mm: 7.0,
            castellation_tooth_mm: 8.0,
            castellation_gap_mm: 6.0,
            railing_height_mm: 18.0,
            railing_slat_width_mm: 3.0,
            railing_slat_gap_mm: 6.0,
            railing_rail_height_mm: 3.2,
            railing_material: RailingMaterial::Iron,
            dome_height_mm: 15.0,
            dome_roundness: 0.5,
        });
        let custom_mesh = build_single_object_mesh(&ov_scene, &custom_line, None);
        assert_watertight_2_manifold(&custom_mesh, "railing_per_object_override");
        let custom_max_z = custom_mesh
            .vertices
            .iter()
            .map(|v| v.position[2])
            .fold(0.0_f32, f32::max);
        assert!(
            (custom_max_z - 48.0).abs() < 0.05,
            "per-object railing override should reach 48.0 mm, got {custom_max_z}"
        );
    }

    #[test]
    fn standalone_floors_holes_stairs_and_ladders_are_watertight() {
        let mut scene = SceneConfig::empty();
        scene.wall.height_mm = 40.0;
        scene.wall.thickness_mm = 6.35;
        scene.floors.enabled = true;
        scene.floors.count = 2;

        // 1. Standalone FillMode::Floor with a manual boolean Subtract hole
        let floor_base = VectorObject {
            id: 1,
            name: "MainFloor".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [7.0, 7.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Floor,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: Some(FloorConfig::default()),
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(),
            pin_holes: Vec::new(),
            stairs: StairsConfig::default(),
            ladder: LadderConfig::default(),
        };
        let cutter = VectorObject {
            id: 2,
            name: "Pit".into(),
            kind: ShapeKind::Rectangle {
                min: [3.0, 3.0],
                max: [5.0, 5.0],
                rotation_rad: 0.0,
            },
            ..floor_base.clone()
        };
        let holed = boolean_enclosed_objects(&[&floor_base, &cutter], BooleanOp::Subtract)
            .expect("floor boolean subtract");
        assert_eq!(holed.len(), 1);
        assert_eq!(holed[0].holes.len(), 1);
        let holed_floor_obj = VectorObject {
            id: 3,
            name: "FloorWithManualHole".into(),
            kind: ShapeKind::Polygon {
                points: holed[0].outer.clone(),
                holes: holed[0].holes.clone(),
                regular_info: None,
            },
            ..floor_base.clone()
        };
        assert!(hit_test_object(Vec2::new(2.0, 2.0), &holed_floor_obj, 0.1));
        assert!(!hit_test_object(Vec2::new(4.0, 4.0), &holed_floor_obj, 0.1));
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &holed_floor_obj, None),
            "standalone_floor_with_manual_hole",
        );

        // 2. Stairs (2x1, solid_base + open stringers, rails) & Ladder (1x1, leaning + vertical) on Floor 1
        // cutting automatic stairwell/ladder openings in Floor 2's standalone floor!
        let mut stairs_solid = VectorObject {
            id: 10,
            name: "StairsSolid".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [1.5, 1.5],
                max: [3.5, 2.5],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Stairs,
            floor: None,
            stairs: StairsConfig {
                material: ConnectorMaterial::Stone,
                step_count: 8,
                solid_base: true,
                side_rails: true,
                cut_upper_floor: true,
                ..StairsConfig::default()
            },
            ..floor_base.clone()
        };
        assert_single_connected_watertight_shell(
            &build_single_object_mesh(&scene, &stairs_solid, None),
            "stairs_2x1_solid_rails",
        );

        let mut stairs_solid_no_rails = stairs_solid.clone();
        stairs_solid_no_rails.id = 101;
        stairs_solid_no_rails.stairs.side_rails = false;
        assert_single_connected_watertight_shell(
            &build_single_object_mesh(&scene, &stairs_solid_no_rails, None),
            "stairs_2x1_solid_no_rails",
        );

        let mut stairs_open = stairs_solid.clone();
        stairs_open.id = 11;
        stairs_open.stairs.solid_base = false;
        stairs_open.stairs.material = ConnectorMaterial::Wood;
        assert_single_connected_watertight_shell(
            &build_single_object_mesh(&scene, &stairs_open, None),
            "stairs_2x1_open_rails",
        );

        let mut stairs_open_no_rails = stairs_open.clone();
        stairs_open_no_rails.id = 111;
        stairs_open_no_rails.stairs.side_rails = false;
        assert_single_connected_watertight_shell(
            &build_single_object_mesh(&scene, &stairs_open_no_rails, None),
            "stairs_2x1_open_no_rails",
        );

        let mut ladder_obj = VectorObject {
            id: 12,
            name: "Ladder1x1".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::Rectangle {
                min: [5.0, 4.5],
                max: [6.0, 5.5],
                rotation_rad: std::f32::consts::FRAC_PI_2,
            },
            fill_mode: FillMode::Ladder,
            floor: None,
            ladder: LadderConfig {
                material: ConnectorMaterial::Wood,
                rung_count: 7,
                rail_thickness_mm: 3.2,
                lean_angle_deg: 12.0,
                cut_upper_floor: true,
            },
            ..floor_base.clone()
        };
        assert_single_connected_watertight_shell(
            &build_single_object_mesh(&scene, &ladder_obj, None),
            "ladder_1x1_leaning_wood",
        );

        let mut ladder_vert = ladder_obj.clone();
        ladder_vert.id = 13;
        ladder_vert.ladder.lean_angle_deg = 0.0;
        ladder_vert.ladder.material = ConnectorMaterial::Iron;
        assert_single_connected_watertight_shell(
            &build_single_object_mesh(&scene, &ladder_vert, None),
            "ladder_1x1_vertical_iron",
        );

        let upper_floor = VectorObject {
            id: 20,
            name: "UpperFloor".into(),
            visible: true,
            floor_level: 1,
            kind: ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [7.0, 7.0],
                rotation_rad: 0.0,
            },
            fill_mode: FillMode::Floor,
            floor: Some(FloorConfig::default()),
            ..floor_base.clone()
        };

        scene.objects.push(stairs_solid.clone());
        scene.objects.push(ladder_obj.clone());
        scene.objects.push(upper_floor.clone());

        let auto_fps = build_floor_footprints_for_scene_mm(&scene.objects[2], &scene);
        assert_eq!(auto_fps.len(), 1);
        assert_eq!(
            auto_fps[0].holes_cw.len(),
            2,
            "Floor 2 must automatically get 2 holes for Stairs + Ladder below"
        );
        let full_mesh = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&full_mesh, "two_story_floor_holes_stairs_ladder_scene");

        // Edge-notched mezzanine check: stairs straddling upper floor edge produces a watertight notch
        let edge_upper = VectorObject {
            id: 21,
            name: "MezzanineEdge".into(),
            floor_level: 1,
            kind: ShapeKind::Rectangle {
                min: [2.5, 1.0],
                max: [7.0, 7.0],
                rotation_rad: 0.0,
            },
            ..upper_floor.clone()
        };
        scene.objects[2] = edge_upper;
        assert_watertight_2_manifold(
            &build_scene_mesh(&scene, None),
            "mezzanine_edge_notched_stairs",
        );

        // Disabling cut_upper_floor leaves Floor 2 without connector holes
        stairs_solid.stairs.cut_upper_floor = false;
        ladder_obj.ladder.cut_upper_floor = false;
        scene.objects[0] = stairs_solid;
        scene.objects[1] = ladder_obj;
        let uncut_fps = build_floor_footprints_for_scene_mm(&scene.objects[2], &scene);
        assert_eq!(uncut_fps.len(), 1);
        assert!(uncut_fps[0].holes_cw.is_empty());

        // Legacy VectorObject JSON without `stairs` / `ladder` fields deserializes with defaults
        let legacy_obj_json = r#"{
            "id":99,"name":"OldWall","visible":true,"floor_level":0,
            "kind":{"Rectangle":{"min":[0.0,0.0],"max":[2.0,2.0]}},
            "fill_mode":"Hollow","custom_height_mm":null,"custom_thickness_mm":null
        }"#;
        let legacy_obj: VectorObject =
            serde_json::from_str(legacy_obj_json).expect("legacy VectorObject json");
        assert_eq!(legacy_obj.stairs.step_count, 8);
        assert!(legacy_obj.stairs.cut_upper_floor);
        assert_eq!(legacy_obj.ladder.rung_count, 7);
    }

    #[test]
    fn per_floor_combined_mesh_and_zip_export_work() {
        let mut scene = SceneConfig::empty();
        scene.floors.enabled = true;
        scene.floors.count = 2;

        let make_obj = |id: u64,
                        name: &str,
                        floor_level: u32,
                        visible: bool,
                        kind: ShapeKind,
                        fill_mode: FillMode| VectorObject {
            id,
            name: name.into(),
            visible,
            floor_level,
            kind,
            fill_mode,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: if fill_mode == FillMode::Floor {
                Some(FloorConfig::default())
            } else {
                None
            },
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(),
            pin_holes: Vec::new(),
            stairs: StairsConfig::default(),
            ladder: LadderConfig::default(),
        };

        // Floor 1: hollow wall perimeter + Stairs with automatic upper-floor cutout
        scene.objects.push(make_obj(
            1,
            "Floor1Walls",
            0,
            true,
            ShapeKind::Rectangle {
                min: [0.5, 0.5],
                max: [6.5, 6.5],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        ));
        scene.objects.push(make_obj(
            2,
            "Floor1Stairs",
            0,
            true,
            ShapeKind::Rectangle {
                min: [1.5, 1.5],
                max: [3.5, 2.5],
                rotation_rad: 0.0,
            },
            FillMode::Stairs,
        ));

        // Floor 2: hollow wall + standalone floor (overlapping Floor 1 stairs) + hidden object
        scene.objects.push(make_obj(
            3,
            "Floor2Walls",
            1,
            true,
            ShapeKind::Rectangle {
                min: [0.5, 0.5],
                max: [6.5, 6.5],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        ));
        scene.objects.push(make_obj(
            4,
            "Floor2Slab",
            1,
            true,
            ShapeKind::Rectangle {
                min: [0.5, 0.5],
                max: [6.5, 6.5],
                rotation_rad: 0.0,
            },
            FillMode::Floor,
        ));
        scene.objects.push(make_obj(
            5,
            "HiddenFloor2Obj",
            1,
            false,
            ShapeKind::Rectangle {
                min: [4.5, 4.5],
                max: [5.5, 5.5],
                rotation_rad: 0.0,
            },
            FillMode::Filled,
        ));

        let f1_mesh = build_floor_mesh(&scene, 0, None, true);
        let f2_grounded = build_floor_mesh(&scene, 1, None, true);
        let f2_stacked = build_floor_mesh(&scene, 1, None, false);

        assert_watertight_2_manifold(&f1_mesh, "per_floor_f1");
        assert_watertight_2_manifold(&f2_grounded, "per_floor_f2_grounded");
        assert_watertight_2_manifold(&f2_stacked, "per_floor_f2_stacked");

        let z_bounds = |m: &WallMesh| -> (f32, f32) {
            let min_z = m.vertices.iter().map(|v| v.position[2]).fold(f32::MAX, f32::min);
            let max_z = m.vertices.iter().map(|v| v.position[2]).fold(f32::MIN, f32::max);
            (min_z, max_z)
        };
        let (f1_min, _) = z_bounds(&f1_mesh);
        let (f2g_min, f2g_max) = z_bounds(&f2_grounded);
        let (f2s_min, f2s_max) = z_bounds(&f2_stacked);
        let step_z = scene.floor_base_z_mm(1);

        assert!(f1_min.abs() < 0.05, "Floor 1 min Z expected ~0, got {f1_min}");
        assert!(
            f2g_min.abs() < 0.05,
            "Grounded Floor 2 min Z expected ~0, got {f2g_min}"
        );
        assert!(
            (f2s_min - step_z).abs() < 0.05,
            "Stacked Floor 2 min Z expected ~{step_z}, got {f2s_min}"
        );
        assert!(
            ((f2s_max - f2g_max) - step_z).abs() < 0.05,
            "Grounded Floor 2 height offset mismatch: stacked max={f2s_max}, grounded max={f2g_max}, step={step_z}"
        );

        let full_scene = build_scene_mesh(&scene, None);
        assert_eq!(
            f1_mesh.triangle_count() + f2_grounded.triangle_count(),
            full_scene.triangle_count(),
            "Sum of per-floor triangle counts must match full scene (including Floor 2 stairwell hole and excluding hidden objects)"
        );
        assert_eq!(
            build_floor_mesh(&scene, 2, None, true).triangle_count(),
            0,
            "Inactive/empty floor level must produce 0 triangles"
        );

        let mut items: Vec<(String, WallMesh)> = Vec::new();
        for obj in &scene.objects {
            if scene.is_object_active_in_scene(obj) {
                let m = build_single_object_mesh(&scene, obj, None);
                items.push((format!("{}_{}", obj.name, obj.id), m));
            }
        }
        items.push(("floor_1_combined".into(), f1_mesh));
        items.push(("floor_2_combined".into(), f2_grounded));
        items.push(("dungeonwalls_combined_scene".into(), full_scene));
        let layout_json = serde_json::to_vec_pretty(&scene).expect("serialize scene");
        let zip_bytes =
            build_scene_zip(&items, StlFormat::Binary, Some(&layout_json)).expect("build zip");

        let mut archive = ZipArchive::new(Cursor::new(zip_bytes)).expect("read zip");
        let names: Vec<String> = (0..archive.len())
            .map(|i| archive.by_index(i).unwrap().name().to_string())
            .collect();
        for expected in [
            "floor1walls_1.stl",
            "floor1stairs_2.stl",
            "floor2walls_3.stl",
            "floor2slab_4.stl",
            "floor_1_combined.stl",
            "floor_2_combined.stl",
            "dungeonwalls_combined_scene.stl",
            "dungeonwalls_layout.json",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "Missing expected ZIP entry {expected}; got {names:?}"
            );
        }
        assert!(
            !names.iter().any(|n| n.contains("hiddenfloor2obj")),
            "Hidden object should not appear in ZIP: {names:?}"
        );
    }

    fn mesh_signed_volume_mm3(mesh: &WallMesh) -> f64 {
        let mut vol6 = 0.0_f64;
        for tri in mesh.indices.chunks_exact(3) {
            let a = glam::Vec3::from_array(mesh.vertices[tri[0] as usize].position).as_dvec3();
            let b = glam::Vec3::from_array(mesh.vertices[tri[1] as usize].position).as_dvec3();
            let c = glam::Vec3::from_array(mesh.vertices[tri[2] as usize].position).as_dvec3();
            vol6 += a.dot(b.cross(c));
        }
        vol6 / 6.0
    }

    fn ray_triangle_hit_count(
        mesh: &WallMesh,
        orig: glam::Vec3,
        dir: glam::Vec3,
        t_max: f32,
    ) -> usize {
        let mut hits = 0usize;
        for tri in mesh.indices.chunks_exact(3) {
            let v0 = glam::Vec3::from_array(mesh.vertices[tri[0] as usize].position);
            let v1 = glam::Vec3::from_array(mesh.vertices[tri[1] as usize].position);
            let v2 = glam::Vec3::from_array(mesh.vertices[tri[2] as usize].position);
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let h = dir.cross(e2);
            let a = e1.dot(h);
            if a.abs() < 1e-6 {
                continue;
            }
            let f = 1.0 / a;
            let s = orig - v0;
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
            if t > 1e-4 && t < t_max {
                hits += 1;
            }
        }
        hits
    }

    #[test]
    fn hollow_roofs_and_dormer_windows_are_watertight_and_open_to_cavity() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 0.8;
        scene.texture.mesh_step_mm = 2.0;

        // 1. Legacy RoofConfig JSON without wall_thickness_mm defaults cleanly to 3.0 mm
        let legacy_cfg: RoofConfig = serde_json::from_str(r#"{"rect_style":"Gable"}"#).unwrap();
        assert!((legacy_cfg.wall_thickness_mm - 3.0).abs() < 1e-4);

        let base_obj = |id: u64, name: &str, kind: ShapeKind, fill_mode: FillMode| VectorObject {
            id,
            name: name.into(),
            visible: true,
            floor_level: 0,
            kind,
            fill_mode,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(),
            pin_holes: Vec::new(),
            stairs: StairsConfig::default(),
            ladder: LadderConfig::default(),
        };

        // supports_windows vs supports_doors behavior across FillModes
        let roof_flag = base_obj(
            1,
            "Roof",
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Roof,
        );
        assert!(roof_flag.supports_windows());
        assert!(!roof_flag.supports_doors());
        let filled_flag = base_obj(
            2,
            "Filled",
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Filled,
        );
        assert!(!filled_flag.supports_windows());

        // 2. Hollow filament volume savings across all roof shapes & styles
        // 4x3" rectangle = 101.6 x 76.2 mm; eave = 4 mm, roof_h = 24 mm -> analytical solid Gable = 101.6 * 76.2 * (4 + 12) = 123,870 mm3
        let mut gable_thin = roof_flag.clone();
        gable_thin.roof.rect_style = RectRoofStyle::Gable;
        gable_thin.roof.eave_height_mm = 4.0;
        gable_thin.roof.roof_height_mm = 24.0;
        gable_thin.roof.wall_thickness_mm = 2.0;
        gable_thin.roof.relief_depth_mm = 0.0;
        let m_gable_thin = build_single_object_mesh(&scene, &gable_thin, None);
        assert_watertight_2_manifold(&m_gable_thin, "hollow_gable_2mm");
        let v_thin = mesh_signed_volume_mm3(&m_gable_thin);

        let mut gable_thick = gable_thin.clone();
        gable_thick.roof.wall_thickness_mm = 5.0;
        let m_gable_thick = build_single_object_mesh(&scene, &gable_thick, None);
        assert_watertight_2_manifold(&m_gable_thick, "hollow_gable_5mm");
        let v_thick = mesh_signed_volume_mm3(&m_gable_thick);

        let solid_gable_vol = 101.6_f64 * 76.2 * (4.0 + 12.0);
        assert!(
            v_thin > 5_000.0 && v_thin < solid_gable_vol * 0.45,
            "2mm hollow gable volume ({v_thin:.0}) should be < 45% of solid ({solid_gable_vol:.0})"
        );
        assert!(
            v_thick < solid_gable_vol * 0.65 && v_thin < v_thick,
            "5mm hollow gable volume ({v_thick:.0}) should exceed 2mm ({v_thin:.0}) while beating solid"
        );

        for style in RectRoofStyle::ALL {
            let mut r = roof_flag.clone();
            r.roof.rect_style = style;
            r.roof.roof_height_mm = 24.0;
            r.roof.eave_height_mm = 4.0;
            r.roof.wall_thickness_mm = 3.0;
            let m = build_single_object_mesh(&scene, &r, Some(&hm));
            assert_watertight_2_manifold(&m, &format!("hollow_rect_{}", style.label()));
            let vol = mesh_signed_volume_mm3(&m);
            assert!(vol > 10_000.0 && vol < solid_gable_vol * 0.70);
        }

        // 3. Dormers on Rectangle (Pyramidal, Gable, Gambrel, Shed) + Gable/Shed vertical walls
        for style in RectRoofStyle::ALL {
            for &shape in &WindowShape::ALL {
                let mut r = roof_flag.clone();
                r.roof.rect_style = style;
                r.roof.eave_height_mm = 3.5;
                r.roof.roof_height_mm = 26.0;
                r.roof.wall_thickness_mm = 3.0;
                r.roof.stone_struts = style == RectRoofStyle::Pyramidal;
                // Rectangle CCW t: 0.0..~0.285 bottom (south sloped face), ~0.285..0.50 east gable/side
                r.windows = vec![
                    WallWindow {
                        id: 501,
                        t: 0.14,
                        width_squares: 0.75,
                        height_mm: 10.0,
                        sill_height_mm: 7.5,
                        height_pct: None,
                        custom_frame: Some(if shape == WindowShape::Square {
                            WindowFrameStyle::WoodenMullions
                        } else {
                            WindowFrameStyle::StoneFrame
                        }),
                        custom_shape: Some(shape),
                    },
                    WallWindow {
                        id: 502,
                        t: 0.39,
                        width_squares: 0.60,
                        height_mm: 9.0,
                        sill_height_mm: 5.0,
                        height_pct: None,
                        custom_frame: Some(WindowFrameStyle::WoodenFrame),
                        custom_shape: Some(shape),
                    },
                ];
                let m = build_single_object_mesh(&scene, &r, Some(&hm));
                assert_watertight_2_manifold(
                    &m,
                    &format!("dormer_{}_{}", style.label(), shape.short_label()),
                );
            }
        }

        // 4. Perimeter alignment & open-to-cavity raycast verification (Gable + Pyramidal dormers)
        for style in [RectRoofStyle::Gable, RectRoofStyle::Pyramidal] {
            let mut plain_scene = SceneConfig::empty();
            plain_scene.texture.preset = PresetTexture::None;
            plain_scene.texture.relief_depth_mm = 0.0;
            let mut r = roof_flag.clone();
            r.roof.rect_style = style;
            r.roof.eave_height_mm = 3.5;
            r.roof.roof_height_mm = 26.0;
            r.roof.wall_thickness_mm = 3.0;
            r.roof.relief_depth_mm = 0.0;
            r.windows = vec![WallWindow {
                id: 601,
                t: 0.142, // Center of south face ([1..5] at y=1.0 -> u_mid=50.8 -> world (76.2, 25.4))
                width_squares: 0.75,
                height_mm: 10.0,
                sill_height_mm: 7.5,
                height_pct: None,
                custom_frame: Some(WindowFrameStyle::None),
                custom_shape: Some(WindowShape::Square),
            }];
            let m = build_single_object_mesh(&plain_scene, &r, None);
            assert_watertight_2_manifold(&m, &format!("dormer_raycast_{}", style.label()));

            // Outer boundary alignment: no vertex may overhang outside 2D [1..5] x [1..4] inches ([25.4..127] x [25.4..101.6] mm)
            for v in &m.vertices {
                assert!(
                    v.position[0] >= 25.35
                        && v.position[0] <= 127.05
                        && v.position[1] >= 25.35
                        && v.position[1] <= 101.65,
                    "Dormer vertex {:?} overhung outside 2D perimeter bounds on {}",
                    v.position,
                    style.label()
                );
            }

            // Unobstructed ray straight through dormer opening into hollow cavity
            let mid_x = 76.2_f32;
            let start_y = 15.0_f32; // outside south perimeter (y = 25.4)
            let cavity_y = 63.5_f32; // dead center of 1..4" hollow roof cavity
            let travel = cavity_y - start_y;
            let hits_open = ray_triangle_hit_count(
                &m,
                glam::Vec3::new(mid_x, start_y, 12.5),
                glam::Vec3::Y,
                travel,
            );
            assert_eq!(
                hits_open,
                0,
                "Ray through dormer opening on {} should enter hollow interior unobstructed, got {hits_open} hits",
                style.label()
            );

            // Solid wall below sill hits both outer & inner faces (2 hits)
            let hits_apron = ray_triangle_hit_count(
                &m,
                glam::Vec3::new(mid_x, start_y, 3.0),
                glam::Vec3::Y,
                travel,
            );
            assert!(
                hits_apron >= 2,
                "Ray below dormer sill on {} should hit outer & inner apron wall (>= 2 hits), got {hits_apron}",
                style.label()
            );

            // Dormer header/roof above window hits >= 2 triangles
            let hits_header = ray_triangle_hit_count(
                &m,
                glam::Vec3::new(mid_x, start_y, 19.0),
                glam::Vec3::Y,
                travel,
            );
            assert!(
                hits_header >= 2,
                "Ray through dormer header/roof on {} should hit >= 2 triangles, got {hits_header}",
                style.label()
            );
        }

        // 5. Dormer windows on Circle, Regular Hexagon, Concave L-Poly, & Closed Freehand
        let mut circle_dormer = base_obj(
            10,
            "TowerDormer",
            ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 24,
            },
            FillMode::Roof,
        );
        circle_dormer.roof.roof_height_mm = 26.0;
        circle_dormer.roof.eave_height_mm = 3.5;
        circle_dormer.roof.stone_struts = true;
        circle_dormer.windows = vec![
            WallWindow::new(701, 0.0, 0.5, 8.0, 6.5),
            WallWindow::new(702, 0.5, 0.5, 8.0, 6.5),
        ];
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &circle_dormer, Some(&hm)),
            "circle_roof_two_dormers",
        );

        let mut hex_dormer = base_obj(
            11,
            "HexDormer",
            ShapeKind::Polygon {
                points: Vec::new(),
                holes: Vec::new(),
                regular_info: Some(RegularPolyInfo {
                    center: [4.0, 4.0],
                    radius: 1.5,
                    sides: 6,
                    rotation_rad: 0.0,
                }),
            },
            FillMode::Roof,
        );
        hex_dormer.roof.roof_height_mm = 26.0;
        hex_dormer.roof.eave_height_mm = 3.5;
        hex_dormer.windows = vec![WallWindow::new(703, 0.08, 0.5, 8.0, 6.5)];
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &hex_dormer, Some(&hm)),
            "hex_roof_dormer",
        );

        let mut fh_dormer = base_obj(
            12,
            "FreehandDormer",
            ShapeKind::FreehandSquiggle {
                points: vec![
                    [1.2, 2.0],
                    [2.2, 1.2],
                    [3.8, 1.4],
                    [4.8, 2.3],
                    [4.5, 3.8],
                    [3.2, 3.3],
                    [2.0, 4.1],
                    [1.0, 3.2],
                ],
                closed: true,
                smooth_passes: 2,
                snap_points: false,
            },
            FillMode::Roof,
        );
        fh_dormer.roof.roof_height_mm = 26.0;
        fh_dormer.roof.eave_height_mm = 3.5;
        fh_dormer.windows = vec![WallWindow::new(704, 0.15, 0.5, 8.0, 6.5)];
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &fh_dormer, Some(&hm)),
            "freehand_roof_dormer",
        );
    }

    fn ray_first_hit_t(mesh: &WallMesh, orig: glam::Vec3, dir: glam::Vec3) -> Option<f32> {
        let mut best: Option<f32> = None;
        for tri in mesh.indices.chunks_exact(3) {
            let v0 = glam::Vec3::from_array(mesh.vertices[tri[0] as usize].position);
            let v1 = glam::Vec3::from_array(mesh.vertices[tri[1] as usize].position);
            let v2 = glam::Vec3::from_array(mesh.vertices[tri[2] as usize].position);
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let h = dir.cross(e2);
            let a = e1.dot(h);
            if a.abs() < 1e-6 {
                continue;
            }
            let f = 1.0 / a;
            let s = orig - v0;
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
            if t > 1e-4 && best.map_or(true, |b| t < b) {
                best = Some(t);
            }
        }
        best
    }

    #[test]
    fn alignment_pin_holes_bridge_floors_watertight_and_suppress_non_flat_tops() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        // 1. Legacy VectorObject JSON without pin_holes deserializes cleanly
        let mut scene = SceneConfig::empty();
        scene.floors.enabled = true;
        scene.floors.count = 2;
        scene.wall.height_mm = 25.4;
        scene.wall.thickness_mm = 6.35;
        scene.wall.top_style = TopStyle::Flat;
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.texture_top = false;

        let legacy_json = r#"{
            "id": 99,
            "name": "Legacy",
            "visible": true,
            "kind": { "StraightPolyline": { "points": [[1.0, 1.0], [3.0, 1.0]], "closed": false } },
            "fill_mode": "Hollow",
            "custom_height_mm": null,
            "custom_thickness_mm": null
        }"#;
        let legacy_obj: VectorObject = serde_json::from_str(legacy_json).unwrap();
        assert!(legacy_obj.pin_holes.is_empty());

        let make_wall = |id: u64, name: &str, floor_level: u32, min: [f32; 2], max: [f32; 2]| {
            VectorObject {
                id,
                name: name.into(),
                visible: true,
                floor_level,
                kind: ShapeKind::Rectangle {
                    min,
                    max,
                    rotation_rad: 0.0,
                },
                fill_mode: FillMode::Hollow,
                custom_height_mm: None,
                custom_thickness_mm: None,
                custom_top_style: None,
                overrides: ObjectOverrides::default(),
                doors: Vec::new(),
                windows: Vec::new(),
                floor: None,
                rocks: RocksConfig::default(),
                roof: RoofConfig::default(),
                columns: Vec::new(),
                pin_holes: Vec::new(),
                stairs: StairsConfig::default(),
                ladder: LadderConfig::default(),
            }
        };

        // 2. Stacked 2-floor walls with two 2.5mm x 3.0mm filament alignment pin holes on Floor 0
        // Perimeter of [1..5, 1..4] is 14 sq:
        // t = 2/14 -> (3.0, 1.0) sq = (76.2, 25.4) mm (south midline)
        // t = 5.5/14 -> (5.0, 2.5) sq = (127.0, 63.5) mm (east midline)
        let mut f0_wall = make_wall(1, "F0_Wall", 0, [1.0, 1.0], [5.0, 4.0]);
        f0_wall.pin_holes = vec![
            WallPinHole::new(501, 2.0 / 14.0, 2.5, 3.0),
            WallPinHole::new(502, 5.5 / 14.0, 2.5, 3.0),
        ];
        let f1_wall = make_wall(2, "F1_Wall", 1, [1.0, 1.0], [5.0, 4.0]);
        let f1_offset = make_wall(3, "F1_Offset", 1, [6.0, 1.0], [7.5, 3.5]);

        scene.objects = vec![f0_wall.clone(), f1_wall.clone(), f1_offset.clone()];
        let pin_a = glam::Vec2::new(76.2, 25.4);
        let pin_b = glam::Vec2::new(127.0, 63.5);
        let solid_ref = glam::Vec2::new(82.0, 25.4);
        let wall_h = scene.wall.height_mm;

        let f0_mesh = build_floor_mesh(&scene, 0, Some(&hm), true);
        let f1_mesh = build_floor_mesh(&scene, 1, Some(&hm), true);
        let f1_single = build_single_object_mesh(&scene, &f1_wall, Some(&hm));
        let full_mesh = build_scene_mesh(&scene, Some(&hm));

        assert_watertight_2_manifold(&f0_mesh, "pin_holes_floor0");
        assert_watertight_2_manifold(&f1_mesh, "pin_holes_floor1");
        assert_watertight_2_manifold(&f1_single, "pin_holes_floor1_single");
        assert_watertight_2_manifold(&full_mesh, "pin_holes_full_scene");

        for &pin_xy in &[pin_a, pin_b] {
            // Downward ray from above Floor 0 top passes into 3.0mm blind cavity
            let hit_top_t = ray_first_hit_t(
                &f0_mesh,
                glam::Vec3::new(pin_xy.x, pin_xy.y, wall_h + 10.0),
                -glam::Vec3::Z,
            )
            .expect("top pin ray hit");
            let hit_top_z = (wall_h + 10.0) - hit_top_t;
            assert!(
                (hit_top_z - (wall_h - 3.0)).abs() < 0.08,
                "Expected Floor 0 blind plug at Z={:.2}, got {:.2}",
                wall_h - 3.0,
                hit_top_z
            );

            // Upward ray from below Floor 1 Z=0 passes into matching 3.0mm underside blind cavity
            let hit_bot_t = ray_first_hit_t(
                &f1_mesh,
                glam::Vec3::new(pin_xy.x, pin_xy.y, -5.0),
                glam::Vec3::Z,
            )
            .expect("underside pin ray hit");
            let hit_bot_z = -5.0 + hit_bot_t;
            assert!(
                (hit_bot_z - 3.0).abs() < 0.08,
                "Expected Floor 1 underside plug at Z=3.00, got {:.2}",
                hit_bot_z
            );

            // Single-object export of Floor 1 piece also has the matching underside hole
            let floor1_z = scene.floor_base_z_mm(1);
            let single_hit_t = ray_first_hit_t(
                &f1_single,
                glam::Vec3::new(pin_xy.x, pin_xy.y, floor1_z - 5.0),
                glam::Vec3::Z,
            )
            .expect("single floor 1 underside hit");
            let single_hit_z = (floor1_z - 5.0) + single_hit_t - floor1_z;
            assert!(
                (single_hit_z - 3.0).abs() < 0.08,
                "Single-object Floor 1 underside plug should sit at +3.0 mm, got {:.2}",
                single_hit_z
            );
        }

        // Solid top & solid underside nearby remain un-punched
        let solid_top_z = (wall_h + 10.0)
            - ray_first_hit_t(
                &f0_mesh,
                glam::Vec3::new(solid_ref.x, solid_ref.y, wall_h + 10.0),
                -glam::Vec3::Z,
            )
            .unwrap();
        assert!((solid_top_z - wall_h).abs() < 0.08);
        let solid_bot_z = -5.0
            + ray_first_hit_t(
                &f1_mesh,
                glam::Vec3::new(solid_ref.x, solid_ref.y, -5.0),
                glam::Vec3::Z,
            )
            .unwrap();
        assert!(solid_bot_z.abs() < 0.08);

        // Non-overlapping Floor 1 wall receives no underside hole
        let off_mesh = build_single_object_mesh(&scene, &f1_offset, Some(&hm));
        let floor1_z = scene.floor_base_z_mm(1);
        let off_bot_z = (floor1_z - 5.0)
            + ray_first_hit_t(
                &off_mesh,
                glam::Vec3::new(6.75 * 25.4, 25.4, floor1_z - 5.0),
                glam::Vec3::Z,
            )
            .unwrap()
            - floor1_z;
        assert!(off_bot_z.abs() < 0.08);

        // 3. Suppression: non-flat top styles AND top textures suppress BOTH Floor 0 top and Floor 1 underside holes
        for top_style in [TopStyle::Jagged, TopStyle::Castellation] {
            let mut suppressed = scene.clone();
            suppressed.objects[0].custom_top_style = Some(top_style);
            let m0 = build_floor_mesh(&suppressed, 0, Some(&hm), true);
            let m1 = build_floor_mesh(&suppressed, 1, Some(&hm), true);
            assert_watertight_2_manifold(&m0, &format!("suppressed_{:?}_f0", top_style));
            assert_watertight_2_manifold(&m1, &format!("suppressed_{:?}_f1", top_style));
            let b_z = -5.0
                + ray_first_hit_t(&m1, glam::Vec3::new(pin_a.x, pin_a.y, -5.0), glam::Vec3::Z)
                    .unwrap();
            assert!(
                b_z.abs() < 0.08,
                "{:?} on Floor 0 must suppress Floor 1 underside hole, got Z={:.2}",
                top_style,
                b_z
            );
        }

        // Filled + Domed also suppresses pin holes
        let mut domed_sup = scene.clone();
        domed_sup.objects[0].fill_mode = FillMode::Filled;
        domed_sup.objects[0].custom_top_style = Some(TopStyle::Domed);
        assert!(!domed_sup.objects[0].pin_holes_top_eligible(&domed_sup));
        let m1_domed = build_floor_mesh(&domed_sup, 1, Some(&hm), true);
        assert_watertight_2_manifold(&m1_domed, "suppressed_domed_f1");
        let domed_bot_z = -5.0
            + ray_first_hit_t(
                &m1_domed,
                glam::Vec3::new(pin_a.x, pin_a.y, -5.0),
                glam::Vec3::Z,
            )
            .unwrap();
        assert!(domed_bot_z.abs() < 0.08);

        // Top texture relief active -> suppressed
        let mut tex_sup = scene.clone();
        tex_sup.texture.texture_top = true;
        let m0_tex = build_floor_mesh(&tex_sup, 0, Some(&hm), true);
        let m1_tex = build_floor_mesh(&tex_sup, 1, Some(&hm), true);
        assert_watertight_2_manifold(&m0_tex, "suppressed_tex_top_f0");
        assert_watertight_2_manifold(&m1_tex, "suppressed_tex_top_f1");
        let tex_bot_z = -5.0
            + ray_first_hit_t(
                &m1_tex,
                glam::Vec3::new(pin_a.x, pin_a.y, -5.0),
                glam::Vec3::Z,
            )
            .unwrap();
        assert!(
            tex_bot_z.abs() < 0.08,
            "texture_top with relief must suppress pin holes, got Z={:.2}",
            tex_bot_z
        );

        // Top texture enabled with grime (no preset heightmap) -> also suppressed
        let mut grime_sup = scene.clone();
        grime_sup.texture.preset = PresetTexture::None;
        grime_sup.texture.texture_top = true;
        grime_sup.texture.grime_enabled = true;
        grime_sup.texture.grime_depth_mm = 0.7;
        assert!(!grime_sup.objects[0].pin_holes_top_eligible(&grime_sup));
        let m1_grime = build_floor_mesh(&grime_sup, 1, None, true);
        assert_watertight_2_manifold(&m1_grime, "suppressed_grime_top_f1");
        let grime_bot_z = -5.0
            + ray_first_hit_t(
                &m1_grime,
                glam::Vec3::new(pin_a.x, pin_a.y, -5.0),
                glam::Vec3::Z,
            )
            .unwrap();
        assert!(grime_bot_z.abs() < 0.08);

        // 4. Overhanging Floor 1 Hollow Roof enclosing pin_a gets a watertight matching underside hole
        // when the solid eave rim is tall enough to contain the 3.0 mm cavity cleanly
        let mut roof_scene = SceneConfig::empty();
        roof_scene.floors.enabled = true;
        roof_scene.floors.count = 2;
        roof_scene.wall.height_mm = 25.4;
        roof_scene.wall.top_style = TopStyle::Flat;
        roof_scene.texture.preset = PresetTexture::None;
        let mut roof_obj = make_wall(4, "F1_Roof", 1, [0.85, 0.85], [5.15, 4.15]);
        roof_obj.fill_mode = FillMode::Roof;
        roof_obj.roof.wall_thickness_mm = 10.0;
        roof_obj.roof.eave_height_mm = 12.0;
        roof_obj.roof.roof_height_mm = 20.0;
        roof_scene.objects = vec![f0_wall, roof_obj];

        let rf1 = build_floor_mesh(&roof_scene, 1, None, true);
        assert_watertight_2_manifold(&rf1, "pin_hole_overhanging_hollow_roof");
        let rf_bot_z = -5.0
            + ray_first_hit_t(
                &rf1,
                glam::Vec3::new(pin_a.x, pin_a.y, -5.0),
                glam::Vec3::Z,
            )
            .expect("hollow roof underside pin hit");
        assert!(
            (rf_bot_z - 3.0).abs() < 0.08,
            "Hollow roof over Floor 0 pin should have matching 3.0mm underside recess, got Z={:.2}",
            rf_bot_z
        );
    }

    #[test]
    fn select_all_on_active_floor_and_60x60_canvas_limits_work() {
        let mut scene = SceneConfig::empty();
        scene.floors.enabled = true;
        scene.floors.count = 3;
        scene.floors.active_floor = 0;

        let f0_vis = scene.add_object(
            "F0Vis".to_string(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [3.0, 3.0],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );
        let f0_hid = scene.add_object(
            "F0Hid".to_string(),
            ShapeKind::Rectangle {
                min: [4.0, 1.0],
                max: [6.0, 3.0],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );
        scene.objects.iter_mut().find(|o| o.id == f0_hid).unwrap().visible = false;

        scene.floors.active_floor = 1;
        let f1_a = scene.add_object(
            "F1A".to_string(),
            ShapeKind::Circle {
                center: [5.0, 5.0],
                radius: 1.5,
                segments: 16,
            },
            FillMode::Filled,
        );
        let f1_b = scene.add_object(
            "F1B".to_string(),
            ShapeKind::Rectangle {
                min: [10.0, 10.0],
                max: [14.0, 14.0],
                rotation_rad: 0.0,
            },
            FillMode::Floor,
        );

        // Floor 1 active -> selects only visible Floor 1 objects
        assert_eq!(scene.active_floor_object_ids(), vec![f1_a, f1_b]);

        // Floor 0 active -> selects only visible Floor 0 object
        scene.floors.active_floor = 0;
        assert_eq!(scene.active_floor_object_ids(), vec![f0_vis]);

        // Floors disabled -> still selects only active visible Floor 0 objects
        scene.floors.enabled = false;
        scene.floors.active_floor = 1;
        assert_eq!(scene.active_floor_object_ids(), vec![f0_vis]);

        // 60x60 canvas limits, framing, and 2D fit
        assert!((MAX_GRID_SQUARES - 60.0).abs() < 1e-4);
        scene.grid.width_squares = MAX_GRID_SQUARES;
        scene.grid.height_squares = MAX_GRID_SQUARES;
        assert!((scene.grid.width_in() - 60.0).abs() < 1e-4);
        assert!((scene.grid.height_mm() - 60.0 * 25.4).abs() < 1e-2);

        let cam = OrbitCamera::for_grid(
            scene.grid.width_mm(),
            scene.grid.height_mm(),
            scene.wall.height_mm,
        );
        assert!(cam.distance > 2000.0 && cam.distance <= 5500.0);

        let mut c2d = Canvas2DState::default();
        c2d.fit_grid(
            &scene,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(600.0, 600.0)),
        );
        assert!(c2d.px_per_sq >= 6.0 && c2d.px_per_sq < 16.0);
        assert!((c2d.center_grid.x - 30.0).abs() < 1e-4);
        assert!((c2d.center_grid.y - 30.0).abs() < 1e-4);
    }

    #[test]
    fn ten_floors_stack_watertight() {
        assert_eq!(MAX_FLOORS, 10);
        let mut scene = SceneConfig::empty();
        scene.floors.enabled = true;
        scene.floors.count = MAX_FLOORS;
        scene.floors.active_floor = MAX_FLOORS - 1;

        let f10_id = scene.add_object(
            "Floor10Tower".to_string(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );

        assert_eq!(scene.active_floor_object_ids(), vec![f10_id]);
        let z9 = scene.floor_base_z_mm(9);
        let z8 = scene.floor_base_z_mm(8);
        assert!(z9 > z8 + 1.0);

        let floor10_mesh = build_floor_mesh(&scene, 9, None, false);
        assert_watertight_2_manifold(&floor10_mesh, "floor_10_stacked");
        let min_z = floor10_mesh
            .vertices
            .iter()
            .map(|v| v.position[2])
            .fold(f32::MAX, f32::min);
        assert!((min_z - z9).abs() < 0.05);
    }

    #[test]
    fn geometry_only_preview_and_per_floor_view_toggles_reduce_mesh_and_stay_watertight() {
        let mut scene = SceneConfig::empty();
        scene.floors.enabled = true;
        scene.floors.count = 3;
        scene.floors.active_floor = 2;
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.2;
        scene.texture.mesh_step_mm = 0.8;
        scene.texture.texture_top = true;
        scene.texture.grime_enabled = true;
        scene.texture.grime_depth_mm = 0.6;

        // Floor 1 (level 0): textured hollow wall + textured floor with grid
        scene.floors.active_floor = 0;
        let f0_wall = scene.add_object(
            "F0Wall".to_string(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );
        let f0_floor = scene.add_object(
            "F0Slab".to_string(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Floor,
        );
        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == f0_floor) {
            o.floor = Some(FloorConfig {
                texture: FloorTexture::Cobblestone,
                relief_depth_mm: 0.8,
                show_grid: true,
                ..FloorConfig::default()
            });
        }

        // Floor 2 (level 1): textured rock cluster
        scene.floors.active_floor = 1;
        let f1_rocks = scene.add_object(
            "F1Rocks".to_string(),
            ShapeKind::Rectangle {
                min: [2.0, 2.0],
                max: [4.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Rocks,
        );

        // Floor 3 (level 2): textured hollow roof
        scene.floors.active_floor = 2;
        let f2_roof = scene.add_object(
            "F2Roof".to_string(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Roof,
        );
        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == f2_roof) {
            o.roof.relief_depth_mm = 1.0;
        }

        let hm = Heightmap::from_preset(PresetTexture::StoneBrick).expect("stone preset");
        let full_mesh = build_scene_mesh(&scene, Some(&hm));
        assert_watertight_2_manifold(&full_mesh, "full_textured_multi_floor");

        let fast_mesh = build_scene_mesh_with_options(
            &scene,
            Some(&hm),
            MeshBuildOptions {
                geometry_only: true,
                respect_floor_visibility: false,
                preview_vertex_budget: None,
            },
        );
        assert_watertight_2_manifold(&fast_mesh, "geometry_only_multi_floor");

        assert!(
            fast_mesh.triangle_count() * 3 < full_mesh.triangle_count(),
            "Expected geometry-only preview to dramatically reduce triangles: fast={} vs full={}",
            fast_mesh.triangle_count(),
            full_mesh.triangle_count()
        );
        // Non-destructive: scene's original texture settings are untouched
        assert_eq!(scene.texture.preset, PresetTexture::StoneBrick);
        assert!(scene.texture.grime_enabled);

        // Per-floor view toggle: show only Floor 3 (level 2)
        scene.floors.show_only_floor(2);
        assert!(scene.is_floor_view_visible(2));
        assert!(!scene.is_floor_view_visible(0));
        assert!(!scene.is_floor_view_visible(1));

        let filtered_preview = build_scene_mesh_with_options(
            &scene,
            Some(&hm),
            MeshBuildOptions {
                geometry_only: false,
                respect_floor_visibility: true,
                preview_vertex_budget: None,
            },
        );
        assert_watertight_2_manifold(&filtered_preview, "floor3_only_preview");

        let f2_base_z = scene.floor_base_z_mm(2);
        let min_filtered_z = filtered_preview
            .vertices
            .iter()
            .map(|v| v.position[2])
            .fold(f32::MAX, f32::min);
        assert!(
            min_filtered_z >= f2_base_z - 0.05,
            "Filtered preview should exclude lower floors: min_z={min_filtered_z} vs f2_base_z={f2_base_z}"
        );
        assert!(filtered_preview
            .vertices
            .iter()
            .all(|v| (v.object_id - f2_roof as f32).abs() < 0.1));
        assert!(!filtered_preview
            .vertices
            .iter()
            .any(|v| (v.object_id - f0_wall as f32).abs() < 0.1
                || (v.object_id - f1_rocks as f32).abs() < 0.1));

        // Unfiltered export mesh still includes Floor 1 at Z = 0
        let export_all = build_scene_mesh(&scene, Some(&hm));
        let min_export_z = export_all
            .vertices
            .iter()
            .map(|v| v.position[2])
            .fold(f32::MAX, f32::min);
        assert!(min_export_z.abs() < 0.5);

        // Legacy JSON without hidden_floors keeps all floors visible
        let legacy_floors: crate::model::BuildingFloorsConfig =
            serde_json::from_str(r#"{"enabled":true,"count":4,"active_floor":1}"#)
                .expect("legacy floors deserialize");
        assert!(legacy_floors.hidden_floors.is_empty());
        assert!(!legacy_floors.has_hidden_floors());
    }

    #[test]
    fn doors_and_windows_height_pct_centering_floor_lock_and_no_floor_protrusion() {
        // 1. Legacy JSON deserializes safely without height_pct
        let legacy_door: WallDoor = serde_json::from_str(r#"{"id":1,"t":0.5,"width_squares":1.0}"#)
            .expect("legacy door");
        assert!((legacy_door.height_pct - 100.0).abs() < 1e-4);
        let legacy_win: WallWindow = serde_json::from_str(
            r#"{"id":2,"t":0.5,"width_squares":0.75,"height_mm":18.0,"sill_height_mm":18.0}"#,
        )
        .expect("legacy win");
        assert_eq!(legacy_win.height_pct, None);

        // 2. Doors locked to floor (Z = 0) with upper wall headers at 20% and 60% height, plus 100% never protruding above wall/floor
        let mut scene = SceneConfig::empty();
        scene.floors.enabled = true;
        scene.floors.count = 2;
        scene.wall.height_mm = 25.4;
        scene.texture.preset = PresetTexture::None;
        let f1_base_z = scene.floor_base_z_mm(1);

        let mut door_wall = VectorObject {
            id: 10,
            name: "DoorPctWall".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: vec![WallDoor::new_with_height_pct(11, 0.5, 1.0, 50.0)],
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(),
            pin_holes: Vec::new(),
            stairs: StairsConfig::default(),
            ladder: LadderConfig::default(),
        };

        // 50% door: open near floor (Z=5mm), solid header above midpoint (Z=20mm), watertight
        assert!((door_opening_top_z(50.0, 25.4) - 12.7).abs() < 1e-4);
        let mid_x = 3.0 * 25.4;
        let mid_y = 2.0 * 25.4;
        let m_50 = build_single_object_mesh(&scene, &door_wall, None);
        assert_watertight_2_manifold(&m_50, "door_50_pct");
        let hits_low = ray_triangle_hit_count(
            &m_50,
            glam::Vec3::new(mid_x, mid_y - 30.0, 5.0),
            glam::Vec3::Y,
            60.0,
        );
        assert_eq!(hits_low, 0, "50% door must remain open near floor (Z=5mm)");
        let hits_header = ray_triangle_hit_count(
            &m_50,
            glam::Vec3::new(mid_x, mid_y - 30.0, 20.0),
            glam::Vec3::Y,
            60.0,
        );
        assert!(hits_header >= 2, "50% door must have solid header at Z=20mm");

        // All DoorFrameStyles with & without lintels across 20%, 60%, 100%: zero protrusion above f1_base_z!
        for pct in [20.0_f32, 60.0, 100.0] {
            for style in DoorFrameStyle::ALL {
                for lintel in [false, true] {
                    let mut s = scene.clone();
                    s.wall.door_frame_style = style;
                    s.wall.door_frame_lintel = lintel;
                    let mut w = door_wall.clone();
                    w.doors[0].height_pct = pct;
                    let m = build_single_object_mesh(&s, &w, None);
                    assert_watertight_2_manifold(
                        &m,
                        &format!("door_{pct}_{}_{lintel}", style.short_label()),
                    );
                    let max_z = m
                        .vertices
                        .iter()
                        .map(|v| v.position[2])
                        .fold(f32::MIN, f32::max);
                    assert!(
                        max_z <= scene.wall.height_mm + 1e-4,
                        "Door wall ({pct}%, {:?}, lintel={lintel}) exceeded wall height: max_z={max_z:.3} > wall_h={:.3}",
                        style,
                        scene.wall.height_mm
                    );
                    let max_frame_z = m
                        .vertices
                        .iter()
                        .filter(|v| v.material_id >= 1.5)
                        .map(|v| v.position[2])
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_frame_z <= f1_base_z + 1e-4,
                        "Door frame ({pct}%, {:?}, lintel={lintel}) protruded into Floor 1: max_frame_z={max_frame_z:.3} > f1_base_z={f1_base_z:.3}",
                        style
                    );
                }
            }
        }

        // 3. Windows centered on face midpoint and scaling cleanly 20% -> 100% without protrusion
        door_wall.doors.clear();
        let wall_h_50 = 50.8_f32;
        scene.wall.height_mm = wall_h_50;
        let (s20, h20) = window_vertical_bounds_for_window(
            &WallWindow::new_with_height_pct(1, 0.5, 0.75, 20.0),
            wall_h_50,
        );
        let (s50, h50) = window_vertical_bounds_for_window(
            &WallWindow::new_with_height_pct(2, 0.5, 0.75, 50.0),
            wall_h_50,
        );
        let (s100, h100) = window_vertical_bounds_for_window(
            &WallWindow::new_with_height_pct(3, 0.5, 0.75, 100.0),
            wall_h_50,
        );
        assert!(((s20 + h20) * 0.5 - wall_h_50 * 0.5).abs() < 0.05);
        assert!(((s50 + h50) * 0.5 - wall_h_50 * 0.5).abs() < 0.05);
        assert!(((s100 + h100) * 0.5 - wall_h_50 * 0.5).abs() < 0.05);
        assert!((h20 - s20) < (h50 - s50) && (h50 - s50) < (h100 - s100));

        for pct in [20.0_f32, 50.0, 100.0] {
            for shape in WindowShape::ALL {
                let mut s = scene.clone();
                s.wall.window_frame_style = WindowFrameStyle::StoneFrame;
                s.wall.window_shape = shape;
                let mut w = door_wall.clone();
                w.windows = vec![WallWindow::new_with_height_pct(21, 0.5, 0.75, pct)];
                let m = build_single_object_mesh(&s, &w, None);
                assert_watertight_2_manifold(&m, &format!("win_{pct}_{}", shape.short_label()));
                let max_z = m
                    .vertices
                    .iter()
                    .map(|v| v.position[2])
                    .fold(f32::MIN, f32::max);
                assert!(
                    max_z <= wall_h_50 + 1e-4,
                    "Window ({pct}%, {:?}) exceeded wall height: max_z={max_z:.3} > {wall_h_50}",
                    shape
                );
            }
        }
        // Verify raycast open at midpoint for 50% Square window without frame
        let mut s_open = scene.clone();
        s_open.wall.window_frame_style = WindowFrameStyle::None;
        door_wall.windows = vec![WallWindow::new_with_height_pct(22, 0.5, 0.75, 50.0)];
        let m_win50 = build_single_object_mesh(&s_open, &door_wall, None);
        assert_eq!(
            ray_triangle_hit_count(
                &m_win50,
                glam::Vec3::new(mid_x, mid_y - 30.0, wall_h_50 * 0.5),
                glam::Vec3::Y,
                60.0
            ),
            0,
            "50% window should be centered and open at face midpoint"
        );
        assert!(
            ray_triangle_hit_count(
                &m_win50,
                glam::Vec3::new(mid_x, mid_y - 30.0, 5.0),
                glam::Vec3::Y,
                60.0
            ) >= 2,
            "50% window should have solid wall apron below sill"
        );

        // 4. Roof dormer windows also support height_pct cleanly
        let mut roof_obj = door_wall.clone();
        roof_obj.fill_mode = FillMode::Roof;
        roof_obj.kind = ShapeKind::Rectangle {
            min: [1.0, 1.0],
            max: [5.0, 4.0],
            rotation_rad: 0.0,
        };
        roof_obj.roof.rect_style = RectRoofStyle::Gable;
        roof_obj.roof.eave_height_mm = 4.0;
        roof_obj.roof.roof_height_mm = 26.0;
        roof_obj.windows = vec![
            WallWindow::new_with_height_pct(31, 0.142, 0.75, 50.0),
            WallWindow::new_with_height_pct(32, 0.39, 0.65, 65.0),
        ];
        let m_roof = build_single_object_mesh(&scene, &roof_obj, None);
        assert_watertight_2_manifold(&m_roof, "roof_windows_height_pct");
    }

    #[test]
    fn delete_vertex_breaks_filled_region_into_open_vector_and_tall_rooftops_work() {
        // 1. Deleting a vertex of a Filled Polygon breaks it into an open vector chain
        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::None;
        let _poly_id = scene.add_object(
            "FilledRoom".to_string(),
            ShapeKind::Polygon {
                points: vec![[1.0, 1.0], [4.0, 1.0], [4.0, 4.0], [1.0, 4.0]],
                regular_info: None,
                holes: Vec::new(),
            },
            FillMode::Filled,
        );
        scene.objects[0].floor = Some(FloorConfig::default());
        scene.objects[0].columns = vec![
            WallColumn::new(101, 0, ColumnShape::Cylinder, ColumnMaterial::Stone, 10.0),
            WallColumn::new(102, 2, ColumnShape::Square, ColumnMaterial::Wood, 10.0),
        ];

        // Delete vertex #2 (index 1: [4.0, 1.0]): loop breaks -> [4.0, 4.0] -> [1.0, 4.0] -> [1.0, 1.0]
        let msg = delete_object_vertex(&mut scene.objects[0], 1).expect("delete poly vertex");
        assert!(msg.contains("open vector"));
        assert_eq!(scene.objects[0].fill_mode, FillMode::Hollow);
        assert!(scene.objects[0].floor.is_none());
        assert!(!scene.objects[0].kind.is_enclosed());
        assert_eq!(
            scene.objects[0].columns.iter().map(|c| (c.id, c.vertex_idx)).collect::<Vec<_>>(),
            vec![(101, 2), (102, 0)]
        );
        if let ShapeKind::StraightPolyline { points, closed } = &scene.objects[0].kind {
            assert!(!closed);
            assert_eq!(points, &vec![[4.0, 4.0], [1.0, 4.0], [1.0, 1.0]]);
        } else {
            panic!("Expected open StraightPolyline after deleting polygon vertex");
        }
        let open_mesh = build_single_object_mesh(&scene, &scene.objects[0], None);
        assert_watertight_2_manifold(&open_mesh, "broken_poly_open_vector");

        // 2. Round-trip back to an enclosed filled region by adding a closing vector & merging
        scene.objects[0].columns.clear();
        let _closing_id = scene.add_object(
            "ClosingSeg".to_string(),
            ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.0], [4.0, 4.0]],
                closed: false,
            },
            FillMode::Hollow,
        );
        let merged = merge_open_lines(&[&scene.objects[0], &scene.objects[1]])
            .expect("merge broken chain + closing segment");
        assert_eq!(merged.len(), 1);
        let merged_kind = merged.into_iter().next().unwrap().kind;
        let ShapeKind::StraightPolyline { closed, .. } = &merged_kind else {
            panic!("Expected closed StraightPolyline");
        };
        assert!(*closed, "Re-closing vector chain should form enclosed shape again");

        let mut refilled = scene.objects[0].clone();
        refilled.kind = merged_kind;
        refilled.fill_mode = FillMode::Filled;
        assert_watertight_2_manifold(
            &build_single_object_mesh(&scene, &refilled, None),
            "reclosed_filled_shape",
        );

        // 3. Deleting a corner of a Filled Rectangle breaks it into an open 3-point vector
        let rect_id = scene.add_object(
            "FilledRect".to_string(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 3.0],
                rotation_rad: 0.0,
            },
            FillMode::Filled,
        );
        let rect_obj = scene.objects.iter_mut().find(|o| o.id == rect_id).unwrap();
        delete_object_vertex(rect_obj, 0).expect("delete rect corner");
        assert_eq!(rect_obj.fill_mode, FillMode::Hollow);
        assert!(!rect_obj.kind.is_enclosed());
        assert!(matches!(
            rect_obj.kind,
            ShapeKind::StraightPolyline { ref points, closed: false } if points.len() == 3
        ));

        // 4. Open 3-point vector drops interior vertex cleanly; 2-point vector refuses deletion
        let mut line = VectorObject {
            id: 77,
            name: "OpenVec".into(),
            visible: true,
            floor_level: 0,
            kind: ShapeKind::StraightPolyline {
                points: vec![[1.0, 1.0], [2.5, 2.0], [4.0, 1.0]],
                closed: false,
            },
            fill_mode: FillMode::Hollow,
            custom_height_mm: None,
            custom_thickness_mm: None,
            custom_top_style: None,
            overrides: ObjectOverrides::default(),
            doors: Vec::new(),
            windows: Vec::new(),
            floor: None,
            rocks: RocksConfig::default(),
            roof: RoofConfig::default(),
            columns: Vec::new(),
            pin_holes: Vec::new(),
            stairs: StairsConfig::default(),
            ladder: LadderConfig::default(),
        };
        delete_object_vertex(&mut line, 1).expect("remove middle vertex");
        if let ShapeKind::StraightPolyline { points, closed } = &line.kind {
            assert!(!closed);
            assert_eq!(points, &vec![[1.0, 1.0], [4.0, 1.0]]);
        }
        assert!(delete_object_vertex(&mut line, 0).is_err());

        // 5. Tall rooftops (> 90mm / > 120mm, taller than floor height) build watertightly
        assert!(MAX_ROOF_HEIGHT_MM >= 300.0);
        scene.floors.enabled = true;
        scene.floors.count = 3;
        scene.wall.height_mm = 50.8;

        let mut tall_gable = refilled.clone();
        tall_gable.id = 88;
        tall_gable.kind = ShapeKind::Rectangle {
            min: [1.0, 1.0],
            max: [5.0, 4.0],
            rotation_rad: 0.0,
        };
        tall_gable.fill_mode = FillMode::Roof;
        tall_gable.roof.rect_style = RectRoofStyle::Gable;
        tall_gable.roof.eave_height_mm = 4.0;
        tall_gable.roof.roof_height_mm = 160.0;
        let m_tall_gable = build_single_object_mesh(&scene, &tall_gable, None);
        assert_watertight_2_manifold(&m_tall_gable, "tall_gable_160mm");
        let max_gable_z = m_tall_gable
            .vertices
            .iter()
            .map(|v| v.position[2])
            .fold(0.0_f32, f32::max);
        assert!(
            max_gable_z >= 163.5,
            "Tall gable roof should reach ~164mm, got {max_gable_z}"
        );
        assert!(scene.object_reaches_floor(&tall_gable, 2));

        let mut tall_cone = tall_gable.clone();
        tall_cone.id = 89;
        tall_cone.kind = ShapeKind::Circle {
            center: [3.0, 3.0],
            radius: 1.5,
            segments: 20,
        };
        tall_cone.roof.roof_height_mm = 220.0;
        let m_tall_cone = build_single_object_mesh(&scene, &tall_cone, None);
        assert_watertight_2_manifold(&m_tall_cone, "tall_cone_220mm");
        let max_cone_z = m_tall_cone
            .vertices
            .iter()
            .map(|v| v.position[2])
            .fold(0.0_f32, f32::max);
        assert!(max_cone_z >= 223.5);
    }

    #[test]
    fn test_dome_roof_circle_and_polygon_watertight_and_curved() {
        let mut scene = SceneConfig::default();
        scene.texture.mesh_step_mm = 1.6;
        let sq_mm = scene.grid.square_size_mm();

        // Legacy JSON without poly_style deserializes as Pointed
        let legacy_id = scene.add_object(
            "CircleRoof".to_string(),
            ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 1.5,
                segments: 20,
            },
            FillMode::Roof,
        );
        let legacy = scene.objects.iter().find(|o| o.id == legacy_id).unwrap().clone();
        let json = serde_json::to_string(&legacy).unwrap();
        let stripped = json.replace("\"poly_style\":\"Pointed\",", "");
        let parsed: VectorObject = serde_json::from_str(&stripped).unwrap();
        assert_eq!(parsed.roof.poly_style, PolyRoofStyle::Pointed);

        // 1. Circle Dome (hollow + curved stone struts + shingles)
        let mut circle_dome = legacy.clone();
        circle_dome.id = 10;
        circle_dome.roof.poly_style = PolyRoofStyle::Dome;
        circle_dome.roof.texture = RoofTexture::Shingles;
        circle_dome.roof.roof_height_mm = 32.0;
        circle_dome.roof.eave_height_mm = 4.0;
        circle_dome.roof.relief_depth_mm = 1.2;
        circle_dome.roof.wall_thickness_mm = 3.0;
        circle_dome.roof.stone_struts = true;
        circle_dome.roof.circle_strut_count = 6;
        let m_cd = build_single_object_mesh(&scene, &circle_dome, None);
        assert_watertight_2_manifold(&m_cd, "circle_dome");

        // Verify true curved dome profile at r ~= 0.5 * R:
        // linear cone gives z_eave + 0.5 * H = 20.0; ellipsoidal dome gives sin(acos(0.5)) ~= 0.866 => ~31.7mm
        let c_mm = glam::Vec2::new(4.0 * sq_mm, 4.0 * sq_mm);
        let r_mm = 1.5 * sq_mm;
        let mut mid_ring_roof_zs = Vec::new();
        let mut inner_dome_zs = Vec::new();
        for v in &m_cd.vertices {
            let p2 = glam::Vec2::new(v.position[0], v.position[1]);
            let d = p2.distance(c_mm);
            if v.material_id >= 7.5 && (d - 0.5 * r_mm).abs() <= 4.0 {
                mid_ring_roof_zs.push(v.position[2]);
            }
            if v.material_id == 0.0
                && d < r_mm - 3.5
                && v.position[2] > 4.2
                && v.position[2] < 35.0
            {
                inner_dome_zs.push(v.position[2]);
            }
        }
        let max_mid_z = mid_ring_roof_zs.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            max_mid_z > 4.0 + 0.72 * 32.0,
            "Dome mid-radius elevation should curve well above linear cone, got {max_mid_z}"
        );
        assert!(
            !inner_dome_zs.is_empty(),
            "Dome should contain hollow inner dome ceiling vertices"
        );

        // 2. Hexagon Polygon Dome (hollow + stone struts + stone texture)
        let hex_info = RegularPolyInfo {
            center: [4.0, 4.0],
            radius: 1.8,
            sides: 6,
            rotation_rad: 0.0,
        };
        let mut hex_dome = legacy.clone();
        hex_dome.id = 11;
        hex_dome.kind = ShapeKind::Polygon {
            points: hex_info.compute_points(),
            holes: Vec::new(),
            regular_info: Some(hex_info),
        };
        hex_dome.roof.poly_style = PolyRoofStyle::Dome;
        hex_dome.roof.texture = RoofTexture::Stone;
        hex_dome.roof.roof_height_mm = 30.0;
        hex_dome.roof.eave_height_mm = 4.0;
        hex_dome.roof.stone_struts = true;
        let m_hd = build_single_object_mesh(&scene, &hex_dome, None);
        assert_watertight_2_manifold(&m_hd, "hexagon_dome");

        // 3. Circle Dome with eave-drum window (eave_height_mm >= 5.5)
        let mut drum_dome = circle_dome.clone();
        drum_dome.id = 12;
        drum_dome.roof.eave_height_mm = 20.0;
        let mut win = WallWindow::new_with_height_pct(1, 0.25, 0.65, 55.0);
        win.custom_frame = Some(WindowFrameStyle::WoodenFrame);
        win.custom_shape = Some(WindowShape::RoundArch);
        drum_dome.windows.push(win);
        let m_dd = build_single_object_mesh(&scene, &drum_dome, None);
        assert_watertight_2_manifold(&m_dd, "circle_dome_with_eave_window");
    }

    #[test]
    fn test_tall_conical_and_elongated_roof_uniform_relief() {
        let mut scene = SceneConfig::default();
        scene.texture.mesh_step_mm = 1.4;
        let sq_mm = scene.grid.square_size_mm();

        let center_grid = [4.0_f32, 4.0_f32];
        let r_grid = 1.5_f32;
        let c_mm = glam::Vec2::new(center_grid[0] * sq_mm, center_grid[1] * sq_mm);
        let r_mm = r_grid * sq_mm;
        let z_eave = 3.0_f32;
        let roof_h = 180.0_f32;
        let relief_mm = 1.6_f32;

        // 1. Tall Conical Circle roof
        let cone_id = scene.add_object(
            "TallCone".to_string(),
            ShapeKind::Circle {
                center: center_grid,
                radius: r_grid,
                segments: 20,
            },
            FillMode::Roof,
        );
        let mut tall_cone = scene.objects.iter().find(|o| o.id == cone_id).unwrap().clone();
        tall_cone.id = 20;
        tall_cone.roof.poly_style = PolyRoofStyle::Pointed;
        tall_cone.roof.texture = RoofTexture::Shingles;
        tall_cone.roof.eave_height_mm = z_eave;
        tall_cone.roof.roof_height_mm = roof_h;
        tall_cone.roof.relief_depth_mm = relief_mm;
        let m_cone = build_single_object_mesh(&scene, &tall_cone, None);
        assert_watertight_2_manifold(&m_cone, "tall_conical_circle_180mm");

        // Measure radial relief spread across lower (20..35%), middle (48..62%), upper (75..88%) height bands
        for (band_name, f_min, f_max) in [
            ("lower", 0.20_f32, 0.35_f32),
            ("middle", 0.48_f32, 0.62_f32),
            ("upper", 0.75_f32, 0.88_f32),
        ] {
            let mut min_disp = f32::MAX;
            let mut max_disp = f32::MIN;
            let mut count = 0usize;
            for v in &m_cone.vertices {
                if v.material_id < 7.5 {
                    continue;
                }
                let z = v.position[2];
                let f = (z - z_eave) / roof_h;
                if f >= f_min && f <= f_max {
                    let p2 = glam::Vec2::new(v.position[0], v.position[1]);
                    let r_actual = p2.distance(c_mm);
                    // Theoretical cone radius along radial segment at elevation z
                    let r_base = r_mm * (1.0 - f).max(0.0);
                    let disp_r = r_actual - r_base;
                    min_disp = min_disp.min(disp_r);
                    max_disp = max_disp.max(disp_r);
                    count += 1;
                }
            }
            let spread = max_disp - min_disp;
            assert!(
                count >= 50 && spread >= 0.55,
                "Tall conical roof {band_name} band relief too small: count={count}, spread={spread:.3} (min={min_disp:.3}, max={max_disp:.3})"
            );
        }

        // 2. Tall Conical Dome roof
        let mut tall_dome = tall_cone.clone();
        tall_dome.id = 21;
        tall_dome.roof.poly_style = PolyRoofStyle::Dome;
        tall_dome.roof.texture = RoofTexture::Stone;
        let m_dome = build_single_object_mesh(&scene, &tall_dome, None);
        assert_watertight_2_manifold(&m_dome, "tall_dome_circle_180mm");

        // 3. Tall Polygon spire roof
        let hex_info = RegularPolyInfo {
            center: center_grid,
            radius: r_grid,
            sides: 6,
            rotation_rad: 0.0,
        };
        let mut tall_hex = tall_cone.clone();
        tall_hex.id = 22;
        tall_hex.kind = ShapeKind::Polygon {
            points: hex_info.compute_points(),
            holes: Vec::new(),
            regular_info: Some(hex_info),
        };
        let m_hex = build_single_object_mesh(&scene, &tall_hex, None);
        assert_watertight_2_manifold(&m_hex, "tall_polygon_spire_180mm");

        // 4. Elongated Gable roof (10" x 1.5", 120mm tall)
        let mut long_gable = tall_cone.clone();
        long_gable.id = 23;
        long_gable.kind = ShapeKind::Rectangle {
            min: [1.0, 1.0],
            max: [11.0, 2.5],
            rotation_rad: 0.0,
        };
        long_gable.roof.rect_style = RectRoofStyle::Gable;
        long_gable.roof.texture = RoofTexture::Shingles;
        long_gable.roof.eave_height_mm = 4.0;
        long_gable.roof.roof_height_mm = 120.0;
        long_gable.roof.relief_depth_mm = relief_mm;
        let m_long_gable = build_single_object_mesh(&scene, &long_gable, None);
        assert_watertight_2_manifold(&m_long_gable, "elongated_gable_roof");
    }

    #[test]
    fn test_spiral_stairs_all_modes_watertight_and_exact_floor_projection() {
        let mut scene = SceneConfig::default();
        scene.floors.enabled = true;
        scene.floors.count = 2;
        scene.wall.height_mm = 38.0;
        let sq_mm = scene.grid.square_size_mm();

        // 1. Legacy JSON deserialization of StairsConfig without spiral fields
        let legacy_json = r#"{"material":"Stone","step_count":8,"solid_base":true,"side_rails":true,"cut_upper_floor":true}"#;
        let parsed: StairsConfig = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed.spiral_width_squares, 1.0);
        assert_eq!(parsed.spiral_sweep_deg, 270.0);
        assert_eq!(parsed.spiral_start_angle_deg, 0.0);
        assert!(!parsed.spiral_clockwise);

        let st_id = scene.add_object(
            "SpiralStairs".to_string(),
            ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 2.0,
                segments: 32,
            },
            FillMode::Stairs,
        );
        let base_spiral = scene.objects.iter().find(|o| o.id == st_id).unwrap().clone();
        assert!(base_spiral.is_spiral_stairs());

        // 2. Watertight 2-manifold verification across width, sweep (45..360), CW/CCW, solid/open, rails, step counts
        for &width in &[1.0_f32, 2.0_f32] {
            for &sweep in &[45.0_f32, 90.0_f32, 180.0_f32, 270.0_f32, 360.0_f32] {
                for &cw in &[false, true] {
                    for &solid in &[true, false] {
                        for &rails in &[true, false] {
                            let mut st = base_spiral.clone();
                            st.stairs.spiral_width_squares = width;
                            st.stairs.spiral_sweep_deg = sweep;
                            st.stairs.spiral_start_angle_deg = if cw { 90.0 } else { 0.0 };
                            st.stairs.spiral_clockwise = cw;
                            st.stairs.solid_base = solid;
                            st.stairs.side_rails = rails;
                            st.stairs.step_count = if sweep <= 90.0 {
                                4
                            } else if sweep >= 360.0 {
                                16
                            } else {
                                12
                            };

                            let mesh = build_single_object_mesh(&scene, &st, None);
                            let label = format!(
                                "spiral_w{width}_s{sweep}_cw{cw}_solid{solid}_rails{rails}"
                            );
                            assert_watertight_2_manifold(&mesh, &label);

                            let min_z = mesh
                                .vertices
                                .iter()
                                .map(|v| v.position[2])
                                .fold(f32::MAX, f32::min);
                            let max_z = mesh
                                .vertices
                                .iter()
                                .map(|v| v.position[2])
                                .fold(f32::MIN, f32::max);
                            let target_h = scene.connector_target_height_mm(&st);
                            assert!(
                                min_z.abs() <= 0.05 && max_z >= target_h - 0.05,
                                "{label}: should span floor (0) to ceiling ({target_h}), got [{min_z}, {max_z}]"
                            );
                        }
                    }
                }
            }
        }

        // Variable step count stress check (min=3, high=24)
        for &steps in &[3u32, 24u32] {
            let mut st = base_spiral.clone();
            st.stairs.step_count = steps;
            st.stairs.solid_base = false;
            st.stairs.spiral_width_squares = 1.25;
            let mesh = build_single_object_mesh(&scene, &st, None);
            assert_watertight_2_manifold(&mesh, &format!("spiral_steps_{steps}"));
        }

        // 3. Exact 2D projection floor-above cutout checks on Floor 2 slab [0..8] x [0..8]
        let fl_id = scene.add_object(
            "Floor2Slab".to_string(),
            ShapeKind::Rectangle {
                min: [0.0, 0.0],
                max: [8.0, 8.0],
                rotation_rad: 0.0,
            },
            FillMode::Floor,
        );
        if let Some(fl) = scene.objects.iter_mut().find(|o| o.id == fl_id) {
            fl.floor_level = 1;
        }
        let point_in_floor2 = |sc: &SceneConfig, x_sq: f32, y_sq: f32| -> bool {
            let fl_obj = sc.objects.iter().find(|o| o.id == fl_id).unwrap();
            let fps = build_floor_footprints_for_scene_mm(fl_obj, sc);
            let p_mm = glam::Vec2::new(x_sq * sq_mm, y_sq * sq_mm);
            fps.iter().any(|fp| point_in_footprint(p_mm, fp))
        };

        // 3a. 180 deg full-radius sector (start=0 deg CCW -> upper semicircle y > 4 cut, lower y < 4 solid)
        if let Some(st) = scene.objects.iter_mut().find(|o| o.id == st_id) {
            st.stairs.spiral_width_squares = 2.0;
            st.stairs.spiral_sweep_deg = 180.0;
            st.stairs.spiral_start_angle_deg = 0.0;
            st.stairs.spiral_clockwise = false;
        }
        assert!(
            !point_in_floor2(&scene, 4.0, 5.2),
            "180-deg spiral upper semicircle must cut floor above"
        );
        assert!(
            point_in_floor2(&scene, 4.0, 2.8),
            "Opposite 180-deg half must remain solid floor above"
        );
        let full_mesh_180 = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&full_mesh_180, "scene_spiral_180_floor2_cutout");

        // 3b. 270 deg annular spiral (R=2, W=1 -> r in [1..2] for 0..270 deg CCW; inner well r < 1 and 270..360 quadrant stay solid)
        if let Some(st) = scene.objects.iter_mut().find(|o| o.id == st_id) {
            st.stairs.spiral_width_squares = 1.0;
            st.stairs.spiral_sweep_deg = 270.0;
            st.stairs.spiral_start_angle_deg = 0.0;
            st.stairs.spiral_clockwise = false;
        }
        assert!(
            !point_in_floor2(&scene, 4.0, 5.5),
            "270-deg annular band must be cut from floor above"
        );
        assert!(
            point_in_floor2(&scene, 4.0, 4.0),
            "Inner open well center must remain solid on floor above for W < R"
        );
        assert!(
            point_in_floor2(&scene, 5.1, 2.9),
            "Uncovered 90-deg quadrant (315 deg) must remain solid on floor above"
        );
        let full_mesh_270 = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&full_mesh_270, "scene_spiral_270_annular_floor2_cutout");

        // 3c. 360 deg annular spiral (ring r in [1..2] cut, center r=0 preserved as solid disk)
        if let Some(st) = scene.objects.iter_mut().find(|o| o.id == st_id) {
            st.stairs.spiral_sweep_deg = 360.0;
        }
        assert!(
            !point_in_floor2(&scene, 4.0, 5.5),
            "360-deg annular ring must be cut from floor above"
        );
        assert!(
            point_in_floor2(&scene, 4.0, 4.0),
            "360-deg annular center well must remain solid on floor above"
        );
        let full_mesh_360 = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&full_mesh_360, "scene_spiral_360_annular_floor2_cutout");
    }

    #[test]
    fn test_long_aspect_gambrel_roof_no_aliasing_and_uniform_struts() {
        let mut scene = SceneConfig::default();
        scene.texture.mesh_step_mm = 0.8;
        let sq_mm = scene.grid.square_size_mm();

        let id = scene.add_object(
            "LongGambrel4x40".to_string(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [41.0, 5.0],
                rotation_rad: 0.0,
            },
            FillMode::Roof,
        );
        let mut roof = scene.objects.iter().find(|o| o.id == id).unwrap().clone();
        roof.roof.rect_style = RectRoofStyle::Gambrel;
        roof.roof.texture = RoofTexture::Shingles;
        roof.roof.eave_height_mm = 2.5;
        roof.roof.roof_height_mm = 28.0;
        roof.roof.relief_depth_mm = 1.5;
        roof.roof.stone_struts = true;
        roof.roof.strut_width_mm = 3.6;

        let mesh = build_single_object_mesh(&scene, &roof, None);
        assert_watertight_2_manifold(&mesh, "long_aspect_gambrel_4x40");

        // 1. Verify dense, uniform X sampling (no coarse 2mm Moire aliasing along 40" length)
        let x0 = 1.0 * sq_mm;
        let x1 = 41.0 * sq_mm;
        let y0 = 1.0 * sq_mm;
        let d_mm = 4.0 * sq_mm;
        let z_eave = 2.5_f32;
        let z_knee = z_eave + 0.66 * 28.0;
        let dy_low = 0.22 * d_mm;
        let dz_low = z_knee - z_eave;
        let slope_low_len = dy_low.hypot(dz_low);
        // Outward normal of the south lower slope in (Y, Z)
        let ny_out = -dz_low / slope_low_len;
        let nz_out = dy_low / slope_low_len;

        let mut x_bins_1mm = std::collections::HashSet::<i32>::new();
        let mut band_disps = [
            Vec::<f32>::new(), // 10%
            Vec::<f32>::new(), // 50%
            Vec::<f32>::new(), // 90%
        ];
        let x_len = x1 - x0;
        for v in &mesh.vertices {
            if (v.material_id - 8.0).abs() > 0.25 {
                continue;
            }
            let x = v.position[0];
            let y = v.position[1];
            let z = v.position[2];
            x_bins_1mm.insert(x.round() as i32);

            // Inspect interior of south lower slope
            if y > y0 + 4.0 && y < y0 + dy_low - 4.0 && z > z_eave + 2.0 && z < z_knee - 2.0 {
                let disp = (y - y0) * ny_out + (z - z_eave) * nz_out;
                let xf = (x - x0) / x_len;
                if (0.08..=0.14).contains(&xf) {
                    band_disps[0].push(disp);
                } else if (0.47..=0.53).contains(&xf) {
                    band_disps[1].push(disp);
                } else if (0.86..=0.92).contains(&xf) {
                    band_disps[2].push(disp);
                }
            }
        }
        assert!(
            x_bins_1mm.len() >= 900,
            "40\" Gambrel roof should have fine horizontal sampling along all 1016mm (got {} 1mm bins)",
            x_bins_1mm.len()
        );
        for (bi, disps) in band_disps.iter().enumerate() {
            let min_d = disps.iter().copied().fold(f32::MAX, f32::min);
            let max_d = disps.iter().copied().fold(f32::MIN, f32::max);
            let spread = max_d - min_d;
            assert!(
                disps.len() >= 30 && spread >= 0.45 && spread <= 2.2,
                "40\" Gambrel shingle band {bi} has inconsistent relief (count={}, spread={spread:.3})",
                disps.len()
            );
        }

        // 2. Verify stone strut block lengths along the 40" ridge match end-face strut blocks
        let strut_verts: Vec<usize> = mesh
            .vertices
            .iter()
            .enumerate()
            .filter(|(_, v)| (v.material_id - 3.0).abs() < 0.25)
            .map(|(idx, _)| idx)
            .collect();
        assert!(
            !strut_verts.is_empty(),
            "Long Gambrel roof with stone_struts must emit stone strut blocks"
        );
        let mut vert_to_comp = std::collections::HashMap::<usize, usize>::new();
        let mut adj = std::collections::HashMap::<usize, Vec<usize>>::new();
        for tri in mesh.indices.chunks_exact(3) {
            let a = tri[0] as usize;
            let b = tri[1] as usize;
            let c = tri[2] as usize;
            if (mesh.vertices[a].material_id - 3.0).abs() < 0.25 {
                adj.entry(a).or_default().extend([b, c]);
                adj.entry(b).or_default().extend([a, c]);
                adj.entry(c).or_default().extend([a, b]);
            }
        }
        let mut ridge_block_lens = Vec::new();
        let mut end_block_lens = Vec::new();
        let mut comp_id = 0usize;
        for &start in &strut_verts {
            if vert_to_comp.contains_key(&start) {
                continue;
            }
            let mut stack = vec![start];
            vert_to_comp.insert(start, comp_id);
            let mut min_p = glam::Vec3::splat(f32::MAX);
            let mut max_p = glam::Vec3::splat(f32::MIN);
            while let Some(u) = stack.pop() {
                let p = glam::Vec3::from_array(mesh.vertices[u].position);
                min_p = min_p.min(p);
                max_p = max_p.max(p);
                if let Some(nbrs) = adj.get(&u) {
                    for &w in nbrs {
                        if !vert_to_comp.contains_key(&w) {
                            vert_to_comp.insert(w, comp_id);
                            stack.push(w);
                        }
                    }
                }
            }
            comp_id += 1;
            let ext = max_p - min_p;
            let major = ext.x.max(ext.y).max(ext.z);
            if min_p.z > 28.0 && ext.x > ext.y {
                ridge_block_lens.push(major);
            } else if max_p.z < 27.0 && (min_p.x < x0 + 8.0 || max_p.x > x1 - 8.0) {
                end_block_lens.push(major);
            }
        }
        assert!(
            ridge_block_lens.len() >= 100 && !end_block_lens.is_empty(),
            "Expected >=100 blocks along 40\" ridge (got {}) and end-face blocks (got {})",
            ridge_block_lens.len(),
            end_block_lens.len()
        );
        let avg_ridge = ridge_block_lens.iter().sum::<f32>() / ridge_block_lens.len() as f32;
        let avg_end = end_block_lens.iter().sum::<f32>() / end_block_lens.len() as f32;
        let ratio = (avg_ridge / avg_end).max(avg_end / avg_ridge);
        assert!(
            avg_ridge < 10.0 && ratio < 1.35,
            "40\" ridge stone strut blocks should match end-face block length (ridge={avg_ridge:.2}mm, end={avg_end:.2}mm, ratio={ratio:.2})"
        );
    }

    #[test]
    fn test_dome_roof_dormer_windows_at_default_eave_watertight_and_open() {
        let mut scene = SceneConfig::default();
        scene.texture.mesh_step_mm = 1.6;
        let sq_mm = scene.grid.square_size_mm();

        let id = scene.add_object(
            "CircleDomeDormer".to_string(),
            ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 2.0,
                segments: 24,
            },
            FillMode::Roof,
        );
        let mut dome = scene.objects.iter().find(|o| o.id == id).unwrap().clone();
        dome.roof.poly_style = PolyRoofStyle::Dome;
        dome.roof.texture = RoofTexture::Shingles;
        dome.roof.eave_height_mm = 2.5;
        dome.roof.roof_height_mm = 30.0;
        dome.roof.wall_thickness_mm = 3.0;
        dome.roof.relief_depth_mm = 1.0;
        dome.roof.stone_struts = true;
        dome.roof.circle_strut_count = 6;

        // Window on +X rim (t=0.0 for Circle centerline)
        let mut win = WallWindow::new_with_height_pct(1, 0.0, 0.85, 65.0);
        win.custom_frame = Some(WindowFrameStyle::None);
        win.custom_shape = Some(WindowShape::Square);
        dome.windows.push(win.clone());

        let m_open = build_single_object_mesh(&scene, &dome, None);
        assert_watertight_2_manifold(&m_open, "circle_dome_dormer_default_eave_open");

        let c_mm = glam::Vec2::new(4.0 * sq_mm, 4.0 * sq_mm);
        let r_mm = 2.0 * sq_mm;
        // Locate the secant dormer front chord plane near +X rim
        let front_x = m_open
            .vertices
            .iter()
            .filter(|v| {
                v.material_id < 0.5
                    && v.position[0] > c_mm.x + r_mm * 0.5
                    && (v.position[1] - c_mm.y).abs() < 3.0
                    && v.position[2] <= 2.6
            })
            .map(|v| v.position[0])
            .fold(0.0_f32, f32::max);
        assert!(front_x > c_mm.x + r_mm * 0.7);
        // Verify protruding dormer front/roof geometry rises above z_eave = 2.5mm near front_x
        let dormer_max_z = m_open
            .vertices
            .iter()
            .filter(|v| (v.position[0] - front_x).abs() < 2.0 && (v.position[1] - c_mm.y).abs() < 6.0)
            .map(|v| v.position[2])
            .fold(0.0_f32, f32::max);
        assert!(
            dormer_max_z > 10.0,
            "Circle dome at eave=2.5mm must generate protruding dormer above eave (got max z={dormer_max_z:.2})"
        );

        // Compute the midpoint of the open window cavity at the perimeter and raycast straight into dome interior
        let mut z_below = Vec::new();
        let mut z_above = Vec::new();
        for v in &m_open.vertices {
            if (v.position[0] - front_x).abs() < 2.0 && (v.position[1] - c_mm.y).abs() < 3.0 {
                if v.position[2] < 12.0 {
                    z_below.push(v.position[2]);
                } else if v.position[2] < dormer_max_z - 0.5 {
                    z_above.push(v.position[2]);
                }
            }
        }
        let sill_est = z_below.into_iter().fold(0.0_f32, f32::max);
        let head_est = z_above.into_iter().fold(f32::MAX, f32::min);
        assert!(
            head_est > sill_est + 2.0 && head_est < dormer_max_z,
            "Dormer opening interval should be cleanly bounded: sill≈{sill_est:.2}, head≈{head_est:.2}"
        );
        let z_mid = 0.5 * (sill_est + head_est);
        let hits = ray_triangle_hit_count(
            &m_open,
            glam::Vec3::new(front_x + 15.0, c_mm.y, z_mid),
            -glam::Vec3::X,
            35.0,
        );
        assert_eq!(
            hits, 0,
            "Ray straight through Circle dome dormer opening (Z={z_mid:.2}) must enter hollow dome unobstructed, got {hits} hits"
        );

        // Test all WindowShape variants + WoodenFrame/StoneFrame on Circle Dome at default eave=2.5mm
        for shape in WindowShape::ALL {
            for frame in [WindowFrameStyle::WoodenFrame, WindowFrameStyle::StoneFrame] {
                let mut d_var = dome.clone();
                d_var.windows[0].custom_shape = Some(shape);
                d_var.windows[0].custom_frame = Some(frame);
                let m_var = build_single_object_mesh(&scene, &d_var, None);
                assert_watertight_2_manifold(
                    &m_var,
                    &format!("dome_dormer_{}_{}", shape.short_label(), frame.short_label()),
                );
            }
        }

        // Test Hexagon Polygon Dome with dormer window at default eave = 2.5mm
        let hex_info = RegularPolyInfo {
            center: [4.0, 4.0],
            radius: 2.0,
            sides: 6,
            rotation_rad: 0.0,
        };
        let mut hex_dome = dome.clone();
        hex_dome.id = 202;
        hex_dome.kind = ShapeKind::Polygon {
            points: hex_info.compute_points(),
            holes: Vec::new(),
            regular_info: Some(hex_info),
        };
        hex_dome.roof.texture = RoofTexture::Stone;
        hex_dome.windows = vec![win.clone()];
        let m_hex = build_single_object_mesh(&scene, &hex_dome, None);
        assert_watertight_2_manifold(&m_hex, "hexagon_dome_dormer_default_eave");
        let hex_max_front_z = m_hex
            .vertices
            .iter()
            .filter(|v| v.position[2] > 6.0)
            .count();
        assert!(hex_max_front_z > 50);

        // Test Circle Dome with tall eave (eave=8.0mm) straddling eave + pure eave window
        let mut straddle_dome = dome.clone();
        straddle_dome.id = 203;
        straddle_dome.roof.eave_height_mm = 8.0;
        straddle_dome.windows = vec![
            WallWindow::new(10, 0.0, 0.85, 11.5, 3.5),
            WallWindow::new(11, 0.5, 0.65, 4.0, 2.0),
        ];
        let m_straddle = build_single_object_mesh(&scene, &straddle_dome, None);
        assert_watertight_2_manifold(&m_straddle, "circle_dome_straddle_and_eave_windows");
    }

    #[test]
    fn test_dormer_stone_struts_toggle_sloped_and_domed_watertight() {
        // Legacy RoofConfig JSON without dormer_stone_struts defaults to true
        let legacy: RoofConfig = serde_json::from_str("{}").expect("legacy RoofConfig JSON parses");
        assert!(
            legacy.dormer_stone_struts,
            "Legacy RoofConfig must default dormer_stone_struts to true"
        );

        let mut scene = SceneConfig::default();
        scene.texture.mesh_step_mm = 1.6;
        let sq_mm = scene.grid.square_size_mm();

        let mat3_count = |m: &WallMesh| -> usize {
            m.vertices
                .iter()
                .filter(|v| (v.material_id - 3.0).abs() < 0.1)
                .count()
        };

        // 1. Sloped Rectangular Pyramidal roof with dormer window on bottom (S) edge (t ≈ 0.125)
        let rect_id = scene.add_object(
            "PyramidalDormerStruts".to_string(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Roof,
        );
        let mut rect = scene.objects.iter().find(|o| o.id == rect_id).unwrap().clone();
        rect.roof.rect_style = RectRoofStyle::Pyramidal;
        rect.roof.texture = RoofTexture::Shingles;
        rect.roof.eave_height_mm = 3.0;
        rect.roof.roof_height_mm = 28.0;
        rect.roof.wall_thickness_mm = 3.0;
        rect.roof.relief_depth_mm = 0.0;
        rect.roof.stone_struts = false;
        rect.roof.dormer_stone_struts = false;

        let mut win_rect = WallWindow::new_with_height_pct(1, 0.125, 0.9, 65.0);
        win_rect.custom_frame = Some(WindowFrameStyle::None);
        win_rect.custom_shape = Some(WindowShape::Square);
        rect.windows.push(win_rect);

        let m_none = build_single_object_mesh(&scene, &rect, None);
        assert_watertight_2_manifold(&m_none, "dormer_struts_none");
        assert_eq!(mat3_count(&m_none), 0);

        rect.roof.stone_struts = true;
        rect.roof.dormer_stone_struts = false;
        let m_roof_only = build_single_object_mesh(&scene, &rect, None);
        assert_watertight_2_manifold(&m_roof_only, "dormer_struts_roof_only");
        let c_roof_only = mat3_count(&m_roof_only);
        assert!(c_roof_only > 0, "Expected main roof stone struts");

        rect.roof.dormer_stone_struts = true;
        let m_both = build_single_object_mesh(&scene, &rect, None);
        assert_watertight_2_manifold(&m_both, "dormer_struts_sloped_enabled");
        let c_both = mat3_count(&m_both);
        assert!(
            c_both > c_roof_only,
            "Enabling dormer_stone_struts should emit extra stone blocks on dormer edges (both={c_both} vs roof_only={c_roof_only})"
        );

        // Verify the dormer window center stays unobstructed along +Y through S face (X=3.0 in grid, Y=1.0*sq_mm)
        let wx = 3.0 * sq_mm;
        let wy = 1.0 * sq_mm;
        let dormer_max_z = m_both
            .vertices
            .iter()
            .filter(|v| (v.position[0] - wx).abs() < 3.0 && (v.position[1] - wy).abs() < 2.0)
            .map(|v| v.position[2])
            .fold(0.0_f32, f32::max);
        assert!(dormer_max_z > 8.0);
        let hits_rect = ray_triangle_hit_count(
            &m_both,
            glam::Vec3::new(wx, wy - 12.0, 0.5 * dormer_max_z),
            glam::Vec3::Y,
            30.0,
        );
        assert_eq!(
            hits_rect, 0,
            "Dormer stone accents must not block window opening on sloped roof"
        );

        // 2. Circle Dome roof with dormer window at default eave = 2.5mm
        let dome_id = scene.add_object(
            "DomeDormerStruts".to_string(),
            ShapeKind::Circle {
                center: [4.0, 4.0],
                radius: 2.0,
                segments: 24,
            },
            FillMode::Roof,
        );
        let mut dome = scene.objects.iter().find(|o| o.id == dome_id).unwrap().clone();
        dome.roof.poly_style = PolyRoofStyle::Dome;
        dome.roof.texture = RoofTexture::Shingles;
        dome.roof.eave_height_mm = 2.5;
        dome.roof.roof_height_mm = 30.0;
        dome.roof.wall_thickness_mm = 3.0;
        dome.roof.relief_depth_mm = 0.0;
        dome.roof.stone_struts = true;
        dome.roof.circle_strut_count = 6;
        dome.roof.dormer_stone_struts = false;

        let mut win_dome = WallWindow::new_with_height_pct(2, 0.0, 0.85, 65.0);
        win_dome.custom_frame = Some(WindowFrameStyle::None);
        win_dome.custom_shape = Some(WindowShape::Square);
        dome.windows.push(win_dome);

        let m_dome_roof_only = build_single_object_mesh(&scene, &dome, None);
        assert_watertight_2_manifold(&m_dome_roof_only, "dome_dormer_struts_roof_only");
        let c_dome_roof_only = mat3_count(&m_dome_roof_only);
        assert!(c_dome_roof_only > 0);

        dome.roof.dormer_stone_struts = true;
        let m_dome_both = build_single_object_mesh(&scene, &dome, None);
        assert_watertight_2_manifold(&m_dome_both, "dome_dormer_struts_enabled");
        let c_dome_both = mat3_count(&m_dome_both);
        assert!(
            c_dome_both > c_dome_roof_only,
            "Enabling dormer_stone_struts on Dome roof should add curved valley & gable stone blocks (both={c_dome_both} vs roof_only={c_dome_roof_only})"
        );
    }

    #[test]
    fn test_freehand_door_cutouts_have_flat_jambs_and_no_wall_inside_door() {
        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 2.6;
        scene.texture.mesh_step_mm = 1.0;
        scene.wall.thickness_mm = 6.35;
        scene.wall.height_mm = 40.0;
        scene.wall.door_frame_style = DoorFrameStyle::None;
        let sq = scene.grid.square_size_mm();

        // 1. Open straight freehand wall with unframed door + heavy texture
        let id_straight = scene.add_object(
            "FreehandStraightDoor".into(),
            ShapeKind::FreehandSquiggle {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
                smooth_passes: 2,
                snap_points: false,
            },
            FillMode::Hollow,
        );
        let mut fh_straight = scene.objects.iter().find(|o| o.id == id_straight).unwrap().clone();
        fh_straight.doors.push(WallDoor::new(1, 0.5, 1.0));

        let m_straight = build_single_object_mesh(&scene, &fh_straight, Some(&hm));
        assert_watertight_2_manifold(&m_straight, "freehand_straight_door_unframed");

        // Door opening is centered at x = 3.0", width = 1.0" => interior void is (2.5", 3.5")
        let x_l = 2.5 * sq;
        let x_r = 3.5 * sq;
        let y_c = 2.0 * sq;
        let door_top_z = door_opening_top_z(fh_straight.doors[0].height_pct, scene.wall.height_mm);
        for v in &m_straight.vertices {
            if v.material_id < 0.5 && v.position[2] < door_top_z - 0.5 {
                let in_x = v.position[0] > x_l + 0.05 && v.position[0] < x_r - 0.05;
                let in_y = (v.position[1] - y_c).abs() < scene.wall.thickness_mm * 0.6;
                assert!(
                    !(in_x && in_y),
                    "Freehand wall vertex intrudes into doorway negative space: {:?}",
                    v.position
                );
            }
        }
        // Check natural free ends (x ≈ 1.0" and x ≈ 5.0") retain rounded cap vertices extending beyond endpoint
        let min_x = m_straight.vertices.iter().map(|v| v.position[0]).fold(f32::MAX, f32::min);
        let max_x = m_straight.vertices.iter().map(|v| v.position[0]).fold(f32::MIN, f32::max);
        assert!(min_x < 1.0 * sq - 1.5, "Natural start cap should remain rounded (min_x={min_x:.2})");
        assert!(max_x > 5.0 * sq + 1.5, "Natural end cap should remain rounded (max_x={max_x:.2})");

        // 2. Curved wavy freehand wall with framed door
        let id_wavy = scene.add_object(
            "FreehandWavyDoor".into(),
            ShapeKind::FreehandSquiggle {
                points: vec![[1.0, 2.0], [2.2, 2.8], [3.5, 1.5], [4.8, 2.7], [6.0, 2.0]],
                closed: false,
                smooth_passes: 2,
                snap_points: false,
            },
            FillMode::Hollow,
        );
        let mut fh_wavy = scene.objects.iter().find(|o| o.id == id_wavy).unwrap().clone();
        fh_wavy.doors.push(WallDoor::new_with_height_pct(2, 0.5, 1.0, 75.0));
        let mut framed_scene = scene.clone();
        framed_scene.wall.door_frame_style = DoorFrameStyle::WoodenPillars;
        framed_scene.wall.door_frame_lintel = true;
        let m_wavy = build_single_object_mesh(&framed_scene, &fh_wavy, Some(&hm));
        assert_watertight_2_manifold(&m_wavy, "freehand_wavy_door_framed");

        // 3. Closed freehand loop with door (including seam-crossing door at t = 0.0)
        let id_closed = scene.add_object(
            "FreehandClosedDoor".into(),
            ShapeKind::FreehandSquiggle {
                points: vec![[1.0, 1.0], [5.0, 1.0], [5.0, 5.0], [1.0, 5.0]],
                closed: true,
                smooth_passes: 2,
                snap_points: false,
            },
            FillMode::Hollow,
        );
        let mut fh_closed = scene.objects.iter().find(|o| o.id == id_closed).unwrap().clone();
        fh_closed.doors.push(WallDoor::new(3, 0.0, 1.0));
        let m_closed = build_single_object_mesh(&scene, &fh_closed, Some(&hm));
        assert_watertight_2_manifold(&m_closed, "freehand_closed_door_unframed");
    }

    #[test]
    fn test_midpoint_snapping_priority_over_grid_and_toggle() {
        // Legacy GridConfig without midpoint_snap defaults to true
        let legacy_grid: GridConfig = serde_json::from_str(
            r#"{"width_squares":8,"height_squares":8,"square_size_in":1.0,"snap_increment":0.25}"#,
        )
        .expect("legacy GridConfig deserializes");
        assert!(legacy_grid.midpoint_snap);

        // Non-grid-aligned straight segment from 0.0 to 2.7 -> exact midpoint is 1.35
        let poly = ShapeKind::StraightPolyline {
            points: vec![[0.0, 2.0], [2.7, 2.0]],
            closed: false,
        };
        let probe = glam::Vec2::new(1.30, 2.02);

        // Midpoint snap ON overrides 0.25 grid snap (would otherwise hit 1.25)
        let (_, pos_mid, _, _, hit_mid) =
            project_point_onto_centerline_with_midpoint(probe, &poly, 0.25, true, 0.25)
                .expect("poly projection with midpoint");
        assert!(hit_mid);
        assert!((pos_mid.x - 1.35).abs() < 1e-4, "expected 1.35, got {}", pos_mid.x);

        // Midpoint snap OFF falls back to grid snap (1.25)
        let (_, pos_grid, _, _, hit_mid_off) =
            project_point_onto_centerline_with_midpoint(probe, &poly, 0.25, false, 0.25)
                .expect("poly projection without midpoint");
        assert!(!hit_mid_off);
        assert!((pos_grid.x - 1.25).abs() < 1e-4, "expected 1.25, got {}", pos_grid.x);

        // Rectangle edge midpoint snapping
        let rect = ShapeKind::Rectangle {
            min: [1.0, 1.0],
            max: [3.7, 3.0],
            rotation_rad: 0.0,
        };
        let (_, rpos, _, _, rhit) = project_point_onto_centerline_with_midpoint(
            glam::Vec2::new(2.30, 1.01),
            &rect,
            0.25,
            true,
            0.25,
        )
        .expect("rect projection");
        assert!(rhit);
        assert!((rpos.x - 2.35).abs() < 1e-4);

        // Polygon edge midpoint snapping
        let tri = ShapeKind::Polygon {
            points: vec![[0.0, 0.0], [3.0, 0.0], [1.5, 2.6]],
            regular_info: None,
            holes: Vec::new(),
        };
        let (_, tpos, _, _, thit) = project_point_onto_centerline_with_midpoint(
            glam::Vec2::new(1.48, 0.02),
            &tri,
            0.25,
            true,
            0.25,
        )
        .expect("poly tri projection");
        assert!(thit);
        assert!((tpos.x - 1.50).abs() < 1e-4);

        // Circle & Freehand ignore segment midpoint snapping
        let circle = ShapeKind::Circle {
            center: [4.0, 4.0],
            radius: 2.0,
            segments: 24,
        };
        let (_, _, _, _, chit) = project_point_onto_centerline_with_midpoint(
            glam::Vec2::new(6.0, 4.0),
            &circle,
            0.25,
            true,
            0.5,
        )
        .expect("circle projection");
        assert!(!chit);

        let fh = ShapeKind::FreehandSquiggle {
            points: vec![[0.0, 2.0], [2.7, 2.0]],
            closed: false,
            smooth_passes: 2,
            snap_points: false,
        };
        let (_, _, _, _, fhit) = project_point_onto_centerline_with_midpoint(
            glam::Vec2::new(1.35, 2.0),
            &fh,
            0.25,
            true,
            0.5,
        )
        .expect("freehand projection");
        assert!(!fhit);
    }

    #[test]
    fn test_wireframe_edge_indices_deduplicated_and_valid() {
        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::None;
        let id = scene.add_object(
            "WireCube".into(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [3.0, 3.0],
                rotation_rad: 0.0,
            },
            FillMode::Filled,
        );
        let mesh = build_single_object_mesh(&scene, &scene.objects[0], None);
        let _ = id;
        let wire = build_wireframe_edge_indices(&mesh.indices);
        assert!(!wire.is_empty());
        assert_eq!(wire.len() % 2, 0);

        let mut seen = std::collections::HashSet::new();
        for pair in wire.chunks_exact(2) {
            let a = pair[0];
            let b = pair[1];
            assert!((a as usize) < mesh.vertices.len());
            assert!((b as usize) < mesh.vertices.len());
            let key = (a.min(b), a.max(b));
            assert!(seen.insert(key), "Duplicate wireframe edge detected: {:?}", key);
        }
        // Split-normal hard seams on a 12-triangle box yield 20 (sides) + 5 (top) + 5 (bottom) = 30 unique index edges
        assert_eq!(seen.len(), 30);

        // Closed welded 2-manifold triangle list satisfies exact Euler edge count E = 3F / 2
        let welded_cube: [u32; 36] = [
            0, 1, 2, 0, 2, 3, // bottom
            4, 6, 5, 4, 7, 6, // top
            0, 4, 5, 0, 5, 1, // front
            1, 5, 6, 1, 6, 2, // right
            2, 6, 7, 2, 7, 3, // back
            3, 7, 4, 3, 4, 0, // left
        ];
        let cube_wire = build_wireframe_edge_indices(&welded_cube);
        assert_eq!(cube_wire.len(), 18 * 2);
    }

    #[test]
    fn test_window_texture_suppression_slider_0_50_100_percent() {
        let legacy_wall: WallConfig = serde_json::from_str(
            r#"{"thickness_mm":6.35,"height_mm":50.8,"top_style":"Flat","jagged_amplitude_mm":6.0,"jagged_frequency":1.0,"dome_height_mm":15.0,"dome_roundness":0.5}"#,
        )
        .expect("legacy WallConfig deserializes");
        assert!((legacy_wall.window_texture_suppression_pct - 0.0).abs() < 1e-4);

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);
        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 3.0;
        scene.texture.mesh_step_mm = 1.0;
        scene.wall.window_frame_style = WindowFrameStyle::WoodenFrame;

        let wall_id = scene.add_object(
            "WinSuppWall".into(),
            ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            FillMode::Hollow,
        );
        scene.objects[0].windows.push(WallWindow::new(1, 0.5, 1.0, 18.0, 16.0));
        let half_t = scene.wall.thickness_mm * 0.5;
        let mid_x = 3.0 * 25.4;
        let y_mid = 2.0 * 25.4;

        let max_near_disp = |m: &WallMesh| -> f32 {
            m.vertices
                .iter()
                .filter(|v| {
                    v.material_id < 0.5
                        && (v.position[0] - mid_x).abs() < 12.0
                        && v.position[2] > 16.5
                        && v.position[2] < 33.5
                        && (v.position[1] - y_mid).abs() >= half_t - 0.1
                })
                .map(|v| ((v.position[1] - y_mid).abs() - half_t).abs())
                .fold(0.0_f32, f32::max)
        };

        scene.wall.window_texture_suppression_pct = 0.0;
        let d0 = max_near_disp(&build_single_object_mesh(&scene, &scene.objects[0], Some(&hm)));

        scene.wall.window_texture_suppression_pct = 50.0;
        let d50 = max_near_disp(&build_single_object_mesh(&scene, &scene.objects[0], Some(&hm)));

        scene.wall.window_texture_suppression_pct = 100.0;
        let d100 = max_near_disp(&build_single_object_mesh(&scene, &scene.objects[0], Some(&hm)));

        assert!(
            d0 > d50 && d50 > d100 && d100 < 0.04,
            "Expected monotonically decreasing displacement near window (d0={d0:.3}, d50={d50:.3}, d100={d100:.3})"
        );

        // Per-object override when global_overrides.windows is false
        scene.global_overrides.windows = false;
        scene.objects[0].overrides.windows = Some(WindowSettingsOverride {
            frame_style: WindowFrameStyle::WoodenFrame,
            shape: WindowShape::Square,
            texture_suppression_pct: 0.0,
        });
        let _ = wall_id;
        let d_override = max_near_disp(&build_single_object_mesh(&scene, &scene.objects[0], Some(&hm)));
        assert!(
            (d_override - d0).abs() < 0.01,
            "Per-object 0% override should override global 100% ({d_override:.3} vs {d0:.3})"
        );
    }

    #[test]
    fn test_duplicate_floor_objects_copies_all_elements_with_unique_ids_watertight() {
        use std::collections::HashSet;

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::None;

        // Build Floor 0 with a hollow room containing door, window, column, pin hole + standalone floor slab
        let room_id = scene.add_object(
            "Keep Room".into(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );
        let d_id = scene.alloc_id();
        let w_id = scene.alloc_id();
        let c_id = scene.alloc_id();
        let p_id = scene.alloc_id();
        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == room_id) {
            o.doors.push(WallDoor::new(d_id, 0.125, 1.0));
            o.windows.push(WallWindow::new(w_id, 0.625, 0.75, 18.0, 16.0));
            o.columns
                .push(WallColumn::new(c_id, 0, ColumnShape::Cylinder, ColumnMaterial::Stone, 10.0));
            o.pin_holes.push(WallPinHole::new(p_id, 0.375, 2.5, 3.0));
        }

        let floor_id = scene.add_object(
            "Keep Floor".into(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [5.0, 4.0],
                rotation_rad: 0.0,
            },
            FillMode::Floor,
        );
        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == floor_id) {
            o.floor = Some(FloorConfig::default());
        }

        let f0_ids: HashSet<u64> = scene
            .objects
            .iter()
            .flat_map(|o| {
                std::iter::once(o.id)
                    .chain(o.doors.iter().map(|d| d.id))
                    .chain(o.windows.iter().map(|w| w.id))
                    .chain(o.columns.iter().map(|c| c.id))
                    .chain(o.pin_holes.iter().map(|p| p.id))
            })
            .collect();

        scene.floors.enabled = true;
        scene.floors.count = 2;
        scene.floors.active_floor = 1;
        let new_ids = scene.duplicate_floor_objects(0, 1);
        assert_eq!(new_ids.len(), 2);

        let f1_objs: Vec<&VectorObject> = scene.objects.iter().filter(|o| o.floor_level == 1).collect();
        assert_eq!(f1_objs.len(), 2);
        for o in &f1_objs {
            assert!(!f0_ids.contains(&o.id));
            for d in &o.doors {
                assert!(!f0_ids.contains(&d.id));
            }
            for w in &o.windows {
                assert!(!f0_ids.contains(&w.id));
            }
            for c in &o.columns {
                assert!(!f0_ids.contains(&c.id));
            }
            for p in &o.pin_holes {
                assert!(!f0_ids.contains(&p.id));
            }
        }
        assert_eq!(
            serde_json::to_value(&f1_objs[0].kind).unwrap(),
            serde_json::to_value(&scene.objects[0].kind).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&f1_objs[1].kind).unwrap(),
            serde_json::to_value(&scene.objects[1].kind).unwrap()
        );

        let mesh = build_scene_mesh(&scene, None);
        assert_watertight_2_manifold(&mesh, "duplicated_two_story_floor");
    }

    #[test]
    fn test_straight_stairs_direct_length_and_width_editing_watertight() {
        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::None;
        let sq_mm = scene.grid.square_size_mm();

        let id = scene.add_object(
            "EditableStairs".into(),
            ShapeKind::Rectangle {
                min: [2.0, 2.0],
                max: [4.0, 3.0],
                rotation_rad: 0.4,
            },
            FillMode::Stairs,
        );
        let obj = scene.objects.iter_mut().find(|o| o.id == id).unwrap();
        assert!(set_rect_dimensions_centered(&mut obj.kind, 3.5, 1.75));
        if let ShapeKind::Rectangle {
            min,
            max,
            rotation_rad,
        } = obj.kind
        {
            let cx = 0.5 * (min[0] + max[0]);
            let cy = 0.5 * (min[1] + max[1]);
            assert!((cx - 3.0).abs() < 1e-4);
            assert!((cy - 2.5).abs() < 1e-4);
            assert!((max[0] - min[0] - 3.5).abs() < 1e-4);
            assert!((max[1] - min[1] - 1.75).abs() < 1e-4);
            assert!((rotation_rad - 0.4).abs() < 1e-4);
        } else {
            panic!("Expected Rectangle");
        }

        let mesh = build_single_object_mesh(&scene, &scene.objects[0], None);
        assert_watertight_2_manifold(&mesh, "resized_straight_stairs");
        let max_x = mesh.vertices.iter().map(|v| v.position[0]).fold(f32::MIN, f32::max);
        let min_x = mesh.vertices.iter().map(|v| v.position[0]).fold(f32::MAX, f32::min);
        assert!(
            max_x - min_x > 3.2 * sq_mm,
            "Resized stairs mesh should span new rotated footprint ({:.1} mm)",
            max_x - min_x
        );
    }

    #[test]
    fn test_detail_texturing_door_frames_columns_and_stairs_with_no_texture_option() {
        // 1. Legacy JSON deserializes cleanly to MatchWall / None override / 0.75mm relief
        let legacy_wall: WallConfig = serde_json::from_str(
            r#"{"thickness_mm":6.35,"height_mm":50.8,"top_style":"Flat","jagged_amplitude_mm":6.0,"jagged_frequency":1.0,"dome_height_mm":15.0,"dome_roundness":0.5}"#,
        )
        .expect("legacy WallConfig");
        assert_eq!(legacy_wall.door_frame_texture, DetailTextureMode::MatchWall);
        assert_eq!(legacy_wall.column_texture, DetailTextureMode::MatchWall);
        assert!((legacy_wall.detail_relief_mm - 0.75).abs() < 1e-4);

        let legacy_door: WallDoor = serde_json::from_str(r#"{"id":1,"t":0.5,"width_squares":1.0}"#)
            .expect("legacy WallDoor");
        assert_eq!(legacy_door.custom_texture, None);

        let legacy_col: WallColumn =
            serde_json::from_str(r#"{"id":1,"vertex_idx":0}"#).expect("legacy WallColumn");
        assert_eq!(legacy_col.custom_texture, None);

        let legacy_stairs: StairsConfig =
            serde_json::from_str(r#"{}"#).expect("legacy StairsConfig");
        assert_eq!(legacy_stairs.texture, DetailTextureMode::MatchWall);
        assert!((legacy_stairs.relief_depth_mm - 0.75).abs() < 1e-4);

        let mut hm = Heightmap::from_preset(PresetTexture::StoneBrick).unwrap();
        hm.apply_processing(1.0, false, 0);

        let mut scene = SceneConfig::empty();
        scene.texture.preset = PresetTexture::StoneBrick;
        scene.texture.relief_depth_mm = 1.4;
        scene.texture.mesh_step_mm = 1.5;
        scene.wall.detail_relief_mm = 0.85;
        scene.wall.door_frame_lintel = true;

        // 2. Door frames: MatchWall, explicit WoodPlanks, and None ("No Texture")
        let wall_id = scene.add_object(
            "TexturedFrameWall".into(),
            ShapeKind::StraightPolyline {
                points: vec![[1.0, 2.0], [5.0, 2.0]],
                closed: false,
            },
            FillMode::Hollow,
        );
        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == wall_id) {
            o.doors.push(WallDoor::new(10, 0.5, 1.0));
            o.columns
                .push(WallColumn::new(20, 0, ColumnShape::Cylinder, ColumnMaterial::Stone, 12.0));
        }

        for style in [DoorFrameStyle::WoodenPillars, DoorFrameStyle::StoneColumns] {
            scene.wall.door_frame_style = style;
            let expected_mat = if style == DoorFrameStyle::WoodenPillars {
                2.0_f32
            } else {
                3.0_f32
            };
            let count_mat = |m: &WallMesh, mat: f32| -> usize {
                m.indices
                    .chunks_exact(3)
                    .filter(|t| (m.vertices[t[0] as usize].material_id - mat).abs() < 0.1)
                    .count()
            };

            scene.wall.door_frame_texture = DetailTextureMode::None;
            scene.wall.column_texture = DetailTextureMode::None;
            let m_none = build_single_object_mesh(&scene, &scene.objects[0], Some(&hm));
            assert_watertight_2_manifold(&m_none, &format!("door_frame_no_tex_{}", style.short_label()));
            let tris_none = count_mat(&m_none, expected_mat);

            scene.wall.door_frame_texture = DetailTextureMode::MatchWall;
            scene.wall.column_texture = DetailTextureMode::MatchWall;
            let m_match = build_single_object_mesh(&scene, &scene.objects[0], Some(&hm));
            assert_watertight_2_manifold(&m_match, &format!("door_frame_match_{}", style.short_label()));
            let tris_match = count_mat(&m_match, expected_mat);
            assert!(
                tris_match > tris_none,
                "{style:?}: MatchWall textured door frame should subdivide beyond No Texture ({tris_match} vs {tris_none})"
            );

            scene.wall.door_frame_texture = DetailTextureMode::WoodPlanks;
            let m_wood = build_single_object_mesh(&scene, &scene.objects[0], Some(&hm));
            assert_watertight_2_manifold(&m_wood, &format!("door_frame_wood_{}", style.short_label()));
            assert!(count_mat(&m_wood, expected_mat) > tris_none);
        }

        // Verify geometry_only preview strips detail textures
        let m_fast = build_scene_mesh_with_options(
            &scene,
            Some(&hm),
            MeshBuildOptions {
                geometry_only: true,
                respect_floor_visibility: true,
                preview_vertex_budget: None,
            },
        );
        let m_full = build_scene_mesh(&scene, Some(&hm));
        assert_watertight_2_manifold(&m_fast, "detail_tex_geometry_only_preview");
        assert!(
            m_fast.triangle_count() < m_full.triangle_count(),
            "geometry_only preview must strip detail textures ({} vs {})",
            m_fast.triangle_count(),
            m_full.triangle_count()
        );

        // 3. Straight & Spiral stairs texturing vs No Texture
        for &solid in &[true, false] {
            for &rails in &[true, false] {
                let mut st = VectorObject {
                    id: 50,
                    name: "TexStairs".into(),
                    visible: true,
                    floor_level: 0,
                    kind: ShapeKind::Rectangle {
                        min: [1.0, 1.0],
                        max: [3.0, 2.0],
                        rotation_rad: 0.0,
                    },
                    fill_mode: FillMode::Stairs,
                    custom_height_mm: None,
                    custom_thickness_mm: None,
                    custom_top_style: None,
                    overrides: ObjectOverrides::default(),
                    doors: Vec::new(),
                    windows: Vec::new(),
                    floor: None,
                    rocks: RocksConfig::default(),
                    roof: RoofConfig::default(),
                    columns: Vec::new(),
                    pin_holes: Vec::new(),
                    stairs: StairsConfig {
                        solid_base: solid,
                        side_rails: rails,
                        texture: DetailTextureMode::None,
                        ..StairsConfig::default()
                    },
                    ladder: LadderConfig::default(),
                };
                let ms_none = build_single_object_mesh(&scene, &st, Some(&hm));
                assert_watertight_2_manifold(&ms_none, "stairs_no_tex");

                st.stairs.texture = DetailTextureMode::Cobblestone;
                st.stairs.relief_depth_mm = 0.8;
                let ms_tex = build_single_object_mesh(&scene, &st, Some(&hm));
                assert_watertight_2_manifold(&ms_tex, "stairs_cobble_tex");
                assert!(
                    ms_tex.triangle_count() > ms_none.triangle_count(),
                    "Textured stairs should subdivide beyond No Texture ({} vs {})",
                    ms_tex.triangle_count(),
                    ms_none.triangle_count()
                );
                assert!(
                    ms_tex.vertices.iter().any(|v| v.position[2].abs() < 0.01),
                    "Textured stairs must keep bottom resting flush at Z=0"
                );
            }
        }

        for &sweep in &[270.0_f32, 360.0_f32] {
            let mut sp = VectorObject {
                id: 60,
                name: "TexSpiral".into(),
                visible: true,
                floor_level: 0,
                kind: ShapeKind::Circle {
                    center: [4.0, 4.0],
                    radius: 1.8,
                    segments: 24,
                },
                fill_mode: FillMode::Stairs,
                custom_height_mm: None,
                custom_thickness_mm: None,
                custom_top_style: None,
                overrides: ObjectOverrides::default(),
                doors: Vec::new(),
                windows: Vec::new(),
                floor: None,
                rocks: RocksConfig::default(),
                roof: RoofConfig::default(),
                columns: Vec::new(),
                pin_holes: Vec::new(),
                stairs: StairsConfig {
                    spiral_sweep_deg: sweep,
                    texture: DetailTextureMode::MatchWall,
                    relief_depth_mm: 0.7,
                    ..StairsConfig::default()
                },
                ladder: LadderConfig::default(),
            };
            let m_sp = build_single_object_mesh(&scene, &sp, Some(&hm));
            assert_watertight_2_manifold(&m_sp, &format!("spiral_tex_{sweep:.0}"));
            sp.stairs.texture = DetailTextureMode::None;
            let m_sp_none = build_single_object_mesh(&scene, &sp, Some(&hm));
            assert_watertight_2_manifold(&m_sp_none, &format!("spiral_no_tex_{sweep:.0}"));
            assert!(m_sp.triangle_count() > m_sp_none.triangle_count());
        }
    }

    #[test]
    fn preview_lod_budget_coarsens_large_scene_watertight_and_keeps_exports_full() {
        // 1. Small scene stays untouched at DEFAULT_PREVIEW_VERTEX_BUDGET
        let mut small = SceneConfig::empty();
        small.texture.preset = PresetTexture::StoneBrick;
        small.texture.relief_depth_mm = 1.0;
        small.texture.mesh_step_mm = 1.0;
        small.add_object(
            "SmallWall".to_string(),
            ShapeKind::Rectangle {
                min: [1.0, 1.0],
                max: [3.0, 3.0],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );
        let hm = Heightmap::from_preset(PresetTexture::Cobblestone).expect("cobblestone preset");
        let small_full = build_scene_mesh(&small, Some(&hm));
        let small_lod = build_scene_mesh_with_options(
            &small,
            Some(&hm),
            MeshBuildOptions {
                geometry_only: false,
                respect_floor_visibility: true,
                preview_vertex_budget: Some(DEFAULT_PREVIEW_VERTEX_BUDGET),
            },
        );
        assert!(small_lod.preview_lod.is_none());
        assert_eq!(small_lod.vertices.len(), small_full.vertices.len());
        assert_eq!(small_lod.triangle_count(), small_full.triangle_count());

        // 2. Large multi-floor tall-wall castle triggers automatic LOD coarsening
        let mut scene = SceneConfig::empty();
        scene.grid.width_squares = 32.0;
        scene.grid.height_squares = 24.0;
        scene.wall.height_mm = 120.0;
        scene.wall.thickness_mm = 3.5;
        scene.wall.door_frame_style = DoorFrameStyle::StoneColumns;
        scene.wall.door_frame_lintel = true;
        scene.texture.preset = PresetTexture::Cobblestone;
        scene.texture.relief_depth_mm = 1.2;
        scene.texture.tile_size_in = 2.75;
        scene.texture.mesh_step_mm = 1.0;
        scene.floors.enabled = true;
        scene.floors.count = 3;

        scene.floors.active_floor = 0;
        let wall_id = scene.add_object(
            "TallKeep".to_string(),
            ShapeKind::Rectangle {
                min: [2.0, 2.0],
                max: [10.0, 8.0],
                rotation_rad: 0.0,
            },
            FillMode::Hollow,
        );
        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == wall_id) {
            o.doors.push(WallDoor::new_with_height_pct(1001, 0.125, 1.0, 80.0));
        }
        let slab_id = scene.add_object(
            "KeepFloor".to_string(),
            ShapeKind::Rectangle {
                min: [2.0, 2.0],
                max: [10.0, 8.0],
                rotation_rad: 0.0,
            },
            FillMode::Floor,
        );
        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == slab_id) {
            o.floor = Some(FloorConfig {
                texture: FloorTexture::Cobblestone,
                relief_depth_mm: 0.85,
                show_grid: true,
                ..FloorConfig::default()
            });
        }
        scene.add_object(
            "Rubble".to_string(),
            ShapeKind::Rectangle {
                min: [14.0, 4.0],
                max: [18.0, 8.0],
                rotation_rad: 0.0,
            },
            FillMode::Rocks,
        );

        scene.floors.active_floor = 1;
        let dome_id = scene.add_object(
            "TowerDome".to_string(),
            ShapeKind::Circle {
                center: [16.0, 14.0],
                radius: 3.5,
                segments: 24,
            },
            FillMode::Roof,
        );
        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == dome_id) {
            o.roof.poly_style = PolyRoofStyle::Dome;
            o.roof.roof_height_mm = 70.0;
            o.roof.relief_depth_mm = 1.6;
            o.roof.stone_struts = true;
        }

        scene.floors.active_floor = 2;
        let gambrel_id = scene.add_object(
            "HallGambrel".to_string(),
            ShapeKind::Rectangle {
                min: [2.0, 2.0],
                max: [12.0, 7.0],
                rotation_rad: 0.0,
            },
            FillMode::Roof,
        );
        if let Some(o) = scene.objects.iter_mut().find(|o| o.id == gambrel_id) {
            o.roof.rect_style = RectRoofStyle::Gambrel;
            o.roof.roof_height_mm = 40.0;
            o.roof.relief_depth_mm = 1.6;
            o.roof.stone_struts = true;
        }

        let orig_step = scene.texture.mesh_step_mm;
        let full_mesh = build_scene_mesh(&scene, Some(&hm));
        assert!(full_mesh.preview_lod.is_none());

        let lod_mesh = build_scene_mesh_with_options(
            &scene,
            Some(&hm),
            MeshBuildOptions {
                geometry_only: false,
                respect_floor_visibility: true,
                preview_vertex_budget: Some(120_000),
            },
        );
        let lod = lod_mesh
            .preview_lod
            .expect("Large textured scene should activate automatic preview LOD");
        assert!(
            lod.effective_step_mm > lod.base_step_mm,
            "Expected effective_step_mm ({}) > base_step_mm ({})",
            lod.effective_step_mm,
            lod.base_step_mm
        );
        assert!(
            lod_mesh.vertices.len() * 2 < full_mesh.vertices.len(),
            "Expected LOD preview ({} verts) to be less than half of full mesh ({} verts)",
            lod_mesh.vertices.len(),
            full_mesh.vertices.len()
        );
        assert_watertight_2_manifold(&lod_mesh, "preview_lod_multi_floor");
        // Non-destructive: scene's original mesh step is untouched
        assert!((scene.texture.mesh_step_mm - orig_step).abs() < 1e-6);
    }

    #[test]
    fn hex_grid_geometry_snapping_segments_and_floor_engraving_watertight() {
        use std::collections::HashSet;

        // 1. Backward compatibility & JSON roundtrip
        let legacy: GridConfig = serde_json::from_str(
            r#"{"width_squares":8,"height_squares":8,"square_size_in":1.0,"snap_increment":0.25}"#,
        )
        .expect("legacy GridConfig deserializes");
        assert_eq!(legacy.grid_type, GridType::Square);
        assert!(!legacy.is_hex());

        for gt in [GridType::HexPointyTop, GridType::HexFlatTop] {
            let mut g = GridConfig::default();
            g.grid_type = gt;
            let json = serde_json::to_string(&g).expect("serialize hex GridConfig");
            let back: GridConfig = serde_json::from_str(&json).expect("deserialize hex GridConfig");
            assert_eq!(back.grid_type, gt);
            assert!(back.is_hex());

            // 2. Exact 1" flat-to-flat geometry & edge distance
            let expected_edge = 1.0_f32 / 3.0_f32.sqrt();
            let origin = hex_origin(1.0, gt);
            let c0 = hex_axial_to_world(0, 0, 1.0, origin, gt);
            let corners = hex_corners(c0, 1.0, gt);
            for i in 0..6 {
                let a = corners[i];
                let b = corners[(i + 1) % 6];
                assert!(
                    (a.distance(b) - expected_edge).abs() < 1e-4,
                    "hex edge length mismatch for {gt:?}: {} vs {expected_edge}",
                    a.distance(b)
                );
                let mid = 0.5 * (a + b);
                assert!(
                    (c0.distance(mid) - 0.5).abs() < 1e-4,
                    "hex apothem mismatch for {gt:?}: {}",
                    c0.distance(mid)
                );
            }

            let cell_mm = 25.4_f32;
            let origin_mm = hex_origin(cell_mm, gt);
            let c0_mm = hex_axial_to_world(0, 0, cell_mm, origin_mm, gt);
            let corners_mm = hex_corners(c0_mm, cell_mm, gt);
            assert!((grid_edge_distance_mm(c0_mm, cell_mm, gt) - 12.7).abs() < 0.01);
            for i in 0..6 {
                let a = corners_mm[i];
                let b = corners_mm[(i + 1) % 6];
                let mid = 0.5 * (a + b);
                assert!(grid_edge_distance_mm(a, cell_mm, gt) < 0.01);
                assert!(grid_edge_distance_mm(mid, cell_mm, gt) < 0.01);
            }

            // 3. Snapping at 1.0 (center & corners) and 0.5 (midpoints)
            g.snap_increment = 1.0;
            let near_c = c0 + Vec2::new(0.05, -0.04);
            assert!(snap_point_for_grid(near_c, &g).distance(c0) < 1e-4);
            let near_v = corners[0] + Vec2::new(0.03, 0.02);
            assert!(snap_point_for_grid(near_v, &g).distance(corners[0]) < 1e-4);

            g.snap_increment = 0.5;
            let mid0 = 0.5 * (corners[0] + corners[1]);
            let near_m = mid0 + Vec2::new(0.02, -0.02);
            assert!(snap_point_for_grid(near_m, &g).distance(mid0) < 1e-4);

            // 4. Deduplicated clipped segments inside [0, 8] x [0, 8]
            let segs = build_hex_grid_segments(0.0, 0.0, 8.0, 8.0, 1.0, gt);
            assert!(!segs.is_empty());
            let mut seen = HashSet::new();
            let qkey = |v: Vec2| ((v.x * 1000.0).round() as i32, (v.y * 1000.0).round() as i32);
            for &(a, b) in &segs {
                assert!(a.x >= -1e-4 && a.x <= 8.0 + 1e-4 && a.y >= -1e-4 && a.y <= 8.0 + 1e-4);
                assert!(b.x >= -1e-4 && b.x <= 8.0 + 1e-4 && b.y >= -1e-4 && b.y <= 8.0 + 1e-4);
                let ka = qkey(a);
                let kb = qkey(b);
                let key = if ka <= kb { (ka, kb) } else { (kb, ka) };
                assert!(seen.insert(key), "duplicate hex edge emitted for {gt:?}: {key:?}");
            }
        }

        // Hex translation delta snap for Pointy-Top at snap = 1.0
        let mut gp = GridConfig::default();
        gp.grid_type = GridType::HexPointyTop;
        gp.snap_increment = 1.0;
        let expected_step = Vec2::new(0.5, 3.0_f32.sqrt() * 0.5);
        let snapped_d = snap_delta_for_grid(expected_step + Vec2::new(0.06, -0.05), &gp);
        assert!(
            snapped_d.distance(expected_step) < 1e-4,
            "expected hex delta {expected_step:?}, got {snapped_d:?}"
        );
        assert!(snap_delta_for_grid(Vec2::new(0.04, -0.03), &gp).length() < 1e-4);

        // 5. 3D engraved hex floor watertightness & groove placement
        let make_floor_scene = |gt: GridType| {
            let mut s = SceneConfig::empty();
            s.grid.grid_type = gt;
            s.texture.mesh_step_mm = 0.8;
            let id = s.add_object(
                "HexFloor".to_string(),
                ShapeKind::Rectangle {
                    min: [0.5, 0.5],
                    max: [4.5, 4.5],
                    rotation_rad: 0.0,
                },
                FillMode::Floor,
            );
            if let Some(o) = s.objects.iter_mut().find(|o| o.id == id) {
                o.floor = Some(FloorConfig {
                    texture: FloorTexture::None,
                    thickness_mm: 3.5,
                    relief_depth_mm: 0.0,
                    show_grid: true,
                    grid_depth_mm: 0.8,
                    grid_width_mm: 1.4,
                    ..FloorConfig::default()
                });
            }
            s
        };

        let sq_mesh = build_scene_mesh(&make_floor_scene(GridType::Square), None);
        for gt in [GridType::HexPointyTop, GridType::HexFlatTop] {
            let s = make_floor_scene(gt);
            let m = build_scene_mesh(&s, None);
            assert_watertight_2_manifold(&m, &format!("hex_floor_{gt:?}"));
            let cell_mm = s.grid.square_size_mm();
            let mut depressed_near_edge = 0usize;
            let mut flat_at_center = 0usize;
            for v in &m.vertices {
                if v.position[2] < 2.0 {
                    continue;
                }
                let p = Vec2::new(v.position[0], v.position[1]);
                let d_edge = grid_edge_distance_mm(p, cell_mm, gt);
                if d_edge < 0.25 && v.position[2] < 3.15 {
                    depressed_near_edge += 1;
                }
                if d_edge > 5.0 && (v.position[2] - 3.5).abs() < 0.08 {
                    flat_at_center += 1;
                }
            }
            assert!(
                depressed_near_edge > 20,
                "expected engraved hex groove vertices for {gt:?}, got {depressed_near_edge}"
            );
            assert!(
                flat_at_center > 20,
                "expected flat hex center vertices for {gt:?}, got {flat_at_center}"
            );
            // Differs from square floor groove heights
            let sq_low = sq_mesh
                .vertices
                .iter()
                .filter(|v| v.position[2] > 2.0 && v.position[2] < 3.15)
                .count();
            let hex_low = m
                .vertices
                .iter()
                .filter(|v| v.position[2] > 2.0 && v.position[2] < 3.15)
                .count();
            assert_ne!(
                sq_low, hex_low,
                "expected hex floor engraving to differ from square floor for {gt:?}"
            );
        }
    }

    #[test]
    fn responsive_mobile_layout_touch_helpers_and_mobile_lod_budget() {
        // 1. LayoutMode classification across desktop, phone landscape, phone portrait, and tablet
        let desktop = LayoutMode::from_viewport(1280.0, 800.0);
        assert!(!desktop.compact && desktop.landscape);

        let phone_land = LayoutMode::from_viewport(844.0, 390.0);
        assert!(phone_land.compact && phone_land.landscape);

        let phone_port = LayoutMode::from_viewport(390.0, 844.0);
        assert!(phone_port.compact && !phone_port.landscape);

        let wide_short = LayoutMode::from_viewport(1000.0, 460.0);
        assert!(wide_short.compact && wide_short.landscape);

        let narrow_tablet = LayoutMode::from_viewport(800.0, 700.0);
        assert!(narrow_tablet.compact && narrow_tablet.landscape);

        // 2. Touch zoom clamping & draft helper safety
        let mut c2d = Canvas2DState::default();
        let start_z = c2d.px_per_sq;
        c2d.zoom_by(1.25);
        assert!(c2d.px_per_sq > start_z);
        c2d.zoom_by(100.0);
        assert!((c2d.px_per_sq - 260.0).abs() < 1e-4);
        c2d.zoom_by(0.0001);
        assert!((c2d.px_per_sq - 6.0).abs() < 1e-4);
        assert!(c2d.active_polyline_point_count().is_none());

        let mut s = SceneConfig::empty();
        let mut sel = Vec::new();
        assert!(c2d.finish_polyline_draft(&mut s, &mut sel, &mut |_| {}).is_none());
        assert!(c2d.close_polyline_draft(&mut s, &mut sel, &mut |_| {}).is_none());

        // 3. Mobile LOD budget is strictly tighter than desktop and stays watertight
        assert!(MOBILE_PREVIEW_VERTEX_BUDGET < DEFAULT_PREVIEW_VERTEX_BUDGET);
        s.grid.width_squares = 32.0;
        s.grid.height_squares = 24.0;
        s.wall.height_mm = 120.0;
        s.texture.preset = PresetTexture::Cobblestone;
        s.texture.relief_depth_mm = 1.2;
        s.texture.mesh_step_mm = 0.8;
        s.floors.enabled = true;
        s.floors.count = 3;
        for f in 0..3 {
            s.floors.active_floor = f;
            s.add_object(
                format!("MobKeep{f}"),
                ShapeKind::Rectangle {
                    min: [2.0, 2.0],
                    max: [14.0, 10.0],
                    rotation_rad: 0.0,
                },
                FillMode::Hollow,
            );
        }
        let hm = Heightmap::from_preset(PresetTexture::Cobblestone).expect("cobblestone preset");
        let mob_mesh = build_scene_mesh_with_options(
            &s,
            Some(&hm),
            MeshBuildOptions {
                geometry_only: false,
                respect_floor_visibility: true,
                preview_vertex_budget: Some(MOBILE_PREVIEW_VERTEX_BUDGET),
            },
        );
        assert!(
            mob_mesh.preview_lod.is_some(),
            "Expected mobile LOD budget to engage on large 3-floor textured scene"
        );
        assert_watertight_2_manifold(&mob_mesh, "mobile_lod_preview");
    }

    #[test]
    fn multi_floor_reference_images_roundtrip_and_backcompat() {
        // 1. Legacy JSON without `floor_reference_images` deserializes cleanly
        let mut legacy = SceneConfig::empty();
        legacy.reference_image.name = Some("ground.png".into());
        legacy.reference_image.visible = true;
        legacy.reference_image.width_squares = 12.0;
        let mut legacy_val = serde_json::to_value(&legacy).expect("serialize legacy");
        legacy_val
            .as_object_mut()
            .expect("json object")
            .remove("floor_reference_images");
        let parsed_legacy: SceneConfig =
            serde_json::from_value(legacy_val).expect("deserialize legacy");
        assert_eq!(
            parsed_legacy
                .reference_image_for_floor(0)
                .and_then(|c| c.name.as_deref()),
            Some("ground.png")
        );
        assert!(parsed_legacy.reference_image_for_floor(1).is_none());

        // 2. Independent per-floor configs roundtrip via serde_json
        let mut s = SceneConfig::empty();
        s.floors.enabled = true;
        s.floors.count = 3;
        {
            let f0 = s.reference_image_for_floor_mut(0);
            f0.name = Some("f1.png".into());
            f0.visible = true;
            f0.width_squares = 10.0;
            f0.offset_x = 0.5;
            f0.opacity = 0.6;
        }
        {
            let f1 = s.reference_image_for_floor_mut(1);
            f1.name = Some("f2.png".into());
            f1.visible = true;
            f1.width_squares = 14.0;
            f1.offset_y = -1.5;
            f1.show_in_3d = false;
        }
        {
            let f2 = s.reference_image_for_floor_mut(2);
            f2.name = Some("f3.png".into());
            f2.visible = true;
            f2.width_squares = 8.0;
            f2.opacity = 0.8;
        }
        let json = serde_json::to_string(&s).expect("serialize multi-floor refs");
        let mut rt: SceneConfig =
            serde_json::from_str(&json).expect("deserialize multi-floor refs");
        assert_eq!(
            rt.reference_image_for_floor(0).unwrap().name.as_deref(),
            Some("f1.png")
        );
        assert!((rt.reference_image_for_floor(0).unwrap().width_squares - 10.0).abs() < 1e-4);
        assert_eq!(
            rt.reference_image_for_floor(1).unwrap().name.as_deref(),
            Some("f2.png")
        );
        assert!(!rt.reference_image_for_floor(1).unwrap().show_in_3d);
        assert!((rt.reference_image_for_floor(1).unwrap().offset_y + 1.5).abs() < 1e-4);
        assert_eq!(
            rt.reference_image_for_floor(2).unwrap().name.as_deref(),
            Some("f3.png")
        );

        // Clearing Floor 2 leaves Floors 1 and 3 intact
        rt.clear_reference_image_for_floor(1);
        assert!(rt.reference_image_for_floor(1).is_none());
        assert_eq!(
            rt.reference_image_for_floor(0).unwrap().name.as_deref(),
            Some("f1.png")
        );
        assert_eq!(
            rt.reference_image_for_floor(2).unwrap().name.as_deref(),
            Some("f3.png")
        );

        // 3. Floor elevations increase strictly per floor
        let z0 = rt.floor_base_z_mm(0);
        let z1 = rt.floor_base_z_mm(1);
        let z2 = rt.floor_base_z_mm(2);
        assert!((z0 - 0.0).abs() < 1e-4);
        assert!(z1 > 0.0);
        assert!(z2 > z1);
    }

    #[test]
    fn discord_invite_url_reconstructs_cleanly() {
        let url = crate::app::discord_invite_url();
        assert!(url.starts_with("https://"));
        assert_eq!(url.len(), 28);
        let expected_host = ["dis", "cord", ".", "gg"].concat();
        let expected_code = ["8Nrr", "KKE6N"].concat();
        assert_eq!(url, format!("https://{expected_host}/{expected_code}"));
    }
}
