# DungeonWalls v1.1 — 3D Tabletop Dungeon Wall Generator

Cross-platform 2D-to-3D vector wall and dungeon terrain generator for tabletop RPGs (D&D, Pathfinder, etc.), built in Rust with `eframe` / `egui` / `glow` / `lyon` for both **Native Desktop** (Windows & Linux) and **WebAssembly** (browser).

- **Live Web App**: [dungeonwalls.studio](https://dungeonwalls.studio)
- **Repository**: [github.com/NonchalantWombat/dungeonwalls](https://github.com/NonchalantWombat/dungeonwalls)

## Features

- **2D Blueprint View**:
  - Configurable grid dimensions (1–24 squares) and physical square scale (defaults to `1.00"` = `25.4 mm` D&D battlemat scale).
  - Snap-to-grid drawing (`0.25"`, `0.50"`, `1.00"`, or `Off`).
  - Distinct **Straight Line** (sharp mitered corners) and **Freehand Squiggle** (RDP-simplified + Chaikin-smoothed organic curves with rounded endcaps) tools.
  - **Rectangle**, **Circle**, and **Polygon** (free-click or regular `N`-gon with snapped rotation angles when grid snapping is on) tools.
  - **Door Tool (`D`) & Doorway Frames**: Add adjustable-width doorway breaks along non-filled walls (open lines and **Hollow** enclosed shapes) in 2D, drag to reposition along walls, or right-click / edit in the Object Inspector. Optionally frame doorways with **Wooden Pillars**, **Stone Columns**, **Stone Pilasters**, or **Rough Stone Pillars**, plus an optional matching **Top Beam / Arch**.
  - **Window Tool (`W`)**: Place adjustable-width/height/sill cutouts along non-filled walls in 2D (preserving wall below the sill and above the header), with optional **Wooden Frame**, **Wooden Mullions**, **Stone Frame**, or **Stone + Iron Bars**.
  - **Shape & Line Merging (`M`)**: Union overlapping enclosed shapes into a single clean outer profile, or merge endpoint-connected vector lines into continuous chains (and closed loops when ends meet).
  - **Battlemap Reference Image Overlay**: Import, center, scale, and align 2D floorplan/battlemap images on the 2D and 3D grid as a tracing reference.
  - Interactive selection, box-selection, dragging, vertex/handle editing, and real-time wall footprint preview.
- **3D Model View**:
  - Extrudes every 2D vector shape into watertight 2-manifold 3D walls (`Z`-up, resting flush on `Z = 0` in millimeters).
  - Configurable wall thickness, wall height, and **0.6 mm** default mesh detail step (`0.25–3.0 mm`) with uniform top-cap triangulation.
  - Enclosed shapes toggle cleanly between **Hollow** (perimeter walls with open center), **Filled** (solid extruded volume), and **Rocks** (procedural clustered 3D boulder/rubble piles that fill the region while yielding priority to intersecting walls).
  - **Floor Component**: Optionally add or remove a textured floor slab (**Cobblestone**, **Wood Planks**, **Flagstone**, **Cave Rock**, or **Smooth**) inside any **Hollow** enclosed shape, complete with configurable thickness and a world-aligned engraved **1" tabletop grid** on top.
  - **Top Surface Styles**: Choose **Flat**, **Jagged** (organic height variation along walls and tops), or **Domed** (rounded mound/bubble tops for filled shapes), globally or per object.
- **Surface Relief Texture (Heightmap) & Organic Grime**:
  - Open any square repeating image (`PNG`, `JPG`, `BMP`, `WebP`, `TGA`) or choose a built-in seamless tileable preset (`Stone Brick`, `Cobblestone`, `Wood Planks`, `Cave Rock`).
  - Converts the image to a heightmap with contrast, invert, and blur controls and displaces 3D wall and top surfaces cleanly while keeping meshes watertight.
  - Optional **Organic Grime & Variation** layer adds non-repeating 3D procedural weathering, base-pattern wear, pitted erosion, and floor-hugging buildup to break up tile regularity (works layered over any base texture or standalone on plain walls).
- **3D Print Ready Export**:
  - Export **Binary STL**, **ASCII STL**, or a **ZIP** of individual pieces + combined scene.
  - Save and reload full scene layouts as JSON.

## Building & Running

### Native Desktop
```sh
cargo test
cargo run --release
# Output binary: target/release/dungeonwalls.exe (Windows) or target/release/dungeonwalls (Linux)
```

### WebAssembly (Browser via Trunk)
```sh
rustup target add wasm32-unknown-unknown
cargo install trunk
trunk serve --open
```

## GitHub Pages Deployment (`dungeonwalls.studio`)
Pushing to `main` triggers `.github/workflows/pages.yml`, which builds the WebAssembly release bundle with Trunk and deploys `dist/` (including `CNAME` set to `dungeonwalls.studio`) via GitHub Pages.
