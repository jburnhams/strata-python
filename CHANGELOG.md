# Changelog

What each release adds or changes for an app that depends on strata-python, newest first. Every breaking change says what to do in one line. Versions follow [semver](https://semver.org); while the version is 0.x a minor release may break, so depend on `strata-python>=0.N,<0.N+1`. Why each change was made is in [DEVLOG.md](DEVLOG.md).

## Unreleased

## 1.18.11 (2027-01-02)

### Changed

- `TemplateStore.save_version` and `OverlayStore.save_version` with an `author_run_id` return that run's newest revision
  when it already holds the same content, instead of appending another: a submission retried after a lost reply files one draft.

## 1.18.10 (2027-01-02)

### Added

- A round generator may have `answer_is_a_place(params) -> bool`: true where the question is which place a tile is in
  ("Which one is on the right?"), and `DIST_SLOT_BIAS` is not raised. The generator itself returns the tiles in order.
  A pool is excused only when every entry is such a question.

## 1.18.9 (2027-01-02)

### Changed

- `maths.classification` takes one, two or three numbers (`count` was four or more), for a first round: one number put
  in its box (with `require_both_nonempty` false), then one for each box, then two in one box and one in the other.

## 1.18.8 (2027-01-01)

### Changed

- `maths.path_count`: in half the picture maps (`walks`) of three roads the shortest is an outer road. It was always the
  middle one. A stored seed of three roads may draw another map than it did; maps of two roads are as they were.

## 1.18.7 (2027-01-01)

### Changed

- `maths.classification`: each box gets at least two numbers where the range has them (`require_both_nonempty`), so a
  stored seed may build other numbers than it did.

## 1.18.6 (2027-01-01)

### Fixed

- `maths.path_count`: a picture map (`walks`) of two roads says it has two answers, so a template with one passes the
  verifier's check for variety.

## 1.18.5 (2027-01-01)

### Added

- `clients.models.submit_many(keys=)` and `chat_submit(key=)` name a submission to strata-models, so asking again after a
  stop gets the job already queued; `FakeModels` does the same.

## 1.18.4 (2027-01-01)

### Added

- `maths.classification`: predicates `prime` ("prime" and "not prime") and `factor_of` ("factors of 12" and "not factors
  of 12"), off unless a template names them: an easier round to play before listing every prime or factor.

## 1.18.3 (2027-01-01)

### Added

- `maths.path_count`: `walks` (who is going where, by picture name) makes a picture map of winding roads, with one
  plainly shortest or longest way; `roads` sets how far apart they are and `scenery` names pictures to put beside them.
  The stimulus gains `scenery` and a `picture` on a node, both only when used.

### Changed

- `maths.roman_numerals`: `{direction}` says "our numbers" where it said "decimal numbers", and a round with one value
  says "Write this Roman numeral in our numbers.". An app that asserts or pre-records the old words updates them.

## 1.18.2 (2027-01-01)

### Changed

- `maths.classification`: the two boxes of an odd or even sort are labelled "odd" and "even" (they were "odd numbers"
  and "even numbers"), and the default question says "Sort the numbers into odd and even."
  or "... even and odd.". An app that asserts or pre-records the old words updates them. `{rule}` and `{other}` in an
  app's own wording change too: "Find {rule}." on an odd or even round becomes "Find the {rule} numbers.".

## 1.18.1 (2026-12-31)

### Fixed

- `model3d.health`: `RENDER_VIEWS` now uses `still.YAW` / `still.PITCH` (`-20°` pitch, looking down from above instead of
  `+22°` underneath; front yaw `35° → 150°`, back yaw `215° → 330°`, side yaw `125° → 60°`) so `check_render` matches
  `still.camera` and `ModelViewer`.

## 1.18.0 (2026-12-31)

### Added

- `model3d.health`: shared GLB quality checks (`check`, `check_level`, `check_render`, `check_looks`, `wasted`,
  `geometry`, `inside_out`, `whole_only`, `bloat`, `coplanar_sheets`, `stray_debris`, `placement`, `draw_calls`,
  `textures`, `physics`, `Finding`, `Severity`) for unattended asset imports, covering non-finite/degenerate geometry,
  active-scene winding, bloat, pinched sheets, stray debris, floor/centre placement, draw-call count, UV/texture
  integrity and texel density, `KHR_physics_rigid_bodies` validity, derived-LOD area retention, and multi-angle render
  sanity.

### Changed

- `model3d.detail`: passes world-space `area_transform` into `simplify.simplify_primitive` so `min_area_ratio` checks
  match `simplify_glb` under anisotropic node scales.

## 1.17.0 (2026-12-30)

### Added

- `client`: `ServiceClient.post_bytes(..., idempotent=..., max_bytes=...)` for bounded binary POST calls with explicit
  idempotent retry opt-in and chunked `max_bytes` / `Content-Length` enforcement.
- `clients.etch`: `picture_path`, `EtchClient.bundle`, `EtchClient.pictures`, and matching module-level `bundle` /
  `pictures` helpers (validating paths, deduping wire requests, chunking past `MAX_BUNDLE_PATHS`, preserving caller
  order/duplicates and per-item 404s, and mapping corrupt/truncated/wrong-type/omitted bundles to `Unavailable`).

## 1.16.1 (2026-12-30)

## 1.16.0 (2026-12-30)

### Added

- `clients.taxonomy`: `TaxonomyClient.categories()` answers the tree strata-taxonomy files concepts in and the node
  of each (`CategoryBook`, `CategoryNode`), and `MemoryTaxonomy` does too (`category_nodes`, `category_of`).
- `model3d.detail.lighten_all(data)`: builds the `medium`, `low`, `tiny`, and `speck` lighter levels in a single pass.
- `model3d.simplify.SIGNIFICANT` (`0.005`): shared surface-area threshold reused across `simplify`, `detail`, and
  `looks.light`.
- `model3d.simplify.mesh_scales(doc)`: shared mesh-scale helper used by `detail._scales`.

### Changed

- `model3d.simplify`: separates opposing-normal faces during welding, retries halved error when zero-triangle collapse
  occurs (`not allow_drop and not prune`), guards primitives holding at least `SIGNIFICANT` of world-transformed surface
  area with `min_area_ratio`, and vectorizes `creased_normals` with bounded high-valence chunks. Simplified GLB output
  can differ from earlier versions for the same input.
- `model3d.detail` (`VERSION = 5`): guards `medium` (`0.95`) and `low` (`0.90`) against thin-wall area collapse, packs
  directed edges in `_is_closed_welded`, and eliminates recursive level rebuilding.
- `model3d.looks.light` (`VERSION = 3`): collapses overbuilt (`> 128` triangles) sub-grain specks smaller than
  `SIGNIFICANT` of scene area so `light` previews stay smaller than `medium`.

## 1.15.1 (2026-12-30)

### Fixed

- `bundle.validate_bundle_path`: allow percent-encoded `#` (`%23`) in decoded query values (such as hex colour params
  `?colour.sponge=%23e8c48d`) while continuing to reject raw `#` fragments, encoded `#` in path segments, and `..`, `\`,
  or control characters in both paths and queries.

## 1.15.0 (2026-12-30)

### Added

- `bundle`: compact binary framing (`application/x-strata-bundle`, magic `STBD`, version 1) with `pack_bundle`,
  `unpack_bundle`, `validate_bundle_path`, `BundleRequest`, `BundleItemMeta`, `BundleManifest`, and `BundleEntry` for
  batched read-only HTTP asset endpoints.

## 1.14.0 (2026-12-30)

### Changed

- `model3d.normalize.texture_tier_for_size`: raised tiers from `128 / 256 / 512 / 1024` to `512 / 1024 / 2048`
  (`<0.25 m -> 512`, `<1.0 m -> 1024`, else `2048`) to keep small props with printed covers and labels sharp.
- `model3d.usd.ingest_usd_hero`: defaults updated to `max_texture_size=2048`, `webp_quality=90`, and
  `max_texture_mb=8.0` (passing `max_texture_bytes` to `normalize_glb`).

### Added

- `model3d.normalize`: optional `max_texture_bytes` budget on `compress_textures` and `normalize_glb`, halving the
  texture cap (down to 128) from the untouched pre-Pass-2 source until aggregate embedded image bytes fit.

## 1.13.1 (2026-12-30)

### Added

- `model3d.normalize.compress_textures(convert=True)` leaves every texture in `texture_format`, also where that makes it
  larger, and keeps byte for byte one that is already in it and small enough; `texture_format` may now be `"png"`. An app
  can store its models' textures as WebP and hand them out as JPEG or PNG. With `"jpeg"`, what a JPEG would spoil is PNG:
  see-through pictures, and normal and roughness maps.

### Changed

- `model3d.normalize` writes a picture of at most 256 colours as lossless WebP: a sheet of flat colours is smaller that way,
  and its colours do not run into each other.

### Fixed

- `model3d.normalize` keeps the transparency of a palette or grey PNG, which it dropped, and scales a 16-bit grey one
  to 8 bits instead of turning it white.
- `colours.recolour_glb` repaints a WebP texture; it said the texture named no picture.

## 1.13.0 (2026-12-30)

### Added

- `model3d.usd.usd_to_glb` embeds `KHR_physics_rigid_bodies` rigid bodies, effective masses (falling back to
  non-double-counted descendant collider masses), deduplicated `physicsMaterials`, convex-hull colliders, and
  `physicsJoints` + `+X`-aligned anchor nodes (`embed_physics: bool = True`, listed in `extensionsUsed` only) and
  supports optional `ground_center: bool = False` (default `True` in `ingest_usd_hero`). Rigid-body node names use the
  USD RB prim name deduplicated across the stage so shared child mesh names do not collide.

### Fixed

- `model3d.usd.usd_to_glb` leaves unauthored `UsdPhysics.RevoluteJoint` / `PrismaticJoint` limits as `None` instead of
  defaulting to `0..90` deg / `0..0.35` m, so free-spinning caster and wheel joints emit unbounded `KHR_physics_rigid_bodies`
  spin constraints.

## 1.12.1 (2026-12-30)

### Added

- `model3d.usd.usd_to_glb` reads boxes (`UsdGeom.Cube`) as well as meshes, and paints what has a single `displayColor` and
  no material that colour, its own or the one it inherits; it was white before. A box with a picture and no coordinates
  for it shows the whole picture on each side.

### Fixed

- `model3d.usd.usd_to_glb` leaves out a mesh whose `guide` or `proxy` purpose is set on something it is in, not only on
  itself.

## 1.12.0 (2026-12-30)

### Added

- Native `EXT_texture_webp` support across `model3d.gltf` (`texture_source`, WebP detection in `pack`), `model3d.still`,
  and `model3d.normalize`.
- `model3d.normalize`: WebP is now the default `texture_format="webp"` (lossy WebP for opaque and alpha albedos,
  lossless WebP for normal and ORM maps; `texture_format="jpeg"` remains available). Added tag-only `material_labels`
  so semantic labels tag stripped uniform/tileable materials without force-stripping bespoke textures.
- `model3d.simplify`: error-bounded mesh simplification powered by bundled MIT `meshopt_simplifier.wasm` (v1.2.0) run
  in-process via `wasmtime` (`simplify_glb`, defaulting to `error=0.002` for 0.2% hero ingest).
- `model3d.detail`: `supported(doc)` predicate covering plain, open, and textured non-skinned models; raised `VERSION`
  from 3 to 4 so downstream caches regenerate with the new simplifier.
- `model3d.usd`: `UsdGeom.Subset` per-face material bindings, `UsdUVTexture` + `UsdTransform2d`, `OmniPBR`
  (`mdl:surface`) fallback, `faceVarying` UVs/normals and indexed primvars, `guide`/`proxy`/invisible mesh skipping,
  embedded textures, `SIMREADY_IGNORE_PATTERNS`, `find_simready_root_usd`, and `ingest_usd_hero`.
- `model3d.usd`: full `UsdPhysics` extraction into `UsdBindings` (`PhysicsMaterialSpec`, `PhysicsBodySpec`,
  `JointDriveSpec`, `PhysicsSummary`, `FixedJoint`, joint anchors/drives/collision flags, `PhysicsFilteredPairsAPI`,
  non-double-counted nested masses, and JSON-safe `None` for non-finite limits/forces).

### Changed

- `strata-python[model3d]` now depends on `wasmtime` (running bundled MIT `meshopt_simplifier.wasm`) instead of
  `manifold3d`. `model3d.detail` simplifies open and textured meshes as well as closed solids.

### Fixed

- `model3d.normalize`: switched image statistics (`_albedo_stats`, `_orm_stats`, `_occlusion_std`, `_is_flat_normal`)
  from `float32` to `float64`, fixing precision overflow on 4096x4096 textures.

## 1.11.3 (2026-12-30)

### Added

- `clients.taxonomy`: strata-taxonomy's game worlds (made-up places, apart from its facts about the real world).
  `game_worlds()`, `game_world(slug, revision=)` (the JSON-LD document), `where_in_world`, `contents_in_world` and
  `route_in_world`, with `GameWorldSummary`, `Whereabouts`, `ThingContents`, `Route`, `RouteLeg`, `HolderStep` and
  `ThingRef`; `MemoryTaxonomy` answers them from what a test puts in it. They need the strata-taxonomy that has the routes.

## 1.11.2 (2026-12-30)

### Changed

- `model3d.town` and `model3d.floorplan` use the words of the
  [`world` glossary](https://github.com/jburnhams/taxonomies/blob/main/domains/world/glossary.md): `TownPlot`
  (was `TownLot`), `NetworkLink` (`NetworkEdge`), `GroundPatch` (`TerrainPatch`), `PlacedFixture` (`PlacedProp`),
  `DoorwaySpec` and `doorways()` (`PortalSpec`, `portals()`), and the fields `plots`, `plot_id`, `links`, `link_id`,
  `fixtures`, `fixture_type`, `fixture_ids` (were `lots`, `lot_id`, `edges`, `edge_id`, `props`, `prop_type`,
  `prop_ids`). The old class names, attributes, constructor arguments and saved documents still work. What an app will
  see: JSON is written with the new names, a doorway's id starts `doorway_` and not `portal_`, and a type checker
  refuses the old constructor arguments, so rename those when you upgrade.

## 1.11.1 (2026-12-29)

## 1.11.0 (2026-12-29)

### Added

- `model3d.looks`: `luminous`, `impressionist`, and `watercolour-wash` looks for models and scenes (Turn the Day's candidate looks, alongside existing `watercolour`).
- Optional `usd` extra (`usd-core>=25,<27`, `numpy>=2,<3`, `pillow>=13,<14`) in `pyproject.toml`.
- `model3d.normalize`: two-pass GLB normalization — Pass 1 (`generalize_materials`) strips generic/tiling/near-uniform
  textures into scalar PBR factors + `extras.strata_material` tags and unused UV attributes so `detail.plain()` becomes
  `True`; Pass 2 (`compress_textures`) downsamples retained bespoke textures into `128 / 256 / 512 / 1024` tiers
  (JPEG opaque albedo, PNG alpha albedo & normals, scalar collapse for low-variance ORM); `normalize_glb` runs both.
- `model3d.usd`: lazy-`pxr` OpenUSD adapters (`CoordinateFrame`, `to_canonical_pos`/`from_canonical_pos`/`to_engine_*`,
  `hollow_drawer_boxes`, `validate_stage`, `glb_to_usd`, `usd_to_glb` handling `instanceable=true` via
  `Usd.TraverseInstanceProxies()`, `write_world_stage`, `slice_world_stage`).
- `model3d.placement`: pure stdlib + Pydantic placement contracts (`PlacementRequest`, `PlacementResult`,
  `PlacementShortfall`, `DeterministicPlacementBackend`, `SceneSynthesizerAdapter`, `swap_cabinet`, `move_item`,
  `evaluate_bddl`).

## 1.10.0 (2026-12-29)

### Added

- `model3d.floorplan`: pure stdlib + Pydantic unified floorplan schema (`FloorplanDocument`, `RoomSpec`, `WallSpec`,
  `OpeningSpec`, `WallBox`, `OpeningBox`, `PortalSpec`, `rectangular_floorplan`) emitting wall piers/sills/lintels,
  opening bounds, semantic door/archway portals, and exterior openings per facade from one source.
- `model3d.town`: `AssetRef.part_colours` and `AssetRef.part_materials` for Etch per-part overrides, plus
  `DistrictChunk`, `TownDocument.chunks(chunk_size_m=32.0)`, and `TownDocument.slice_chunks(chunk_coords, chunk_size_m=32.0)`.

## 1.9.9 (2026-12-29)

### Added

- `model3d.textures`: `oak`, `pine`, `birch`, `walnut`, `cedar` and `plywood` generators, each with its own grain
  (ring spacing, pores, knots, figure), taking the same parameters as `wood_grain`.

## 1.9.8 (2026-12-28)

### Added

- `strata.maths.column_addition` takes `operation` (`add`, `subtract` or `mixed`): take-aways of up to 999, marked on the
  answer digits, with `op: "-"` in the stimulus (`check_column_subtraction`). An app needs a strata-react that draws it.

## 1.9.7 (2026-12-28)

### Added

- `model3d.looks` has `icing`: any model as if modelled in sugar paste, in early sun.

## 1.9.6 (2026-12-28)

### Changed

- `model3d.textures`: `wood_grain`, `wood_planks`, `brick`, `cobblestone`, `leather` and `fabric_weave` draw finer
  detail (growth rings, fibres and pores, mottled and pitted stone, a smaller grain and weave). The names and parameters
  are the same, the pictures are not: bake kept textures again.

## 1.9.5 (2026-12-28)

### Fixed

- `strata.maths.path_count` reach rounds: the roads that can and can't get to the flag are tangled together, so the
  answer can no longer be read from two separate blocks.

## 1.9.4 (2026-12-28)

### Changed

- `model3d.still.draw`'s standard look draws a material's normal map, so grain, mortar and weave have depth in a still.
  Kept stills are drawn again (`still.VERSION` 3).

## 1.9.3 (2026-12-28)

### Changed

- `model3d.still.draw`'s standard look gives metal something to reflect, so a metal block reads as metal and not grey
  paint. Only a material that says it is metal (`metallicFactor` or a metal map) changes. Kept stills are drawn again
  (`still.VERSION` 2).

## 1.9.2 (2026-12-28)

### Added

- `colours.Part` has `shaded`: set it for a GLB material whose vertex colours are only shading, and `recolour_glb` changes
  the material's colour under them instead of refusing.

## 1.9.1 (2026-12-28)

## 1.9.0 (2026-12-28)

### Added

- `model3d.waste.audit` counts the triangles of a GLB that are wasted (no area, doubled, never seen, or removable without
  the surface or its colour moving) and those on curves cut too coarsely to look round, for a generator's test to hold to
  a budget.
- `model3d.detail` has two coarser levels, `tiny` and `speck`, for things a few points across or one of thousands. They also thin open surfaces, and drop pieces smaller than their grid. An app whose API types list the levels regenerates them.
- A model with vertex colours now has levels, and keeps its colours in them.

### Fixed

- Story "altogether" rounds are built again from two counts whose total the story then states; 1.8.6 refused them, which left too few stories to ask about.
- A story "how many" question names the thing in the plural ("How many eggs?", not "How many egg?").

## 1.8.6 (2026-12-28)

### Fixed

- Story "how many" rounds no longer ask about a thing the story counts twice, and "altogether" rounds are not built from a total or a share.

## 1.8.5 (2026-12-28)

### Fixed

- Comparing one number with another (`<`, `>`, `operands_max: 1`) no longer accepts the two piles' total.
- A count-between sequence question says aloud that the two ends are not counted.

## 1.8.4 (2026-12-27)

### Added

- `strata_python.games.maze`: seeded square grid mazes (`carve`, `open_walls`, `shortest_path`, `choices` for the turns a walker is asked at each split, and `design`, which anneals towards an `Aim` of splits, length and loops).

## 1.8.3 (2026-12-27)

### Changed

- From the round reviews: a random arrow diagram stays within 20; rule rewriting says how many ways; random crossing counts and number blocks have one answer; a shape "difference" is one of sides; a random sign question offers <, > and = (`Stack.signs`).

## 1.8.2 (2026-12-27)

### Changed

- `model3d.builder`: a scene's GLB is smaller for the same picture: alike vertices are written once.

## 1.8.1 (2026-12-27)

### Fixed

- A flat pane of glass no longer slides what is behind it sideways in the looks (a picture frame's mount looked loose); curved glass bends it as before. Ten looks have a new version.

## 1.8.0 (2026-12-27)

### Added

- `strata_python.model3d.textures`: pure-Python + NumPy + Pillow seamless procedural PBR texture generators (zero Blender dependency) with `PBRTextureParams`, `PBRMaps` (`albedo`, `roughness`, `metallic`, tangent-space OpenGL `normal`, cavity `ao`, and packed glTF ORM `metallic_roughness_image()`), 37 named generators in `PROCEDURAL_MATERIALS` (`list_procedural_materials()`, `generate_pbr()`), periodic noise primitives (`tileable_value_noise`, `tileable_fbm`, `tileable_ridged`, `tileable_voronoi`), `apply_pbr_textures()` (glTF 2.0 embedder with `REPEAT` sampler, lossless PNG normal/ORM maps, and box-projected `TEXCOORD_0` fallback), and `render_material_swatch_glb()`.
- `strata_python.model3d.kit`: 27 streetscape, signage, kerbstone, road, park, rail, and riverside assembly helpers (`add_kerb_run`, `add_pavement_slab`, `add_bollard`, `add_postbox`, `add_phone_box`, `add_fingerpost`, `add_street_sign`, `add_noticeboard`, `add_a_frame_sign`, `add_bus_shelter`, `add_litter_bin`, `add_planter_box`, `add_fountain`, `add_bike_rack`, `add_fence_section`, `add_garden_gate`, `add_zebra_crossing`, `add_road_drain`, `add_manhole_cover`, `add_stone_bridge`, `add_river_jetty`, `add_picnic_table`, `add_village_pump`, `add_handcart`, `add_football_goal`, `add_railway_track`, `add_duck_pond`), all supporting `physics=True` with `authoring_to_world_matrix` + `transform_part_subtree`, plus `add_chain_span` for adding hanging-chain geometry to an existing node.
- `strata_python.model3d.town`: shared 6-layer `TownDocument` Pydantic schema (`TownGrid`, `TerrainPatch`, `TownNetwork` with A* `find_path()`, `TownLot`, `AssetRef`, `PlacedBuilding`, `PlacedProp`, `TownPlace`, `TownEnvironment`) supporting hand-authored towns, procedural generators, and future chunked city builders.
- `SceneBuilder.remove_part(name)` in `strata_python.model3d.builder`: removes a part node, its descendants, and any attached physics joints cleanly.

## 1.7.9 (2026-12-27)

### Changed

- `pattern_continue` says how many to carry on for; `position_ordinal` asks to tick everyone beside, and says "in the picture" for left and right; a random `calendar_days` relative question has no labelled wheel; `word_problem_story` items take `counters: false`.

## 1.7.8 (2026-12-27)

### Added

- `model3d.slim` `slim(glb)`: the same model, materials and moves in a smaller file, with nothing dropped that shows: no keys for bones that stay still, a bone's pull in a byte, one copy of what is said twice. Core glTF, so every reader reads it. Make it the last step of anything that writes a GLB; `builder.SceneBuilder` now does.
- `model3d.looks.light` `detailed(scene, "light" | "medium" | "full")` and `DETAILS`: the named levels of detail. Send a browser `medium`, and `light` for small pictures or to show first; `full` is for drawing on the server.
- `model3d.gltf` `Glb.numbers(index)`: an accessor's rows.

### Changed

- `looks.scene.prepare` keeps each move at the fewest moments a second that show no difference (6 to 30, not always 30) and every number to what can be seen, in the same layout. Ten moving animals zip to 8.6 MB, not 13.3.
- `looks.light.lighter` keeps a move at 15 moments a second at most, and its numbers a little shorter. `light.VERSION` is 2: make kept copies again.

## 1.7.7 (2026-12-27)

## 1.7.6 (2026-12-27)

### Added

- `model3d.looks` `bundle()`: every look's files in one JSON object, so a page of looks is one download. strata-react's `LookViewer` and `LookPictures` take its URL as `looks` from their next release.
- `model3d.looks.light` `lighter(scene, grain, skin_size=, moves=)`: a lighter copy of any prepared scene, in the same frame, for small pictures or to show first while the whole one loads.
- `strata_python.model3d.builder`: pure-Python + numpy procedural glTF 2.0 mesh and scene builder (`MaterialSpec`, `Opening`, `RoofGeometry`, `PhysicsJoint`, `PartMeta`, `MeshBuilder`, `SceneBuilder`, `wall_frame`, `wall_point`, `wall_box`) with world-space metre UVs, named hierarchical nodes, flat PBR materials compatible with `colours.recolour_glb` and `materials.with_materials`, full architectural/prop primitives (`add_box`, `add_beveled_box`, `add_prism`, `add_extruded_xy`, `add_extruded_zy`, `add_cylinder`, `add_cone`, `add_sphere`, `add_dome`, `add_lathe`, `add_torus`, `add_capsule`, `add_tube`, `add_arch`, `add_stairs`, `add_wall_with_openings`, `add_roof`), `volume_estimate()`, per-part rigid-body physics, `KHR_physics_rigid_bodies` joints (`fixed`, `hinge`, `slide`, `spin`), structural `breakForce` metadata, `part_manifest()`, and `"move"` animation clips.
- `strata_python.model3d.kit`: high-level shared procedural assembly helpers usable by both Potion Shop sets/props and building/town generators (`jitter_hex`, `shift_lightness`, `wood_shades`, `add_plank_surface`, `add_timber_frame`, `add_framed_window`, `add_panelled_door`, `add_awning`, `add_hanging_sign`, `add_chimney_stack`, `add_roof_dormer`, `add_column`, `add_balustrade`, `add_clock_face`, `add_lantern`, `add_potion_bottle`, `add_book_stack`, `add_shelf_with_clutter`, `add_barrel`, `add_counter`, `add_crate`, `add_street_lamp`, `add_bench`, `add_tree`).
- `strata_python.model3d.params`: deterministic `SeededRNG` with SHA-256 `fork(label)` sub-streams, `ComplexityTier` (`1..5`), `COMPLEXITY_NAMES` and `parse_complexity`.

## 1.7.5 (2026-12-27)

### Changed

- `model3d.looks` `prepare(..., moves=True)` and `model3d.gltf` `Glb.bones` work out a move about ten times sooner: every moment at once, with the same matrices as before.

## 1.7.4 (2026-12-27)

### Changed

- `strata_python.images` returns sRGB: `open_upright`, `thumbnail`, `crop`, `jpeg_bytes` and `webp_bytes` convert a picture tagged with another RGB space (Display P3 from phones, Adobe RGB, ProPhoto), which came out dull before because the profile was dropped. Untagged and sRGB pictures are pixel for pixel as before, and their cached thumbnails keep their keys; a wide-colour file's thumbnails and crops are made again. `open_upright(..., srgb=False)` keeps a file's own values. An app whose `make=` returns a profiled picture should bump its `version`. Anything an app has computed from such a picture's pixels (embeddings, measures) was computed on the unconverted values.

### Added

- `strata_python.images.to_srgb(im)`, for a picture an app opened itself.

## 1.7.3 (2026-12-27)

### Added

- `looks.scene.prepare(..., moves=True)` (or the names of some) keeps the things' moves in the scene, and `Renderer.draw(..., move="walk", time=0.5)` draws any look at any moment of one without preparing the scene again. `Scene.moves` names them. `looks.text("move.wgsl")` is the shader that poses the points, which a browser runs too. A scene made without `moves` is as it was.
- `gltf.Glb.held()` and `Glb.bones(clip, times)`: which bones hold each point of a model, and where the bones are.

## 1.7.2 (2026-12-27)

### Added

- Two looks in `strata_python.model3d.looks`, 61 in all: `realistic` (what the file says it is made of, in a bright room, with a soft shadow on the ground that turns with the thing) and `flat` (the paint with no light and no perspective, inside an ink line). With `standard`, `toon` and `lamplit` they cover every look strata-react's `ModelViewer` has of its own.

## 1.7.1 (2026-12-27)

### Added

- 25 more looks in `strata_python.model3d.looks`, 59 in all, among them carved stone, felt, glass bricks, ribbed glass and video tape, brought in from the `shaders` package with their credits. `looks.names()` lists them.

### Fixed

- `tasks.queue.Worker`: a thread that cannot claim a job (the database locked for too long, or away) logs it and tries again. It used to stop for good, and its jobs waited until the app restarted.
- `model3d.looks`: a lamp put straight overhead or underneath (`lamp_way` of `(0, 1, 0)`) casts its shadow.

## 1.7.0 (2026-12-27)

### Added

- `strata_python.openapi_types` and `strata-py-types` CLI: generates deterministic Python `TypedDict`s, `Literal` enums, and `ENDPOINTS` metadata from any FastAPI `openapi.json` (`--prefix`, `--check`).
- `strata_python.testing`: added `assert_openapi_types_current`, `assert_client_covers_openapi`, and `assert_test_double_matches_client` to fail CI on OpenAPI/client/test-double drift.
- `strata_python.clients.taxonomy` & `taxonomy_memory`: generated `_taxonomy_types.py` from `strata-taxonomy`'s OpenAPI schema, synced `TaxonomyClient` and `MemoryTaxonomy` across all 25 `/api/v1` endpoints (adding `concept`, `remove_concept_name`, `colours`, `world_gaps`, `words`, `word_links`, `pronunciation`), added `joint` on `PartFact`, `states`/`wear_slot`/`actions`/`material_family`/`density_kg_m3` on `WorldFacts` (all serialized by `to_json() -> WorldFactsIn`), `kind_of`/`pronunciation` on `Concept`, and `friction`/`restitution`/`basis`/`source` on `Material`.
- `strata_python.scene_questions`: added `SpatialRelation` (`inside`, `on_top`, `touching`, `on_floor`), container occlusion for `closed`/`locked` containers (with lasting recall and explicit `Told` overrides), world-fact grounded `compare` (`size`/`mass`) and `affordance`/`relation` questions, and `can_open` locked-state preconditions.

## 1.6.8 (2026-12-26)

### Added

- `strata_python.model3d.looks`: 34 looks as data (a JSON file and WGSL each), nine of ours and 25 brought in from openly licensed libraries with their credits. `looks.names()` and `looks.load(name)` list them by collection, `looks.text(file)` hands their files to a browser, and `Look.having({...})` changes a look's numbers.
- `looks.scene.prepare([Thing(glb, ...)], slabs, camera)`: one model or several, posed and placed, as arrays that the server and a browser both draw. `fit=` names things to leave room for, so the frames of a move line up.
- `looks.draw.Renderer().draw(look, scene, size)` (the new `[looks]` extra: wgpu): a PNG up to 4096 across, with no browser or Blender. It needs a Vulkan, Metal or Direct3D 12 driver; Mesa's software one will do. `CannotDraw` says what is missing.
- `gltf.Surface.material`: the glTF material as the file has it.

## 1.6.7 (2026-12-26)

### Added

- `materials.with_material(glb, look)` draws the whole of a model in one material, for a model with no parts declared.
- A part defined by `swatches` (patches of a colour atlas) can now take another material: `with_materials` and `with_variants` move its triangles into a primitive of their own, leaving the rest on the atlas. Before, they raised a ValueError.

## 1.6.6 (2026-12-26)

### Fixed

- `strata.maths.position_ordinal@1`: a left, right, above or below question that wants only the nearest one now asks who is "just" there.

## 1.6.5 (2026-12-26)

### Added

- `strata_python.model3d.painted`: the lamplit look. `painted.draw(glb, python, size, view, shots)` gives any GLB as a transparent PNG painted by hand to the eye: a warm lamp from the upper left, moonlight down the right side, umber shadows and brush marks, so models from anywhere fit one scene. `Shot("walk", 0.5)` draws a moment of an animation, and all shots of a call share one camera (`fit` names shots to leave room for, so moves drawn in separate calls line up). Needs the `model3d` and `vision` extras and a Python that has `bpy`, as `realistic` does.
- `painted.layers(...)`: the same pictures, each with two more that lie over it, which way every point faces and which bone it follows, so a game can light or colour one part of a drawn character.

## 1.6.4 (2026-12-26)

### Added

- `strata_python.materials`: `Look`, `with_materials` and `with_variants` give a model's part another material, baked in or as `KHR_materials_variants`. `colours.read_glb` is public.
- `TaxonomyClient.materials()` and `plausible_materials(concept_id)`: strata-taxonomy's materials, and what a thing can believably be made of.

## 1.6.3 (2026-12-26)

### Changed

- `strata.maths.comparison_count@1`: the stimulus carries `direction`, so a board can ask "how many fewer" and not "more or fewer".

### Fixed

- `strata.maths.equation_from_picture@1`: a take-away draws the kept and crossed-out things as one set, and its model answer subtracts the crossed-out number (6 leaves with 5 crossed out answers 6 − 5 = 1, not 6 − 1 = 5).

## 1.6.2 (2026-12-26)

### Added

- `strata_python.clients.taxonomy`: `TaxonomyClient.colouring(ids)` says which colours each thing may be repainted, and `WorldFacts.usual_colours` (needs a strata-taxonomy that serves them).

## 1.6.1 (2026-12-26)

### Added

- `strata_python.colours`: `Part.swatches` repaints patches of a GLB's embedded texture (needs the `model3d` extra), so models coloured from a texture atlas can be recoloured, parts apart.

## 1.6.0 (2026-12-26)

### Added

- `strata_python.svg`: added stdlib-only `strip_svg_background(svg)` (also re-exported from `strata_python.svg.render`) to strip a leading full-canvas background `<rect>` (`data-bg="1"` or unstroked, unrounded full-viewport fill), and extended `render_svg_to_png` with `background=None | "transparent"` (preserving RGBA alpha) and `strip_background=True`.

## 1.5.0 (2026-12-26)

### Added

- `strata_python.clients.taxonomy`: added `PartFact`, `WorldFacts`, optional `Concept.world` / `Concept.world_variants`, and `TaxonomyClient.world()` / `set_world()` / `delete_world()` for concept-level physical and behavioural world facts.

## 1.4.0 (2026-12-26)

### Added

- `strata_python.versus`: race candidates on a person's left/right/same votes: what to show next (only where the two visibly differ), who is out and why, and when there is a winner or no difference that matters, safe to look at after every vote.

## 1.3.4 (2026-12-25)

## 1.3.3 (2026-12-25)

### Added

- `strata_python.colours`: an asset's colourable parts and what each may be (set colours with a name and a value, ranges, or any), `resolve` for a request by names or values (a `ColourError`, so a 400, saying what each part allows), `key` for caches, `ColourRequest` (a structured main and per-part colours), `offers` (whether an asset is or can be made a colour, for filtering) and `recolour_svg` / `recolour_glb`, which repaint a part's shades or a model's materials.
- `strata_python.model3d`: `still.draw` (a transparent PNG of a GLB, standard, toon or flat), `still.vector` (the same view as SVG, from any camera), `detail.lighten` (lighter copies of a model) and `realistic.draw(glb, python)` (Blender Cycles, in the Python you pass that has bpy). The `[model3d]` extra now includes manifold3d.

## 1.3.2 (2026-12-25)

### Changed

- `strata_python.assets`: of several approved assets that answer a request equally well, a concept or name is now answered with the newest, not the oldest.

## 1.3.1 (2026-12-25)

### Added

- `strata_python.clients.taxonomy`: `understand(request, among=, meaning=)` (the concept and variant a request means, the concepts nearest it by words (BM25) and meaning together, and a place it names), `places()`, `name_table` (what each name means, now settled in one place) and `ConceptBook.called`. Needs a strata-taxonomy with `/api/v1/understand`.
- `strata_python.assets.referenced`: names are read by the table strata-taxonomy serves; `Vocabulary.named` puts a phrase that is no name to it ("sliced apple"), `named(name, parse=False)` does not; `ReferencedLibrary.nearest` gives the things an app has that are near a request in meaning.

## 1.3.0 (2026-12-25)

## 1.2.6 (2026-12-25)

### Added

- `strata_python.model3d`: `Options(sounds={"death": [wav, ...], "pain": [...]})` puts a model's sounds in the Quake 2 export, converted to the WAV the game loads (a player's by the names the game asks for, others under `sound/<name>/`). `model3d.sound.to_game` converts one WAV, 32-bit float included.
- `strata_python.clients.etch`: `PictureMeta` has `shows` (the colour, state, broken part and action recorded for a drawing; an absent fact is not known), `concept_id`, `source_ref` and `tags`, and `source_meta("noto:red-apple")` finds a picture by where it was imported from. Needs a strata-etch of 2026-12-25 or later; an older one leaves the new fields empty.

## 1.2.5 (2026-12-25)

## 1.2.4 (2026-12-25)

### Added

- Bounds that template authoring asked for, so a ladder can start small: `grid_work` `moves_min`, `moves_max`, `diagonals`, `pieces`, `digit_max`; `measurement_conversion` `units`; `missing_equation` `max_result`; `number_crossword` `digit_max`. `classification` wording takes `{other}`, the second group's name.
- `strata_python.streaming`: video to HLS with ffmpeg. `OnDemandHls` offers any local film at every quality up to its own size and converts only the segments a player asks for, so a large 4K file plays on a slow link and seeks anywhere. `event_hls_args` and `video_filters` are the growing-playlist and scale/HDR pieces for an app that converts from the start.
- `strata_python.browse.add_browser`: routes that list a folder, download, view, play and add to it, and never change or remove what is there (README, "A folder in the browser").

### Changed

- `hwenc`: Linux uses NVENC too when it works (`encoder="auto"`); `STRATA_ENCODER=software` keeps x264.

### Fixed

- `chance_lists` "Which has most?" is never a tie; `classification` names the other group ("numbers 33 or more", not "not numbers less than 33"); `branching_arrows` draws the same arrow twice only when there is no other to draw; fractions are read aloud in words ("three quarters") by `fraction_shading` and the picture generators.

## 1.2.3 (2026-12-25)

### Added

- `strata_python.scene_questions`: which questions a scene can be asked. `Telling` reads the pictures and what is told with them, `questions()` gives those with exactly one answer and those refused with the reason, and `answer` and `text` give one question's answer and words. A picture of the app's own (`art`) shows only what `Moment.shows` records of it.

## 1.2.2 (2026-12-25)

### Added

- `strata_python.model3d` (the `[model3d]` extra): 3D models read from glTF and written out in other formats. `export.export(glb, "md2", Options(name=..., kind="player"))` makes a Quake 2 player, monster or animated model (MD2 and PCX skins, frames filled from the model's clips, or the model moved as one piece where it has none); `"obj"` gives the still model. `export.FORMATS` lists what there is, `gltf` packs, reads and poses GLB files, and `md2.read` reads an MD2 (README, "3D models").

## 1.2.1 (2026-12-25)

### Added

- A maths generator step can draw from a list of authored questions: `params.one_of` is at least 2 different objects of params, each laid over the step's other params, and the round's seed picks one (README, "A pool of questions"). Every `strata.maths.*` generator takes it; `verify_template` accepts the variety and proves every entry. An app's own generator joins with `PooledParams` and `drawn` from `strata_python.templates`.

## 1.2.0 (2026-12-25)

### Added

- `strata_python.assets.referenced`: the asset library with its words held in strata-taxonomy. An app's concepts table is `RefRow` (`id`, `ref`), `Vocabulary` reads the concepts over the client and keeps them in memory, and `ReferencedLibrary` answers as `AssetLibrary` does. `AssetLibrary` gains `name_of`, `variants_of` and `same`.
- `strata_python.clients.taxonomy_memory.MemoryTaxonomy`: those concepts in memory, for tests.
- `strata_python.clients.taxonomy`: `concepts`, `concepts_version`, `ensure_concept`, `change_concept`, `add_concept_name`, `merge_concepts`. Needs a strata-taxonomy with `/api/v1/concepts`.

## 1.1.2 (2026-12-25)

## 1.1.1 (2026-12-24)

### Added
- `strata.maths.draw_cut@1` takes `figure`, `parts` and `sides` to bound the figures it draws for itself.

- `clients.taxonomy.missing`: the items of a strata-taxonomy list (such as `key-concepts`, what a picture or model library should cover) that an app has nothing for. It compares meanings, and names only where one side has no meaning.
- `strata_python.geo` (standard library): `distance_m`, `path_length_m`, `bounds`, `simplify` (a path with fewer points, for drawing) and `cluster` (positions grouped into places).

## 1.1.0 (2026-12-24)

### Changed

- Python 3.13 or later is required. An app sets `requires-python = ">=3.13"` to take this release; one below that keeps resolving the last release before it.

## 1.0.38 (2026-12-24)

### Added

- `pen_canvas` tasks: `points` (dots, corner squares, joins to unprinted places), `containers` (a rule over several places), `clusters` (own pictures in groups), `copy` (copy beside a model), `portion` (part of an unmarked line), `bridge` (a line square between two lines).
- `pen_canvas` `select`: `marks` (tick or cross told apart by shape), `inks`, `anyOf`, `optional`, `subsetOf`. `join`: `required`, `optional`, `total` with `values`, `cover`, `perTarget`, `printed`. `place`: `offerNone` with `count: 0`, `axis`, `sign`. `trace`: `eachPath`, `optional`, `ink`, `pathInks`, `anyOf`. `colour`: `parity`, `unitCounts`, `anyInk`, `penLines`, `distinct.sets` and `rotations`. `shapes`: pentagon, hexagon, quadrilateral, `ink`, `fill`, `width`, `height`, `order`, `relations`, `net`. `linesum`: values to 15000 and `repeat`.
- `pen_canvas` inks `orange`, `white`, `stripes`, `spots`, `triangles`; `hidden` objects and regions; object `priority`; labels to 120 characters; a `percent` template. The board must draw these, offer the None button and sign box, and send `none` and `sign` events.

## 1.0.37 (2026-12-24)

## 1.0.36 (2026-12-24)

### Added

- `strata_python.clients.taxonomy`: read strata-taxonomy's word lists and picture catalogue whole (`word_list`, with a `version` to keep), or ask what there is for one everyday word (`find`: pictures, usual meaning, lists), so apps join words, pictures and models by meaning. Needs a strata-taxonomy with `/api/v1`.
- `strata_python.assets`: a library of assets (pictures, 3D models) kept against the concepts they show. `assets.names` (standard library only) writes names, tags and variants one way; `assets.store` (the `[db]` extra) gives the shared columns (`ConceptRow`, `AliasRow`, `AssetRow`, `DecisionRow`) and `AssetLibrary` over an app's own tables: `find` by name, `matching` and `page` for a search, `counts` for its filters, and `approve`, `reject`, `reopen`, `prefer` and `decisions`. A `keyword` alias finds a concept in a search and never answers for it.

## 1.0.35 (2026-12-24)

### Added

- `strata.maths` drawn rounds take bounds, so a template step can be easy and still vary: `heard_count@1` `count_min`/`count_max`/`change_max`, `mark_correct@1` `statements`/`number_max`/`operations`/`signs`, `round_route@1` `places`/`road_min`/`road_max`, `own_sort@1` `per_group`/`ways`. `spoken_answer@1` takes `turns_per_round` to ask a few of a pool of turns. Without them rounds are as before.
- `strata.maths.rubric_marker@1`: number-property rules (`remainder`, `multiple`, `divides`, `square`, `rounded`, `not`), `exclude` for printed answers, `×` and `÷` in relations, `sign` slots, sets of rows whose number is not shown (`members`, `open_rows`), `varied`, `one_rule`, `encodes`, `roman`, ages either way round with who is older (`either`, `older` and `names` beside `difference`), an authored `solution`, and `mode: "exact"` for whole-answer phrases and signs. `prompt` takes up to 600 characters. A board must draw the new stimulus keys `add_rows`, slot `choices`, `sign` slots and `keys`.
- `strata.maths.grid_work@1` marks much more: finds over typed numbers to 10000 with sum or product rules, turns, colours and cell-by-cell writing; new tasks `split`, `draw` (stated measures, tiling, copies and enlargements, views, cut-and-write-areas), `plot` (join, reflect, loci, fills), `lines`, `shade` and `terms`; typed move lists on `path`; labelled squares on `pieces`; and `boxes` and `choices` on any task. Old questions and stimuli are unchanged; the new ones need board work in strata-react.
- `strata.maths.value_entry@1` art can be a `figure`: polygons, lines and labels on a lattice, drawn by the board.
- `strata.maths.diagram_entry@1`: typed answers placed in the gaps of a drawn table, picture or factor tree, each marked in its place, with links that judge boxes together (magic squares, relation pictures, pairs making a total), levels on a scale and arrows the pupil draws. Its stimulus kind `diagram_entry` needs a strata-react board.
- `strata_python.clients.agent`: ask strata-agent for a run (`submit`, with `mcp_servers` so the run can call your app's own MCP tools), `wait` for it, and read its answer (`Run.summary`, `json_answer`, `transcript`). `mcp_servers` needs a strata-agent whose `POST /api/runs` takes it.
- `strata.maths.equation_from_picture@1` `stated` param: sheets whose right lines are listed as tiles (card sentences, comparisons of amounts and letters, routes read in order), each line with its own or a shared list, printed tiles before and after, mirrored comparisons, a true or untrue line of the pupil's own and the correction of a printed one. Stimulus mode `stated` needs a board.
- The `times` param takes `ordered`, `bare`, `methods`, accepted entries with `brackets` required or barred, comparisons `<` `>` `≤` `≥`, a printed `stem` and a typed-number `#` in slots, chains of a picture's facts, open `relation`, `positional` and `optional`, rules with capitals, shapes, `x`, repeated letters and constants, numbers to 100000, up to 20 lines and 64 numbers to choose from.

## 1.0.34 (2026-12-24)

### Fixed

- `lessons.detail_item` no longer offers the lesson's other claims as wrong answers, since the lesson said them too; a lesson with no contrasts now raises `CannotBuild` for a detail round.

### Added

- `strata.maths.ruler@1` takes authored questions (give `prompt`): task `measure` (a `figure`, hidden `measures`, answer `boxes` with units, sums over measures for scales, perimeters and areas, estimates, printed choices), task `draw` with `draw` lines (lengths, ranges, multiples, parallel pairs, ticks, colours, a written length) and task `mark` (points a distance apart, by direction or along a path). `perimeter` shapes take `boxes` to ask for some sides only. Boards need the new stimulus fields.

## 1.0.33 (2026-12-24)

## 1.0.32 (2026-12-24)

### Added

- `svg.drawing` has a `picture` shape: `{ref, x, y, w, h}` places a whole SVG (from `Drawing.pictures[ref]`, which the app fills, so a model only names the ref) into a box, checked by `svg.guard` and with its ids kept apart.
- `strata.maths.value_entry@1`: typed answer fields marked whole and exactly (numbers, fractions, quantities with units, sets of unshown size, chains, units, words, Roman numerals, rules, expressions, "no number"), with relations between fields and open lists. Its stimulus kind `value_entry` needs a board; `maths_feedback` covers it. An authored screen passes template verification; typed quantities are held to the item's form.

## 1.0.31 (2026-12-24)

## 1.0.30 (2026-12-23)

### Fixed

- A `strata.maths.spoken_answer@1` template passes verification: its questions are authored, so it no longer has to give three different answers across seeds.

### Added

- `clients.models.chat` and `chat_submit` take `reasoning_effort` (low, medium, high): how hard the model thinks on this call; left out, the model's own.

## 1.0.29 (2026-12-23)

### Added

- An app can mark the globe (`geography`: oceans and the seas round the UK from Natural Earth outlines, climate belts, a voyage), the sound mixer (`sound_desk`: match or remix speed and loudness) and two-hemisphere daylight predictions (`science.check_daylight`, `day_length`).
- `strata.maths.comparison_count@1` takes `groups`, `max_count`, `ask_one`, `difference` and `dimension` params for easier random questions ("How many boats are there?"). Defaults make the same seeded rounds as before.

## 1.0.28 (2026-12-23)

### Fixed

- A chain mixing `≠` with other relations and its mirror count as one statement, and a composer never offers a single number above 1000.
- `pen_canvas.solve` finds a linesum answer from a number bank when an empty node shares its symbol with a given one.
- A composer picture with more than ten items in one row widens its `viewBox` to show them all.

## 1.0.27 (2026-12-23)

## 1.0.26 (2026-12-23)

### Added

- `strata.maths.spoken_answer@1` (MEP `spoken-answer`): up to 20 spoken turns marked by the rubric rules, with adult confirmation, private turns that are never transcribed, and `strata_models_hear(app)` to transcribe a take through strata-models and delete it. `mark_turns` gives each turn's status, `stored_turns` what may be kept, `maths_feedback` the hints. Boards need stimulus kind `spoken_answer`.
- `strata_python.science`: rules and marks for a circuit bench (`Circuit`, `circuit_state`, `check_lamps`, `check_switch`, `check_prediction_of_lamps`), a food web (`check_arrows`, `effect`, `check_effect`), a branching key (`Specimen`, `check_key`, `place_in_key`) and a particle model (`check_particles`, `check_particle_change`).
- Mixed scenes (`comparison_count` with `objects`): `maths_feedback` marks each tapped thing (`item_statuses`), names the things to count once the answer is right (`highlight`) and one of them from the second miss (`demo`). The built key now holds `nodes`; rounds built earlier get no feedback. An object may name an Etch picture (`art`), and `doing` can be drawn and asked about (node `props.art` and `props.doing`; the board's `art` resolver should prefer `art` over `kind`).
- `strata.maths.ruler@1` (MEP `ruler`): estimate then measure lines, measure sides and write the perimeter sentence, draw a line of a length and tick its parts, ink a share of a line, place things a distance apart. Boards need stimulus kind `ruler`.
- `strata.maths.draw_cut@1` (MEP `draw-and-cut`): draw figures on dots, cut convex shapes and discs, ink edges by class or by equal length. Stimulus kind `draw_cut`.
- `strata.maths.arrange_pieces@1` (MEP `arrange-pieces`): join two pieces into different shapes, make a bigger copy of a shape, one-eared rabbits, tile a floor. Stimulus kind `arrange_pieces`. `matchstick_board(shown, moves=2)` states a puzzle that moves two sticks.
- `strata.maths.mirror_fold@1` (MEP `symmetry-design`): tasks `axes`, `design` and `piece`, and `half` with coloured regions (`items[].fills`) or two axes (`items[].second_axis`).
- `maths_feedback` answers for `ruler`, `draw_cut`, `arrange_pieces` and the symmetry tasks of `mirror_fold`.
- `strata.maths.chance_lists@1` (MEP `chance-and-lists`): tally printed data or seeded coin, die and marble throws (a mark count or a pen-canvas event log per cell), and list stair climbs, shape orders and two-dice results.
- `strata.maths.own_sort@1` (MEP `sort-by-own-rule`): sort cards into two or three boxes by any authored rule, then by a different one.
- `strata.maths.heard_count@1`, `mark_correct@1`, `basket_additions@1`, `number_crossword@1` and `round_route@1` (MEP `other-interactions`). `heard_count` sends `times_ms` for the player to sound; a board must never draw it.
- `strata.maths.product_puzzles@1` (MEP `product-puzzles`): fill numbers so rules hold, place shape outlines on a number grid, or draw a route with a given product (or say there is none).
- `equation_from_picture` takes a `times` param (MEP `times-divide-composer`): sentences with × ÷, brackets and remainders about pictures, stories, sign gaps, own sentences, letter rules, tables of one's own columns and colour-then-write. Its stimulus has `mode: "times"`; the response is `{"lines": [...]}` (`columns` for a table, `events` when colouring). `equations.parse_line`, `canon` and `value_of` read such lines.
- `pen_canvas` task `group` (MEP `ring-groups`): loops round groups of a size or mix, printed loops, and a coin stamped beside each loop.
- `number_line_marking` long lines (MEP `number-line-drawing`, Year 2): `start`/`end` to 1000, at most 81 ticks, `lines[i].snap` positions for marks and joins, `jumps[i].given` printed arcs and `lines[i].ask: "landings"` (response `labels`).

### Changed

- A sentence-composer scene group may hold 60 things (was 40). Upgrade every process that marks rounds before publishing content that uses this, `art` or `doing`: an older release cannot rebuild it.

### Fixed

- `times` sentences about a loose set of things accept division, with or without a remainder, and `require` can ask for `mul`, `div` and `rem` there.

## 1.0.25 (2026-12-22)

### Added

- `number_line_marking` drawing (MEP `number-line-drawing`): `jumps[i]` may be `{from, sizes}` (a chain of unequal jumps, negative back, with `alternatives` for other accepted orders), `lines[i].ask` puts label boxes on chosen ticks only (that line's response row is `{"tick": value}`), `lines[i].pictures` stands pictures on ticks, a `join-line` line may carry arcs (`jumps`, null for none), and new tasks `join-pairs` (`pairs`, `optional`) and `steps` (`distance`, `step_lengths`). `rubric` constraints gain `uses` (`{"uses": ["a", "b"], "is": [[2, 6]]}`), so an equation takes only the pictured numbers.
- A settable clock (MEP `clock-and-calendar`): `strata_python.clock`, and `manipulatives` `variant="clock"` (stimulus kind `clock_set`), whole hours only.
- `calendar_days` ops `weekday_of`, `weekday_count` and `today`, and `today="device"` for `relative` and `today`: the app calls `calendar_days.resolve_today(params, local_date)` when the question is first shown, builds the round from the result and stores it with the attempt. A board told `needs_today` must not offer the round unresolved.
- `strata_python.games.guess` (MEP `board-games`): the `guess` rules, a hidden number or logic shape found by yes/no questions, with `play`, `replay`, `example` and `check_game`. `game_engine` takes it as `game` or `rules="guess"`; step these rounds with `games.guess.play`, not `games.engine.play`.
- `path_count` (MEP `routes-and-mazes`): task `exits` (where each entrance comes out), `min_routes` for `sum-route` (different routes; `duplicate_route`, `too_few`), and `background`, `draw_roads` and `colours` for the board.
- `manipulatives` variants `rods` and `cubes` (MEP `stick-and-build`, `strata_python.building`): build a shape with coloured rods and count boxes; copy, count, build from a top view or build any shape of so many unit cubes.
- `strata.maths.growing_pattern@1` (MEP `growing-patterns`): growing runs, differences, shape progressions, "change one thing" rows, carry-on-with-your-own-rule numbers, free patterns with a count, authored continuations and shading.
- `strata.maths.combinations@1` (MEP `tables-and-combinations`): keep different ways to share, pick to a total, pay with coins or split cards equally (including "cannot be done"), and write take-away chains. `rule_rewrite` tables take up to 24 columns, `own_columns` (0 to 4) and `ask_k`.
- `strata.maths.mirror_fold@1` (MEP `mirror-and-fold`): draw the other half across an axis, mirror a domino's dots, finish or cut a folded ribbon to a length. The response is a pen canvas event log.
- `strata.maths.grid_work@1` (MEP `grid-and-shapes`): find a printed shape on a number grid (or cover an outline), follow a string of arrows, place picture pieces by square. `shape_attributes` triangles can lie on one triangle (`figure: "triangle"`, `side`), and copies can have their originals outside the grid (`reference: "outside"`).
- `pen_canvas` handwriting (MEP `handwriting`): a `copyrow` task (digits and the signs `+ - = < >` in cells, copied or traced), a `write` task (words or numbers on a ruled region, sent with a `read` event of what the player read), a `shapes` task (draw so many squares, rectangles, triangles, circles), `relative` on a place task (more or fewer than a number), and sign templates in `digit_paths`. A reading that does not match is `done`, never wrong.
- `captures.store.CaptureStore` keeps a whole pen recording (`strata.ink`, as strata-react records it) as an `ink` capture, as well as a list of strokes.

### Changed

- Templates: publishing now refuses a round that waits for the device's date (`calendar_days` `today="device"`), which a template check cannot mark.
- `number_line_marking` `join-line`: `jumps`, once ignored, are now drawn as arcs and checked, so authored params with arcs that do not fit their lines are refused.
- `replay_rods` and `replay_cubes` raise `ValueError` for a log that has lost its oldest events.
- `path_count` `sum-route`: an empty `paths` is `no_route` (was `invalid_value`), and two or more different right routes now pass where only one path was taken.

## 1.0.24 (2026-12-22)

### Added

- `equation_from_picture` composed sheets (MEP `equation-composer`): the generator's `compose` param lets the pupil write their own statements (other relations and chains, expressions, facts, balances with a chosen number, signs between neighbours, sentences in words). Its stimulus has `mode: "compose"` with `panels`; `item` rounds are unchanged.
- `comparison_count` mixed scenes (MEP `mixed-scene`): `objects` of several kinds drawn in one picture (`layout` scatter, row or free; `by`, `mark`, `prompt`), with the counts derived from them. The stimulus gains `picture`, `groups` and `mark`, and a group count may now reach 60 in a mixed scene.
- `pen_canvas` joining cards (MEP `link-cards`): a join among `sets` of cards takes `groups`, `directed` arrows with `order` or `relations`, pairs with an ink, `combos` or `open`; a new `linesum` task numbers shape-number diagrams (`value` and `combo` events). Scene objects take `art`; a task in the stimulus says `directed`, `given`, `slots`, `nodes`, `lines` and `total` where the board needs them.
- `pen_canvas` colouring by rule (MEP `colour-rules`): a colour task takes a list of rules that must all hold; new rules `countRange`, `same` (and `differ`), `distinct`, `perGroup`, `compare` with `<=`/`>=`, no `total`, and `among`; `optional` objects and `allowBlank`. A place task takes `relate` (counts between regions), `inkAt` and `allowBlank`; a select task takes `count` (any that many). Scene objects take `label` and `labelFrom`. The stimulus gains `allow_blank` and `tap_crosses` for the board.

## 1.0.23 (2026-12-22)

### Added

- Calendar, comparison, position, inequality and equation-from-picture rounds now carry what a board needs for feedback: `walk` (calendar), `where`, `target`, `choose` (comparison) and `ask` (position).
- `calendar_days` can ask which days are the weekend (`op=weekday_nth, ask=weekend`, answered with a list of days); `equation_from_picture` open pictures accept one line that takes several groups away; `inequality_set` scenes can be `ovals` or `pots`.
- A template check of `inequality_set` or `equation_from_picture` returns `item_statuses` (and, for sentences, `item_messages`) for the board; a generator offers them through `item_feedback`.
- `strata.maths.maths_feedback(kind, key, response, attempt)`: the sentence, highlighted ids, per-item statuses and second-miss demonstration for `number_line_marking`, `measure_compare`, `shape_attributes`, `path_count` and `pen_canvas`.
- `measure_compare`: a picture for the learner to draw taller than another (`draw_item`, `taller_than`; response `drawing`; the drawn item's `magnitude` is null).
- `path_count`: `grids` asks for that many blank maps for "every route".
- `manipulatives` zones take `paint` (kinds a thing may be coloured) and `dot_strip`; `manipulatives.feedback` and `pattern_continue.feedback` return a check's `item_statuses` and `item_messages` for the boards.
- `part_whole` rows take `names` for their boxes, and `whole: null` for an open column (any a + b = c, answered `[a, b, c]`).
- Rubric marking also reads drawings (`input: "drawing"` with `shape` and `mirror` constraints), ages in years and months (`difference`), strictly fewest and most (`extremes`) and first letters (`initial`, with your `dictionary` or listed `words`), wraps the `equation_from_picture` and `part_whole` families, takes `choice_pictures`, shows one valid answer when a response says `attempt` 2 or more, and `eval_rubric` compares a judge with the authored examples.
- `word_problem_story.act_out(params, response)` gives what a board needs to act a story out after a wrong answer. Generated sharing stories now have three people, so their rule has more than one answer.
- Games: the view says `authored` and, after a refused move, `recount` (the spaces each move passes, to count aloud); `play` and `Game.act` take `t` and `input` from the action; a game that runs out of turns before the pupil's third is `unscored`. `arrow_diagram` takes `machine`.

### Fixed

- A calendar question that shows a year accepts only that year's February; comparison lengths closer than 20% are refused; position pictures are drawn without names unless the question uses them.
- `path_count`: an authored traced question accepts the count of the route actually traced (generated "shortest way" rounds still need the shortest); height comparisons differ by at least a quarter.
- `number_line_marking`: generated label and colour lines end at 10 or 20.
- Generated rounds match the MEP specs: `pattern_continue` varies one attribute (two only at level 3) and uses pictured objects too; `coin_model` `move` and `left` totals are 8 to 20; `manipulatives` `share` uses two or three boxes. A seed now gives a different round than in the unreleased first build.
- An "every route" map set by an app must offer a map per route: with more than 10 routes, set `grids` to at least the route count.
- `measure_compare`: the item to draw must be the tallest, is shown last, and the prompt always asks for the drawing and follows `direction`. `part_whole` compares split identities without an open column's total. `manipulatives` painting can no longer add to a kind that is not a paint, `solve` finds recoloured boards, and `feedback` marks the zones of failed `any_of` and relation rules, and says why when the board itself was broken.
- Rubric marking: drawings no longer depend on where they sit, huge ones are read quickly, unscored drawings are `answered`, first letters read the word as typed, far fewest-and-most answers are found, and a `shape` `min` must be 1 or more.
- Games: a throw of no steps is not recounted as an overshoot, and a recounted path has as many steps as the throw.
- Generated `inequality_set` and `arrow_diagram` rounds keep `scene` and `machine`; `comparison_count` "choose a set" needs a group that answers; spoken patterns say colour and shape; story feedback no longer blames a sign that gives the same number; malformed arrows are marked, not raised.

## 1.0.22 (2026-12-22)

### Added

- `strata_python.ink_recording`: an app can validate and replay the raw pen recordings strata-react's recorder makes (every sample with pressure and tilt, cancelled contacts, undo).
- `pen_canvas`: a `shade` task marks colouring in by how much of a shape is inked and how much ink stays inside it; `CanvasParams.line_width` gives a sheet a wide crayon; a trace's facts now include `offset`, the mean distance from the line.
- `pen_canvas.Tolerances`: how forgiving the marking is, set as `CanvasParams.tolerances` for a sheet and `tolerances` on any task, field by field. It covers what was fixed before (mark merging distance and time, brush radius and share for colouring, how near an object a line or tick must be, ring closure, trace precision, copy shape, route drift, the noise and palm filters) and three new choices, all off by default: merge only strokes that run the same way (`merge_angle`, `merge_overlap`), a ring drawn in several strokes (`ring_join`), and a later colour replacing an earlier one (`overpaint`).
- `PlaceTask.also`: other counts that are right. `TaskResult.score`: 1 when passed, else how near.

### Removed

- `strata_python.ink` (published in 1.0.20 and 1.0.21): `strata_python.pen_canvas` does the same job. An app that imports it must declare its sheet as `pen_canvas.CanvasParams` and mark the `PenCanvas` response with `pen_canvas.interpret`.

## 1.0.21 (2026-12-22)

### Added

- Twenty more `strata.maths.*@1` generators for picture and open questions, drawn by the boards of the next strata-react release: `pen_canvas`, `comparison_count`, `number_line_marking`, `equation_from_picture`, `position_ordinal`, `rubric_marker`, `inequality_set`, `pattern_continue`, `word_problem_story`, `measure_compare`, `manipulatives`, `arrow_diagram`, `rule_rewrite`, `calendar_days`, `shape_attributes`, `part_whole`, `sequence_rule`, `game_engine`, `coin_model`, `path_count`. `answered`, `review`, `unsure` and `unscored` verdict reasons are not wrong answers: do not count them as such.
- The engines they share: `strata_python.scene` (picture scenes, layout, hit testing, replay), `pen_canvas` (stroke and tap interpretation for one board; not the worksheet reader `ink`), `equations`, `manipulatives` (zone and matchstick rules), `rubric` (marking with an injected model judge) and `games` (seeded, replayable board games).
- `SampleResponses.neutral`: responses `check` must leave unmarked (`answered`, `unscored`, `review`), so open and unscorable questions pass template verification.

## 1.0.20 (2026-12-22)

### Added

- `strata_python.ink`: reads pen strokes drawn on a printed sheet (marks, rings and ticks, joins, colouring) and scores worksheet parts (`CountMarks`, `ColourObjects`, `RingObjects`, `JoinObjects`, `Done`) with per-part tolerances; `Drawing` and `Stroke` models for the strokes strata-react's `SketchPad` records.
- `strata_python.templates.model`: added `"trial"` to `STATUSES` and `TemplateStatus` (`"draft" | "reviewed" | "trial" | "live" | "retired"`).
- `strata_python.templates.trial` (re-exported from `strata_python.templates`): pure canary lifecycle policy helpers `is_perfect_review()`, `band_rank()`, `trial_queue_key()`, `select_trial_slots()` (global WIP cap default `4`, optional per-band cap default `2`, live refinements easiest-first `B0 -> B7` then unpublished easiest-first allowing ahead-of-band once earlier bands clear), `initial_trial_meta()`, and `evaluate_trial_progress()` (T1 calibration `3–5`, T2 ramp `6–10`, ahead-of-band direct-T2 fallback, and safety tripwires).
- `strata_python.templates.store`: added nullable `trial_version` (`Integer`) and `trial_meta` (`Text` JSON, matching `review_summary`/`meta`/`payload`) on `round_templates` and `template_overlays` (defaulting to `None` on `StoredTemplate` / `StoredOverlay`), plus atomic retired-guarded `start_trial()`, `update_trial_meta()`, `promote_trial()` (recording `prior_live_version` and accepting `expected_version`/`expected_run_id`), `quarantine_trial()` (accepting `expected_version`/`expected_run_id`), and `rollback_live()` (accepting `expected_live_version`) on both `TemplateStore` and `OverlayStore`. Apps with existing databases **must** add nullable `trial_version` (`Integer`) and `trial_meta` (`Text`) columns to both `{prefix}_templates` (`round_templates` by default) and `{prefix}_overlays` (`template_overlays` by default), accounting for any custom table prefixes, before running the new store code. `export_release(..., include_drafts=True)` and `export_overlays(include_drafts=True)` preserve `status="trial"`, `trial_version`, `trial_meta`, rollback revisions referenced by `trial_meta["prior_live_version"]`, and extra `draft_versions` while default live-only exports stay unchanged.
- `strata_python.templates.api`: exposed `trial_version` and `trial_meta` (default `None`) on `TemplateSummary`, `trial` (default `None`) on `TemplateDetail`, and `start_trial()`, `promote_trial()`, `quarantine_trial()`, `rollback_live()` methods and routes (`/{id}/trial`, `/{id}/trial/promote`, `/{id}/trial/quarantine`, `/{id}/rollback`) on `TemplateService` and `make_templates_router()`. `promote_trial()` and `rollback_live()` run `publish`-mode verification before moving `live_version` and return `(PublishOut, VerificationReport)` (HTTP 400 with the failing report on failure); pass explicit `version` and `expected_live_version` on rollback when retries must be idempotent.
- `strata_python.templates.export`: `import_release_bundle()` accepts and restores `status="trial"`, `trial_version`, and `trial_meta` for templates and overlays (including live refinements whose trial spec appears in `draft_versions` even when hashes match), translates `prior_live_version` through destination revision numbers, preserves destination trial progress when re-importing the same active `trial_version`, rejects unresolved explicit `trial_version` references up front, and never auto-publishes `"trial"` entries even when `publish=True`.

## 1.0.19 (2026-12-21)

### Added

- `strata_python.templates.store`: `TemplateStore.export_release(..., include_drafts=False)` and `OverlayStore.export_overlays(*, include_drafts=False)` so portable bundles can export all non-retired templates and overlays with `status`, `live_version`, and unpublished `draft_versions` while keeping default exports strictly `live`-only.
- `strata_python.templates.export`: `include_drafts` and optional `overlay_store` on `export_release_bundle()`, plus optional `overlay_store` and `verify_fn` on `import_release_bundle()`. Entries marked `draft` or `reviewed` (and legacy overlay entries without an explicit `status`) are never auto-published even when `publish=True`.

## 1.0.18 (2026-12-21)

### Added

- `strata_python.templates.runtime`: app-agnostic `RuntimeTemplate`, `candidate_key` / `split_candidate_key`, `templates_from_specs`, `has_db_templates`, `load_runtime_templates`, `expand_candidates`, `resolve_template_spec`, `snapshots_from_version`, `validate_round_bounds`, `build_template_round`, `check_template_response`, `blind_built_round`, `blind_built_round_to_api`, `built_round_to_key`, `built_round_to_api`, and typed `ApiModel` round/check DTOs (`BlindTemplateOptionOut`, `BlindTemplatePlaceOut`, `BlindTemplateRoundOut`, `TemplateOptionOut`, `TemplatePieceOut`, `TemplatePlaceOut`, `TemplateRoundOut`, `TemplateCheckIn`, `TemplateCheckOut`).
- `strata_python.templates.api`: shared Pydantic DTOs (`CapabilitiesOut`, `VerifyIn`, `VerifyVersionIn`, `SaveVersionIn`, `PublishIn`, `TemplateSummary`, `TemplateVersionOut`, `TemplateDetail`, `SaveVersionOut`, `PublishOut`), `verification_summary()`, `TemplateConflictError(Conflict)`, store-backed `TemplateService` (with 3-attempt `IntegrityError` retry on `save_version` and `publish`-mode verification gating `publish_version`), and `make_templates_router()` FastAPI `APIRouter` factory (optional runtime `/round` and `/check` routes; `/round` is blinded by default via `blind_rounds=True`, both routes share `min_choices`/`max_choices`/`seed_limit`, `fastapi` and `sqlalchemy` stay lazy at module import time).
- `strata_python.templates.export`: portable D1/R2 `release.json` bundle `export_release_bundle()` (fail-closed `voice_manifest` allowlist, optional `asset_lookup` and `extra_pictures` hooks) and `import_release_bundle()` (rejects `seeds < 1`, verifies canonical `content_hash(spec)` for template revisions, supports optional `snapshot_validator` for generic snapshot hashes, checks live revisions before appending, records retired destination templates in `failed` instead of aborting mid-loop, and runs `publish`-mode verification before promoting live). All public names are re-exported from `strata_python.templates`.
- `strata_python.templates.overlay` (re-exported from `strata_python.templates`): `TemplateOverlay` envelope for stories and spoken lessons (`overlay_kind: "story" | "spoken_lesson"`), `OverlayBinding`, `overlay_from_story()`, `overlay_from_lesson()`, `compute_overlay_affordances()`, `check_overlay_eligibility()`, `bind_overlay()` (resolving `(template_id, target_skill)` / `(template_id, overlay_id, target_skill)` and dynamic `transfer_for`), `overlay_manifest()` / `overlay_manifest_hash()`, and `verify_overlay()` returning `VerificationReport` with stable `OVERLAY_*` codes.
- `strata_python.templates.model`: optional typed `BuiltClock` dataclass and `BuiltOption.clock: BuiltClock | None = None` (defaulting to `None` for full backward compatibility), allowing clock-choice generators to attach clock faces directly to options instead of stashing them in `stimulus["option_clocks"]`.
- `strata_python.templates.verify`: optional `overlays=` keyword argument on `verify_template()` validating `extensions["overlay"]` bindings, `overlay:*` input compatibility, required affordances, and dynamic `transfer_for` for `role="transfer"` templates with `dynamic_skills=True` and a resolvable overlay binding.
- `strata_python.templates.store` (`[db]` extra): `overlay_tables(metadata, prefix="template")` (`template_overlays`, `template_overlay_versions`) and `OverlayStore` (`save_version`, `get_overlay`, `list_overlays`, `get_version`, `list_versions`, `publish`, `set_status`, `export_manifest`).

## 1.0.17 (2026-12-21)

### Added

- `strata_python.maths`: twelve additional product-neutral KS1/LKS2/geometry MEP maths exercise generators (`number_grid`, `place_value`, `number_order`, `classification`, `branching_arrows`, `missing_digit`, `measurement_conversion`, `roman_numerals`, `factor_list`, `prime_list`, `shape_properties`, `fold_lines`), pure `Verdict` checkers with misconception `reason` codes, `sample_responses`/`verify_round` hooks, and `all_generators()` (bringing the built-in registry to 21 `strata.maths.*@1` generators).
- `strata_python.templates.etch` (`[db]` extra): pin selected **descriptive** Etch names through the real `EtchClient`
  into one immutable `etch_manifest` `TemplateStore` snapshot, with the raw approved manifest, exact look and PNG size,
  source commit when available, SHA-checked SVG/PNG bytes, full regions, spec provenance and licences. Replay reads only
  immutable stored bytes (never a mutable live URL) and creates a full-region verification context. Strict decoding
  validates canonical content hashes, binary digests, names, schemas and regional geometry; ID-keyed legacy region
  objects remain accepted. Slash-bearing names, including names ending `/meta`, use the merged real client's
  unambiguous query fallback without changing their pinned binary or replay semantics. Export/import uses the existing portable JSON release/R2 shape, not a new object store.
- `EtchAsset.regions` accepts full region dictionaries or ID-keyed mappings in addition to its historical region IDs,
  with `region(id)` full-region lookup and `region_ids`. To migrate an ID-only verification context to hotspot geometry,
  load a pinned snapshot with `EtchAssetSnapshots(...).load(hash).verification_context()`.
- `VerificationContext.snapshot_pins` and `VerificationReport.snapshot_pins` retain every version hash per input source
  when pinned contexts compose; legacy `snapshots` keeps the most recently composed hash per source. Snapshots merge
  their pictures idempotently and reject same-name pictures with different look, SVG digest or regional content,
  instead of silently replacing one. `TemplateStore.export_release` still selects the latest snapshot per source.

## 1.0.16 (2026-12-21)

### Changed

- `strata_python.clients.etch`: slash-bearing names use `/api/v1/picture?name=` and `/api/v1/picture/meta?name=`, avoiding both the `/meta` route ambiguity and reverse proxies that reject encoded slashes. Ordinary names retain their existing paths and all public methods/results remain compatible, including raw SVG/PNG bytes.
- `strata_python.clients.etch.DEFAULT_URL` follows Etch's actual default port `8376`, rather than the superseded `8375` which could point at an unrelated application. Explicit base URLs and `STRATA_ETCH_URL` overrides are unchanged, as are the query/path choices for descriptive picture names.

## 1.0.15 (2026-12-21)

### Added

- `strata_python.maths`: nine product-neutral MEP maths exercise generators implementing `strata_python.templates.Generator` (`number_pyramid`, `bar_model`, `fact_family`, `column_addition`, `missing_equation`, `comparison_signs`, `number_sequence`, `operation_chain`, `fraction_shading`), pure `Verdict` checkers with misconception `reason` codes, `sample_responses`/`verify_round` hooks, and `register_maths_generators()`.

## 1.0.14 (2026-12-21)

### Added

- `strata_python.templates`: shared `RoundTemplate` envelope (`extra="forbid"`, frozen), `Generator` protocol and `GeneratorRegistry` (`capabilities()` JSON Schemas), `content_hash`, `strip_answer`, and the six-layer programmatic verifier `verify_template()` returning `VerificationReport` with stable issue codes across `schema`, `generator`, `references`, `sweep`, `distribution` and `assets` (supporting `option_match`, `arrangement_match`, `verifier_check` valid/invalid/trap proof, and `capture_only`/`rubric`).
- `strata_python.templates.store` (`[db]` extra): `templates_tables(metadata, prefix="round")` (`round_templates`, `round_template_versions`, `input_snapshots`) and `TemplateStore` (`save_version`, `get_template`, `list_templates`, `get_version`, `list_versions`, `publish`, `set_status`, `save_snapshot`, `get_snapshot`, `latest_snapshot`, `export_release`) for SQLite and Postgres.

- `ServiceClient.get_bytes(path, *, params=None, accept="*/*", timeout=None)` returns `(bytes, media_type)` for non-JSON GET endpoints, sharing URL/query building, headers, 4xx `Rejected`, and GET retry on `Unavailable`.
- `strata_python.clients.etch`: standard-library-only client for strata-etch's `/api/v1/` contract (`EtchClient` and module-level `available`, `meta`, `svg`, `png`, `manifest`, `request`, reading `STRATA_ETCH_URL` on each call). Frozen result shapes (`PictureRegion`, `PictureMeta`, `ManifestItem`, `Manifest`, `PictureRequest`) keep the full decoded payload in `raw`.

## 1.0.13 (2026-12-19)

### Added

- `StoryStore` records which judge preset made each reading (`judge_preset=` on `save_run`, `add_manual` and `rejudge`; `StoredScore.judge_preset`), and `eligible_best`/`refresh_auto` compare only readings of the newest preset present (the one first used latest; a rescore never moves it), so a total from `story-judge-v1` is never set against one from `story-judge-v5`; a candidate read by an older preset (or one that records none, once any records one) sits out of the pick until it is judged again. `rejudge_all(story, judge, ...)` reads every candidate again with a callable and re-picks once. A story with no recorded preset picks exactly as before.

### Breaking

- The `<prefix>_scores` table has a new nullable `judge_preset` column (`String(200)`): add it with a migration (`uv run strata-db revision -m "score judge preset"`; existing rows stay NULL). `StoredScore` gains a `judge_preset` field before `computed`; build it by keyword.

## 1.0.12 (2026-12-19)

## 1.0.11 (2026-12-17)

### Added

- `strata_python.tags`: the shared shape of curated tags for an app that lets a person tag items. `fold` makes a tag value's key (case, accents, punctuation, `&`, a leading article and a regular plural folded), `Aliases` joins what folding cannot, `parse_ref` reads `type:key`, a type has a colour slot (`COLOURS`, 8) that the theme gives a look, and `TagTypeOut`, `TagOut` and `TagValueOut` are the answer models the shared React tag components read. Storage stays the app's.

## 1.0.10 (2026-12-16)

### Added

- `strata_python.montage`: choose the best N pictures of one person over a date range for a montage of aligned faces. `Face` (box, landmarks, pose, size, date, optional age estimate and crop brightness), `alignment(face, Target())` (the scale, turn and offset that put the eyes on the same two points of a frame, with how much of the frame the picture fills and how far the face is from being enlarged), `face_score` and `set_score` (resolution, picture left around the face, frontal pose, ages spread evenly over the range, pose, light and size alike, one picture a day), `date_outliers` (drops pictures whose date disagrees with an age model beyond its own bias) and `pick(faces, n, start=, end=)`, which searches by `search.anneal_state` and is deterministic for a seed.
- `search.anneal_subset(size, k, score)`: the best k of size things by annealing with a swap move over `anneal_state` (exact score; deterministic for a seed).
- `clients.faces.check(identity_id)`: a person's confirmed faces that look doubtful (`DoubtfulFace`: far from their centre, or nearer another person's), most doubtful first; needs strata-models from 2026-12-16.

## 1.0.9 (2026-12-16)

### Added

- `strata_python.search`: find the best combination of choices (which model authors, judges and scores; a prompt, a preset and a model) by simulated annealing instead of running the whole grid. `Space` holds the factors and a validity rule, `anneal(space, items, evaluate, ...)` walks it (a small probe for each new combination, more items only for one still in the running, never the same item twice), `ranking` orders what was tried. A cost per run is recorded and can be weighed (`cost_weight`), runs lost to the infrastructure are left out and asked again, and a second reading of the same items (a combination's own scorer against a fixed reference) reports its `gap()`. `race(points, items, evaluate)` is the other strategy on the same records, for a plain list of candidates: items in a fixed random order in doubling rungs (8, 16, 32 ... all), and after each rung a candidate whose interval lies wholly behind the leader's is dropped (never one in `keep`, such as the baseline); an app with its own rule (an error rate over a whole set) passes `behind`. `anneal_state(start, neighbour, score, ...)` is the same walk over any state with an exact score (a plan as a list of segments, moves that swap or trade, a move that breaks a rule refused), and `accept` the shared Metropolis rule that draws from the generator only when a move loses (so a numpy `Generator` or a `random.Random` replays draw for draw). Stdlib only and deterministic for a seed.

## 1.0.8 (2026-12-15)

### Added

- A story's character can carry a `pronoun` ("he", "she" or "they"; `stories.model.Pronoun`). The then-and-now round tells a character by name and asks "How is she now?", where it used to word every thing as "the Hen ... What is it now?". A character with no pronoun is asked "How is Mia now?". A character can also carry a `species` ("hen", "man"), and `pronoun_forms` gives a pronoun's subject, object and possessive words ("she", "her", "her") for richer sentences. `problems` refuses a pronoun or species on anything but a character.

## 1.0.7 (2026-12-15)

### Added

- `strata_python.lessonspec`: build a lesson spec for any factual or conceptual skill from a curriculum export (`load_curriculum`, `build_spec`, `build_specs`): the passages where the programme speaks of the skill with their sources, the misconceptions that point at it, held-out example forms, and sentence, word and claim limits by band. An author agent and a judge are given the spec instead of a hand-written brief.

## 1.0.6 (2026-12-15)

### Added

- Two more things a story's reading can say, and the rounds that use them: a `fix` relation (the event that is a problem to the later event that mends it) feeds `problem_fix_item` ("What did they do about it?"), and a `change` relation (an entity to the event that changes it, `detail` "before>after", two different words) feeds `change_item` ("Then the barn was dark. What is it now?"). `stories.change_words(detail)` reads the pair; `structure_checks` holds both to the text (a fix is told later than its problem, both change words are words of the story); `affordances` tags them `fixes` and `changes`; both are in `ROUND_TYPES`, so `matrix` and `check_matrix` cover them. `ROUND_KINDS` and `structure_supports` are unchanged.

## 1.0.5 (2026-12-15)

## 1.0.4 (2026-12-14)

### Added

- Lessons build round items: `lessons.detail_item`, `true_false_item`, `gap_item`, `order_item`, `transfer_item` and `derive_all` (kinds `detail`, `truefalse`, `gap`, `order`, `transfer`; a transfer round asks which claim a new example shows, and a true-or-false round has a false version), and `support`/`coverage` are decided by trying them. A claim shown only by `order` counts for the steps the item keeps (four).
- `readaloud` holds the round kit stories and lessons share: `Item`, `Card`, `CannotBuild`, `BLANK`, `shuffled`, `edge`, `word_in`, `swap_word(count=)` and `cover`, the one rule for testing a fact twice. They are still importable from `stories.rounds`.

### Changed

- `lessons.transfer_item` no longer takes `truth=` and its key is `("right",)` (the id of the claim card) instead of a bool: it asks which claim a new example shows, so drop `truth=` and compare the key as `detail_item`'s.
- `lessons.ROUND_KINDS` no longer lists `why`: `support(lesson, "why")` raises `ValueError`, and a cause claim is tested by the other kinds until a cause has a structure to blank a reason from.

## 1.0.3 (2026-12-14)

### Added

- `decide(..., mode="sample", size=n)` draws `n` distinct activities one after another (softmax of the scores, the uniform share, by group when there are groups), for a list that differs from visit to visit. Each offer's `propensity` is its chance at its own step and each `Considered.chance` its chance of being first. `Preset(group_exposure=...)` makes each pick count as more shown for the rest of its group, so a list does not fill with one channel's videos. `Considered.own` records that an app's own score was used (records from before it was kept replay by their logged scores). The events table gains an index on name and time (an app that already added `recommend_tables` needs a revision for it).
- `recommend.decayed_exposure(shown_at, now, half_life_s)` counts how much something has been shown lately; `Activity(exposure=...)` carries it and `Preset(fatigue=...)` discounts the rule's score by it, so the most popular item gives way when it keeps being shown. An app's own `utility` is not discounted. Each `Considered` records its `exposure`.

## 1.0.2 (2026-12-14)

### Added

- `strata_python.lessons` (stdlib only): a `Lesson` is a read-aloud text of true claims, each with a source, wording the sentences must contain, plausible wrong versions (`Contrast`) and new instances the text never shows (`Example`). `problems`/`validate` check it, `support` says which round kinds it can feed, `coverage` reports per claim whether it is tested two ways and once on an example never shown, and `load_pack`/`dump_pack`/`json_schema` read and write a pack of lessons through the same codec as stories.

## 1.0.1 (2026-12-14)

## 1.0.0 (2026-12-14)

### Added

- `recommend.Activity(utility=...)` takes an app's own finished score, on any scale, in place of the rule; `Activity(group=...)` shares a single pick's uniform slice by group and then by member; `Preset(shortlist=None)` lets the slice reach every eligible activity; each `Considered` records its `chance` of being offered, the whole distribution. Records written before this load as they were (no group, no chance).

### Added

- `stories.rounds.coverage(story)`: for every fact, the ways it is tested (the story's own questions and the derived rounds) and whether that is enough: at least two, one of them held out (`HELD_OUT`: `truefalse`, `gap`, `fix`, `clue`, a fact asked in a form the text did not use). A report (`FactCover`), never a gate, so an author sees which facts a learner could pass by remembering the wording.
- `strata_python.readaloud`: what a story and a lesson share, so a new kind of read-aloud text is its own fields and checks over one base. `ReadAloudText` (id, title, level, status, language, theme, brief, tags, sentences), `Sentence`, `WordTiming`, `text_problems` (no sentence, repeated sentence ids, word times out of order), the type-hint codec that loads, dumps and describes a pack (`decode`, `encode`, `type_schema`), `read_pack_file` and `write_pack_file`, and one error class, `ReadAloudError`. A kind of text subclasses `ReadAloudText` with its own fields and gets load, dump, schema and the header checks; `stories.story_tables(metadata, prefix="lesson")` and the review routes already work for any text kept as JSON.

### Changed

- `stories.Story` now extends `ReadAloudText`; `Sentence`, `WordTiming` and the pack codec live in `strata_python.readaloud`, and every old name still imports from `strata_python.stories` (`StoryError` is the same class as `ReadAloudError`); `Status` is now also exported from `strata_python.stories`.

### Breaking

- `stories.Story` field order changed: `tags` now comes before `stops`, so a positional call with nine or more arguments assigns the old `stops` value to `tags` (a dumped pack also lists `tags` earlier). Build a `Story` with keywords, or pass no more than its first five fields positionally.

## 0.7.26 (2026-12-14)

### Added

- `strata_python.svg`: pictures as named shapes, moved here from strata-agent's redraw and vectorise tasks so any task that draws can share them. `Drawing` and `Shape` (`rect`, `ellipse`, `polygon`, `path`, `text`, `tile`, `scatter`) validate every change before making it and write the SVG (`to_svg()`), so no caller's value can put markup into it; `validate_and_measure_svg` is the safety check for an untrusted SVG; `render_svg_to_png` (new `svg` extra: resvg-py and Pillow) renders the same pixels on every machine. The new `text` shape is one short label (1 to 40 plain characters) set in the drawing's `font_family`; `Drawing.words()` and `unlisted_words(allowed)` let a check refuse a printed word a brief never listed. `to_svg()` checks everything that reaches the markup (background, font, every shape, ids, limits) every time, so a `Drawing` built with its shapes in it, or a shape changed after it was added, is refused rather than written; `add` keeps its own copy of a shape. The guard refuses `@import`, any `url()` that is not a `#fragment` in an attribute or a `<style>` (quoted or spaced), any `href` or `src` that is not a `#id`, and a tile that would draw more than 2500 motifs is refused instead of cut short. `unlisted_words` reads a label as its words. System fonts are never loaded, so a label draws only when `render_svg_to_png(..., font_files=[...])` is given the font file.

## 0.7.25 (2026-12-14)

## 0.7.24 (2026-12-14)

### Added

- `stories.rounds`: `difference_item` and a `difference` round type (how many more of one counted thing than another: two counts of different things, different whole numbers up to twenty, both with the same owner (`of`); a thing counted twice is skipped as ambiguous; the gap as the key and the smaller count among the wrong answers; the affordance tag is `differences`), credited to `number` and `subtract`.

## 0.7.23 (2026-12-13)

### Fixed

- `stories.structure_story` keeps a reading's `hooks` (they were dropped, so `hook_skills` and the Hook checks saw none on a story loaded from a reading).

## 0.7.22 (2026-12-13)

### Added

- `stories.rounds`: `sum_item` and a `sum` round type (how many altogether: two counts of the same thing, up to twenty in all, with the larger count alone as a wrong answer; the affordance tag is `sums`), and `hook_skills(story, subject=None)`, the curriculum node ids a story's subject hooks give evidence on, so an app's pool for a maths or science round can ask for stories woven into that subject.

## 0.7.21 (2026-12-13)

### Added

- `stories.rounds`: four more round types an app can build from a read story, each with its item function and a row in `ROUND_TYPES` (so `matrix`, `derive_all` and `check_matrix` cover them): `gap_item` (a sentence with the word a wrong answer changes taken out, said as `BLANK`), `fix_item` (the story told with one sentence changed, tap the wrong one), `clue_item` (which sentence states a fact) and `ordinal_item` (what happened second or third). New tags `swaps`, `spare-sentence`, `clues` and `ordinal` in `affordances`; `ORDINALS` and `BLANK` exported by the module.

## 0.7.20 (2026-12-13)

### Added

- `render.smart_cut`, `render.stream_smart_cut`, `render.plan_smart_cut`, `render.probe_keyframe_frames`, and `render.SmartCutPlan`: frame-exact clip cutting by source frame range `[start_frame, end_frame)` that stream-copies all complete middle GOPs and re-encodes only partial leading/trailing GOPs (for H.264 and FFV1), falling back to a full frame-exact re-encode when no complete GOP lies inside or concat fails.

## 0.7.19 (2026-12-12)

### Added

- `clients.models.describe_story(story, app)`: a reading of a finished story's structure from strata-models' `describe-story` role (preset `story-structure-v2`, 6000 tokens): `{entities, events, facts, quantities, relations, seeds}` over the numbered sentences the program sends, or None when the call failed.
- `stories`: `structure_sentences` and `describe_context` (what the role is sent), `structure_checks` and `structure_score` (hold a reading to the story's text: references declared, events in order, numbers equal to those said, cause links forward and stated, wrong answers distinct), `structure_supports` (which of order, scene, feelings, cause, maths and retell a reading can feed) and `structure_story` (the reading with the text as a `Story` for `stories.rounds`). A reading is a draft until a person has looked: the score measures consistency with the text, not correctness.

## 0.7.18 (2026-12-12)

### Added

- `clients.faces.validate_identity_fields`: supports optional `death_date`, `death_precision` (`day`, `month`, `year`, `circa`), and `death_source` (`exif`, `human`, `inferred`) alongside `birth_*`, rejecting a `death_date` strictly earlier than `birth_date`.

## 0.7.17 (2026-12-12)

### Changed

- `clients.models`: `judge_story` (and so `run_story`) now sends the `story-judge-v5` preset of strata-models' `judge-story` role instead of `story-judge-v1`; v5 caught more faults than v1 on three judge models in strata-models' evals. strata-models must be on the release that has v5 (its v1 to v4 presets stay, so an app that needs an older one sets `clients.models.STORY_ROLES["judge"] = ("judge-story", "story-judge-v1")` before calling).

## 0.7.16 (2026-12-12)

### Added

- `render`: added `frame_step(probe)` (exact `Fraction` frame duration from a `media.Probe`, defaulting to `1/30` s) and `render_still(cuts, output, *, offset_s=0.0, timeout_s=120.0)` (renders at full display resolution in square pixels with lossless software H.264 through `render()` and extracts one lossless PNG frame).
- `loudness`: pure ITU-R BS.1770 integrated loudness (LUFS) measurement and normalization math (`DEFAULT_TARGET_LUFS`, `MAX_NORMALIZE_BOOST_DB`, `MIN_NORMALIZE_CUT_DB`, `measure_lufs` via ffmpeg `ebur128`, `normalize_gain_db`, and `post_subtract_lufs`).

## 0.7.15 (2026-12-12)

### Added

- `strata_python.db.keyset` (the `[db]` extra): cursor paging under any sort for SQLAlchemy, the ORM twin of `strata_python.keyset` (same cursor: the id of the last row, whatever the sort). `page(db, select(...), key=, id_col=, descending=, cursor=, limit=, make=, id_of=)` returns a `contracts.Page` (`next` only when another row follows, `total` when the app counted); `order_by` and `after` are the two parts for an app that builds its own query. The cursor row's key is read by a scalar subquery, so a key read through a join says where from with `source=`; NULL keys are wrapped by the app so unknown values sort last. Found building strata-agent's Reviews page (sorts by date, repository, status, findings, cost). Tests on SQLite and Postgres: every row once and in order for each page size and way, a key read through a join, a row added or gone while paging.

## 0.7.14 (2026-12-12)

### Changed

- `scan.align_and_merge_scans`: add native-axis dual-scan differential destriping (`diff_destripe=True`, `diff_streak_thresh=2.2`, `diff_profile_window=61`) to eliminate subtle vertical/horizontal scanner sensor streaks, wide glass-smudge bands, and sub-threshold fixed-pattern banding using the orthogonal second pass.

## 0.7.13 (2026-12-12)

### Added

- `tone`: added `upscale_base_if_small` (Lanczos4 upscale toward 4K only when below `min_ratio`, leaving 600 DPI scans native), `estimate_flat_grain` (MAD flat-area L* grain sigma), and `restore_upscale_grain` (restores organic luminance-weighted film grain proportionally to `upscale_ratio` up to `max_target_sigma=1.4`, leaving un-upscaled scans untouched).

### Changed

- `tone.frequency_blend_detail`: scale DIS optical-flow `max_mag` proportionally with image size (`max(25.0, max(h, w) * 0.015)`) for clean 4K alignment.

## 0.7.12 (2026-12-12)

## 0.7.11 (2026-12-12)

### Added

- `photo_meta`: normalize handwritten photo-back metadata (`PhotoDate`, `PhotoBackMeta`, `normalize_back_meta`) without guessing missing date parts, format adjacent paired filenames (`format_date_slug`, `format_photo_filename`), and embed/read lossless PNG text chunks + ExifIFD metadata (`build_png_text`, `write_photo_with_metadata`, `read_photo_metadata`).
- `audio_align` (the `[audio]` extra: `numpy`, plus `ffmpeg` via `media.ffmpeg`): app-independent multi-signal audio alignment (`align_pair` cascading bandpassed GCC-PHAT, 12-bin Chroma CENS via `chroma_cens`, and word-bigram transcript matching), multi-point clock-drift and piecewise sync-curve measurement (`measure_sync_curve`), and bounded mono PCM decoding (`decode_mono`).
- `audio_split` (the `[audio]` extra: `numpy`, plus `ffmpeg` via `media.ffmpeg`): reference-guided backing-track suppression (`subtract_reference`) and exact additive clean/bleed splitting (`split_reference`, where `clean + bleed == mic`) with optional `sync_points` piecewise frame alignment, plus stereo PCM decoding with optional `atempo` (`decode_stereo`) and atomic stereo FLAC encoding (`encode_flac`).

### Changed

- `tone`: tightened `local_tone(pin_blacks=True)` black toe (`t^1.6 * (1-t)^2.8`), added chroma compensation on lifted shadows in `apply_tone` (`black_target=0.0`, `vibrance=20.0`, `look_strength=0.22` in `plan_photo_enhance`), and upgraded `frequency_blend_detail` to edge-gated hybrid sharpness (`1.4..6 px` @ `sharp_alpha=0.75`, ±8 L) + gentle mid-band structure (`6..14 px` @ `mid_alpha=0.30`, ±5 L) with edge-gated grain blending (`grain_keep=0.80`) so smooth skin/flat areas stay artifact-free.
- `scan.rectify_photo_quad` / `PhotoRectify`: added geometric `confidence` (`0..1`), rejected extreme (>12°) unsnapped skew edges, and guarded against divergent/self-crossing quad intersections so callers can trigger automatic corner-detection retries.

## 0.7.10 (2026-12-12)

### Added

- `scan.rectify_photo_quad` / `PhotoRectify`: perspective-rectify phone/camera photographs of physical prints from normalized `0..1000` corners (`tl`, `tr`, `br`, `bl`), snapping non-frame edges to collinear sub-pixel OpenCV LSD segments before Lanczos4 homography warping and border-sliver inset.

## 0.7.9 (2026-12-11)

## 0.7.8 (2026-12-11)

### Added

- `film_looks` (stdlib only): analytic OKLab / OKLCh period film and documentary looks (`LookSpec`, `make_look`, `family_film_cinema`, `family_film_reversal`, `family_film_print`, `modern_documentary`, `modern_bright_family`, `LOOKS`, `srgb_to_oklab`, `oklab_to_srgb`), shared by `strata-reels`, `strata-scan`, and `strata-stills`.
- `tone` (the `[vision]` extra): shared tonal shaping and period-faithful photo enhancement (`guided_base`, `local_tone` with optional `pin_blacks=True` black-pinned shadow bell, `anchor_black_white`, `curve_knots`, `clarity`, `vignette`, `skin_rotation`, `apply_skin_guard`, `apply_vibrance`, `apply_film_look`, `ToneParams`, `apply_tone`, `plan_photo_enhance`), plus `frequency_blend_detail` (DIS optical-flow alignment + 3-band Lab frequency separation preserving real film grain and low-frequency colour/tone while nudging mid-frequency detail from an AI restore pass).
- `scan` (the `[vision]` extra: `opencv-python-headless` and `numpy`): scanner streak detection and repair (`active_scan_rows`, `find_streaks`, `streak_mask`, `remove_streaks`), scanned-photo cropping (`crop_scanned_photo`: trims white ADF padding, linear-falloff scanner-bed margins and edge shadows while keeping an aligned pre-rotation streak mask), rotation-invariant visual pairing of duplicate rotated scans (`estimate_affine`, `pair_rotated_scans`, preserving earliest order so adjacent front/back filenames stay together), and sub-pixel affine registration + artifact-masked merging (`align_and_merge_scans`: SIFT + RANSAC + ECC affine, DIS optical-flow non-rigid refinement, streak masking, single-pass dust/hair local-median outlier rejection, dual-streak intersection inpainting, and common-footprint crop).

## 0.7.7 (2026-12-11)

## 0.7.6 (2026-12-11)

### Added

- `stories.best_of_n`: `stop_total` (default 0.95) and `stall` (default 2) are arguments; `max_calls` and `budget` (with `cost`, a function returning the caller's running spend) stop before the next edit call; `concurrent=True` judges the draft while the first edit is asked (that edit sees only what code finds wrong, not the judge's blockers); `edit` may return a list of patches (n-best), each a candidate of the round from the same parent, the best leading the next; `weights_version` is stored on every `Candidate` (new field) and `score_candidate` takes it. The defaults behave as before.
- `stories.code_checks` checks the number of choices per question kind: a sequence has 3 to 4 cards, any other question 2 to 3 choices; a spec's `limits.choice_counts` (`{"sequence": [3, 4], "*": [2, 3]}`) overrides, and `DEFAULT_CHOICE_COUNTS` is the default.

- `strata_python.stories.rounds` (stdlib only, imported by name): round items derived from a story by code, each with the evidence sentence ids and a seedable shuffle: `order_item`, `first_item`, `scene_item`, `route_item`, `count_item`, `compare_item`, `who_item`, `cause_item`, `true_false_item` (a `CannotBuild` says what the story lacks). `ROUND_TYPES` is the round matrix as data (id, family, interaction, needs, levels, skills); `affordances(story)` computes the tags the needs name from the story's events, relations, quantities and seeds, `matrix(story)` gives a `Cell` per round (built, not just tagged), `derive_all(story)` every item the story can feed, and `check_matrix(story, claimed)` lists claimed cells that cannot build and rows whose tags and derivation disagree.
- `exercises`: `check_scene(moves, key)` (final object-target pairs, an object's last placement counts; reasons `unplaced`, `extra`, `swapped`), `check_route(visited, route)` (an ordered list of places, a repeated tap is one visit; `wrong_start` plus `check_order`'s reasons) and `check_pairs(chosen, key)` (matching pairs in any order; `missing`, `extra`, `crossed`). Ordered cards by id are `check_order`.

- `strata_python.stories.web` (the `[db]` extra and the web extras): `add_stories(app, store=, queue=, dependencies=)` adds the story review routes in the style of `add_jobs` and `add_workflow`: list stories (`status`, `band`, cursor paging, with candidate count and the best score), one story with its candidates, choose a candidate, save a person's edit as a scored candidate, queue a model edit with notes (job kind `EDIT_JOB`; the handler is the app's), set status, put and clear review marks, soft-delete a candidate. Answers are `ApiModel`s (`StorySummary`, `StoryDetail`, `CandidateOut`, `MarkOut`); the login is the app's, passed as `dependencies`.
- `StoryStore`: `page` (a cursor over stories with candidate count and best score), `set_mark` / `clear_mark` / `marks` (a review mark `ok`, `flag` or `fix` per round, question or story, with a note), `delete_candidate` (soft; clears a pick of it and re-picks `auto`). `story_tables` declares a `marks` table and a nullable `deleted` column on candidates: an app that already migrated the 0.7.6 tables adds both in a revision.

- `strata_python.stories.build` (imported by name): `build_story(story, ClipStore, app=, voice=)` says every sentence with strata-models' `speak` role and hears each clip with `transcribe` (word timestamps), returning the story with `Sentence.clips` (served clip names) and `Sentence.words` filled in, plus what was `built`, `kept` and `failed`. Idempotent: clips are `speech.build`'s (a line is made again for another voice, or for another model or settings than `now`, which you pass as `speech.build` takes it; `params` and `model` alone are not compared), and a sentence whose clips and words are already there is not heard again (`force` redoes it). The transcript is checked against the sentence with `wer` (`max_wer`) and the word times are checked (in order, inside the clip); a sentence that fails is reported with why and left without clips or words. `split=lead_and_last` makes a line that ends in a word of its own two clips, timed end to end. `build_handler(load, save, store, app=, voice=)` is the `tasks.queue` handler for `JOB_KIND`, one job per story: a failed sentence is saved and in the result, but a call that raised (service down) raises after saving so the queue retries.
- `stories.Sentence` has a `clips` field (default empty, so existing packs still load): the clips that say the sentence, played end to end, which its `words` are timed on.
- `stories.supports(story, round_kind)` returns a `Support(ok, reason)`: can this story feed that round, decided from structure, with the first missing piece as the reason (`ROUND_KINDS` lists the kinds). A gap round needs a gap question with the right word and two wrong ones, an order round three or more events in different sentences (or an order question with three choices), a cause round a cause relation between two of the story's events, a maths round a quantity about one of its entities.
- `strata_python.stories.store` (the `[db]` extra): `story_tables(metadata, prefix="story")` declares the tables (stories, candidates, scores, runs) in the app's models so its migrations create them, and `StoryStore(engine, tables)` keeps stories and every candidate: `create`, `save_run` (a `best_of_n` result, rejected edits included, with `auto` re-picked as the eligible best of everything kept, so it is None when nothing is judged), `add_manual` (a person's story scored like any other, then `auto` is re-picked), `rejudge` (a new score from a fresh reading), `rescore` (new weights over the stored readings, no model call), `eligible_best` / `refresh_auto` (judged candidates only, every key fact preferred, ties to the earlier), `choose` (a person's pick, separate from `auto`), `candidates`, `scores`, `runs`, `get`, `find`, `set_status`. Candidates never change and scores are only added.

### Changed

- `stories.code_checks` now reports a question with too few or too many choices for its kind (a sequence of two cards, a detail question of four choices). A story that has such a question now has a blocker where it had none: give a spec `limits.choice_counts` to allow others.
- `stories.support(story)` is now `supports` over every kind, so it is stricter than 0.7.5: a gap or detail question with too few choices or no key among them, a relation whose ends are not in the story (or a position or feeling without its word), and a quantity about no entity of the story no longer count. Check a story with `supports` to see why a kind is off.

## 0.7.5 (2026-12-11)

### Added

- `clients.models`: `write_story(spec, app)`, `judge_story(spec, story, app)` and `edit_story(spec, story, issues, weakest, app)` run strata-models' story roles (`write-story`, `judge-story`, `edit-story`, presets `story-write-v1`, `story-judge-v1`, `story-edit-v1`, 3500 tokens) with the contexts `stories` builds (hidden spec fields never sent, the judge blind to the keys) and return the parsed JSON object, or None when the call failed or answered something that is not an object (logged, never a pass). `run_story(spec, app, n=3)` wires them into `stories.best_of_n` and returns the `BestOfN` (None without a draft). All take the priority, model and timeout to use; `STORY_ROLES` names each step's role and preset.
- `strata_python.stories.model` (stdlib only): the story model for reading and listening rounds. A `Story` is sentences with ids (and optional word timings) plus the facts, entities, events, quantities, relations, hooks, wrong-answer seeds and questions that point back at them; `load_pack` reads a `.json` or `.toml` pack and refuses one with any problem (`StoryError` names the place), `problems(story)` lists the problems of a story a loop is still editing, `support(story)` gives which round types it can feed, `dump_pack` writes a pack as JSON and `json_schema()` returns the pack file's JSON Schema. Its names are also importable from `strata_python.stories`.

### Changed

- `strata_python.stories` is now a package: the 0.7.4 module became `strata_python.stories.checks`, and every public name it had is still importable from `strata_python.stories`, so no import changes. Only `strata_python.stories._has`-style private names moved (use `stories.checks`).

## 0.7.4 (2026-12-11)

### Added

- `stories`: what an app needs around the strata-models roles `write-story`, `judge-story` and `edit-story` for short read-aloud stories with listening questions, with no model call in it: `code_checks` and `computed_scores` (key-fact wording, limits, word list as a score only, required skills, choice form and sound-alikes, British English), `judged_scores` and `composite` (half computed, half the judge's reading; `DEFAULT_SCORING` holds the weights; a story missing a key fact takes a penalty), `apply_patch` (validates an edit's exact replacements and remaps evidence), `blind_context` and `edit_context` (what the models are shown), and `best_of_n(spec, draft, judge, edit)`, which edits up to N times from the best candidate so far, tells the editor its weakest categories, and keeps every candidate with its scores, parent and patch (`Candidate.source` says draft, edit, manual or rejected; `score_candidate` scores a person's own change the same way).

## 0.7.3 (2026-12-11)

### Fixed

- The `fake_urlopen` fixture reaches `http.Http` again: Http opens through its own redirect-safe opener (since 0.5.x), which the fixture did not replace, so an app's tests of an `Http` client reached for the real network. Nothing to change, except a test that patched `urllib.request.urlopen` or the private `http._OPENER` by hand: use `fake_urlopen` instead (the opener is now the public `http.OPENER`).

## 0.7.2 (2026-12-10)

### Added

- `keyset`: `after(key, way, after_id, table=...)` and `order_by(key, way)` give the SQL for paging by cursor under any sort (views, length, date), reading the last row's key by its id so the cursor stays one opaque id (`contracts.Page.next`) whatever the sort. Use it instead of an offset or a per-sort cursor format.

## 0.7.1 (2026-12-09)

### Changed

- `render.RECIPE` is 6: every cut is scaled to its display shape from an even coded height, so an odd-height source's width can differ by two pixels. A manifest keyed on the recipe is made again.

### Added

- `effects` `camera`: a rostrum camera (Ken Burns) and handheld look, for a still or a video. `Applied("camera", {"waypoints": [{"t": 0, "zoom": 1}, {"t": 1, "cx": 0.7, "cy": 0.4, "zoom": 2, "ease": "inout"}], "interpolation": "eased"})` moves a window of the output's shape over a `Cut`'s picture: each waypoint is a centre (`cx`, `cy`, fractions of the source), a `zoom` (1 is the largest window that fits) and an ease into it (`inout`, `in`, `out`, `linear`, `hold`); `interpolation="smooth"` drifts through three or more points without stopping. `shake` (0 to 1, with `shake_rate` and `breath`) adds a seeded handheld wobble. It works on the source's own pixels before the fit to the output, so a 720p pan over a 4K picture is as sharp as the pixels allow; it belongs on a `Cut` (`Output.effects` refuses it), one camera to a cut (give it more waypoints), and a source of another shape than the output (a 4:3 tape into 16:9) is cropped to the output's shape, not stretched. The manifest's cut gets `camera: {used_min, moves}`: `used_min` is the smaller of the window's shares of the source's width and height at its smallest (a ratio; `needed_source_height` is the source height a later upscaler needs, from the window's own shape), with `window_min_px`, `needed_scale` and `needed_source_height` per move. `shake` also tilts the picture a little (`shake_roll`, degrees; the picture is taken larger and cut back so no corner shows). `motion` plays a measured clip's shake back on the picture: a `MotionTrack` (`rate`, per-frame `dx`, `dy` as fractions of the frame, optional `zoom` and `roll` in degrees), with `motion_gain`, `motion_start` and `motion_loop` (`mirror`, `wrap`, `hold`); `camera.shake_only(track)` takes a clip's deliberate pan out of a track. The measuring itself is not here (it belongs with the strata-models tape analyses); a setting of kind `"track"` in `schema("camera")` is chosen from a clip, not typed.
- `camera.slice_params(params, length, a, b)` gives the settings for the stretch `[a, b)` of a camera item, so an editor that cuts the item across shots (one `Applied` per cut, as a cut takes one camera) keeps the move whole: the path, the handheld wobble and a clip's motion carry on from piece to piece, frame for frame. It sets the `slice_from`, `slice_to` and `slice_offset` settings (group "Slice" in the schema, for an editor to leave out of its form).
- `effects.stage(name)` ("pre" or "post"), `effects.pre_fit_filters(...)`, and a `waypoints` kind of setting (a list of records; `schema(name)` gives it as kind `"waypoints"`).

## 0.7.0 (2026-12-09)

### Added

- `effects` `focus`: fits itself to how different the two shots are. `render` measures the end of the cut before and the start of the cut after (their mean colour, how their light is laid out and how their colours are, `effects.blend.difference`, 0 to 1) and sets `difference` on both halves of a focus pair, which scales the blur, the breathing before the cut, the blend and the breath: shots that are alike get a short, shallow pull (never below `min_depth` 0.3 and `min_length` 0.35, with the blend at least 0.5 s), unlike shots the full pull. Both halves get the same number, so the blur at the cut matches. `adapt` (default on) turns it off; `difference` can be set by hand; the measured value is in the schedule's `params` and so in the manifest.

### Changed

- A focus pair rendered by `render` is now fitted to its shots by default, so it differs from 0.5.14's fixed full pull unless `adapt` is false. `render.RECIPE` is 5.

## 0.6.1 (2026-12-09)

### Added

- `render.Cut(look=Look(...))`: a look for one cut alone (an app's look for that source in that project), a 3D `.cube`, laid on after the cut's `grade` and before the cuts are joined, so each cut can have its own look and `Output.look` still grades the whole edit after it. A strength below 1 is baked into a table written for that render (a `.cube` only, with a table inside 0 to 1 and not `nearest` interpolation; otherwise a `ValueError`; full strength has no such limits). `look` is the last field of `Cut`, so positional calls are unchanged. A Hald CLUT is refused on a cut (`ValueError`; keep it on `Output.look`). The manifest's cut entry carries the look (with the file's hash). `grade.cut_look_filters` and `grade.blended_cube` are the pieces.

## 0.6.0 (2026-12-09)

## 0.5.16 (2026-12-09)

### Added

- A render's sound effects now act in the order given: each effect's processing (a `gain`, a `pause`'s mute) applies to the sound so far, the footage and the stems of the effects before it, and then its own stem is mixed in. Before, all processing ran on the footage and all stems were mixed after, so a mute could not silence a hiss. Nothing changes for effects that only process or only generate.
- `effects` `pause`: a paused VHS tape. `Applied("pause", {...}, start=..., end=...)` holds the picture at its start for the whole stretch, whatever is under it (other clips, a `Gap`, nothing), so on `Output.effects` it can run past the last clip. It line-doubles one field and flips between two fields (`fields`, `judder`, `bounce`), draws a blocky 5x7 "PAUSE" sign (`sign_style`, `sign_text`, `sign_colour`, `sign_corner`, `sign_size`, `sign_delay`, `sign_blink`, `sign_duty`), crawls a noise band (`band`, `band_height`, `band_speed`, `band_direction`) and lays the `vhs` damage for a stopped tape under it with one `intensity` and `faults`. Sound: the footage's own sound is muted or ducked for the stretch (`audio_mode`, `duck_db`) and a generated stem of hiss, tape faults and a thump is mixed in (`hiss`, `hiss_db`, `thump`). Events `hold`, `flip`, `sign`, `thump` plus the VHS kinds; `schema("pause")` draws its form. Items on later effects stack on top of it as usual.
- `effects` `gain` and `hiss`: sound-only effects, so a picture effect's sound can be its own timeline item beside it. `Applied("gain", {"mute": True})` silences (or `gain_db` ducks or lifts) the sound under its stretch with a fade at each end; `Applied("hiss", {"level_db": -18})` adds steady hiss as a generated stem. Both draw their forms from `schema(name)`, have no picture filters, and take part in the sound pass whether on a `Cut` or on `Output.effects`. `pause` now also takes part in it when it only mutes or ducks (before, a pause with no hiss and no thump left the sound alone).
- `effects` `vhs`: heaviness over time. `intensity_start` and `intensity_end` (0 to 1; -1, the default, is the same as `intensity`, which is the middle), `mid_at` and `curve` (`smooth`, `linear`, `ease_in`, `ease_out`). Faults, wear, echoes and sound follow `curves["intensity"]`; below 0.2 everything fades out, so a start or end of 0 is the clean picture. New `curves["presence"]`.
- `effects` `vhs`: how tape looks on a screen: `detail` (horizontal resolution), `lines` (fewer lines, doubled up), `chroma_smear`, `scanlines`, `scanline_spacing`, `interlace` with `field_order`, and `field_jitter`. With `rate` 0 and the other wear set to 0 these are a clean VHS look on their own.

### Changed

- `effects` `pause`: its tape takes the new screen look in proportion to its `intensity` (none at 0, so frames still stay the input's), without interlacing or field jitter.
- A `vhs` effect with default (or older stored) settings now has the picture settings on (`detail` 0.6, `chroma_smear` 3, `scanlines` 0.22, `interlace` 0.6, `field_jitter` 1). Setting them to 1, 0, 0, 0, 0 gives the 0.5.13 picture for a fixed, non-transition `intensity` of 0.5; the softness (`gblur`) now follows the heaviness (sigma `softness * (0.5 + heaviness)`), so at other intensities it differs from 0.5.13's constant `softness`. `render.RECIPE` is 5.

### Breaking

- `VhsParams`, `FocusParams` and every `Params` subclass are keyword-only: `VhsParams(0.5, 2)` is a `TypeError`. Construct with keywords (`VhsParams(rate=2)`), or change settings with `params.with_(intensity=0.9)`. (Stored JSON, `from_json` and `Applied` are unchanged.)
- A `vhs` `Schedule` saved by version 2 (before `curves["presence"]`) is refused with a version error when rendered or its sound made: make it again with `effects.make_schedule`.

## 0.5.15 (2026-12-09)

### Fixed

- `effects` `vhs`: a render with sound events no longer differs between identical runs on some ffmpeg builds. ffmpeg's `vibrato` gives different samples on identical runs (seen on the Windows ffmpeg 9.1 build, in every form, even with no depth), so the footage's own sound is no longer pitch-warbled; `warble` now wobbles the pitch of the sounds the effect makes (rolls, jitter, hum).

## 0.5.14 (2026-12-09)

### Fixed

- `captures` review fixes: ids no longer allow `:` (Windows drive and stream paths); `put` writes a temp file, inserts the row, then renames, so a failed or racing put never leaves or overwrites a file (a lost race is a `Conflict`); `delete` tombstones before unlinking; ink strokes reject booleans. `exercises`: an empty `repeat` no longer spins on a huge count, `check_beat` takes the earliest tap as origin even when unsorted, `check_extreme` raises `ValueError` for an index out of range.

### Added

- `strata_python.exercises`: server-side answer checks for the new strata-react exercise components, standard library only and deterministic. Each returns a `Verdict(correct, score, reason)` where `reason` is a fixed near-miss word (`"reversed"`, `"off_by_one"`, `"late"`, `"mirrored"`, ...). `check_hotspot` and `check_labels` (with `Rect`, `Circle`, `Polygon`, `in_region`) judge `Hotspots`; `check_order` and `check_cycle` (a ring is right whichever card is at the top, unless `anchor=True`) judge sequences and `CycleWheel`; `check_counts` judges a built chart; `run(World, program)` steps a GridWorld program (`forward`, `left`, `right`, `("repeat", n, [...])`, `("if", "blocked"|"on_goal", [...], [...])`) and `check_run` and `check_prediction` judge the build and predict rounds; `check_beat` judges taps against a pulse (`rushing`, `dragging`, `early`, `late`); `check_copy`, `check_symmetry` and `mirror` judge a stamped grid; `check_polygon` judges a shape copied by its corners on a dot grid (any start corner and either direction; `anywhere=True` accepts it drawn in another place, else `shifted`; also `too_few`, `wrong_count`); `check_extreme` judges which sound is highest or lowest; `floats`, `attracted`, `shadow` and `plant_outcome` are the Experiment scenes' rules.
- `strata_python.captures.store` (the `[db]` extra): keep a child's recorded speech (WAV) or handwriting (ink strokes) for a grown-up to rate, with nothing auto-scored. `capture_tables(Base.metadata)` adds the tables; `CaptureStore(engine, tables, root).put(id, learner=, task=, kind=, data=, keep_days=)` keeps it once on the client's id (same bytes are a duplicate, other bytes a `Conflict`), checks the bytes are what they say and a size limit, and writes the file under `root`; `rate` and `ratings` are a grown-up's; `add_verdict` and `verdicts` hold a model's judgement beside them (never replacing a rating); `held(unrated=True)` is the queue to work through. Retention: `delete` removes the file and leaves a tombstone so a retried upload does not bring it back, `delete_learner` and `purge_expired` (from `keep_days`) clear the rest.

## 0.5.13 (2026-12-09)

### Added

- `render.Output(encoder="auto")` encodes with the platform's hardware H.264 encoder (VideoToolbox on macOS, NVENC on Windows) when this ffmpeg has it and a test encode works, else software; `Output.bitrate` (default `6M`) is what a hardware encoder is asked for (x264 keeps using `crf`). The default `encoder="software"` is unchanged and bit-exact; hardware output is not, and the manifest's output names what was used (`encoder_used`). `strata_python.hwenc` has the probes (`hardware_h264()`, `video_args()`); `STRATA_ENCODER=software` forces software. An output without it has the JSON it had, so an app's render key is unchanged.
- `render.Gap(length)`: black picture and silence for `length` seconds between cuts, for an edit with nothing placed there (a timeline's gap). `render([Cut(...), Gap(Fraction(2)), Cut(...)], out)`; the first item must be a `Cut` (it gives the size), a gap is rounded to the output's frames (half a frame up), and the manifest's `cuts` lists it as `{"gap": true, "length", "at"}`. An edit without gaps is unchanged, so `RECIPE` stays 2.

## 0.5.12 (2026-12-09)

### Changed

- `effects` `focus` is far stronger and, between two cuts, no longer a visible cut. The blur at the cut is 90 px (was 22), the breath is slow and deep and swings through sharp to the other side of focus, and the shot before breathes the same way backwards into the cut (`lead`, 3 s; `lead=0` for the old single defocus over `ramp`). Where a `side="out"` cut is followed by a `side="in"` cut, `render` crossfades their blurred pictures across the cut (`blend`, 1 s, half each side; 0 for a plain cut), mixing colour perceptually (OKLab lightness, chroma and hue) so it does not pass through grey. The edit's length is unchanged. New event kinds `breath_out` and `blend`.
- `effects` `vhs` is rebuilt (schedule version 2). One `intensity` setting; faults overlap; new kinds `ghost`, `colour`, `luma`, `jitter`, `stutter`, `crease`, each with a weight; `transition="out"`/`"in"` destroys the picture into a cut and eases it back after (`ramp`, `peak`, `ease`, `ease_curve`, `curves["cover"]`); dropouts move every frame, tears are ragged, there is `tracking` noise along the bottom; the sound follows the footage's loudness (`audio_follow`) and warbles it. Stored settings still load (every old name and bound is kept), but keep the values they were saved with; `static_level_min`/`max` are now a percentage of cover (over 100 is full), a line is never shifted more than 127 px, and several defaults differ. `effects.audio_wav` takes `level_db`; new `effects.follows_level`.
- `render.RECIPE` is 3: renders with effects differ for the same arguments; renders without effects are unchanged.

## 0.5.11 (2026-12-08)

### Added

- `strata_python.effects`: configurable picture and sound effects for `render`, with their timings as data. `Cut(effects=(Applied("vhs", {"rate": 1.2}, seed=7, start=1, end=4),))` puts effects on a cut (times in the cut's own time); `Output(effects=...)` on the joined edit (the edit's time); they apply in the order given and nothing excludes anything. Two effects: `vhs` (rolls, tears, static, dropouts, tape wear and a generated glitch sound stem mixed into the cut) and `focus` (`side="out"`: defocus into the end of a cut; `side="in"`: a breath into focus from the start of the next; a low-pass on the cut's sound follows the blur). `make_schedule(applied, total, rate)` returns the `Schedule` (events with exact times, per-frame curves, `cues()` for sound design, `to_json`) without rendering; `schema(name)` lists each setting with label, kind, bounds, unit, choices and group for a form; `Applied` and `Params` validate and refuse out-of-range values. The render manifest records every schedule (`cuts[].effects`, `effects`) and `Output.to_json()` its effects. A render without effects is unchanged, so `RECIPE` stays 2.

## 0.5.10 (2026-12-08)

### Added

- `strata_python.grade`: colour for `render`. `Cut(grade=Grade(black=, white=, gain=(r, g, b), saturation=))` is a cut's fix (an app estimates one per shot) and `Output(look=Look(path, strength=))` is a creative LUT applied to the whole edit after the cuts are joined: a `.cube` (also `.3dl`, `.dat`, `.m3d`) through `lut3d` with tetrahedral interpolation, or a Hald CLUT picture (`.png`) through `haldclut`, blended in at `strength` (0 to 1). A `Look` checks its `.cube` when it is made. `grade.write_cube(path, fn)` writes a `.cube` from a function, for looks an app generates; `read_cube_size` validates one. The manifest records each cut's grade and the look with its file's SHA-256.

### Changed

- `render` converts standard-definition sources to Rec.709 and tags the output BT.709 (primaries, curve, matrix, TV range). It read a PAL or NTSC tape's 601 colour as 709 before and left the file untagged, so reds and greens were a little off and a LUT written for Rec.709 landed wrongly. A source's own colourspace tag wins; untagged material under 720 lines is read as 601 (625-line from 501 lines up, else 525-line). Untagged HD sources and neutral greys are unchanged (a source tagged 601 or BT.2020 is converted at any size; HDR sources are refused with `ValueError`; full-range sources are converted to TV range), but an SD file's saturated colours move, so `render.RECIPE` is now 2: an app that keys its renders on it re-renders, as it should.

## 0.5.9 (2026-12-07)

### Added

- `recommend.Preset(temperature=...)` draws a single pick by softmax of the scores, for variety, with the chances recorded; 0 (the default) takes the best, as before.

## 0.5.8 (2026-12-07)

## 0.5.7 (2026-12-07)

### Added

- `strata_python.arrange`: `arrange(kind, count, seed=0)` gives the points of a counting picture's dots in the unit square, for `kind` `line`, `array`, `circle` or `scattered` (`KINDS`). Deterministic from the seed, with a margin so a dot fits its picture. The points come in each kind's counting order: reading order for `line`, `array` and `scattered`, from the top clockwise for `circle`. A `scattered` layout that jams in every run raises `ValueError` rather than crowding. Counts 0 to 100.
- `strata_python.recommend` is one decision engine for what to offer next. `decide(activities, preset=..., rules=...)` filters to the eligible set, scores with a fixed rule (acceptance times what doing it is worth, raised by the app's desirability), offers a single activity, a slate or a ranking, draws a small uniform slice from the shortlist and records every candidate and the exact chance of each offer; `adaptive=False` follows the app's fixed order with no profile. `recommend.store.DecisionLog` (the db extra) keeps the decisions, what happened after them and the nightly model snapshots; add `recommend_tables(Base.metadata)` to the app's models and a revision.

## 0.5.6 (2026-12-07)

### Added

- `strata_python.groups` groups rows for breakdown tables: `aggregate(rows, by={...}, measures={...})` gives one dict per group (its key values, `count` and each measure summed, in first-seen order), and `Bands([1_000, 10_000])` names a number by its band (`bands.of(n)`, `bands.labels` in order, so a table can sort by size). Standard library only.

## 0.5.5 (2026-12-06)

### Added

- `clients.models.ChatToolCall.thought_signature` keeps the signature Gemini 3 returns with a tool call. Send it back with the call when you replay it in the next turn's messages, or Gemini answers 400.
- `strata_python.github.GitHub` reads pull requests from the GitHub REST API (`pulls`, `pull`, `files`, `review_comments`, `reviews`, `issue_comments`) as typed records that keep the raw JSON, and posts one review with line comments (`post_review`, `COMMENT` by default, bound to the head SHA that was read). The token comes from the argument, `GITHUB_TOKEN` or `GH_TOKEN` and is sent only as a bearer header.
- `strata_python.gitrepo.checkout(url, head_sha, base_sha, dest)` and `checkout_temp(...)` fetch an exact commit by SHA into a fresh directory (blobless partial clone), verify `HEAD`, and return a `Checkout` whose `base_sha` is the merge-base and whose `git()` runs read commands with prompts and the pager off, repository-supplied hooks and diff drivers disabled, a timeout and an output cap. An https token goes in through `GIT_CONFIG_*`, never in a URL or an argument list. `gitrepo.remove_tree(path)` deletes such a directory, including the read-only pack files that stop a plain `rmtree` on Windows.

### Changed
- `strata_python.http.Http` no longer carries `Authorization`, `Cookie` or `Proxy-Authorization` to another host on a redirect, and refuses a redirect from https to http. `GitHub(token, api_url=...)` refuses a plain-http API URL that is not loopback when it has a token. `Checkout.git()` and `checkout()` keep the caller's own `GIT_CONFIG_*` entries (the token header is appended), clear `GIT_COMMON_DIR` and `GIT_OBJECT_DIRECTORY`, hold at most `max_bytes` of output in memory (git is stopped past it), bound the timeout on Windows too, and stop external diff drivers and textconv filters named in a repository's attributes.

## 0.5.4 (2026-12-06)

### Added

- `strata_python.mix` joins tracks into one seamless mix. `order_tracks(analyses)` orders them for mixing (close tempo with half and double time folded, a neighbouring Camelot key, a small energy step); `plan_mix(analyses, MixOptions())` plans every hand-over (on bar lines and beatmatched where the tracks can share a tempo within 6% and their bar grids keep step, with a bass swap; otherwise a plain crossfade where one track's sound ends and the next begins; loudness levelled to a target); `render(plan, paths, "mix.flac")` writes it with ffmpeg. `Analysis.from_json` reads what the strata-models `music-analysis` role returns. Standard library only.
- `clients.models.music_analysis(path, app=...)` runs the strata-models `music-analysis` role; `MusicAnalysis.from_json(...).to_analysis()` gives the `mix.Analysis` to plan with (the shortcut returns the service's JSON: convert it with that, or `Analysis.from_json`, before planning).

## 0.5.3 (2026-12-05)

### Added

- `OAuthClient(..., client_metadata_url=...)` uses an https URL that serves the client's metadata document (the CIMD draft) as its client ID, where the server supports it. Dynamic registration is the fallback.
- `OAuthClient` follows the scope a server asks for: the `scope` in a `WWW-Authenticate` challenge is requested first, then the caller's `scope`, then the resource's `scopes_supported`. A 403 `insufficient_scope` triggers one sign-in for the challenged scope. A server that publishes no resource metadata is treated as its own authorization server (2025-03-26), with the default endpoints when it publishes no metadata either.
- `OAuthClient` without a `client_id` registers the client with the authorization server (RFC 7591, as a public client) when it first signs in, and keeps the issued client ID beside the tokens, so a later process reuses it. Pass a `client_id` to skip registration, as before.
- `OAuthClient(..., client_secret=...)` signs in a pre-registered confidential client. The secret is sent as HTTP Basic or in the form body, whichever the authorization server advertises (`token_endpoint_auth_methods_supported`, Basic when it is absent). Without a secret the client stays public, as before. 

### Fixed

- `OAuthClient` sends a refresh token only to the authorization server that issued it. Tokens saved by an earlier version have no issuer on file and are refreshed as before. Apps need no change.
- A 401 retry uses the token the sign-in just produced, even when it expires within the 30-second skew, so the retry is no longer sent without a token. Apps need no change.
- The `scope` in a `WWW-Authenticate` challenge is read when it is a bare token (`scope=write`) as well as a quoted string, and a parameter whose name only ends in `scope` is no longer taken for it. Apps need no change.
- A notification (`notifications/initialized`) renews an expired stored token before it is sent, so it is no longer rejected for a token that expired during `initialize`. Apps need no change.

## 0.5.2 (2026-12-04)

### Added

- `strata_python.mcp_auth` signs an MCP client in with OAuth 2.1 (the authorization code flow with PKCE S256 and RFC 8707 `resource`), for servers that need a sign-in. `OAuthClient(mcp_url, client_id=..., redirect_uri=..., redirect_handler=..., store=TokenStore(path))` discovers the protected resource (RFC 9728) and its authorization server (RFC 8414, OpenID fallback), refreshes an expired token, and checks `state` and `iss` on the redirect. The `redirect_handler` takes the authorization URL, sends the user through it and returns the URL the server redirected to. Tokens live in `TokenStore`, a JSON file written mode 600. Pass it as `McpHttpClient(url, auth=OAuthClient(...))`: the bearer goes on every request, and a 401 triggers one sign-in and retry. Apps that use no sign-in change nothing.

## 0.5.1 (2026-12-04)

### Fixed

- `strata_python.tasks.queue.Worker.stop` no longer leaves a job running when it is stopped just as the job is claimed: a job that starts during a stop is stopped and released to `queued`. A handler that calls `check` during a shutdown is released too, without counting an attempt. Apps need no change.

### Changed

- `strata_python.mcp.McpHttpClient` sends the 2026-07-28 routing headers (SEP-2243) on stateless requests: `Mcp-Method` on every request and `Mcp-Name` on `tools/call`. A discover that lists only older versions no longer leaves 2026 metadata or the 2026 header on the fallback `initialize`. Apps need no change.
- `strata_python.mcp.McpHttpClient` negotiates the protocol lenient-first: it asks `server/discover`, uses 2026-07-28 (no handshake, each request carries its version in `_meta`) when the server speaks it, and otherwise runs the `initialize` handshake proposing the newest version it shares with the server (2025-11-25 by default). A server that rejects discover, with -32601, -32022 or HTTP 400, falls back the same way. Apps need no change.

### Added

- `strata_python.mcp.McpServer` answers `server/discover` (2026-07-28's up-front version selection): its supported versions, capabilities and identity in `_meta`. Apps need no change.
- `strata_python.mcp.McpRpcError` (a subclass of `McpError`) carries the JSON-RPC `code` and `data` of a server's error, so a caller can act on a specific refusal.
- `strata_python.mcp.McpHttpClient.call_tool(..., on_input_required=...)`: a `tools/call` that the server answers with `resultType: 'input_required'` is no longer returned as if it were a result. Without a callback, or when it returns `None`, the request is cancelled and the call returns an error with `inputCancelled: true` whose text says the call may have done part of its work. A callback that returns answers reissues the call once with `inputResponses`; a second request for input is cancelled. Callers that handled raw input-required results should check `inputCancelled`; other callers need no change, since the parameter is optional. The retry echoes the server's `requestState` when it sends one, as the 2026-07-28 spec requires.
- `strata_python.mcp.input_requests_of(result)` and `input_cancelled_result(requests)`: the parsed requests of an input-required result (keyed or list form) and the cancelled-result builder.

## 0.5.0 (2026-12-03)

### Added

- `strata_python.curriculum`: typed Pydantic v2 loader (`load_bundle`, `CurriculumBundle`, `compute_content_hash`) for slim runtime curriculum bundles exported by `learning-research`, with SHA-256 content-hash verification, DAG acyclicity & progression-band monotonicity checks, indexed prerequisite/ancestor/stage queries, optional-track filtering, and the cross-subject `reached_band` pacing gate.

## 0.4.2 (2026-12-02)

## 0.4.1 (2026-12-02)

### Added

- `clients.models.role_models(role)` and `RoleModel` (`key`, `name`, `backend`, `kind`, `tier`, `leaves`, `current`): the models that can serve a role and are callable now, from strata-models' `GET /api/roles/{role}/models`, for a model picker (pass a `key` as `model=`); an unknown role is a `JobFailed`. The `fake_models` stand-in serves it (`fake_models.choices[role] = [...]`, default just the role's own model).
- `render.AudioStem(path, gain_db=0.0, mute=False)` and `Cut.audio_stems`: multi-track timeline-aligned stem remixing at unity gain (`amix=normalize=0`, latency-compensated `alimiter=latency=1`), per-stem gain/mute, and deterministic manifest recording.
- `clients.models.separate_audio` / `SeparatedAudio` and `clients.models.separate_speech` / `SeparatedSpeech` (roles `separate-audio` and `separate-speech` in `ROLES` and `testing.MODELS_RESULTS`).
- `clients.voices`: stdlib-only client for `strata-models`' shared voice store (`/api/voices/...`, linked to shared `identities`): `index`, `clip`, `clips`, `find_clip`, `search`, `identify`, `assign`, `undo`, `identity_voices`.
- `clients.models.embed_text(texts, app, batch=64)` and `TextEmbeddings` (`vectors`, `model`, `dim`): vectors of texts from the `text-embed` role in batches, one per text in order, a wrong count a `JobFailed`; `write` and `text-embed` join `ROLES` (and `testing.MODELS_RESULTS`), and `ask(..., role="write")` reaches the cloud writer. Replaces an app's own batching loop.
- `McpServer.tool(name=None, *, description=None, input=None, errors=(ValueError,), annotations=None)`: a decorator that makes a function an MCP tool: a pydantic `input` model gives the `inputSchema` and validates the arguments (a bad one is an `isError` sentence naming the field), the function returns the text (or a `tool_ok`/`tool_err` dict), and an exception in `errors` becomes `tool_err(str(e))`. The docstring is the description. No schema or argument-dict plumbing in the app.

## 0.4.0 (2026-12-02)

### Added

- `strata_python.mcp`: shared Streamable HTTP MCP client (`McpHttpClient`) and FastAPI server (`McpServer`) implementing MCP `2026-07-28` (backward-compatible with `2025-11-25` and `2025-03-26`) with the `io.modelcontextprotocol/tasks` extension (`CreateTaskResult`, `tasks/get`, `tasks/result`, `tasks/list`, `tasks/cancel`, `execution.taskSupport`), single-`TextContent` helpers (`tool_ok`, `tool_err`), and localhost `Origin` / `application/json` security guards.

## 0.3.0 (2026-12-01)

## 0.2.39 (2026-12-01)

### Added

- `clients.models.put_eval_dataset`, `put_eval_spec`, `put_eval_outputs`, `run_eval`, `get_eval`, `get_eval_report`: HTTP client helpers for pushing external app eval datasets, specs, and recorded outputs to `strata-models`.
- `clients.faces.AGE_BANDS`, `AGE_SOURCES`, `age_at(birth_date, taken_at)`, `age_band(years)` and `set_face_ages(items, app=)` (`POST /api/faces/ages`, also in `FakeFaceStore`): shared chronological age-band math and append-only face age assertion client.

## 0.2.38 (2026-12-01)

### Added

- `clients.models.face_restore_blind(path, app, ...)`, `clients.models.face_restore_ref(path, references, app, ...)` and shape `FaceRestoreAnswer` (roles `face-restore-blind` and `face-restore-ref` in `ROLES` and `testing.MODELS_RESULTS`): blind and reference-guided face restoration with D15 evidence provenance (`evidence_class`, `evidence_mask`).
- `clients.faces.select_references(identity_id, ...)` and shapes `SelectedReference`, `ReferenceBundle` (`POST /api/identities/{id}/references`, also in `FakeFaceStore`): verified, consent-checked reference selection for face composition.

## 0.2.37 (2026-12-01)

## 0.2.36 (2026-12-01)

### Added

- `render.stream_copy(path, span, *, container=, probe=, chunk_size=)`, `render.stream_container(probe)`, `render.stream_copy_command(path, span, container)` and `StreamContainer` (`MP4`, `MKV`): stream a direct `-c copy` crop of a video span over `pipe:1` with zero re-encoding, preserved A/V sync (`-ss`/`-to` before `-i`, `-avoid_negative_ts make_zero`), automatic fragmented MP4 vs Matroska container selection and clean ffmpeg termination on close.
- `web.content_disposition(filename)` and `web.stream_download(chunks, *, media_type, filename, cache_control="no-store")`: safe `Content-Disposition: attachment` header and `StreamingResponse` helper for streamed file downloads.
- `clients.models.face_judge(items, app, ...)` and shapes `FaceJudgeAnswer`, `FaceJudgeItem` (role `face-judge` in `ROLES` and `testing.MODELS_RESULTS`): untouched judge face embeddings and pre-normalisation quality norms.
- `clients.faces.save_embeddings(model, items, ...)` (`POST /api/faces/embeddings`, also in `FakeFaceStore`) and pure D23 identity metrics (`cosine_similarity`, `FaceIdentityMetrics`, `face_identity_metrics`).

## 0.2.35 (2026-12-01)

## 0.2.34 (2026-12-01)

### Added

- `clients.models.diarize(path, app, model=, **params)` and its shape `Diarization` (`SpeakerTurn`, `Voice`, `VoiceTrack`): strata-models' `diarize` role, who spoke when, with one sound file per voice on `tracks=True`. In `ROLES`, `testing.MODELS_RESULTS` and so `fake_models`.
- `strata_python.speakers`: `Turn`, `from_diarization`, `voices`, `read_labels` / `write_labels` (Audacity label tracks, `?` for unclear) and `compare(ref, hyp, ignore=)` (diarization error rate with miss, false alarm and confusion, and the speaker mapping), for an app that shows, corrects or scores speaker turns.

### Fixed

- `clients.faces`: `StoredFace` (`width_px`, `height_px`, `iod_px`) and `IndexedImage` (`taken_at`, `capture_type`, `taken_precision`, `taken_source`) new fields are now keyword-only after `raw`, preserving positional constructors that pass `raw`.

## 0.2.33 (2026-12-01)

## 0.2.32 (2026-12-01)

### Added

- `clients.faces`: capture metadata (`capture_type`, `taken_precision`, `taken_source`) on `index()` and `IndexedImage`; native face geometry (`width_px`, `height_px`, `iod_px`, `face_geometry()`) on `StoredFace`; shared constants (`CAPTURE_TYPES`, `DATE_PRECISIONS`, `PARTIAL_DATE_PRECISIONS`, `DATE_SOURCES`, `RELATIONS`) and validators (`validate_partial_date()`, `validate_identity_fields()`) for identity birth dates, relatives and consent. `FakeFaceStore` stores capture metadata and computes face geometry.

## 0.2.31 (2026-11-30)

### Added

- `files.BlobStore(folder)`: files named by the SHA-256 of their bytes in two-letter shard folders (`ab/ab12….png`): `put(data, ext) -> sha` writes once and atomically, `read`, `path`, `has`, `rel`; a digest or extension that is not one is refused (`ValueError`), so a value from a URL cannot leave the folder.

## 0.2.30 (2026-11-29)

### Added

- `clients.models.chat`, `chat_submit`, `poll`, `encode_image_block`, and typed `ChatAnswer` (`ChatToolCall`, `ChatUsage`): multi-turn chat with vision blocks, tools, and `tool_choice` over strata-models' `POST /v1/chat/completions` (high priority) or `POST /api/jobs/bulk` on role `chat` (normal/low batchable), plus non-blocking `poll(job_id)` for resumable workers and optional `headers=`/`base_url=` on `request`/`_call`. `ROLES`, `testing.MODELS_RESULTS["chat"]`, and `FakeModels` (`POST /v1/chat/completions`) support it.

## 0.2.29 (2026-11-28)

### Added

- Several apps in one declaration: `[tool.strata-db.apps.NAME]` sub-tables (`[apps.NAME]` in a `strata-db.toml`), each with its own models, migrations folder and schema, for a repo that owns several schemas. `Project.load(start, app="NAME")` (default `$STRATA_DB_APP`, else the primary app), `Project.all(start)`, `strata-db -p NAME ...`, and the `db_app` fixture, set by `@pytest.mark.db_app("NAME")` on a test or module.

### Changed

- The plugin's `db_project`, `db_backend` and template fixtures are per test now (the templates are still migrated once per run, per app), so tests of different apps can share a run. A session-scoped fixture of an app's own that requested `db_project` or `db_backend` must become function-scoped or override them.

## 0.2.28 (2026-11-28)

### Changed

- A Postgres engine from `db.connect` (and so `Project.open`, `add_database` and the job processes) is bounded: 2 connections kept idle, 30 at most, a 10 s wait for a free one (then `sqlalchemy.exc.TimeoutError`), a 2 min `statement_timeout` and a 2 min `idle_in_transaction_session_timeout` on every connection, and `pool_pre_ping`. Before, each engine had SQLAlchemy's 5 + 10, a 30 s wait and no timeout. `add_database` answers a request that waited too long for a connection 503 with `Retry-After`. Migrations lift the statement timeout. Per process: `STRATA_DB_POOL_SIZE`, `STRATA_DB_POOL_MAX`, `STRATA_DB_POOL_WAIT_S`, `STRATA_DB_STATEMENT_TIMEOUT_S`, `STRATA_DB_IDLE_IN_TRANSACTION_S`; per engine: `connect(url, statement_s=, idle_in_transaction_s=)`, and any `create_engine` argument still wins. A query that legitimately runs longer than 2 min needs `statement_s=0` (or a longer one) on its engine; code that holds a session's transaction across slow work (a job that reads a row, then runs ffmpeg or calls a service) must `commit()` or close it first, or the server ends that session after 2 min.

### Added

- `strata_python.links.Links(folder)` and `web.add_files(app, links, fill=)`: a URL for a file under the app's folder (`links.url("face-crops/3/812.webp")`, signed with a key kept in `<folder>/links.key`) that the server serves from disk with no database lookup, and that cannot be guessed or walked; `fill(path)` makes a missing file once and keeps it; a file named by a bare id is typed by its first bytes. Call `add_files` before `add_web`.
- `db.engine.make_engine(url)` (`connect` without the live-database check, for a process handed a checked URL) and `db.engine.pool_settings()`.

## 0.2.27 (2026-11-28)

### Added

- `clients.faces.set_tag(tag, opt_in=True, share_named=True)`: an opt-in tag's faces a person confirmed for someone count in every search of the face store (strata-models PR #165), while its other faces stay out; left out, the setting stays as it was. `fake_models.faces.shared` holds the tags that share.

## 0.2.26 (2026-11-28)

### Added

- `clients.models.face_tracks(path, app, cuts=...)` and `FaceTracks` (`FaceTrack`, `TrackStill`): strata-models' `face-tracks` role, faces followed through each shot of a video, with each track's span, boxes, embedding and best stills, and the pairs of tracks seen together.
- `clients.faces.group_tracks({key: embedding}, app=, faces=, apart=)` and `TrackGroups` (`TrackGroup`, `Suggested`): a video's tracks grouped into people by strata-models (never two seen together in one group), each group with the known person it looks like, as a suggestion; a track whose stored stills (`faces`) are all under the store's bar comes back in `hidden`.
- `clients.faces.images(app, tag=)`: every picture an app indexed, a page at a time, with whom each face is assigned to; `index(..., width=, height=)` gives the picture's size with faces found already.
- `fake_models.faces` (`testing.FakeFaceStore`): the face store's pictures, decisions, people, tags, crops and `group-tracks` in the stand-in service, so an app's tests name people through the real client; `MODELS_RESULTS["face-tracks"]` answers the role.

## 0.2.25 (2026-11-27)

### Added

- `render.render(cuts, out, output=)`: an edit (stretches of files, `Cut(path, Span, gain_db=, interlace=)`) rendered to one MP4 with no gap, frame exact and sample exact, deinterlaced and fitted to the first file's shape, the same bytes each time for the same ffmpeg build. `Rendered` gives the probe, frame count, exact duration and SHA-256; `Rendered.manifest()` is the render manifest to store beside the file; `render.RECIPE` goes in an app's cache key; `render.ffmpeg_version()`.

## 0.2.24 (2026-11-26)

## 0.2.23 (2026-11-26)

### Added

- `clients.models.speaker_embeddings(items, app)` and `SpeakerEmbeddings`: one normalised voice vector per (path, clip) from strata-models' `speaker-embedding` role (ECAPA), to keep one person's speech out of a recording that holds others. `FakeModels` answers the role (`MODELS_RESULTS["speaker-embedding"]`).
- `images` reads what phones and cameras write, not only what Pillow reads on its own: HEIC and HEIF (pillow-heif), JPEG XL (pillow-jxl-plugin) and camera raw files (DNG, CR2, CR3, NEF, ARW, ORF, RW2, RAF and the rest LibRaw knows, developed by rawpy with the camera's white balance and turned as the camera was held), beside Pillow's AVIF, WebP, TIFF and the rest. `open_upright`, `thumbnail` and `crop` take them all with no `make=`. New: `extensions()` (every extension they open, for picking pictures out of a folder), `is_raw(path)`, `open_raw(path, half=)` and `size_upright(path)` (the size `open_upright` returns, read from the header: a photo taken on its side reports its sides swapped). The `[images]` extra now installs the three readers.
- `testing.tiny_dng(path, size, orientation=)` writes a small camera raw file LibRaw reads, for an app's picture tests.
- `testing.tiny_picture(path, size, colour)` writes a picture in any format the readers write (HEIC, AVIF, JPEG XL, WebP...). Make test HEICs with it rather than `Image.save`: the HEIC encoder lowers the priority of its threads, and on macOS that lowers the whole test process and every process it starts after.

## 0.2.22 (2026-11-25)

### Added

- `clients.models.submit_many(role, items, app, priority=, model=, options=, batch=)` queues many jobs in one call (strata-models' `POST /api/jobs/bulk`) and returns their ids; `run_many(...)` waits for each, a failed job's `JobFailed` in its place. A call of 20 or more on a Claude model goes through its batch API at half price, answered within 24 hours: use it for bulk work and wait accordingly, or pass `batch=False`.
- `FakeModels` answers `POST /api/jobs/bulk` (each job keeps the call's `batch`), refuses a normal or low job sent to `POST /api/jobs` as the service now does, and moves a job on only when it is polled with `?wait=`.

### Changed

- `clients.models.submit`, `run` and `run_with_provenance` send a normal or low job through the bulk endpoint, as a call of one; only a `high` job goes to `POST /api/jobs`, the one priority strata-models takes there now. Nothing to change in an app; upgrade before strata-models does, or its normal and low calls are refused.

## 0.2.21 (2026-11-25)

## 0.2.20 (2026-11-25)

### Added

- `strata_python.db.vectors`: `Vector(dim)`, an embedding column that is pgvector's `vector(dim)` on Postgres and JSON text on SQLite (no `pgvector` package needed), `hnsw_index(name, column)` for cosine search, and `nearest(db, Model.vector, query, k=, where=, select=, max_distance=)`, the closest rows with their cosine distance, ordered by `<=>` in Postgres and in Python on SQLite, so unit tests can hold and search embeddings. Replace a `pgvector.sqlalchemy.Vector` column and a hand-written `<=>` query with these.
- `images.webp_bytes`, `images.thumbnail(..., fmt="webp")` (a JPEG keeps its old cache key) and `images.crop(src, box, px, cache_dir=, pad=, square=)`: a cached crop of one region of a picture, padded about its centre and squared, clipped to the picture, with the app's own reader through `make=`. Replace hand-cut face crops with it.
- `strata_python.clients.faces`: the client for strata-models' face store (one database of faces, embeddings and people for every app), with typed `IndexedImage`, `StoredFace`, `Hit`, `Identity`, `Cluster` and `MergeSuggestion`; and `clients.models.request(method, path, body)` for any other endpoint of the service.

## 0.2.19 (2026-11-25)

### Added

- `wer.find(said, heard_words)` returns `Found(start, end, errors)`: which run of a transcript's words is the text meant, ignoring what was said before and after it (a false start, "sorry, again"), with the latest full reading winning a tie. Crop a recorded take to that run's word timings instead of failing it for the extra words.

## 0.2.18 (2026-11-24)

### Fixed

- `derive.frames` with more than 100 frames on ffmpeg 9, which refuses an expression nested that deep ("Cannot allocate memory"): the frames are now picked by sums of 20 terms added up. The pictures, their names and `RECIPE` are the same.

## 0.2.17 (2026-11-24)

### Added

- `strata_python.speech`: a library of spoken clips (issue #73). `ClipStore(root)` keeps each line's WAV, named by its content, with its source (`generated` or `recorded`), voice, model and settings hash; `build(store, lines, app=, voice=, params=, per_line=, now=, force=)` makes the missing clips with strata-models' `speak` role and remakes one whose voice, model or settings changed, never a person's recording, reporting each line that fails (`Built`); `add_clip_routes(app, store, prefix, recordable=)` serves the clip list (`ClipsOut`), the clips with an immutable cache header, and a person's recordings (`PUT`/`DELETE {prefix}/recordings?line=`, `ClipOut`). Replace an app's own clip store, build loop and voice routes with these.
- `strata_python.db.insert_once(db, Model, id, make, same=)` and `lock_row(db, Model, id)` (`strata_python.db.writes`): the server half of strata-react's `createOutbox` (issue #74). A write is taken once by its client-made id: a retry with the same contents gets the stored row back as a duplicate, writing nothing and never running `make`; other contents raise `ConflictingWrite`, a 409. `lock_row` serialises writes per parent row on Postgres and SQLite alike and returns the row read under the lock. Replace a hand-written duplicate check and no-op `UPDATE`.

## 0.2.16 (2026-11-24)

### Added

- `strata_python.workflow`: work in named, versioned stages over one subject. `Pipeline(name, [step(...), gate(...)])` caches each stage by a key of its `version`, the inputs it reads (`keys`) and its `needs`' answers, so a re-run does only what a changed input, version or answer affects; `advance(store, subject, inputs, app)` resumes where it stopped, records a failed stage and runs the rest before raising (a queue retry starts at the failure), and stops at a `gate` until `approve(..., by=)` or the gate's `auto` policy approves it for the answers it saw; `clear` forgets a stage and its dependents; `status` gives each stage's state (done, ready, stale, failed, waiting, blocked) and the whole's. Records go to any `Store` (`load`, `save`): `MemoryStore` or the app's own; `Pipeline(key=fn)` keeps an app's own keys (`default_key` otherwise) and `Pipeline(json=False)` lets stages hand each other values JSON cannot hold in a run kept in memory.  `request_key` (canonical sha256 for any cache key), and `StateMachine` (declared transitions; `InvalidTransition` is a `ValueError`, so a 400). With the `[db]` extra, `workflow.store`: `workflow_table(metadata)` (append-only records; add a revision), `DbStore`, `enqueue(queue, pipeline, subject)` (one job per subject, holding the stages' resources) and `move(conn, machine, table, where, to)` (a state change as one conditional UPDATE). Shared routes, so strata-react can draw any app's jobs and pipelines: `tasks.web.add_jobs(app, queue)` (`GET /api/jobs`, `/api/jobs/counts`, `/api/jobs/{id}`, `POST .../cancel`, `.../retry`) and `workflow.web.add_workflow(app, pipeline, store=, inputs=, queue=)` (`/api/workflows/<pipeline>/subjects`, one subject, a stage's history, run, approve, clear), with the contracts `WorkflowRun`, `StageRun`, `StageEvent`, `StageState` and `WorkflowState`. Replace an app's stage loop, cache-key function, approval signature, `UPDATE ... WHERE state=...` claim and its own job routes with these.

## 0.2.15 (2026-11-24)

## 0.2.14 (2026-11-24)

### Added

- `derive.frames(src, folder, numbers, *, height=360, ...)` returns `Frame(number, path)` JPEGs of chosen frames, by number from 0 (the count `shot-boundaries` gives), deinterlaced like the thumbnails, written into place atomically: one picture per shot, however short the shot. `RECIPE["frames"]` is its version.
- `clients.models.shot_boundaries(path, app, ...)` runs role `shot-boundaries`; `Shots.from_json` reads its answer (`cuts` as `Cut(time, frame, score)`, `shots` and `black` as `Stretch(start, end)`, `fps`, `frames`, `threshold`, `min_shot_s`, `scores`). `ROLES` and `testing.MODELS_RESULTS` include it, so `fake_models` answers it.

- `wav.measure(data_or_path)` returns `WavLevels` (`peak_db`, `clipped`, `noise_db`, `speech_db`, `snr_db`, `seconds`) of a 16- or 24-bit PCM WAV: the levels a studio judges a take of speech by. Replace an app's own sample loop.
- `strata_python.wer`: `word_errors(said, heard)` gives a transcript's word error rate against the text meant, with the words missed and the alignment; `normalise(text)` is how both are read. Use it to check a recording against its prompt.
- `testing.sine_wav(..., lead=, tail=, noise=)`: quiet before and after the tone and a seeded noise under it; an amplitude above 1 is cut at full scale (a clipped take).

## 0.2.13 (2026-11-24)

### Added

- `media.configure(ffmpeg=..., ffprobe=...)`: an app with its own setting for the tools says where they are, as a path or a function read on every run (`media.configure(ffmpeg=lambda: settings.get("ffmpeg"))`), so `probe`, `duration`, `ffmpeg`, `derive` and `available()` run the program the setting names; when it gives nothing the environment and the PATH apply as before, and a setting that names no runnable program is a `MediaError` that says so (#60). Replace an app's own `subprocess` call kept for its ffmpeg setting with `media.ffmpeg`.

## 0.2.12 (2026-11-24)

## 0.2.11 (2026-11-24)

### Added

- `strata_python.derive`: the files an editor shows, made from footage with ffmpeg. `proxy(src, out, *, height=540, gop=1/2, crf=23, interlace=None, info=None, progress=None, timeout=None)` writes an H.264/AAC MP4 for the browser and returns its `Probe`: interlaced footage deinterlaced for display (bwdif, one frame per frame), square pixels, a keyframe every `gop` seconds, the source's frame rate and times, never larger than the source. `thumbnails(src, folder, *, every=10, height=180, ...)` returns `Thumb(time, path)` JPEGs, the first frame at or after each multiple of `every` (`time` is that multiple, exact), the last stretch of the file included. `peaks(src, *, per_second=50, rate=8000)` returns `Peaks` (`min`, `max` from -1 to 1, `to_json()`), the pair strata-react's `Waveform` takes, read as it is decoded. `interlacing(path)` is "tff", "bff" or "progressive", from the stream's field order or ffmpeg's `idet` when the stream does not say interlaced. `RECIPE` holds each recipe's version for an app's cache key.
- `media.ffmpeg(args, sink=callable)` hands stdout to `sink` in chunks as ffmpeg writes it, for output too big to hold (decoded audio of a long tape).

## 0.2.10 (2026-11-23)

### Added

- `settings.positive(hi=None)` and `number_between(lo, hi=None, lo_open=False)`: a number that must be more than 0 with no natural floor (a cache size, a half-life) says "must be more than 0" and is `exclusiveMinimum` in the schema with `numbers=True` (#53). `hi` is optional on `number_between` and `whole_between` too, for a limit with no ceiling. Replace a hand-made `number_between` subclass with `positive()`.
- `tasks.Ticker`: a `fn` that returns a number chooses the wait before its next run (`None`, or no return, keeps `every_s`); `poke()` runs it now; `next_at` is the `time.time()` of the next run (#54). Replace a hand-written `while not stopping: wake.wait(WAITS[step()])` loop.
- `web.add_error_handlers`: a status may be a function of the exception, `{SourceError: lambda e: 502 if source.configured() else 503}`, answered with the same `ErrorBody` (#55). Replace handlers added with `app.add_exception_handler` for that.

### Fixed

- `Settings`: a JSON number in the settings file (or the store) is read for a `number_between` or `whole_between` setting, and a JSON `true`/`false` for a `boolean` one, so a file an app wrote before it moved onto `Settings` keeps its values (#52). A stored or environment value that is ignored is now logged once as a warning. Drop a `JsonFileStore` subclass that turned numbers into text.

## 0.2.9 (2026-11-23)

## 0.2.8 (2026-11-23)

### Added

- `strata_python.wav`: `read_wav(data_or_path, *, channels=1, widths=(2, 3), min_rate=16_000, min_seconds=0.0, max_seconds=None)` returns a `WavInfo` (`sample_rate`, `sample_width`, `channels`, `frames`, `seconds`) or raises `WavError` (a `ValueError`, answered as a 400) with a sentence, for an app that takes recorded speech (strata-react's `useRecorder` uploads). Replace the app's own `wave` header check.
- `strata_python.testing.sine_wav(seconds, *, rate, width, channels, hz, amplitude)`: real PCM WAV bytes for an app's upload tests.
- `clients.models.run_with_provenance(...)` returns `(result, Provenance)`: the job's `model`, the load `options` it ran with, its `settings_hash` and `job_id`; `Provenance.from_job(row)` reads the same from any job row. `clients.models.role_settings(role)` returns `RoleSettings(model, settings_hash)`. Key a result cache on `(model, settings_hash)` so it is made again when strata-models changes a model's options under the same key (strata-models #103; the hash and options are None from a service older than that). `FakeModels.options[role]` sets the stand-in's load options, and its jobs and registry carry the same fields.

## 0.2.7 (2026-11-23)

### Added

- `strata_python.mediatime`: exact time for media. `rational(...)` (seconds as a `Fraction` from an int, "p/q" or decimal text, a Decimal, or a float by its shortest repr), `Rate` (`parse("30000/1001")`, `frame_at`, `time_of`, `snap`), `Span` (half-open `[start, end)`: `duration`, `in`, `&`, `overlaps` (an empty span overlaps nothing), `shift`, `frames(rate)`), `Piece` and `TimeMap` (an edit's output time to its sources and back: `sequence(ranges)`, `to_source(t)`, `to_output(source, t)`), all with exact JSON (`text`, `to_json`, `from_json`).
- `web.add_system(..., extra_model=AppNumbers)` (or `extra` annotated `-> AppNumbers`, which may return the model): the route's response is `<App>SystemInfo`, `SystemInfo` plus the app's fields, so they are in `/api/openapi.json` and the generated types (#46). Replace the hand-written `Schema<'SystemInfo'> & {...}` with `Schema<'<App>SystemInfo'>`. Without a model, `extra` works as before.

### Changed

- The response contracts (`Page`, `Health`, `SystemInfo`, `Folder`, `ServiceStatus`, `ErrorBody`, `Task`, `Progress`) are built on `ApiModel`, so a field with a default is required in the response schema: `Page.next` is `string | null` in the generated types, not `next?` (#45). Drop the app's `page.next ?? null` and similar fill-ins. An app that takes one of them as a request body gets `-Input` and `-Output` schemas for it.

## 0.2.6 (2026-11-23)

### Added

- `strata-public-check` reads web source (`.ts`, `.tsx`, `.mts`, `.cts`, `.js`, `.jsx`, `.mjs`, `.cjs`, `.mdx`, `.css`, `.html`, `.svg`, `.vue`, `.env.example`) and skips `storybook-static/` and `baselines/` (#37). Remove the app's own privacy scan of its front end.
- `[tool.strata-public-check] deny = ["\\bdate of birth\\b", {pattern = "...", kind = "age"}]`: case-insensitive patterns committed in the repo, reported under their kind with the match shown, skipped by an exclude and by `strata-public-check: ignore` like the built-in ones (#38). A bad entry exits 2.
- `cli.add_openapi(sub, create_app)`: `myapp openapi [-o PATH|-] [--check]` writes `web/openapi.json` for strata-react's `strata-api-types`, via `web.openapi_text(app)` (sorted keys, indent 1, final newline); `testing.assert_openapi_current(create_app, path)` is the unit test; `contracts.ApiModel` keeps defaulted response fields required in the schema (#36).
- `Setting(..., choices=[...])` and the `one_of(choices)` normaliser: case-insensitive, stored as the choice is spelled, refused with the list; `set` shows the choices and `/api/openapi.json` types the setting as an `enum`. `Settings(..., numbers=True)` sends `whole_between`/`number_between` settings as JSON numbers with `minimum`/`maximum` in the schema (off by default). `PUT /api/settings` takes numbers. `Settings.allowed(key)` (#41).
- `strata_python.db`: a `strata-db.toml` inside the package (`strata-db init --package src/myapp`, with `[tool.strata-db] file = ...` pointing at it) so `Project.load(__file__)` works from an installed wheel (#40); `local_url(SETTINGS)` and `url_for(app, default=...)` for a SQLite fallback when nothing is configured; `Project.open(url=None, default=...)` connects and migrates; `connect` makes a SQLite file's folder (#39).
- `strata_python.db.web`: `add_database(app, project, default=...)` opens and migrates the engine on the first request that needs it and disposes it when the server stops; `DbSession` is the per-request session dependency (#39).

### Changed

- `strata-public-check` on a folder inside a git checkout reads only the files git would commit (`git ls-files -co --exclude-standard`), so ignored tool output such as `.coverage` is not scanned; a folder git ignores (`dist`) is still read in full when named. A file with no suffix that holds a NUL byte is skipped as binary (#37).
- `whole_between` and `number_between` are now small callable classes with `lo`/`hi` (they used to be closures); calling them is unchanged.

## 0.2.5 (2026-11-23)

### Added

- `strata_python.files`: `atomic_path(path)` (a temp path beside the file, keeping its extension so ffmpeg can write to it, replaced on success and removed on error), `atomic_open`, `write_text_atomic`, `write_bytes_atomic`, `write_json_atomic(path, data, indent=1)`, `read_json(path, default)` (missing or broken file: the default), `sha256`/`sha256_hex`, `quick_fingerprint` (size and both ends of a big file), `stat_key(path, *extra)`, `inside(root, path)` (a path from a request, refused with `ValueError` if it leaves the root) and `DiskCache` (bytes or `json(key, fetch, max_age_s)` on disk with an age). Replace the app's `tmp` + `os.replace` writes, its sha256 helpers and its response caches.
- `strata_python.http.Http(user_agent, ...)`: the polite client for public web APIs. A gap per host across threads (`min_interval`) and processes (`throttle_file`), 429 and 503 waiting for Retry-After (seconds or a date, capped at `max_wait`), a `cool_down` for a host still saying 429, retries of 5xx and network errors only for idempotent requests (`idempotent=True` for a read sent as POST), `max_bytes`, `https_only`, an optional `DiskCache` (`cache_s=`; 200 and 404 kept), and `observe(reply, attempt)`. Errors come back as a `Reply` (`ok`, `status` 0 when unreachable, `error`, `limited`, `cached`, `json()`, `text()`); `raise_for_status()` and `get_json()` raise `HttpError`. Replace the app's own throttle, Retry-After and cache code.
- `strata_python.media`: `probe(path)` returns a `Probe` (duration, format, size, bit rate, tags, `streams` as `Stream`, `chapters`, `video`/`audio`, ffprobe's `warnings`, `raw`); `duration(path)`; `ffmpeg(args, input=, timeout=, progress=)` with `-nostdin -hide_banner -v error -y`, raising `MediaError` with the tail of ffmpeg's stderr; `tool(name)` honours `STRATA_FFMPEG` and `STRATA_FFPROBE`; `available()`. Replace the app's ffprobe and ffmpeg wrappers.
- `strata_python.images` and the `[images]` extra (Pillow): `thumbnail(src, px, cache_dir=, quality=, version=, make=)` returns the path of a cached upright JPEG (keyed on the file, the size, the quality and `version`; never enlarged; one maker per file at a time and `slots` at once); `open_upright`, `flatten`, `jpeg_bytes`. Replace the app's thumbnail cache.
- `strata_python.stats`: `bradley_terry(votes, side=)` (a `Fit` with `strengths`, the side advantage, `ratings()` on the Elo scale and `p_beats`), `intervals` (bootstrap over votes), `head_to_head`, `votes_from(judgments)`, `wilson`, `mcnemar`, `holm`. Pure Python. Replace the arena's and the evals' copies.

### Changed

- `tasks.write_json_atomic` is now `files.write_json_atomic` (the same import still works). It also fsyncs before the replace, writes non-ASCII characters as they are instead of `\u` escapes, and takes `indent=`.

## 0.2.4 (2026-11-23)

### Fixed

- `oslib.lower_priority(nice)` sets the nice value to `nice` (never lower than the current one) instead of adding it, so `lower_priority(19)` gives 19 from a process that starts below 0. An app that worked around it with its own `setpriority` can drop that.
- `pages.render.rasterise(pdf, dpi=page.dpi)` comes back exactly the scan's size: the page's points times `dpi / 72`, rounded. pdfium rounded up, so some sizes came back a pixel wider or taller. An app that padded or cropped the raster to the scan's size can drop that.

## 0.2.3 (2026-11-14)

## 0.2.2 (2026-11-14)

### Added

- `strata_python.contracts`: the shapes the apps' APIs share, as pydantic models to declare as a route's `response_model` (so `/api/openapi.json` describes them and a web app's types can be generated): `Health`, `SystemInfo` (with `Folder`, `ServiceStatus`), `ErrorBody`, `Task` with `TaskState` and `FINISHED`, `Progress`, `Page[T]` (cursor paging), `FileRef`, `Judgment`, and `utc(epoch)`. Times are aware datetimes, sent as ISO 8601.
- `strata_python.client.ServiceClient(base_url, app=...)`: the standard-library base for calling a strata service: `get`/`post`/`put`/`delete` returning parsed JSON, `Rejected` for a 4xx (`.status`, `.detail`, `.payload`) and `Unavailable` for an outage or a 5xx, reads retried with a doubling pause (POSTs never), `wait(path, done)` long-polling with `?wait=`, `health()` and `available()`, and `env_url("MYAPP_URL", default)` reading the URL on each call. `X-Strata-App` and the User-Agent name the calling app. `clients.models.Unavailable` is now a `client.Unavailable`.
- `web.add_error_handlers(app, {MyError: 423})`: the app's exceptions answered as `ErrorBody` responses (`{detail, payload}`); the defaults map `ValueError` to 400, `PermissionError` 403, `KeyError` and `FileNotFoundError` 404, `tasks.Conflict` 409, `client.Rejected` 502 and `client.Unavailable` 503. Delete the app's `guard()`.
- `web.add_system(app, version, commit=, folders=, services=, extra=)`: `GET /api/system` as a `SystemInfo` (version, commit, Python, platform, start time, each folder with its disk's free and total bytes, each service's health probed in parallel). Delete the app's own route.
- `base_app(..., commit=web.source_commit(__file__))`: `/api/health` answers `commit`, read from `.git` without running git (worktrees and packed refs included).
- `Settings.model()`: the settings as a pydantic model (`<App>Settings`), which `base_app` declares as the settings routes' response, so `/api/openapi.json` now names each setting and its type.
- `strata_python.tasks`: `next_state`, `backoff_s`, `RetryLater` and `PROGRAMMING_ERRORS` (retry rules: bugs fail at once, outside failures back off, progress resets the count); `report_progress` with `ProgressReporter` and `reporting` (throttled to one write a second, stage changes and the last step always written); `SingleFlight` and `Flight` (one in-process run per key, `Conflict` on a second start, cooperative `stopping`); `StatusFile` and `Detached` (a process outside the server's session, its state in an atomic JSON file that reads `died` when its pid is gone; the child finds the file in `STRATA_STATUS_FILE`; writes and merges hold `StatusFile.locked()` across processes, so none is lost); `Ticker` (a function every N seconds that survives its own errors and stops at once); `write_json_atomic`.
- `oslib.stdin_from_devnull()` (an empty stdin for the process and its tools; returns the old one) and `oslib.stdout_to_stderr()` (moves stdout for the process and the tools it starts, the Win32 handle too, and returns the old one). `oslib.start_supervised`, `watch_supervisor`, `terminate_own_group` and `kill_group`: listory's per-job process groups. A child started with a lifeline on its stdin ends its whole group when the parent dies; `kill_group` stops it and every tool it started. Replaces listory's `job_process`, `start_job`, `watch_supervisor`, `terminate_job_group` and `kill_job`.
- `strata_python.tasks.queue` (needs `[db]`): a durable job queue in the app's own database, SQLite or Postgres. `jobs_table(metadata)` for the app's models; `Queue(engine, table)` with `enqueue` (priority, `delay_s`, `dedupe`, `resources`, `timeout_s`, `domain`), `claim`, `heartbeat`, `report`, `finish`, `fail` (the `tasks.retry` rules; `on_fail(conn, job, error)` runs in the transaction that fails a job for good), `cancel`, `retry`, `get`, `page` (`Page[Task]`, newest first, cursor paging), `counts`, `recover` (jobs whose worker died are retried; each claim carries a token, so a slow worker whose job was claimed again cannot write over the new attempt), `prune`, and `step(handlers)` for tests; `Worker(queue, handlers, concurrency=)` runs them on threads with heartbeats, cooperative cancel and timeouts, and releases running jobs back to the queue on `stop()`. By default jobs run in a job process per worker thread (`tasks.child`), kept between jobs so a quick job costs well under a millisecond more than on a thread: cancel, timeout and `stop()` kill the job and the tools it started (the next job gets a new process), and jobs die with the server. Handlers must be module-level functions (checked when the `Worker` is made); `max_jobs=N` replaces a process after N jobs, `isolate=False` keeps handlers on threads, and `lower_priority=True` runs the processes at idle priority. Replaces an app's own queue and its job dicts that must survive a restart.
- `oslib.detached_kwargs()` (Popen arguments for a process outside this one's session or console) and `oslib.load_average()`.
- The `fake_models` fixture and `strata_python.testing.FakeModels`: a stand-in strata-models on a real loopback port with `STRATA_MODELS_URL` pointing at it, so an app's own `strata_python.clients.models` calls run in its tests without the service or a GPU. Script `fake_models.results[role]` (a reply or a function of the params; `MODELS_RESULTS` has one in the service's shape per role), `.fail(error, role=...)`, `.busy` (leases stay queued), `.down` (503s), and assert on `.jobs`, `.leases`, `.heartbeats`, `.released`. Delete the app's own stand-in.
- `strata_python.pages` and the `[pdf]` extra (ReportLab, pypdfium2, Pillow): a scanned page described as blocks, lines, styled spans and figures in scan pixels (`Page`, `Block`, `Line`, `Span`, `Figure`, JSON with `to_dict`/`from_dict`), drawn as a PDF with real, embedded fonts by `pages.render.render(page, fonts)`, and read back with `rasterise(pdf, page, dpi)` (greyscale pixels at the scan's size) and `read_text(pdf)`. A span takes a font matcher's per-word fit as it is (`x`, `baseline_y`, `size_pt`, `tracking_em`, `hscale`, `stroke_em`); small capitals are synthesised unless the face is a small-caps cut; the same input gives the same bytes. For apps that rebuild scanned books, and for scoring a rebuild against the scan with the very renderer that prints it.
- `strata_python.clients.models`: the strata-models client, standard library only, with the same functions as `strata_models_client` (`run`, `submit`, `wait`, `wait_job`, `faces`, `transcribe`, `ocr`, `speak`, `role_model`, `acquire`, `gpu_lease`, `Unavailable`, `JobFailed`), now typed, plus a shortcut for each of the other roles the service runs (`ask` for `vision-language`, `text` and the judges; `generate_image`, `embed`, `face_kind`, `denoise_audio`, `audio_quality`, `enhance_video`) and a result shape for every role (`OcrPage`, `Transcript`, `Faces`, `Speech`, `Answer`, `GeneratedImage`, `Embeddings`, `FaceKinds`, `CleanAudio`, `AudioQuality`, `EnhancedVideo`; `.from_json`, with everything the service sent in `.raw`). `ROLES` lists them. To move: replace `import strata_models_client as sm` with `from strata_python.clients import models as sm` and drop the client's path or git dependency.
- Typed settings: normalisers `number_between(lo, hi)`, `whole_between(lo, hi)`, `iso_date(allow_blank=True)` and `boolean`, and getters `get_int`, `get_float`, `get_bool`. Replace an app's own range and date normalisers and its `int(SETTINGS.get(...))` calls.
- `ListSetting(key, default=..., item=..., sep=os.pathsep, env=...)`: a list of strings, a JSON list in the file, split on `sep` in the environment, read with `get_list`. `all()`, `GET /api/settings` and `PUT /api/settings` carry it as a JSON list, and `set` shows and takes it joined. An app with a list of folders can now drop its own settings file handling.
- Settings stores: `Settings(..., store=...)` and `Settings.bind(store)` keep the values in any object with `load()` and `update(changes)`. On the first bind the JSON file's values are copied in once. `strata_python.db.settings` has the table every app shares (`settings_table(Base.metadata)`) and its `TableStore`, on SQLite and Postgres.
- `cli.add_doctor(..., checks=[...], hint="...")`: imports can be `(label, module)` pairs or `cli.Module(label, module, optional=True)`, and `cli.Check(label, fn)` rows (`fn` returns `(status, text)`; `ok`, `missing`, `slow` or `broken`) cover what an import cannot tell, with `cli.program("ffmpeg")` for a program on the PATH. Every app's rows line up the same. `cli.doctor(...)` runs the same thing directly. Replace an app's own `doctor` with these.
- `web.base_app(..., health=lambda: {...})` adds the app's own fields to `GET /api/health` after `ok` and `version`; it may set `ok` to false. Replace an app's own health route with it.
- `oslib.lower_priority(nice, io=True)` also lowers disk priority for batch jobs that read many large files: the idle I/O class on Linux (children inherit it), background mode on Windows, I/O throttling on macOS. Replace the app's own `ionice -c3 -p <pid>` helper with it.
- `strata-public-check` takes `[tool.strata-public-check] exclude = [...]` in pyproject.toml and `--exclude GLOB` to skip the built-in patterns in matching files (an sdist's copy matches too), and skips the built-in patterns on a line that says `strata-public-check: ignore`. Neither silences `STRATA_PUBLIC_DENY`.

### Changed

- `Settings.all()` is typed `dict[str, str | list[str]]`, since a `ListSetting` is a list. It is unchanged for an app with only `Setting`s, but its type checker may now ask it to narrow a value it passes on as a `str`.
- The documented way to declare an app's models base is now the class written out (`class Base(MappedAsDataclass, DeclarativeBase): metadata = MetaData(naming_convention=NAMING_CONVENTION)`, README step 8), because ty rejects `Base = make_base()` as a base class and fails the gate. `make_base()` still works and stays for code that needs a base at run time; an app that uses it for its models should switch.

### Fixed

- The `[pdf]` extra needs Pillow 13 (`pillow>=13,<14`): 12.x has eight published advisories, most of them in PDF parsing, and `uv audit` fails an app that locks it. Run `uv lock --upgrade-package pillow`.
- `strata-public-check` no longer reads three-part versions (`10.4.2` in package.json and package-lock.json) as private IPv4 addresses: only a whole four-part address counts. An app with a web front end can now run it in CI.
- The db pytest plugin no longer stops an app's tests from running when the old database package is installed too ("option names {'--pg'} already added"). It now switches on only for an app that uses `strata_python.db`: the db extra installed and a `[tool.strata-db]` table in pyproject.toml, or `strata_db = true` in `[tool.pytest.ini_options]` (`strata_db = false` turns it off). SQLAlchemy and Alembic brought in by another package no longer switch on its guard. Until it is on it adds no `--pg`; once on, `--pg` is ours unless another plugin has it, and `--strata-pg` always works. Drop the old database package once the app has moved to `strata_python.db`.

## 0.2.1 (2026-11-14)

### Added

- `strata_python.testing`: the test doubles every app copied into `tests/utils/fakes.py` (`FakeResponse`, `http_error`, `FakeUrlopen`, `FakePopen`, `FakeRun`, plus `Sleeper`), and CLI runners `run_cli(main, *args, check=True)` and `run_module(module, *args, src=..., check=True)` returning `CliResult(stdout, stderr, code)`. Delete the app's `fakes.py` and import from here.
- Plugin fixtures `fake_urlopen`, `fake_popen`, `fake_run` and `no_sleep`, so the app's conftest no longer defines them. `fake_popen` gives each test its own `.instances`. `FakeUrlopen.calls` entries are `Call` objects that still answer `call["url"]`.
- `strata_env = ["KEY=VALUE", ...]` in `[tool.pytest.ini_options]` sets the app's own variables for every test (`{env}` is the isolated folder), for what each app's `isolated_env` copy added.
- `strata-python[dev]`: ruff, pyright, ty, httpx and the pytest plugins at the versions `strata-check` is tested with. An app's dev group becomes `dev = ["strata-python[dev]"]`; delete those packages from it.
- `strata-python[db]` and `strata_python.db`: the shared-database code apps took from a git pin of the database package, now typed and released here. `connect`, `session`, `make_base` (the same naming convention, so existing revisions do not drift), `Project` from `[tool.strata-db]`, `upgrade`, `downgrade`, `drift`, `check_migrations`, `lint_revisions`, `stairway`, the live-database guard (`LiveDatabaseRefused`), scratch databases, a private throwaway Postgres for tests (now on Windows too), the `strata-db` command (`init`, `new-app`, `revision`, `migrate`, `check`, `current`; also `python -m strata_python.db`), the fixtures `db_engine`, `db_session`, `db_url`, `db_env`, `db_backend`, `db_project` with `--pg`, and the standard tests in `strata_python.db.testing`. The names are `STRATA_DB_*` (`URL`, `DATABASE`, `LIVE`, `TESTING`, `TEST`, `TEST_ADMIN_URL`, `ADMIN_URL`); throwaway databases are `strata_db_*`. To move: rename the app's table to `[tool.strata-db]`, import from `strata_python.db`, set `STRATA_DB_LIVE=1` and `STRATA_DB_DATABASE` in its service environment, and drop the git dependency (README, step 8).
- Tests under `tests/integration` get the `integration` marker automatically, and the marker is registered; delete the app's `pytest_collection_modifyitems`. Set `strata_auto_integration = false` to opt out.

### Changed

- The shared dependencies are capped below their next release that may break (`fastapi<1`, `uvicorn<1`, `pydantic<3`, `pytest<10`), so a breaking upstream release reaches the apps through a strata-python release, not on its own.
- `FakeRun.check_output` raises `CalledProcessError` when `.code` is set, as the real `check_output` does; the apps' copies returned the output.

## 0.2.0 (2026-11-14)

The first release on PyPI. Apps tracked a git commit before this.

### Changed

- **Install from PyPI.** Replace the `[tool.uv.sources] strata-python = { git = ... }` entry with the dependency `strata-python>=0.2,<0.3`, then run `uv lock`.

### Added

- `strata-public-check`: fails on email addresses, private IPv4 addresses, home-folder paths and the regexes in `STRATA_PUBLIC_DENY`, in a folder, an sdist or a wheel. Run it in a public app's CI.
- `Settings(..., prefix="MA")` names the environment variables an app already uses (from the pre-PyPI commits; listed here because no earlier release exists).
- The MIT licence.

## Before 0.2.0 (git commits only)

`oslib`, `settings`, `web`, `cli`, `http_server`, `live`, the pytest plugin (`isolated_env`, `no_network`, `http_server`, `live_app`) and `strata-check`, taken from python-app-template.
