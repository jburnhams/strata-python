# Development log

Why each change was made and which files it touched, newest day first. For what changed in each release, as an app sees it, read [CHANGELOG.md](CHANGELOG.md).

## 2027-01-02 (A draft sent twice is filed once)

**strata-agent retries a submission whose reply was lost, and the stores appended a second revision each time.**

- `src/strata_python/templates/store.py`: both `save_version`s (templates and overlays) return the run's newest revision when it already has the same content hash; a retired one is still refused.
- `tests/unit/test_templates_store.py`: a run's repeat adds no version; a revert (A, B, A) and a retried save on a retired template behave as a new save would; a retry after another author's save leaves that save latest.
- `tests/unit/test_templates_overlay.py`: a run's repeated overlay save returns the same revision.
- `CHANGELOG.md`: the line for apps.

## 2027-01-02 (A question about a place may keep its tiles in order)

**Flashtap asked which picture is on the right over shuffled tiles, so the tile on the right could be marked wrong; in order, the verifier refused it.**

- `src/strata_python/templates/verify.py`: the optional `answer_is_a_place(params)`; the slot bias hint names it.
- `tests/unit/test_templates.py`: the same unshuffled round with and without it.
- `CHANGELOG.md`.

## 2027-01-02 (Sorting starts with one number)

**A learner's first round should be the smallest way into its topic, and a sort could not be smaller than four numbers.**

- `src/strata_python/maths/classification.py`: `count` from 1; two or three numbers put one in a box.
- `tests/unit/test_maths_wave2.py`: one, two and three numbers, their groups and their wrong answers.
- `CHANGELOG.md`.

## 2027-01-01 (The shortest road is not always the middle one)

**Trying a picture map of three roads found the shortest between the other two every time, which is an answer with no road looked at.**

- `src/strata_python/maths/path_count.py`: a second map with all three roads on one side.
- `tests/unit/test_authoring_bounds.py`: the shortest road is the middle one in 30 to 70 of 100 maps.
- `CHANGELOG.md`: says that a stored seed of three roads may draw another map.

## 2027-01-01 (Two numbers in each box)

**A review of a sorting round found boxes that held one number: there is nothing to sort in that.**

- `src/strata_python/maths/classification.py`: the numbers drawn for each box start at two, or at all there are.
- `tests/unit/test_maths_wave2.py`, `CHANGELOG.md`.

## 2027-01-01 (A map of two roads can be saved)

**The first step of the shortest way is two roads, and the verifier refused it for having fewer than three answers.**

- `src/strata_python/maths/path_count.py`: **new** `PathCountGenerator.expected_cardinality`.
- `tests/unit/test_authoring_bounds.py`, `CHANGELOG.md`.

## 2027-01-01 (Naming a submission)

**strata-agent plan item 1.7: a run that stops between strata-models accepting its job and recording the id must find the
same job again.**

- `src/strata_python/clients/models.py`: `keys` and `key`.
- `src/strata_python/testing.py`: `FakeModels` keeps one job per app and name.
- `tests/unit/test_clients_models.py`, `CHANGELOG.md`.

## 2027-01-01 (Sorting primes and factors)

**Listing every factor or every prime is a first round that asks for everything at once; the owner wants a topic to start
with a choice. Sorting a few numbers into two boxes is that round.**

- `src/strata_python/maths/classification.py`: **new** predicates `prime` and `factor_of`.
- `tests/unit/test_maths_wave2.py`: both, and that each box gets a number.
- `CHANGELOG.md`.

## 2027-01-01 (A map for the shortest way)

**The owner found "which way is shortest?" drawn as three bare lines far too hard, and asked for a stylised map with a
plainly long and a plainly short road.**

- `src/strata_python/maths/path_count.py`: **new** `Walk`, `Scenery`, `Node.picture` and `_random_walk`; the generator's
  `walks`, `scenery`, `roads` and `want`. No road is a ruled line, and each is at least 1.4 times the next shorter.
- `tests/unit/test_authoring_bounds.py`: one plain answer, not always the same road, and nothing standing on a road.
- `src/strata_python/maths/roman_numerals.py`: "our numbers" for "decimal numbers", and a line for one value: a round
  review found the words too hard for who plays it. `tests/unit/test_authoring_bounds.py`: both.
- `CHANGELOG.md`.

## 2027-01-01 (Odd and even in one word)

**The owner asked for the buttons of an odd or even round to say just odd and even.**

- `src/strata_python/maths/classification.py`: `describe_predicate` and `describe_complement`.
- `tests/unit/test_authoring_bounds.py`: the new words.
- `CHANGELOG.md`.

## 2026-12-31 (Top-down `model3d.health` render views)

**`health.RENDER_VIEWS` used positive pitch (`+22°`), which looks up from underneath the model in `still.camera`.**
Aligned `RENDER_VIEWS` with `still.YAW` / `still.PITCH` (`-20°` pitch, looking down from above; front yaw `35° → 150°`,
back yaw `215° → 330°`, side yaw `125° → 60°`) so `check_render` matches `ModelViewer` and `still.camera`.

- `src/strata_python/model3d/health.py`: derive `RENDER_VIEWS` angles from `still.YAW` and `still.PITCH`.
- `tests/unit/test_model3d_health.py`: assert every view in `RENDER_VIEWS` has downward forward vector (`forward[1] < 0`).
- `CHANGELOG.md`: document both pitch and yaw changes under `## Unreleased`.

## 2026-12-30 (Shared `model3d.health` checks for unattended imports)

**Unattended bulk imports need deterministic geometry, texture, physics, and render checks in the shared library.**
Migrated Etch's GLB checks into `strata_python.model3d.health` and expanded them with non-finite/degenerate geometry,
stray-debris bounding checks, floor/centre placement, draw-call counts, UV/texture integrity and texel density,
`KHR_physics_rigid_bodies` validation (treating joint-constrained child bodies without colliders as valid), and
multi-angle render + visual LOD diff checks (`check_render`). Also restricted `inside_out` to active-scene meshes
(skipping sparse accessors) and passed `area_transform=placed.get(m)` in `detail._lighten_upto` to close both minor
review follow-ups from `#487`/`#163`.

- `src/strata_python/model3d/health.py` (**new**), `tests/unit/test_model3d_health.py` (**new**): shared checks and
  unit tests covering all geometry, winding, bloat, debris, placement, draw-call, texture, physics, LOD, and render
  checks.
- `src/strata_python/model3d/still.py`: optional `frame=(middle, radius)` parameter on `draw()` so `check_render()`
  frames full and lighter LODs identically.
- `src/strata_python/model3d/detail.py`, `tests/unit/test_model3d_simplify.py`: order-independent largest-area
  per-primitive `area_transform` pass-through and tightened anisotropic spy assertions.
- `CHANGELOG.md`: document `model3d.health` and the `detail.py` `area_transform` change under `## Unreleased`.

## 2026-12-30 (EtchClient.bundle and bounded post_bytes)

**Batch Etch asset loading for Python callers.** Asked to let every Strata app batch Etch calls through
`POST /api/v1/bundle` instead of issuing individual requests.

- `src/strata_python/client.py`: add `ServiceClient.post_bytes(..., idempotent=False, max_bytes=None)`, bounded
  chunked reads via `_read_bounded` (non-retryable on `max_bytes` overflow, bounded error-body reads), and map
  `http.client.IncompleteRead` to `Unavailable`.
- `src/strata_python/clients/etch.py`: add `picture_path`, `EtchClient.bundle` (deduping, 256-item chunking with
  per-chunk entry isolation, idempotent retry, caller order preserved), `EtchClient.pictures` (routing `/` and `#`
  names through `/api/v1/picture`), and module-level wrappers.
- `tests/unit/test_etch_client.py`: cover `post_bytes` retry opt-in, streaming/truncated/oversized bounded reads,
  error-body bounding, `#` names, cross-chunk overwrite protection, and bundle/picture helpers.
- `CHANGELOG.md`: record the new `EtchClient` and `ServiceClient` helpers under `## Unreleased`.

## 2026-12-30 (Thin-sheet simplification, zero-tri retry, and single-pass detail levels)

**Etch model `#6038` (locker) took 95.5 s cold and lost 70% of its back panel at `detail=medium`.** Four compounding
causes: welding merged opposing faces of thin sheet-metal panels into 4-triangle edges; `simplify_primitive` returned
raw unsimplified meshes (280,656 tris of 3 mm screws) on 0-triangle collapse; `detail.lighten` had no area guard and
rebuilt previous levels recursively with pure-Python `creased_normals`; and `looks/light` kept 204,828 raw screw tris
in the `light` preview.

- `src/strata_python/model3d/simplify.py`: split opposing faces in `weld_attributes` (exact max-axis-span suspect
  filter and full-cluster compatibility check), retry halved error on 0-triangle collapse when `not allow_drop and not
  prune`, add world-transformed `min_area_ratio` guard with shared `SIGNIFICANT = 0.005` and `mesh_scales(doc)`, and
  vectorize `creased_normals` with bounded row chunks for high-valence vertices.
- `src/strata_python/model3d/detail.py`: bump `VERSION = 5`, guard `medium` (`0.95`) and `low` (`0.90`) with
  `AREA_KEPT`, pack `_is_closed_welded` edges into `int64`, and replace recursive `lighten` with iterative
  `_lighten_upto` and public `lighten_all(data)`.
- `src/strata_python/model3d/looks/light.py`: bump `VERSION = 3`, collapse overbuilt (`> 128` tris) sub-grain specks
  below `simplify.SIGNIFICANT` of scene area.
- `tests/unit/test_model3d_simplify.py`, `tests/unit/test_model3d_detail.py`, `tests/unit/test_model3d_light.py`:
  regression tests for opposing sheets, unequal tessellation, cluster compatibility, anisotropic scale area, thin
  slats (guarded vs unguarded), zero-tri retry, sharp/high-valence normals, `lighten_all`, and dense sub-grain specks.
  `CHANGELOG.md`.

## 2026-12-30

**The taxonomy client reads the category tree.** Asked for so the asset library can be browsed by a hierarchy.

- `clients/taxonomy.py`, `clients/taxonomy_memory.py`: `categories()`, `CategoryBook`, `CategoryNode`.
- `clients/_taxonomy_types.py`, `tests/schemas/strata-taxonomy.openapi.json`: from the server's schema.
- `tests/unit/test_taxonomy_client.py`: the round trip. `README.md`, `CHANGELOG.md`.

## 2026-12-30 (Textures in the format asked for)

**`compress_textures` can convert, not only shrink.** Asked: Etch should keep every model's textures as WebP at a sensible
size, and serve whatever format is wanted. Until now a picture that would grow was left as it was, so WebP could not be
turned back into JPEG or PNG for a reader that has no WebP.

- `src/strata_python/model3d/normalize.py`: `convert`, `"png"`, and `_mime`. `_decode_image` reads a palette's
  transparency and a 16-bit grey properly: it matters now that the result may be the only copy kept.
- `src/strata_python/colours.py`: Etch's own tests found that a part painted from a WebP sheet could not be recoloured. The
  repainted copy is WebP too, without loss.
- `tests/unit/test_colours.py`; `tests/unit/test_model3d_normalize.py`: there and back in all three, twice being the same as once, the exact normal map,
  and the two kinds of PNG. `CHANGELOG.md`.

## 2026-12-30 (Boxes in an OpenUSD stage)

**`usd_to_glb` reads `Cube` prims.** strata-game writes Market World as OpenUSD out of boxes, and asked for it to be drawn.

- `src/strata_python/model3d/usd.py`: a box goes the way a mesh does, from eight corners and six sides with their own
  normals; `_display_colour_info`, a material for each `displayColor`; the purpose is the computed one. From review: a
  colour is read through its palette and from what it is in, kept exact and held to 0..1; a box marked left-handed still
  faces out; a box with a picture gets coordinates for it.
- `tests/unit/test_model3d_usd.py`: size, colour, and every side facing out, mirrored or left-handed too; a mesh's colour,
  and a material coming before it. `CHANGELOG.md`.

## 2026-12-29 (Game worlds in the taxonomy client)

**Every app can read a game world from strata-taxonomy and ask about it.** Asked: Market World as JSON-LD, kept in
strata-taxonomy and built by strata-game, which asks it questions such as directions.

- `src/strata_python/clients/taxonomy.py`: the five calls and their answers. `taxonomy_memory.py`: the same from memory; its
  answers are put in by the test, not worked out, so there is one place that works out a route. It refuses what the
  service's schema refuses (a revision below 1, an empty name, an unknown mode) with 422, in process as over HTTP.
- `src/strata_python/clients/_taxonomy_types.py`, `tests/schemas/strata-taxonomy.openapi.json`: from the new schema.
- `tests/unit/test_taxonomy_contract.py`: each call over real HTTP. `CHANGELOG.md`.

## 2026-12-29 (The agreed words for a town)

**The town and floor plan formats use the `world` glossary's names.** Asked: "use the new names", once the glossary was
agreed. The old names still work, because a major version would lock out every app on `<2` for a rename two apps see.

- `src/strata_python/model3d/town.py`, `floorplan.py`: the renames. `_TownModel` reads old field names in documents,
  constructors and `model_copy`; old attributes are properties and old classes are aliases. `place`, `node` and `patches`
  stay: each is the short form of its heading word inside a town. Etch's generator kind `street_prop` stays, as that is
  Etch's own identifier.
- `tests/unit/test_model3d_town.py`, `test_model3d_floorplan.py`: the new names, and that the old ones still load.
- `CHANGELOG.md`.

## 2026-12-29 (Turn the Day looks)

**Three looks for Turn the Day.** Asked: "add each look to etch but lets go with luminous". Existing `watercolour` is
untouched, so our softer storybook wash is added as `watercolour-wash`.

- **New** `src/strata_python/model3d/looks/data/{luminous,impressionist,watercolour-wash}.{json,wgsl}`; `CHANGELOG.md`
  (unreleased note); `AGENTS.md` (65 looks, not 62); `tests/unit/test_model3d_looks.py`.
- After review: `watercolour-wash.wgsl` (and `luminous.wgsl`) fall back to the centre texel when a sampling ring has zero
  coverage; `impressionist.wgsl` uses RGB colour distance instead of luminance so equal-luminance hue seams stay crisp;
  `luminous.json` clarifies that the off-model halo shows on grounded renders; the test compares silhouette pixels over one
  common ground and exercises the filters at `1024` pixels.

## 2026-12-29 (Phase W3: OpenUSD, normalization, placement, Milestone 1)

**Two-pass GLB normalization, OpenUSD adapters, placement contracts, and all 8 Milestone 1 interoperability tests.**
Market World (W3) needs portable OpenUSD scenes, browser-ready normalized GLBs, interchangeable placement backends, and
verified semantic/physical round-trips across `Z-up`, canonical RH `Y-up`, and `ignifx` LH `Y-up`.

- `pyproject.toml`: added optional `usd` extra (`usd-core>=25,<27`, `numpy>=2,<3`, `pillow>=13,<14`) and included it
  in `[dependency-groups].dev` (`usd-core==26.11`).
- **New** `src/strata_python/model3d/normalize.py` and `tests/unit/test_model3d_normalize.py`: Pass 1 material
  generalization (unlocking `detail.plain(doc) == True`) and Pass 2 texture compression/ORM collapse.
- **New** `src/strata_python/model3d/usd.py` and `tests/unit/test_model3d_usd.py`: lazy `pxr`, `Usd.TraverseInstanceProxies()`,
  `hollow_drawer_boxes`, `validate_stage`, `glb_to_usd`, `usd_to_glb`, `write_world_stage`, `slice_world_stage`.
  Smoke-tested against local CC BY 4.0 NVIDIA SimReady samples (fork: `6.1 MB` raw textures → `129 KB` GLB, `plain=True`,
  3 instances, `steel`; filing cabinet: `5.3 MB` raw `*_tile_*` textures → `1.35 MB` GLB, `plain=True`, 52 instances,
  10 joints extracted: 6 prismatic drawers + 4 revolute doors).
- **New** `src/strata_python/model3d/placement.py` and `tests/unit/test_model3d_placement.py`: pure stdlib + Pydantic
  placement-request contracts, `SceneSynthesizerAdapter`, `swap_cabinet`, `move_item`, and `evaluate_bddl`.
- **New** `tests/unit/test_world_milestone1.py`: all 8 Milestone 1 interoperability tests passing offline.

## 2026-12-28 (one grain per wood)

**Each drawn wood gets its own grain.** Asked: oak, pine, birch, walnut, plywood and cedar differed only by colour.

- `src/strata_python/model3d/textures.py`: **new** `_timber` and `_TIMBERS`, registered as six generators;
  `wood_grain` is unchanged.
- `tests/unit/test_model3d_textures.py`: **new** test that they differ in one colour and tile.

## 2026-12-28

**Unified floorplans and district chunking.** Market World (W2b) needs one floorplan source driving walls, window openings,
lintels, and door portals, plus sparse square chunks and per-part Etch material/colour refs on `TownDocument`.

- **New** `src/strata_python/model3d/floorplan.py` and `tests/unit/test_model3d_floorplan.py`: stdlib + Pydantic only so
  `strata-python[db]` apps can import without `[model3d]`/`numpy`.
- `src/strata_python/model3d/town.py` and `tests/unit/test_model3d_town.py`: added `AssetRef.part_colours`,
  `AssetRef.part_materials`, `DistrictChunk`, `TownDocument.chunks()`, and `TownDocument.slice_chunks()`.
- `CHANGELOG.md`: unreleased note.

## 2026-12-28

**Column subtraction.** An authoring agent could not practise written take-aways: only column addition existed.

- `src/strata_python/maths/column_addition.py`: `operation` param, `check_column_subtraction`, its round and samples.
- `src/strata_python/maths/__init__.py`: export the checker.
- `tests/unit/test_maths_families.py`: its tests.
- `CHANGELOG.md`: the release note.

## 2026-12-28

**The icing look.** Asked: "create and add the icing look to etch" (Cube Cakes).

- **New** `src/strata_python/model3d/looks/data/icing.json` and `icing.wgsl`, from the trial in learning-research `games/cube-cakes/icing/`; `CHANGELOG.md` (the line saying `model3d.looks` has `icing`); `AGENTS.md` (62 looks, not 61).
- After review: the soft light in `icing.wgsl` takes samples by what is covered, at the depth of what is seen (glass too, so `icing.json` reads `glass.1`), inside the frame; a test in `tests/unit/test_model3d_looks.py` holds that it spreads.

**Finer procedural textures.** Asked: "the procedural just looks very soft and low detail".

- `src/strata_python/model3d/textures.py`: new `_grid`, `_speckle`, `_wood` helpers; six generators rewritten around
  detail down to a few pixels.

**Path count reach rounds can't be read off the layout**

Asked: fix what round reviews find. The reach map cut every road between two columns, so one block could reach the flag and the other could not.

- `src/strata_python/maths/path_count.py`: `_random_reach` grows two tangled parts; no straight line, at any slope, parts the flag and its starts from the others, and neither the nearest nor the farthest pair is the answer.
- `tests/unit/test_mep_path_count.py`: covers it over 300 seeds.

## 2026-12-28

**A still draws surface relief.** Asked: "the procedural just looks very soft and low detail".

- `src/strata_python/model3d/still.py`: a material's normal map bends the light per pixel, on a frame found from each
  triangle's corners and texture coordinates; `VERSION` 3.
- `tests/unit/test_model3d_still.py`: a flat map changes nothing and a leaning one does.

**A still of metal shows a reflection.** Asked: steel's sample block reads as flat grey paint.

- `src/strata_python/model3d/still.py`: a studio with a bright sky and two strips of light, reflected per pixel by
  metals; a map of metal and roughness is taken as its mean; `VERSION` 2.
- `tests/unit/test_model3d_still.py`: metal shades across a face, and an unsaid `metallicFactor` stays plain.

**Painted models can be tinted.** Asked: recolour the hedge's leaves, whose shading is painted into vertex colours.

- `colours.py`: `Part.shaded` opts a material with vertex colours into recolouring; the default still refuses.
- `tests/unit/test_colours.py`: the tint keeps the vertex colours.

## 2026-12-28 (wasted and too-coarse triangles)

**Model generators should detect wasted triangles.** Asked for high-poly masters whose triangles are worth having.

- **new** `src/strata_python/model3d/waste.py`, `tests/unit/test_model3d_waste.py`: the check.
- `src/strata_python/model3d/detail.py`: the simplifier keeps faces of different shades apart; the levels were collapsing
  colour on flat sides (a correction to the vertex-colour support above, caught by the check before release).
- `src/strata_python/model3d/gltf.py`: a surface carries its normals.
- From review: `detail` keeps corners of two colours apart, takes only the corners a shape draws, measures areas as they are
  stretched where drawn, and never returns a copy whose shown scene is empty.

## 2026-12-28 (coarser levels of a model)

**`tiny` and `speck` levels.** Asked: even coarser levels in the simplifier, for a hedge's leaves and other things later.

- `src/strata_python/model3d/detail.py`: the two levels cluster the `low` shape on a grid, since manifold only moves a surface within its own thickness and leaves open ones alone. A shape with a quarter of the model's surface keeps half of it, by a finer grid if need be.
- `tests/unit/test_model3d_detail.py`, `CHANGELOG.md`.

## 2026-12-27 (grid mazes)

**Mazes any game can use.** Asked: build a maze game with shared code in the libraries; the carving and the ways through are not that game's alone.

- `src/strata_python/games/maze.py` (**new**): carving, open walls, shortest ways, a walker's turns, and design by annealing. A design holds its goal to a dead end as a rule, not a score.
- `src/strata_python/games/__init__.py`: the docstring names the maze module.
- `tests/unit/test_maze.py` (**new**): the above, including no-search designs and bad start cells.
- `AGENTS.md`: the layout line for `games/maze`.
- `CHANGELOG.md`: a line under Unreleased.

## 2026-12-27 (flat glass in the looks)

**Flat glass stays put.** Jonathan saw a framed picture's insides floating on Etch's review page: `lit.wgsl` bent everything behind glass by a fixed amount along the way the glass faced, which slides a flat pane's whole background.

- `src/strata_python/model3d/looks/data/lit.wgsl`: the bend is scaled by how curved the glass is at the point (`curve`), 0 on a flat face.
- `data/*.json`: the ten looks with `glass_bend` have a new `version`.
- `tests/unit/test_model3d_looks.py`: a flat pane leaves what is behind it where it is (**new**).

## 2026-12-27

**Leaner generated GLBs.** Asked: improve the generators so even full models carry no surplus data.

- `src/strata_python/model3d/builder.py`: `to_glb` welds alike vertices (`slim` already shares identical arrays).
- `tests/unit/test_model3d_builder.py`: a test.

## 2026-12-27

**Nothing in a model or a scene that cannot be seen.** Asked: fix the surplus where it is made, so that even `full` has none.
- **new** `src/strata_python/model3d/slim.py`: the last step of a generator. In one of our animals 622 of 810 animation tracks said a bone stays still, and the JSON to say so was 149 KB. Keys go when going evenly between those beside them is within a twelfth of a degree. A file whose arrays an extension names is given back untouched, since `slim` could not follow them. Points and triangles are never dropped. The animals go from 1,056 to 775 KB with this alone, and no point of any move is out by more than 0.15% of the animal's size. A second pass may drop a few more keys, each time by the same small error.
- `src/strata_python/model3d/looks/scene.py`: moves were always kept at 30 moments a second. `_fewer` finds the fewest that move nothing a bone holds by more than a third of a point of a picture 1,000 across. `Grid` says how finely each bone's numbers must be kept, from where they put a point in the scene: one step for all was wrong for a model in millimetres, or one far from its own middle (found in review of `light`).
- `src/strata_python/model3d/gltf.py`: `numbers` and `slerp` lose their underscore, for `slim`.
- `src/strata_python/model3d/builder.py`: its GLBs go through `slim`.
- **new** `tests/unit/test_model3d_slim.py`; `tests/unit/shapes3d.py`: `with_moves` and `turns`, shared by two test files.

**Medium detail for the web, full for the server.** Asked: 13 MB for a scene is too much to send a browser, so medium should be the default there.
- `src/strata_python/model3d/looks/light.py`: `DETAILS` and `detailed`, so every app means the same by a level's name. Fewer points alone took ten moving animals from 13.3 MB to 7 MB zipped, because the moves were most of what was left: a move is now kept at 15 moments a second at most, and numbers are rounded to what a picture 1,000 points across can show, which leaves noughts that zip away. No reader changes, since the numbers are the same kind in the same places. At `medium` those ten are 2.7 MB with every move.
- `tests/unit/test_model3d_light.py`: the levels, the moments of a move, a model in millimetres and far from its middle. README.md, CHANGELOG.md to match.

**A lighter copy of any scene.** Asked: a client could ask for less detail, and a very light version could show at once while the rest loads. `model3d.detail` refuses skins and skeletons, so none of the animals had one.
- **new** `src/strata_python/model3d/looks/light.py`: made from the finished scene, so every model has one and nothing is posed or smoothed twice. Points joined within a cell of a grid become one. A piece that would fold flat (a whisker, an eyelid) is tried again at half the grain, up to five times: keeping such pieces whole left a scene of ten small animals at half its size, and halving takes it from 232,000 triangles to 15,000. Ten animals with their moves are 13.3 MB zipped, and 0.6 MB lighter and standing still; one is 1.4 MB and 0.36 MB. Drawn 130 across, the two are hard to tell apart.
- **new** `tests/unit/test_model3d_light.py`; README.md, CHANGELOG.md, AGENTS.md to match.

**All the looks in one file.** Asked: everything starts from data, and the server makes from it what each consumer can use at once. A browser showing 61 looks asked for 124 files.
- `src/strata_python/model3d/looks/__init__.py`: `bundle()`, the files as they are, name to text. Not each look's finished shader: many share the same WGSL, and the numbers must stay apart for a page that changes them.
- `tests/unit/test_model3d_looks.py`, README.md, CHANGELOG.md to match.

**A scene's moves are worked out about ten times sooner.** The first visit to a scene in Etch waited 42 to 65 seconds, much of it `Glb.bones` walking the nodes once a moment, 30 moments a second for every move.
- `src/strata_python/model3d/gltf.py`: `_sample`, `_slerp` and `_matrix` take every moment at once, so `bones` walks the nodes once. `posed` uses the same code with one moment, so the two cannot come to disagree. A hundred moves of ten animals: 4.5 s before, 0.4 s now, and no number differs by more than 1e-15.
- `tests/unit/test_model3d_export.py`: many moments at once are each moment alone and where `posed` has them, for each way of going between keys.

**Wide-colour photos came out dull.** Every reader dropped the colour profile without converting, so a Display P3 or Adobe RGB picture showed its raw numbers as sRGB. Asked: fix it in the shared reader so it applies everywhere.
- `src/strata_python/images.py`: `to_srgb`, used by `open_upright` (opt out with `srgb=False`), `thumbnail`, `crop`, `jpeg_bytes`, `webp_bytes`. "Is it sRGB" is told by converting a grid of colours, not by the profile's name: phones and editors write many names for sRGB.
- Only a wide-colour file's cache keys change, so apps do not rebuild their whole thumbnail store. The price is a header read when a cached picture is asked for, remembered per file version.
- `tests/unit/test_images_colour.py` (new), with profiles made in the test so no picture or vendor profile is in the repository. CHANGELOG.md, README.md to match.

## 2026-12-27 (moves in every look)

**A model plays its moves in any look.** The looks could only draw a model caught in one moment, so a live view stood still.
- **new** `looks/data/move.wgsl`: a compute step poses the points before a look draws, so no look had to change and none knows. Bones in every look's own vertex shader would have been 61 changes and a rule for each new one.
- `looks/scene.py`: the bones are worked out here 30 times a second and stored, not as glTF's curves, so a server and a browser do not read them in two ways; between two moments both mix the matrices. Four bones a point, as live viewers keep. A move is framed as the thing stands, or one that walks off would shrink it.
- `looks/draw.py`: `move`. `gltf.py`: `held` and `bones`; `_scene` and `posed` split up so they share the reading.
- `tests/unit/shapes3d.py`: a box with bones. `test_model3d_gltf.py`, `test_model3d_looks.py`: mixed through its bones a point is where `posed` has it, and a move is drawn as the posed model is.

## 2026-12-27 (realistic and flat as looks)

**The last two looks of strata-react's viewer, as data.** The owner wants every look to be data from a server, drawn the same in WebGPU and here. `ModelViewer` had two with no counterpart.
- **new** `looks/data/realistic.json`, `realistic.wgsl`: the lamp hangs in the room, not before the eye as in the other lit looks, since a ground shadow that swung round as the camera moved would look wrong. The ground is worked out in the last pass (where the eye's ray meets the lowest point of the scene), so the programs needed no change. The room is a formula, not a picture: nothing to load, and the same on every machine.
- **new** `looks/data/flat.json`, `flat.wgsl`: the vertex shader lays the rays side by side, so the camera is the one every look has.
- `tests/unit/test_model3d_looks.py`: the shadow's side, no ground from below, one colour for every side, no perspective.
- `AGENTS.md`: the count.

## 2026-12-26 (25 more looks)

**59 looks.** The owner asked for lots to be found and brought in. These were made with the first 34 and split off, because a pull request of over 100 files is not reviewed.
- `src/strata_python/model3d/looks/data/`: **new** looks from `shaders` 5.2.1 (MIT; `LICENCES.txt`). That package builds its WGSL as it runs, so they were taken from what it handed a browser, with its numbers put back as named constants.
- The ones that move the picture move its outline too, so they can be cut out.
- After the review: `colour-fringes`, `glitch` and `ribbed-glass` see red and blue to either side of green, and are now there wherever any of the three is (green's outline cut the fringe off); a line of `contour-lines` that is half there is no longer darker too. Every number of every look was changed in turn to see whether the picture changed: `engraving`'s `center_`, `heat-camera`'s `speed_` and `ribbed-glass`'s two wave numbers did nothing and are gone. The rest that seem to do nothing wait on another number (a blur's `falloff_` on its `dispersion_`) or on glass in the scene.
- `src/strata_python/model3d/looks/__init__.py`: the collections "Glass" and "Made of".
- `tests/unit/test_model3d_looks.py`: outlines that move with the picture, soft edges that are not dark, fringes that are not cut off, the lamp straight overhead. `tests/unit/test_queue.py`: a worker whose claim fails logs it and claims again.
- Checked against the browser program: with one graphics driver under both, all 59 came out the same over three scenes to within 1 level of 255.
- `lit.wgsl`: the shadow map had no way across it with the lamp straight overhead (found in the review of strata-react 699, whose copy of the file has the same line).
- `tasks/queue.py`: a worker thread outlives a failed claim. Found while Etch drew looks on a busy machine: SQLite was locked too long once, and that thread was gone.
- `CHANGELOG.md`: the first 34 looks are in 1.6.8, not 1.6.7 as it said; a merge had put them under the release before.

## 2026-12-26 (looks as data)

**The same look on a server and in a browser, from the same files.** The owner liked the lamplit look in strata-react's viewer and asked whether a look could be data that both sides run, then for many more looks and a large render on request.
- **new** `src/strata_python/model3d/looks/`: `data/` (the looks), `__init__.py` (reads them), `scene.py` (models to arrays), `draw.py` (runs them on wgpu). Blender cannot run WGSL, so a look's still is drawn without it; `painted` stays for pictures with traced light.
- Why arrays and not the GLB: two readers would smooth, pose and place a model in two ways, and the pictures would differ before a look was run.
- The brought-in looks are from `@luma.gl/effects` 9.4.2 and `pixi-filters` 6.1.5 (both MIT; `data/LICENCES.txt`), translated by a script. Their sizes are in points of a picture 900 high, so a large render is the same picture, only finer.
- Checked against the browser program: with one graphics driver under both, all 34 looks came out the same to within 1 level of 255. With different drivers a few points on edges differ.
- `src/strata_python/model3d/gltf.py`: `Surface.material`.
- `pyproject.toml`: the `looks` extra (wgpu, BSD). `ci.yml`, `pypi-publish.yml`: Mesa's software Vulkan driver, so the tests draw for real. **new** `tests/unit/test_model3d_looks.py`.
- From review: a skin's own alpha now counts for BLEND, and is ignored for OPAQUE. A BLEND part is drawn as glass only if it is clear somewhere in the part of the skin it uses (what mixes in at its edge included), because many packs mark everything BLEND. Shadows have the skin's holes. Glass is measured by its cover at its edges, so it no longer shows in front of what hides it. Blurs keep their soft edge when cut out, and are not dark there; the bent looks bend their outline (they had black patches; found while fixing the blurs). Drawings on paper show the scene's ground round them. Crosshatch is as dark at any size. A fan of thousands of triangles no longer needs gigabytes, and where a thing stands no longer changes its smoothing. `load` gives each caller its own copy of a look.
- `tests/unit/test_oslib.py`: the file lock test times the wait from when the second process says it has started. On a slow Windows runner Python's own start took a quarter of a second of the 0.6, and a lock that worked failed the test.

## 2026-12-26 (materials for parts of a colour atlas)

**A material for a whole model.** Asked: models with no parts should still take a material.
- `src/strata_python/materials.py`: `with_material`, one material over every primitive, corner colours dropped.
- `tests/unit/test_materials.py`, CHANGELOG.md, README.md to match.

**Try splitting atlas-painted models so a part can take a material.** The sofas colour their cushions and body from one shared texture, so neither could be leather or wood.
- `src/strata_python/materials.py`: a swatch part's triangles (by where their middle is painted from) get their own primitive; vertices are shared, only corner lists are appended. Corrects the module docstring and README, which said such parts were refused.
- `tests/unit/test_materials.py`, `README.md`.

## 2026-12-26

**"Just to the left of" for nearest-only questions.** A round review found that "Who is on the left of Dee?" was marked wrong for a learner who tapped everyone on the left.
- `src/strata_python/maths/position_ordinal.py`: the prompt says "just" when only the nearest counts.
- `tests/unit/test_position_ordinal_words.py`: **new**.

## 2026-12-26 (the lamplit look)

**A look that makes any model fit a painted game scene.** The owner liked a hand-painted backdrop made for a game and asked for a named style that draws any of Etch's objects to match its palette and lighting.
- **new** `src/strata_python/model3d/painted_render.py`: Blender's part. Lamp and moon lights fixed to the camera, brush dabs looked up by the resting position (so they stay on a moving limb), facets joined and smoothed, and three pictures a shot: lit, normals, distances.
- **new** `src/strata_python/model3d/painted.py`: paints over those with a Kuwahara filter, the room's colours, ink lines and a brushed moonlit edge. OpenCV does the filtering; it is the `vision` extra's already, so `model3d` did not grow.
- An image model painting over each render looked good too, but gave a different thing every time, which neither a library nor the frames of a move can use.
- From review: things that share one mesh each get a copy before their brush marks are written, since the second would have failed the drawing; a Blender test draws two. `draw` also takes `fit`, shots to leave room for, so a character's moves can be drawn in separate runs and still line up.
- **new** `tests/unit/test_model3d_painted.py`; `pyproject.toml` leaves the Blender script out of coverage, as it does `blender_render.py`.
- A model with moves was drawn "at rest" in the first moment of its first move, where Blender's importer leaves it. Its rest is now read from a copy without the moves. Found by laying the picture beside strata-react's viewer.
- `painted.layers`: the normals Blender already drew are kept, and a fourth pass numbers each face by the bone it follows most, one sample a pixel so that two numbers are never averaged.

## 2026-12-26 (materials for parts)

**Another material for a model's part.** The first piece of the materials library: the glTF work, before Etch stores any material.
- **new** `src/strata_python/materials.py`, `tests/unit/test_materials.py`.
- `src/strata_python/colours.py`: `read_glb` (was private).
- `src/strata_python/clients/taxonomy.py`: `materials`, `plausible_materials`; `tests/unit/test_taxonomy_client.py`.
- `README.md`.

## 2026-12-26

**Fixes from reviews of the first MEP rounds.** Asked to fix in the generators what model reviews of the rounds found.
- `src/strata_python/maths/equation_from_picture.py`: a take-away is drawn as one set; `example` subtracts what is crossed out.
- `src/strata_python/maths/comparison_count.py`: `direction` in the stimulus.

## 2026-12-26 (usual colours)

**The client for what may be repainted.** So Etch can propose paintable parts from taxonomy's facts.
- `src/strata_python/clients/taxonomy.py`: `Colouring`, `colouring()`, `WorldFacts.usual_colours` (without it `set_world` would clear the fact).
- `tests/unit/test_taxonomy_client.py`.

## 2026-12-26

**Review fix for texture swatches (PR 388).** strata-agent found the shared-picture guard only read base colour.
- `src/strata_python/colours.py`: a repaint is refused when any other texture slot, extensions included, reads the picture.
- `tests/unit/test_colours.py`: a test for each kind of slot.

**Recolour patches of a model's texture.** The pack models are painted from one atlas, so a tint could not reach them; each colour is its own patch of it.

- `src/strata_python/colours.py`: `Part.swatches`, patch repainting and the new texture appended to the binary chunk.
- `tests/unit/test_colours.py`, `README.md`, `CHANGELOG.md`.

## 2026-12-26 (transparent SVG background stripping and RGBA PNG rendering)

**`svg`: `strip_svg_background` and transparent `render_svg_to_png`** (`feat/svg-transparent-png`). Asked: support transparent PNG sprites and SVG UI images without opaque white backgrounds or full-canvas `<rect>` backdrops.

- **new** `src/strata_python/svg/bg.py`: stdlib-only `strip_svg_background(svg)` removing a leading `data-bg="1"` or unstroked, unrounded full-viewport `<rect>`.
- `src/strata_python/svg/__init__.py`, `src/strata_python/svg/render.py`: exported `strip_svg_background`; added `background=None | "transparent"` (RGBA output) and `strip_background=True` to `render_svg_to_png` while preserving default opaque white RGB output.
- `tests/unit/test_svg.py`, `CHANGELOG.md`: unit tests covering background stripping rules, opaque default, transparent RGBA rendering, and resize.

## 2026-12-25

**`versus`: racing on pairwise votes**
Asked: the stills arena should choose pairs as it goes and reach a conclusion as soon as possible; `search.race` needs machine scores per item.

- **new** `src/strata_python/versus.py`: anytime-valid elimination (mixture likelihood ratios), "no difference" from confidence sequences, pair order with the leader favoured, picture choice over scenes.
- **new** `tests/unit/test_versus.py`.
- "Same" answers are left out of elimination and count toward "no difference" through a betting test, which sees that they do not vary.
- Simulated, 4 candidates, alpha 0.05: equal candidates never got a winner, and one was put out in 2 to 4 % of runs, with or without a side lean; one preferred 70 % of the time wins in a median 262 votes (684 with a uniform draw over all pairs; 464 against 1206 with 40 % "same"), 80 % in 103 (290), 60 % in about 1100, and only 3 in 4 within 1500.

## 2026-12-25 (customisable colours)

**Parts an asset lets a caller colour** (`claude/project-thread-5t0w79`). Asked: elements that can be recoloured within set colours or ranges, requested by name or value, with a useful error otherwise. Shared so Etch and threedee read requests alike; Repainting a texture atlas (the KayKit packs) is not done yet.

- **new** `src/strata_python/colours.py`: the part declaration, resolving, filtering and SVG and GLB repainting (OKLCh, on `film_looks`).
- **new** `tests/unit/test_colours.py`.
- `README.md`, `CHANGELOG.md`: what an app can now do.

## 2026-12-25 (3D drawing and detail levels move here)

**Stills, SVG, detail levels and Blender rendering** (`claude/project-thread-fjdgd7`). Asked: merge strata-threedee into strata-etch, with 3D code common, and render a model from a camera as SVG.

- **new** `src/strata_python/model3d/still.py` (threedee's `thumbs.py`, plus `vector`), `detail.py`, `realistic.py` and `blender_render.py`; `realistic.draw` now takes the Python to run instead of reading an environment variable.
- `pyproject.toml`, `uv.lock`: manifold3d 4 in the `model3d` extra; the Blender script is outside coverage.
- **new** `tests/unit/test_model3d_still.py`, `test_model3d_detail.py`, `test_model3d_realistic.py`; `README.md`, `AGENTS.md`: follow.

## 2026-12-25 (the newest approved asset answers)

**Newest wins a tie** (`claude/newest-asset`). Asked: where several approved pictures match a concept or request, use the most recent.

- `src/strata_python/assets/store.py`: the last tie-breaker of `AssetLibrary.best` is the newest row. A preferred asset, an asked look and tags still come first.
- `tests/unit/test_assets.py`, `CHANGELOG.md`: follow.

## 2026-12-25

**strata-taxonomy reads requests.** Asked: it should own the understanding of a request and each app the asset.

- `clients/taxonomy.py`, `clients/taxonomy_memory.py`: `understand`, `places`, `name_table`.
- `assets/referenced.py`: names from the served table, phrases asked of the service, `nearest`.
- `tests/unit/test_referenced.py`, `tests/unit/test_taxonomy_client.py`, `CHANGELOG.md`, `README.md`.

## 2026-12-25 (what a picture shows, in the Etch client)

**Apps can read what a picture shows** (`claude/project-thread-iesqfr`). Asked: let apps use the facts strata-etch now records, first for colour questions in Flashtap.

- `src/strata_python/clients/etch.py`: `PictureMeta.shows`, `concept_id`, `source_ref`, `tags`; `source_meta`. The new fields follow `raw`, so building a `PictureMeta` by position still works.
- `tests/unit/test_etch_client.py`: the fields, an older server without them, and an unknown source.
- `README.md`, `CHANGELOG.md`: named.

## 2026-12-25

**Sounds in the Quake 2 export.** Asked: make sounds available with 3D assets' animations.

- **new** `src/strata_python/model3d/sound.py`; `model3d/quake2.py`, `model3d/export.py`: the `sounds` option. **new** `tests/unit/test_model3d_sound.py`. `CHANGELOG.md`.

## 2026-12-25

**Maths generators: what template authoring asked for.** Asked: check that authoring feedback reached the generators, and add parameters templates can control.

- `maths/grid_work.py`, `measurement_conversion.py`, `missing_equation.py`, `interactions.py`: new bounds on drawn questions.
- `maths/chance_lists.py`, `classification.py`, `branching_arrows.py`, `fraction_shading.py`: the faults authoring recorded.
- **new** `tests/unit/test_authoring_bounds.py`.

## 2026-12-25 (streaming and a folder browser)

**Streaming and a folder browser.** Asked: a page over a shared folder with download, upload but no change or delete, viewing of many formats, and Tubes-like lower-bitrate streaming of large 4K video, in common code.

- **new** `src/strata_python/streaming.py`: the ladder, VOD playlists, on-demand ffmpeg segments with a bounded cache; the HLS output and filter pieces tubes shares.
- **new** `src/strata_python/browse.py`: `add_browser`.
- `src/strata_python/hwenc.py`: NVENC on Linux.
- **new** `tests/unit/test_streaming.py`, `tests/unit/test_browse.py`; `tests/unit/test_hwenc.py` follows.

## 2026-12-25 (what a scene may be asked)

**A question is asked only when the learner can work out the answer** (`claude/project-thread-iesqfr`). Asked: the one test scene of strata-taxonomy's master plan (step W2): a child, a brown table and a blue table with a broken leg that is later mended, with the right questions asked and the impossible ones refused.

- **New** `src/strata_python/scene_questions.py`: facts from a scene and from what is told, each with one answer or a reason. What is not known is refused, never read as false. An app's own picture hides the node's colour and state, so what it shows is recorded beside it.
- **New** `tests/unit/test_scene_questions.py`: that scene, with its WordNet meanings from taxonomies.
- `README.md`, `AGENTS.md`, `CHANGELOG.md`: the module named.
- `.github/workflows/extended.yml`: installs ffmpeg on macOS. The runner no longer has it and nothing installed it, so that job has failed on main too.

## 2026-12-25 (3D model export)

**3D models written out for other programs, Quake 2 first** (`claude/project-thread-gglwsd`). Asked: threedee should export Quake 2 models for players and monsters, as part of general export with the common code here.

- **New** `src/strata_python/model3d/`: `gltf.py` is strata-threedee's GLB reader (as of its PR 11), moved here and given `clips` and `posed`; `bake.py`, `animation.py`, `md2.py`, `anorms.py`, `pcx.py`, `quake2.py`, `obj.py`, `export.py`. The MD2 and PCX code is written from the formats' descriptions; nothing is taken from the GPL engine but the normal table, which is part of the file format.
- **New** `src/strata_python/model3d/__init__.py`: what the package holds and how to call it.
- **New** `tests/unit/test_model3d_gltf.py` (threedee's), `test_model3d_export.py` (the formats), `shapes3d.py` (a small glTF box). `pyproject.toml`, `uv.lock`: the `model3d` extra.
- `README.md` (a "3D models" section), `AGENTS.md` (the layout line), `CHANGELOG.md` (what apps get).

## 2026-12-25 (pools of authored questions)

**A step can draw from a list of authored questions** (`claude/maths-question-pools`). Asked: authored modes took one fixed question, which the verifier refused as too little variety (`DIST_LOW_VARIETY`), so a template could not vary across plays.

- **New** `src/strata_python/templates/pool.py`: `PooledParams` (`one_of`), `drawn`, `pool_entries`. A list of param objects rather than a list-typed `spec`, so one mechanism serves nested questions, flat params and params that go together (manipulatives' `spec` and `witness`). Not named `pool`, which an app's own generator already uses.
- `src/strata_python/maths/*.py`: every `ParamsModel` subclasses `PooledParams`; every `generate` starts with `drawn`. Without a pool nothing is taken from the rng, so old seeds build the same rounds, and `one_of` is left out of dumps, so keys are unchanged.
- `src/strata_python/templates/verify.py`: for a pool the variety counted is distinct questions, not answers; every entry is swept on its own; wording and picture references are checked over all entries.
- **New** `tests/unit/test_templates_pool.py`. `templates/__init__.py`, `README.md`, `AGENTS.md`, `CHANGELOG.md`.

## 2026-12-24 (words held in strata-taxonomy)

**An asset library whose words are strata-taxonomy's** (`claude/referenced-library`). Asked: Etch and threedee should keep only a reference to each thing, since the taxonomy owns the words.

- **New** `src/strata_python/assets/referenced.py`, `clients/taxonomy_memory.py`, `tests/unit/test_referenced.py`. `assets/store.py`: `name_of`, `variants_of` and `same` hooks. `clients/taxonomy.py`: the concept calls. Review fixes: one thread refreshes the words while the others use the copy; merged ids tested.

## 2026-12-24 (what a library is missing)

**One way to compare a wanted list with what an app has** (`claude/project-thread-iesqfr`). Asked: strata-taxonomy should offer a list of key concepts for pictures, which each app reads to check it has them.

- `src/strata_python/clients/taxonomy.py`: `missing`, here so the picture and model libraries cannot disagree about what counts as having something. `tests/unit/test_taxonomy_client.py`, `README.md`, `CHANGELOG.md`.

## 2026-12-24

**Geography helpers for browsing location history.** Asked for shared code under a places app.

- **New** `src/strata_python/geo.py`, `tests/unit/test_geo.py`; lines in `AGENTS.md`, `README.md`, `CHANGELOG.md`.

## 2026-12-24 (Python 3.13)

**The minimum Python is 3.13.** Asked: raise it, now that CI runs one version.

- `pyproject.toml`, `uv.lock`, `tests/conftest.py`: `requires-python`, classifiers, ruff and pyright targets.
- `ruff` then moved the generics to the `class C[T]` / `def f[T]` form across `src/`.

## 2026-12-24 (a client for strata-taxonomy)

**One client for the word lists, so no app writes its own** (`claude/project-thread-iesqfr`). Asked: get the word lists in, so the picture library, the model library and the teaching app can switch to them.

- **new** `src/strata_python/clients/taxonomy.py`, `tests/unit/test_taxonomy_client.py`. `Found.meaning` is None when a word has several meanings and none is settled as the usual one, because a guess would join two different things.
- `README.md`, `AGENTS.md`, `CHANGELOG.md`: the new module.

## 2026-12-24 (one asset library)

**What strata-etch and strata-threedee both do with a library of assets** (`claude/project-thread-g4qog6`). Asked: can the two share code for browsing and searching, now that strata-taxonomy will own the concepts.

- **new** `src/strata_python/assets/names.py`, `assets/store.py`: Etch's rules for a name, a variant, a search and a decision, over tables the app declares from shared columns. The look (Etch) and the pack (threedee) stay the app's own, passed as `slot`, `first` and `then`.
- Differs from Etch in one way: tags that were asked for no longer count against an asset when the best one is chosen.
- **new** `tests/unit/test_assets.py`: SQLite and Postgres.
- `AGENTS.md`: the layout. `CHANGELOG.md`.
- Not here yet: loading the taxonomy's names, merging and renaming concepts. Etch and threedee both run on this, each with columns of its own on an asset and a decision; every name in Etch's catalogue gives the same picture as before.

## 2026-12-24 (rounds that vary)

**Authoring could not build a ladder of steps on several maths generators.** Each took a fixed question, which never varies, or a free draw with no size.
- `src/strata_python/maths/interactions.py`, `own_sort.py`, `spoken_answer.py`: bounds on the draw.
- `tests/unit/test_mep_variety.py` (**new**), `CHANGELOG.md`.

## 2026-12-24: one CI job per PR

- A PR waits for one Linux job in `ci.yml`, with parallel steps, because jobs queued for a runner far longer than they ran.

## 2026-12-24 (rubric marker rules)

**`rubric_marker`: the deterministic needs still missing** (`claude/rubric-rules`). Asked: build what the MEP rubric-marker spec still lists that needs no judge, leaving what `value_entry` takes.

- `rubric.py`: new constraint kinds, `×`/`÷`, `sign` slots and slot `choices`, `open_rows`, `solution`, `exact` mode. `_constraint_kind` now checks each kind's own modifier keys.
- `maths/rubric_marker.py`: examples for exact answers and authored solutions; leak check covers `forms` and `solution`.
- **new** `tests/unit/test_mep_rubric_rules.py`.
- Corrections to the spec's proposals: typed sets, values and sums by value are `value_entry`, so no `list` or `value` mode here; `not` replaces a separate `not_multiple`; the `then` follow-up is an `open_rows` `members` set, which never says how many answers there are.
- Review fixes, each with a test: `difference` modifiers checked at load; `encodes` reads letters without case; `not` needs every slot its rule reads; `example_rows` solves `one_rule` before `extremes` and picks rows that differ for `varied`; `rounded` to a stated place may give 0; wrongly typed `roman` and `not` are refused.
- Not built: judged answers (rules and reasons in words, choice with reason, own stories and statements), drawings, table and shape figures, filled-square cell picking (y2/revision/p030/q02), estimate rules (estimate-entry).

## 2026-12-24 (detail round wrong answers)

**Detail rounds offered true sentences as wrong answers.** Found judging authoring rejections.
- `src/strata_python/lessons.py`: `detail_item` draws wrong tiles from contrasts only.
- `tests/unit/test_lessons.py`, `CHANGELOG.md`: test and entry.

## 2026-12-24 (placing a picture by reference)

**A drawing can place a library picture without a model reading its SVG**
Asked: a scene should be able to add an animal Etch already has.

- `svg/drawing.py`: the `picture` shape and `Drawing.pictures`, rendered as a nested `<svg>`.
- **new** `tests/unit/test_svg_picture.py`. `AGENTS.md`: the layout line.

## 2026-12-24

**`diagram_entry`: typed answers placed in the gaps of a drawing** (`claude/mep-diagram`). Asked: build the MEP diagram-entry component spec (tables, shapes on drawings, factor trees and the rest filled in place).

- **new** `maths/diagram_entry.py`: table, scene and tree layouts, answer types, links, marks, drawn arrows, generator. Not built: the spec's `segments` task (bar cut into parts, places on a road) and rectangles drawn to size.
- `maths/__init__.py`, `maths/feedback.py`: register; highlight the wrong boxes.
- **new** `tests/unit/test_mep_diagram_entry.py`; `test_maths_families.py`, `test_maths_wave2.py`: 59 generators. README, AGENTS.md: count.

**`ruler`: measure, draw several lines, mark points** (`claude/mep-ruler`). Asked: build the ruler spec's needs still missing after 1.0.30.

- **new** `maths/_ruler_measure.py`: figure, measure, box, drawn-line and mark models with their judging; a small expression language so converted values follow the pupil's own accepted reading. The straightness, joining and coverage rules moved here from `maths/ruler.py`.
- `maths/ruler.py`: tasks `measure` and `mark`, `draw` lines, authored `prompt`, `perimeter` side subsets; keys leave defaults out. `maths/feedback.py`: the new reasons.
- **new** `tests/unit/test_mep_ruler_authored.py`.
- One `measure` task covers the spec's groups A to E (printed lines, shape sides, scales, curves, bent routes) instead of widening `perimeter`: every box is a sum over hidden lengths.
- Not built: loci, the draggable fraction strip, the still ruler question (`value_entry` can ask it), drawing a rectangle plan or cover copy, choosing a route on a map, end-to-end marking of sides on a line.

**Composer: listed lines and more `times` sentences** (`claude/composer`). Asked: build the "Still missing" needs of the equation-composer and times-divide-composer specs that mark deterministically.

- **new** `maths/_stated_composer.py`: lines listed as tiles, so decimals, units, signed numbers and letters need no parser.
- `maths/_times_composer.py`: the options listed in the changelog; `equations.py`: `parse_line(largest=)`, and `x` is a letter when it is among the letters.
- `maths/equation_from_picture.py`: the `stated` param. **new** `tests/unit/test_mep_composer_stated.py`.
- Left for later: fraction and decimal arithmetic, unit conversion, a line tied to another line's numbers (bound variables, checks of the pupil's own quotient), own-rule tables, three-factor regrouping, picture and word answers.

**`grid_work`: the rest of the MEP grid-and-shapes spec that can be marked exactly** (`claude/grid-and-shapes`). Asked: build the spec's "Still missing" needs.

- `maths/grid_work.py`: number grids, product rules, turns, colour, typed moves, labelled squares, boxes and choices, the nested tasks. It now sets `lean_key`, so an older release still marks the questions it knew.
- **new** `maths/_grid_lattice.py` (exact geometry, isometric lattices as slanted axes), `maths/_grid_draw.py` (`draw`), `maths/_grid_marks.py` (`split`, `plot`, `lines`, `shade`, `terms`).
- `maths/value_entry.py`: `Art.figure`, so reading a drawn figure is ordinary value entry, not a second input system.
- **new** `tests/unit/test_mep_grid_tasks.py`.
- Review fixes: `perimeter_is` needs `area`; `right_angles: 0` counts for holed shapes; cuts are tested between every meeting; loci include half dots; `congruent` names the odd part, not the others.
- Choices where the spec was open: loci count only grid points exactly at the distance; a shaded share is allowed 8% of the share itself; a "within outline" tolerance of 3%; a distorted grid's copy is compared in grid indices, so no vertex map is needed.

**`pen_canvas`: the deterministic needs left after 1.0.30** (`claude/mep-pen`). Asked: build the "still missing" list of the pen-canvas component spec; 117 records.

- `pen_canvas.py`: six new tasks, new rules on `select`, `join`, `place`, `trace`, `colour`, `shapes`, `linesum`, new inks, hidden hit areas, `solve` for all of them.
- Old behaviour unchanged: the finer shape reading is used only when a five or six sided or general four sided shape is asked for; pen over a printed line counts only with `penLines`.
- Left: recognising a named drawing (needs a model judge), closed shapes read from printed plus drawn lines, crossed-out marks, typed follow-up boxes, choosing among one's own numbers, the longest of one's own lines.
- **new** `tests/unit/test_pen_canvas_needs.py`. Tolerances are first guesses, to be tuned on recorded strokes.
- After review: None counts on `axis`, `sign`, `relative` and `relate` places; `copy` dots match ink column by column; the 120-character label limit is tested.

**`value_entry`: typed answers marked by what they are worth** (`claude/value-entry`). Asked: build the MEP value-entry component spec; `rubric_marker` matches phrases anywhere in the words, so wrong answers passed.

- **new** `maths/value_entry.py`: params, judging, relations, open lists, stimulus, generator; **new** `maths/_value_parse.py`: whole-field reading with `Fraction`.
- `maths/__init__.py`, `maths/feedback.py`: registered.
- **new** `tests/unit/test_mep_value_entry.py`; `test_maths_families.py`, `test_maths_wave2.py`: 58 generators. README, AGENTS.md: count.
- Read into the spec where it was brief: ranges are open and `tolerance` closed; `table_of` means every value is in that times table; `as_percent_of_unit` needs the % sign; a relation's cells are marked `free`.
- Review fixes (CodeRabbit), each with a test: a later compound piece keeps its own minus; one "hundred" per group; comma hint only on numeric fields, with its own words for thousands commas; a chip `£` goes after the minus; every form check applies to typed quantities (`_value_parse.Quantity.numbers`); example answers satisfy all ranges, negative and fractional expressions and distinct pairs; `number_words` range and printed pairs checked at load; the generated tenths task asks for a decimal; `expected_cardinality` of 1 for an authored spec; only a field's own kind of answer counts as done for "no number". Also: places after a minus are all taken away.
- Review follow-ups: a tolerance alone also gets a decimal example, and a narrow range is searched to as many places as a field can hold.
- Not built: accepting any true written statement (l077/a01 b). No kind takes a sentence.

## 2026-12-24 (dependency age)

**Third-party releases wait 48 hours before we take them** (branch `claude/project-thread-h713dv`)
Asked: drop the ask-first rule for version updates, and hold third-party releases for 48 hours, enforced in code.

- `.github/dependabot.yml`, `AGENTS.md`, `pyproject.toml`, `uv.lock`: uv `exclude-newer`, npm `min-release-age` and Dependabot `cooldown` where the repo uses them, and the written rule updated to match.

## 2026-12-24 (strata-agent client)

**A client for strata-agent** (branch `claude/project-thread-iesqfr`)
Asked: strata-taxonomy starts strata-agent jobs that check terms against its MCP tools; "strata-python should have a
client, if not add one". strata-etch had its own transport for the drawing routes, and nothing covered plain runs.

- **new** `src/strata_python/clients/agent.py`: `AgentClient` over `/api/runs`, on `ServiceClient` like the others. `wait` polls, since strata-agent has no `?wait=`.
- **new** `tests/unit/test_agent_client.py`: against a stand-in service on loopback.
- `README.md`, `AGENTS.md`: the new client. Etch's drawing routes are not covered: they are Etch's own contract.

## 2026-12-23 (macOS CI runs apart)

**macOS CI runs in its own workflow, so nothing waits for it**
Asked: still see real macOS failures, without waiting for runners that are slow to start.

- **new** `.github/workflows/macos.yml`: the macOS jobs, moved as they were.
- The other workflows no longer have macOS in their matrices.

## 2026-12-23 Spoken turns verify (`claude/spoken-variety`)

An app could not register `spoken_answer`: the verifier wants three distinct answers across seeds, and authored
turns always give one. The generator now says so with `expected_cardinality`, the hook fold_lines and
comparison_signs already use, rather than the verifier special-casing it.

## 2026-12-23

**`reasoning_effort` on the chat client**: strata-agent wants a different thinking effort on free and paid review models.
- `clients/models.py`: `chat` sends it as `reasoning_effort`, `chat_submit` as the job's `effort`.
- `tests/unit/test_clients_models.py`: both.

**Marks for the globe, sound mixer and daylight boards.** The last learning-research science and geography games without components. New `geography.py` with `waters.json` (Natural Earth marine areas, public domain, thinned), new `sound_desk.py`, `science.py` daylight section, new `tests/unit/test_globe_sound_daylight.py`, AGENTS.md layout, CHANGELOG.

**One-kind counting and easier random comparison questions**
Asked: an easy "how many boats?" mode for Reception. Random "count" only totalled every group.
- `src/strata_python/maths/comparison_count.py`: new generator params; defaults keep the rng sequence.
- `tests/unit/test_mep_comparison_count.py`: covers them.

## 2026-12-23 (late review findings on the composer)

**Two findings that arrived after the merge.**
- `equations.py`, `maths/_equation_composer.py`, **new** `tests/unit/test_composer_late.py`.
- Two more from PRs 307 and later: `pen_canvas.py` (`_numbering` takes the known symbols' numbers out of the bank before searching) and `maths/_equation_composer.py` (`_picture` widens the viewBox to fit a long row); tests in `tests/unit/test_composer_late.py`.

## 2026-12-23 (spoken turns)

**Build the MEP `spoken-answer` spec without a new speech model.**
- **new** `maths/spoken_answer.py`: turns over `rubric.mark`, private and class rules, the `Verdict` from closed turns only, transcription through strata-models' `transcribe-fast` role. Private turns are stimulated as adult confirmation because a strata-models job keeps its result.
- `maths/__init__.py`, `maths/feedback.py`: registered; per-turn feedback.
- **new** `tests/unit/test_mep_spoken_answer.py`; generator counts in `tests/unit/test_maths_families.py`, `test_maths_wave2.py`; README and AGENTS; `CHANGELOG.md`: the release note.
- Review of PR 316: the turn, not the response, says how it may be answered; only checked turns make a part correct; a class is confirmed by an adult; spoken numbers that cannot be read whole are `unsure`; constraint turns are never chosen; the confidence and retry rules are `rubric.heard_clearly` and `may_ask_again`; **new** tests in `tests/unit/test_mep_spoken_answer.py`.
- Not done: the 150 records are not authored into turns.

## 2026-12-23

**Marking for four science boards.** Asked to build more specced components from learning-research; the CIMT MEP specs belong to another thread, so these come from `museum_evidence_desk` and `nature_museum_dispatch`. They are school models (no resistance or brightness; a food web effect counts routes, not populations).
- **`src/strata_python/science.py` (new)**, **`tests/unit/test_science.py` (new)**, `CHANGELOG.md`, `AGENTS.md` (layout).

## 2026-12-23 (gaps left in merged MEP work)

**Close the mixed-scene, composer and loose-sentence gaps found against the MEP specs.**
- `maths/_mixed_scene.py`: `art` and `doing`; `mixed_picture` now returns the picture and the object id behind each node; **new** `picked`, `DOINGS`.
- `maths/_picture_family.py`: **new** `drawn` hook so a drawing can add to the key. `maths/comparison_count.py`, `maths/feedback.py`: mixed-scene feedback. `scene.py`: object props `art`, `doing`.
- `maths/_equation_composer.py`: group count up to 60. `maths/_times_composer.py`: loose sets take division and remainders (spec `y2/lesson/l082/a03`); the other ten records listed under "Needed by particular records" were already accepted.
- `tests/unit/test_mep_mixed_scene.py`; **new** `tests/unit/test_mep_composer_gaps.py`.
- Review of PR 315: `doing` limited to 20 characters; hints respect `mark` and no longer ask for taps already made; the loose example (`_loose_pool`) takes each line's form and identity from the checker, keeps to `forms` and slot templates, and covers the smallest totals.

## 2026-12-23 (review of the new-spec marking)

**Review findings on the pull request fixed.** Each has a test in **new** `tests/unit/test_mep_review_314.py`.
- `pen_canvas.py` groups: coins go to the nearest loop across exchange tasks and must be beside it (and no placing or picking task shares the sheet); printed loops are checked for their ink mix and may not enclose other things; a mix of inks needs every group the sheet allows; loops are not read as colouring without a colouring task, nor because a frame surrounds them; the solver colours before it groups.
- `maths/`: palm history survives an erase (`_marks.py`); symmetry axes, small grids and offered inks; times composer search budget, derived letters, brackets and gaps; product-puzzle domains, refusals and what the stimulus shows; number-line alternative orders; cut, edge, ruler, tile, chance and feedback slips.
- `mirror_fold` keys leave out defaults, so an older release can still mark the older tasks.
- CHANGELOG.md: entries that had landed under the 1.0.25 heading are back under Unreleased (a release was cut on main while the branch was open).
- Not changed: a template authored with the new forms cannot be rebuilt by an older release; that is what adding a form means, and an app keeps a marker at least as new as its authoring.

## 2026-12-22 (review of the games and clock work)

**Review findings on the pull request fixed.**
- `building.py`: rods are paired one-to-one with goal slots (close slots no longer collide); a log missing its oldest events is refused. `games/guess.py`: marks are capped so a game can always be finished.
- `maths/calendar_days.py`: Monday-first whatever `calendar.setfirstweekday` says; a `year` that disagrees with the date is refused; a month view with no mark says its `month` (the board still has to read it).
- `maths/path_count.py`: a `sum-route` route may not pass through a goal; repeated starts count once; the `exits` example no longer relies on a budgeted search.
- `maths/manipulatives.py`: a box called "answer" is not a leak. `templates/verify.py`: device-date rounds cannot be published.
- Calendar, number-line and path keys leave out defaults, so an older release can still mark them.
- **new** `tests/unit/test_mep_review_312.py`; `test_mep_guess_routes_build.py`: the exits assertion checks the key, not the text.
- Correction: drawing the guess secret apart from the game's seed does not hide it from someone who holds the round's seed.

## 2026-12-22 (ruler, draw and cut, arrange pieces, symmetry)

**Server marking for MEP `ruler`, `draw-and-cut`, `arrange-pieces` and `symmetry-design`.**
- **new** `src/strata_python/maths/ruler.py`, `draw_cut.py`, `arrange_pieces.py`: three families; each refuses a question whose own example does not pass, and nothing searches for an arrangement (authors give a `witness` where one cannot be worked out).
- **new** `maths/_symmetry.py`; `maths/mirror_fold.py`: the `axes`, `design`, `piece` and coloured `half` tasks. The old `half`, `dots` and `strip` paths are unchanged.
- **new** `maths/_geometry.py`, `_marks.py` (the canvas log with extra events; palm and noise rules stay `pen_canvas.replay`'s), `_parts.py`.
- `maths/manipulatives.py`: `matchstick_board` takes `moves` (the `moves` rule already allowed 2). `maths/__init__.py`, `maths/feedback.py`.
- **new** `tests/unit/test_mep_geometry.py`; `test_maths_families.py`, `test_maths_wave2.py`: 48 generators.
- Not here: snapping, rulers, turning handles and other board behaviour (strata-react); cutting non-convex shapes; authored items, rabbit art and copy-master sizes (app content).

## 2026-12-22 (lists, loops, puzzles and sentences)

**Server marking for MEP `chance-and-lists`, `ring-groups`, `sort-by-own-rule`, `other-interactions`, `product-puzzles`, `times-divide-composer` and the Year 2 addendum of `number-line-drawing`.**
- **new** `maths/chance_lists.py`, `own_sort.py`, `interactions.py`, `product_puzzles.py`, `_times_composer.py`; `maths/__init__.py` registers the eight new generators; `maths/feedback.py`: their sentences.
- `pen_canvas.py`: the `group` task. On a sheet that is also coloured, a stroke that stays by one thing is colouring and the rest are loops, so scribbles are not read as rings.
- `equations.py`: `parse_line`, `canon`, `value_of`; the older `parse` and `parse_statement` are untouched. `maths/equation_from_picture.py`: the `times` param, beside `compose`.
- Letter rules and tables live in the composer, not in `rule_rewrite`, because both are the same relation check.
- `maths/number_line_marking.py`: long lines, `snap`, `given`, `ask="landings"`.
- **new** tests `tests/unit/test_mep_ring_groups.py`, `test_mep_number_line_long.py`, `test_mep_lists.py`, `test_mep_product_puzzles.py`, `test_mep_times_composer.py`; `test_maths_families.py`: the generator count.
- Choices the specs left open: a sort that leaves a third box empty needs `empty_box` on the rule; marble rows are `same`, `different`, `mixed`; a heard count has to send the sound times; a rule's `domain` gives the free variables' ranges and its `printed` forms are what does not count; product-puzzle `every` covers p080/q02.
- Not here: board behaviour (strata-react), authored records and art.

## 2026-12-22 (games, routes, building)

**Server marking for MEP `board-games`, `routes-and-mazes` and `stick-and-build`.**
- **new** `src/strata_python/games/guess.py`; `maths/game_engine.py`: `guess` params, rounds and checks. A module beside `engine.py`, which is all cards, dice and counters. A generated round's secret is drawn into the key, because the browser is sent the seed.
- `src/strata_python/maths/path_count.py`: `exits`, `min_routes`, `background`, `draw_roads`, `colours`; `maths/feedback.py`: the `exits` message.
- **new** `src/strata_python/building.py`; `maths/manipulatives.py`: the `rods` and `cubes` variants. `count` and `copy` send the drawing as polygons, not heights.
- **new** `tests/unit/test_mep_guess_routes_build.py` (also enumerates the printed stick-move answers); `tests/unit/test_mep_path_count.py`: an empty `sum-route` is now `no_route`, as the spec says of blank answers.
- Not here: authored maps, mazes and Reception game bindings (app content), the tally puzzles that need their page image, and the board behaviour (strata-react).

## 2026-12-22

**Number-line drawing, settable clock and calendar ops.** Asked: build server-side marking for the MEP specs `number-line-drawing` and `clock-and-calendar`.
- `src/strata_python/maths/number_line_marking.py`: jump chains, `ask`, `pictures`, arcs on `join-line`, `join-pairs`, `steps`; `maths/feedback.py`: their messages.
- `src/strata_python/rubric.py`: the `uses` constraint, because a relation alone accepts 1+7=8 for a picture of 2 and 6.
- **new** `src/strata_python/clock.py`, `tests/unit/test_mep_clock.py`; `maths/manipulatives.py`: `variant="clock"`, so no new family.
- `src/strata_python/maths/calendar_days.py`: `weekday_of`, `weekday_count`, `today`, `today="device"` with `device_date`.
- `tests/unit/test_mep_number_line_marking.py`, `tests/unit/test_mep_calendar_days.py`; AGENTS.md, README.md.
- The clock spec contradicts itself: 12:45 for a target of 9:00 is `invalid_value` in worked example 1 and `hands_swapped` in the acceptance checks. It is `hands_swapped`; other off-step minutes are `invalid_value`. A board that snaps the long hand to 12 can never send it.

**Captures accept pen recordings.** Jonathan asked for pen recordings to be saved and checked.

- `src/strata_python/captures/store.py`: `ink` may be a `strata.ink` recording, validated by `ink_recording.InkRecording`.
- `tests/unit/test_captures_store.py`: a recording is kept, a broken one refused.

## 2026-12-22 (equation building)

**Growing patterns (MEP `growing-patterns`).**
- **new** `src/strata_python/maths/growing_pattern.py`, `tests/unit/test_mep_growing_pattern.py`; `maths/__init__.py`, the generator counts. A generator of its own, where the spec said modes of `pattern_continue`, so the repeating-unit one is unchanged.

**Tables and combinations (MEP `tables-and-combinations`).**
- **new** `src/strata_python/maths/combinations.py`, `tests/unit/test_mep_combinations.py`; `maths/rule_rewrite.py` (`own_columns`, `ask_k`, 24 columns); `maths/__init__.py`, the generator counts.

**Mirror and fold (MEP `mirror-and-fold`).**
- **new** `src/strata_python/maths/mirror_fold.py`, `tests/unit/test_mep_mirror_fold.py`; `maths/__init__.py`, the generator counts.

**Grid work (MEP `grid-and-shapes`).**
- **new** `src/strata_python/maths/grid_work.py`, `tests/unit/test_mep_grid_work.py`.
- `maths/shape_attributes.py`: the triangle figure and outside originals; `maths/__init__.py`, the generator counts.

**Handwriting marking.** Jonathan asked for the remaining MEP specs, and to use what strata-pen added for handwriting.
- `src/strata_python/pen_canvas.py`: `copyrow`, `write`, `shapes`, `place.relative`, sign templates, a `read` event. Copied cells are marked by a new direction-aware distance: the old shape measure passed a mirrored 2 and a 5 for a 3. It has only been tried on generated wobbles, not children's strokes; the threshold is `cell_shape`.
- **new** `tests/unit/test_pen_canvas_writing.py`.
- Differs from the spec: writing is read by the player (strata-pen's reader, in strata-react), not a strata-models vision role; signs cannot be read, so number sentences are `done`.

**Review fixes on the three MEP gap specs.** CodeRabbit's findings on #307.
- `maths/_equation_composer.py`: number range checks, facts sheets need an instruction, requirements cannot exceed the lines, identical panels each count, mirrored spellings tried against templates, one set of shown sides per panel, rows without columns drawn in their rows, empty sheets draw.
- `equations.py`: a mixed chain and its mirror are one statement. `maths/_mixed_scene.py`: facing is left or right (default right), rows scale together, a clumped scatter is refused.
- `pen_canvas.py`: typed numbers and kept choices are not stamps, unranked arrows are wrong, symbol keys cannot collide, the number bank is kept while searching; one task of choices and no shared line-sum nodes per sheet.
- strata-agent's findings: numbers from 70 up are spelled, free-text values make safe group ids, a free layout without places is refused, `mark: false` draws nothing tappable, a reversed inked arrow reports its direction.
- Tests in the three `test_mep_*` files.

**MEP gap spec `equation-composer`.**
- **new** `src/strata_python/maths/_equation_composer.py`: params, marking, an example answer and the stimulus.
- `src/strata_python/maths/equation_from_picture.py`: `compose` beside `item`.
- `src/strata_python/equations.py`: `parse_statement` for any relation, chains and expressions; `parse` is unchanged.
- **new** `tests/unit/test_mep_equation_composer.py`: each table record's printed answer passes.
- Differs from the spec: a picture may hold 60 things (not 40), for three heights of 13, 15 and 20.

## 2026-12-22 (mixed scenes)

**MEP gap spec `mixed-scene`, as a mode of `comparison_count`.** It stops the groups doing the sorting for the pupil.
- **new** `src/strata_python/maths/_mixed_scene.py`: groups from objects; the picture, laid out by `scene` with small kinds kept out of one clump.
- `src/strata_python/maths/comparison_count.py`: the new params and stimulus; stated groups are unchanged.
- **new** `tests/unit/test_mep_mixed_scene.py`.

## 2026-12-22 (joining cards)

**MEP gap spec `link-cards`.**
- `src/strata_python/pen_canvas.py`: the join modes and `linesum`; the two-sided join is judged as before.
- `src/strata_python/maths/pen_canvas.py`: new keys checked for leaks.
- **new** `tests/unit/test_mep_link_cards.py`.

## 2026-12-22 (colouring by rule)

**MEP gap spec `colour-rules`.** 33 book questions have a rule, not one picture, as their answer.
- `src/strata_python/pen_canvas.py`: the rules, relations, ink checks and `select.count` above, with `solve` for each. Single-rule rounds judge as before.
- `src/strata_python/maths/pen_canvas.py`: the new rule fields are checked for leaking into a stimulus.
- **new** `tests/unit/test_mep_colour_rules.py`.

## 2026-12-22 (MEP gap fixes: review, and the merge with `ink`'s removal)

**Asked to merge main and address the review of the gap fixes.** Main deleted `strata_python.ink` and added `pen_canvas.Tolerances`.
- `pen_canvas.py`: this branch's per-task `share`, `pad` and `outside` fields are gone; the same tuning is `tolerances` (`fill_share`, `select_pad`, `join_pad`, `route_outside`). Neither was released from here. `tests/unit/test_mep_gestures.py` follows.
- `rubric_drawing.py`: ring finding moved here (it imported `ink`), scaled by the drawing's own extent; sampling and the mirror search are bounded.
- `maths/{measure_compare,path_count,comparison_count,inequality_set,arrow_diagram,pattern_continue,feedback,word_problem_story,part_whole}.py`, `manipulatives.py`, `games/rules.py`, `rubric.py`: one fix per review point; see the changelog.
- `tests/unit/test_mep_review_302.py` (**new**); older path, game, feedback and gap tests updated.

## 2026-12-22 (audit of five MEP component specs)

**Asked to audit calendar-days, comparison-count, position-ordinal, inequality-set and equation-from-picture against their specs and fix every gap.** The boards are in strata-react; here are the data they need and the rules that were missing.
- `maths/calendar_days.py`: weekend question, `walk` for the wheel feedback, February judged by the year drawn.
- `maths/comparison_count.py`: 20% rule enforced, `same` length usually has an answer, `where`/`target`/`choose` in the stimulus.
- `maths/position_ordinal.py`: names only when used, stated `ask` in the stimulus, the six speeds of the spec.
- `maths/inequality_set.py`, `maths/equation_from_picture.py`: `item_feedback`; ovals and pots scenes; chain take-away; open pictures draw three different kinds.
- `templates/{model,runtime,api}.py`: `ItemFeedback`, `ItemVerdict`, optional `item_statuses`/`item_messages` on a check (left out when a generator has none).
- `tests/unit/test_mep_feedback_channel.py` (**new**).

## 2026-12-22 (MEP specs: feedback and gesture gaps)

**Audited five MEP component specs against the build and closed the server side of the gaps.** The boards' gestures and motion are in strata-react.
- `src/strata_python/maths/feedback.py` (**new**), `maths/__init__.py`: `maths_feedback`; values of an answer are never sent, only statuses.
- `maths/measure_compare.py`: draw-taller item. `maths/path_count.py`: blank grids, wider height ratios, traced-route counts for authored questions only, because the generated prompt asks for the shortest way. `maths/number_line_marking.py`: line lengths.
- `pen_canvas.py`: tolerances are task parameters (merged with main into `pen_canvas.Tolerances`, see the `ink` entry). Tuning them needs recorded strokes, which this repo never holds.
- `tests/unit/test_mep_gestures.py` (**new**): tolerances with shaky strokes, and the above.

## 2026-12-22 (MEP specs audit: picture-scene, manipulatives, coin-model, part-whole, pattern-continue)

**Asked to audit the first build against the specs and fix the gaps.** It had skipped clauses, among them tap-to-colour, feedback wording for two families, open columns, and the generate() rules.
- `src/strata_python/manipulatives.py`: `Zone.paint`, `Zone.dot_strip`, `feedback`.
- `src/strata_python/maths/manipulatives.py`: `share` into two or three boxes.
- `src/strata_python/maths/pattern_continue.py`: `feedback`; generator varies one attribute, two or objects as the spec says.
- `src/strata_python/maths/part_whole.py`: `Row.names`, open `whole`.
- `src/strata_python/maths/coin_model.py`: `move`/`left` totals 8 to 20.
- **new** `tests/unit/test_mep_gaps_c.py`.

## 2026-12-22 (MEP specs: clauses the first build skipped)

**Audited game-engine, rubric-marker, word-problem-story, sequence-rule and rule-selection-extension clause by clause against the code and filled the gaps.** The animations and gestures are in strata-react; what the server must tell the board for them is here.
- `src/strata_python/games/engine.py`, `games/rules.py`: `recount`, `walks`, `authored`, pen or touch and time from the action, the turn-limit rule.
- `src/strata_python/rubric.py`, `rubric_drawing.py` (**new**), `maths/rubric_marker.py`: drawings, ages, fewest and most, first letters, two more families, picture choices, the answer after a second try, the judge eval.
- `src/strata_python/maths/word_problem_story.py`: `act_out`; sharing with a rule now has several answers (it had one, against the spec). `maths/arrow_diagram.py`: `machine`.
- `tests/unit/test_mep_{rubric,story}_gaps.py` (**new**), `test_mep_game_engine.py`, `CHANGELOG.md`, `AGENTS.md`.

## 2026-12-22 (tracing and colouring in)

**Recordings and a colouring score.** Asked for: tracing and colouring-in exercises that score how closely a line follows a shape and how well colour stays inside, with every raw sample kept.
- **new** `src/strata_python/ink_recording.py`, `tests/unit/test_ink_recording.py`: the `strata.ink` format strata-react records.
- `src/strata_python/pen_canvas.py`: `ShadeTask` (coverage and inside), `line_width`, the trace `offset` fact. `ColourTask` judges which ink a shape got, not how tidily, so it was left as it is.
- `tests/unit/test_mep_pen_canvas.py`: the new behaviour.
- `AGENTS.md`: the new module.

## 2026-12-22 (`ink` removed)

**`pen_canvas` takes tolerances, and what else `ink` had.** Asked for: "improve it to allow variable tolerances, and add any other features it lacks". The defaults mark as before.
- `src/strata_python/pen_canvas.py`: `Tolerances` on the sheet and on each task (unset fields inherit, so a stored round reads back the same); direction and overlap for merging; `ring_join`; `overpaint`; `PlaceTask.also`; `TaskResult.score`. The noise and palm filters are sheet-only because they act before any task sees the strokes.
- `tests/unit/test_mep_pen_canvas.py`: one test per new behaviour.
- Not carried over: `ink`'s colour names for any hex value, as `PenCanvas` sends ink names.

**Deleted `strata_python.ink`, a day after adding it.** `pen_canvas` arrived with the MEP work and reads the same strokes; its only app moved over. The owner chose to delete it in an ordinary release rather than deprecate it, although removals normally wait for a new first version number: nothing else found by code search imports it.
- `src/strata_python/ink.py`, `tests/unit/test_ink.py`: deleted.
- `AGENTS.md`, `maths/pen_canvas.py`: no longer name it.

## 2026-12-22 (audit: an unfixed Pillow advisory)

**Releases were blocked by GHSA-rr9w-vmjp-9cg9 (Pillow 13.0.0, `ImageMath` integer crash), which has no fixed version.** The owner chose to ignore this one advisory until a fix ships. No code here uses `ImageMath`.
- `.github/workflows/ci.yml`: the `audit` job passes `--ignore-until-fixed` for that id.

## 2026-12-22 (MEP component specs: twenty families)

**Built the top twenty components of the CIMT MEP build specs (private research repo), with the reusable engines here and the boards in strata-react.** The specs are the design; where one was ambiguous or too big, the module says what it does and the pull request lists what is left out. No book text or art is copied.
- `src/strata_python/{scene,pen_canvas,equations,manipulatives,rubric}.py` and `games/` (**new**): the shared pure engines.
- `src/strata_python/maths/` (**new** modules): one generator per family, `arrow_diagram` and `rule_rewrite` both from the rule-selection spec, and `_picture_family.py` shared by four.
- `maths/__init__.py`: registered (41 generators). `tests/unit/test_mep_*.py` (**new**), `test_maths_families.py`, `test_maths_wave2.py`.
- `AGENTS.md`, `README.md`, `CHANGELOG.md`: listed.
- Review fixes (PR 298): the MEP engines and generators refuse unanswerable or ambiguous authored params, checkers stop marking drafts and incomplete input as wrong, and `templates/{model,verify}.py` gained `SampleResponses.neutral` for open and unscored samples. Tests in `tests/unit/test_mep_*.py` and `test_mep_review_fixes.py` (**new**).

## 2026-12-21 (reading pen strokes on a worksheet)

**Added `strata_python.ink`.** Asked for: a pen canvas whose strokes become countable things (tally marks, closed shapes, filled regions, joins), hit-tested against printed objects and scored per part with per-part tolerances.
- `src/strata_python/ink.py` (**new**): the stroke and sheet models, `marks`, `closed_shapes`, `ringed`, `joins`, `coverage`, `score`. Marking is bounded because it reads what a browser sends: points per response, samples compared in `marks` (only strokes in the part's place), cell checks per object in `coverage` (an error when spent, never a part-read), and joins compared as pairs, not joined-up names (both from review).
- `tests/unit/test_ink.py` (**new**): deliberately wobbly lines, near misses, oversized input, hyphenated ids.
- `CHANGELOG.md`, `AGENTS.md`: the new module.

## 2026-12-21 (WIP-capped, easiest-first `trial` canary lifecycle)

**Extended `strata_python.templates` with the five-state `trial` canary lifecycle, pure policy helpers, store transitions, API endpoints, and export/import preservation.** Lets learning apps canary spotless revisions behind a WIP cap without taking already-live revisions offline or blocking routine updates on manual clicks. `trial_meta` is stored as JSON text in a nullable `Text` column to match `review_summary`, `spec`, `meta`, and `payload` across SQLite and Postgres.
- `src/strata_python/templates/model.py`: added `"trial"` to `STATUSES` and `TemplateStatus`.
- `src/strata_python/templates/trial.py` (**new**): pure `is_perfect_review`, `band_rank`, `trial_queue_key`, `select_trial_slots`, `initial_trial_meta`, `evaluate_trial_progress`, `TrialCandidate`, `ActiveTrial`, `TrialConfig`, `TrialDecision`, and default constants/types (zero SQLAlchemy/FastAPI imports).
- `src/strata_python/templates/store.py`: added nullable `trial_version` and `trial_meta` columns and defaulted `StoredTemplate`/`StoredOverlay` fields; shared atomic retired-guarded row helpers `_start_trial_row`, `_update_trial_meta_row`, `_promote_trial_row`, `_quarantine_trial_row`, and `_rollback_live_row` exposed on both `TemplateStore` and `OverlayStore`; updated `publish`/`set_status` guards and `export_release`/`export_overlays` (`include_drafts=True` preserves trial state and older trial specs while default live-only exports remain unchanged).
- `src/strata_python/templates/api.py`: added `trial_version`/`trial_meta` on `TemplateSummary`, `trial` on `TemplateDetail`, request DTOs (`StartTrialIn`, `PromoteTrialIn`, `QuarantineTrialIn`, `RollbackLiveIn`), `TemplateService` methods, and `make_templates_router` routes (`POST /{id}/trial`, `/trial/promote`, `/trial/quarantine`, `/rollback`).
- `src/strata_python/templates/export.py`: added `"trial"` to `_EXPORTABLE_STATUSES`, up-front validation of `trial_version`/`trial_meta`, and round-trip restoration for unpublished `"trial"` items (never auto-published even when `publish=True`) and `"live"` refinements across templates and overlays.
- `src/strata_python/templates/__init__.py`: re-exported new `trial` and `api` symbols.
- `tests/unit/test_templates_trial.py` (**new**), `tests/unit/test_templates_store.py`, `tests/unit/test_templates_api.py`, `tests/unit/test_templates_export.py`: unit coverage across policy rules, SQLite + Postgres store transitions, API routes, and bundle round-trips.
- Review follow-up fixes (CodeRabbit and `strata-agent` on `#296`): added `run_id` and `expected_version`/`expected_run_id`/`expected_live_version` guards on `promote_trial`, `quarantine_trial`, and `rollback_live`; ran `publish`-mode verification before `TemplateService.promote_trial` and `rollback_live` activate a revision; preserved store-owned `prior_live_version`, `run_id`, and `started_at` across `start_trial`/`update_trial_meta` and updated `prior_live_version` on `publish()` without wiping another revision's trial; added optimistic-lock guards to `set_status` and `publish`; included `prior_live_version` rollback specs in draft-inclusive exports; translated `prior_live_version` through destination version numbers, rejected unresolved explicit `trial_version` refs, reused matching primary trial revisions on replay, kept distinct live/trial revisions with matching hashes, and preserved destination trial counters on re-import; collapsed all unrecognised bands into `"unknown"` for `max_per_band`; moved `t2_expected_right` validation up front; preserved inclusive `-0.25` accuracy-gap boundary via `math.isclose`; documented required nullable column migration in `CHANGELOG.md`.
- `AGENTS.md`, `README.md`, `CHANGELOG.md`: documented the `trial` lifecycle.

## 2026-12-21 (template overlays and `BuiltOption.clock`)

**Added `strata_python.templates.overlay` primitives, `OverlayStore`, overlay-aware `verify_template`, and optional `BuiltOption.clock`.** Refines the story and spoken-lesson `template-overlay` seam so learning apps can collapse per-skill lesson modes and story modes onto reusable `RoundTemplate`s keyed by `(template_id, target_skill)` and attach typed clock specs directly to choice options.
- `src/strata_python/templates/model.py`: added `CLOCK_NUMBERS`, `CLOCK_FACES`, `BuiltClock` (frozen dataclass with `__post_init__` bounds validation for JSON-safe `asdict()`), optional `BuiltOption.clock: BuiltClock | None = None`, and shared `RAW_ICON_PREFIXES` / `FORBIDDEN_PHRASES` / `canonical_model_hash` helpers to avoid circular imports with `overlay.py`.
- `src/strata_python/templates/overlay.py` (**new**): added `TemplateOverlay`, `OverlaySentence`, `OverlayWordTiming`, `OverlayMediaRef`, `OverlayAudio`, `OverlayProvenance`, `OverlayBinding`, `OverlayEligibility`, `BoundTemplateOverlay`, `compute_overlay_affordances`, `overlay_from_story`, `overlay_from_lesson`, `check_overlay_eligibility`, `bind_overlay`, `overlay_manifest`/`overlay_manifest_hash`, and `verify_overlay` (reusing `strata_python.stories`, `strata_python.lessons`, and `strata_python.readaloud`).
- `src/strata_python/templates/verify.py`: reused `canonical_model_hash` / shared regex constants, allowed empty static `transfer_for` when `role == "transfer"` and `dynamic_skills=True` with a resolvable overlay binding, and added optional `overlays=` pool validation (`REF_OVERLAY_KIND_MISMATCH`, `REF_OVERLAY_AFFORDANCE_UNMET`).
- `src/strata_python/templates/store.py`: added `OverlayTables`, `overlay_tables()` (`template_overlays`, `template_overlay_versions`), `StoredOverlay`, `StoredOverlayVersion`, and `OverlayStore` with `export_manifest()` for pinning in `input_snapshots`.
- `src/strata_python/templates/__init__.py`: re-exported overlay types/helpers and `BuiltClock` without importing SQLAlchemy.
- `tests/unit/test_templates_overlay.py` (**new**): tests `BuiltClock`/`BuiltOption.clock`, story/lesson adapters, affordances, binding/eligibility, `verify_overlay` issue codes (draft and publish), overlay-aware `verify_template`, and `OverlayStore` on SQLite (and Postgres when available).
- Review follow-up fixes (CodeRabbit and `strata-agent` on `#289`): rejected non-`int` `BuiltClock` fields; reconciled envelope vs decoded content sentences before clip checks and included `snapshot_pins` in `verify_overlay` reports; widened `template_overlays.primary_skill` to `Text`, preserved live `primary_skill` on unpublished saves, added atomic `status != 'retired'` / `latest_version` / `review_summary IS NULL` write guards in `OverlayStore`; added `overlay_input_kinds()` to reject conflicting overlay input kinds independent of dict order and required a resolvable transfer skill before waiving static `transfer_for`.
- `AGENTS.md`, `README.md`, `CHANGELOG.md`: documented the new overlay primitives and `BuiltOption.clock`.

## 2026-12-21 (shared template runtime, API service, and release bundle export)

**Extracted app-agnostic `runtime.py`, `api.py`, and `export.py` into `strata_python.templates`.** Moves the reusable DB-backed template runtime, CRUD/verify/publish API contract, and portable D1/R2 release export/import helpers out of `flashtap` so future learning apps and `strata-agent` share one typed contract. All three modules keep SQLAlchemy (and FastAPI in `api.py`) out of module import time so callers without `[db]` stay lightweight.
- `src/strata_python/templates/runtime.py` (**new**): `candidate_key` / `split_candidate_key`, generic `RuntimeTemplate`, `snapshots_from_version`, `has_db_templates`, `templates_from_specs`, `load_runtime_templates`, `expand_candidates`, `resolve_template_spec`, `validate_round_bounds`, `build_template_round`, `check_template_response`, `blind_built_round`, `blind_built_round_to_api`, `built_round_to_key`, `built_round_to_api`, and `ApiModel` round/check DTOs (preserving `mixer.mixes` and extra stimulus-key stripping; `TemplateCheckIn` defers `choices`/`seed` bounds to `validate_round_bounds`).
- `src/strata_python/templates/api.py` (**new**): DTOs (`CapabilitiesOut`, `VerifyIn`, `VerifyVersionIn`, `SaveVersionIn`, `PublishIn`, `TemplateSummary`, `TemplateVersionOut`, `TemplateDetail`, `SaveVersionOut`, `PublishOut`), `verification_summary`, `TemplateConflictError(Conflict)`, `TemplateService` (3-attempt `IntegrityError` retry on `save_version`, `publish`-mode gate on `publish_version`, `blind_template_round`), and `make_templates_router` FastAPI router factory (optional `/round` and `/check` routes, `/round` blinded by default via `blind_rounds=True`, shared `422` bounds on `/round` and `/check`, `ValueError` mapped to `400` on `/publish`).
- `src/strata_python/templates/export.py` (**new**): `export_release_bundle` (fail-closed `voice_manifest` requiring explicit `allowed_voice_lines`, optional `asset_lookup` and `extra_pictures` hooks) and `import_release_bundle` (rejects `seeds < 1`, requires `registry` and `context_factory` when `publish=True`, computes canonical `content_hash(spec)` for template revisions, documents non-transactional sequential processing and caller-supplied `snapshot_validator` for generic snapshot hashes, checks live revisions before appending, records retired destination templates in `failed` instead of aborting mid-loop, and runs destination `publish`-mode verification before promoting live).
- `src/strata_python/templates/__init__.py`: re-exports the new public symbols without importing SQLAlchemy or FastAPI.
- `tests/unit/test_templates_runtime.py`, `tests/unit/test_templates_api.py`, `tests/unit/test_templates_export.py` (**new**): unit tests over real SQLite `TemplateStore` and FastAPI `TestClient`.
- `AGENTS.md`, `README.md`, `CHANGELOG.md`: documented the new modules and public exports.

## 2026-12-21 (reusable MEP maths exercise generators — Wave 2)

**Added 12 KS1/LKS2/geometry `strata.maths.*@1` generators and `all_generators()` (Phase 5B).** Extends `strata_python.maths` from 9 to 21 native generators implementing `strata_python.templates.Generator` (`sample_responses`, `verify_round`, misconception `Verdict.reason` codes) without touching `strata_python.templates`. Selected 10 non-overlapping arithmetic/number/measures families plus 2 geometry families (`shape_properties` from `learning-research#88` and `fold_lines`), deferring `compare_groups` (closely overlaps wave 1 `comparison_signs`) and `compound_classification` (natural follow-on after `classification`).

- `src/strata_python/maths/number_grid.py` (**new**): `build_number_grid`, `check_number_grid`, `NumberGridGenerator` (`scattered`/`row`/`column`/`adjacent` hiding; `reversed_step`, `off_by_one_step`, `counted_by_one`).
- `src/strata_python/maths/place_value.py` (**new**): `value_to_digits`, `expanded_form`, `check_place_value`, `PlaceValueGenerator` (`blank_leading_zero`, `require_internal_zero`, `digit_in_wrong_column`, `leading_blank_disallowed`).
- `src/strata_python/maths/number_order.py` (**new**): `check_number_order`, `NumberOrderGenerator` (multiplicities/ties, signed integers, `reversed_order`, `magnitude_ignores_sign`, `lost_duplicate`).
- `src/strata_python/maths/classification.py` (**new**): `eval_predicate`, `describe_predicate`, `check_classification`, `ClassificationGenerator` (order-immaterial partition; `swapped_groups`, `duplicate_item`, `missing_item`, `extra_item`).
- `src/strata_python/maths/branching_arrows.py` (**new**): `apply_branch_op`, `check_branching_arrows`, `BranchingArrowsGenerator` (`chained_instead_of_branched`, exact integer division).
- `src/strata_python/maths/missing_digit.py` (**new**): `solve_missing_digit`, `check_missing_digit`, `MissingDigitGenerator` (accepts any valid completion, `use_all_digits` 0–9 pandigital mode, `missing_carry`, `leading_zero`, `repeated_or_missing_digit`).
- `src/strata_python/maths/measurement_conversion.py` (**new**): `UNITS`, `convert_amount`, `format_decimal`, `check_measurement_conversion`, `MeasurementConversionGenerator` (exact `Decimal` checks with exponent guard; `inverse_conversion`, `wrong_power_of_ten`).
- `src/strata_python/maths/roman_numerals.py` (**new**): `int_to_roman`, `roman_to_int`, `check_roman_numerals`, `RomanNumeralsGenerator` (`1..3999` bidirectional; `non_subtractive`, `non_canonical`, `added_subtractive_pair`).
- `src/strata_python/maths/factor_list.py` (**new**): `positive_factors`, `check_factor_list`, `FactorListGenerator` (order-immaterial complete divisors; `duplicate_factor`, `non_factor`, `missing_endpoint`, `missing_factor`).
- `src/strata_python/maths/prime_list.py` (**new**): `is_prime`, `primes_in_range`, `check_prime_list`, `PrimeListGenerator` (excludes `1`; `included_one`, `included_composite`, `not_increasing`, `missing_prime`).
- `src/strata_python/maths/shape_properties.py` (**new**): `SOLID_SHAPES`, `GRID_SEEDS`, `solid_property_count`, `validate_grid_rows`, `grid_property_count`, `check_shape_property`, `ShapePropertiesGenerator` (prism/pyramid topology + tight 4-neighbour connected unit-grid area/perimeter including cavity edges; `confused_with_*`, `confused_area_and_perimeter`, `bounding_box_*`).
- `src/strata_python/maths/fold_lines.py` (**new**): `SYMMETRY_STEPS`, `expected_fold_angles`, `check_fold_lines`, `FoldLinesGenerator` (reflection axes modulo 180° + red/blue halves; `duplicate_axis`, `invalid_axis`, `invalid_colours`).
- `src/strata_python/maths/__init__.py`: added `all_generators()`, registered and re-exported all 21 generators, params, checkers, and helpers.
- `tests/unit/test_maths_wave2.py` (**new**), `tests/unit/test_maths_families.py`: draft (200 seeds) and publish (1000 seeds) `verify_template` sweeps, updated registry count/list test, validation and misconception edge-case coverage.
- Review follow-up fixes: `classification` filters predicates for feasibility when `require_both_nonempty=True` (rejecting infeasible ops in `_check_bounds`); `place_value` validates `min_value..max_value` contains an internal zero when `require_internal_zero=True`; `branching_arrows` removes unreachable `max_start == 0` guard and rejects/avoids degenerate `('/' , 1)` branches in division-only mode; `measurement_conversion` filters/rejects unit pairs whose `require_integer_result` multiple exceeds `max_value`; `missing_digit` rejects `require_carry="never"` and `hide_rows!="mixed"` when `use_all_digits=True`; `prime_list` requires `max_first == 1` when `include_one=True` and removes dead initial assignments via `_pick_prime_interval()`.
- `AGENTS.md`, `README.md`, `CHANGELOG.md`: documented the expanded `strata_python.maths` registry.

## 2026-12-21 (current Etch client with pinned assets)

**Prove the merged slash-name client through capture and offline replay.** Merging #283 preserves the existing pinned asset implementation; its query fallback is now exercised by the same real-client, loopback-HTTP and fresh-SQLite integration path as ordinary names, including the otherwise ambiguous `/meta` suffix.

- Merged `origin/main` (`2ca8269`) with no unresolved paths, retaining its `1.0.15` version, lockfile and corrected Etch default URL alongside this branch's pinned snapshots, composition and decode-only binary validation.
- `tests/conftest.py`: the local service exposes both the legacy path endpoints and `/api/v1/picture` query fallbacks, records their actual route usage and provides slash-bearing regional pictures.
- `tests/integration/test_etch_snapshot.py`: capture two slash-bearing names through the real `EtchClient`, assert query routing, names, full regions and SVG/PNG SHA-256 digests, then verify unchanged replay from an exported release after live approval and content changes.
- `README.md`, `CHANGELOG.md`, `DEVLOG.md`: remove the former pending-client qualification and describe the tested fallback and immutable replay behavior. No snapshot schema, database schema or production code change was needed.
- Validation on the merged tree: `scripts/check` passed **1,617 unit tests**, one pre-existing `CAP_SYS_NICE` skip, **96.70% coverage**, Ruff/format, strict Pyright and ty; all **15 integration tests** passed. The focused client/template/snapshot run passed **56 tests**. `git diff --check` passed.

## 2026-12-21 (Etch client's local default URL)

**Match the default client URL to the Etch service's current port.** Etch already runs on 8376; the older fallback could contact an unrelated application instead. An explicitly configured `STRATA_ETCH_URL` remains authoritative.

- `src/strata_python/clients/etch.py`: `DEFAULT_URL` and its module documentation follow the server's current default from 8375 to 8376. No client method, result type or query routing changes.
- `tests/unit/test_etch_client.py`: asserting a default `EtchClient` targets 8376 now covers the configuration mismatch; existing override and HTTP tests remain.
- `README.md`, `DEVLOG.md`, `CHANGELOG.md`: record the corrected default and that explicit host configuration is unchanged. This does not introduce a model/drawing call.

## 2026-12-21 (slash-bearing Etch picture names)

**Etch client: use unambiguous query routes for slashes without breaking existing callers.** The real-client review showed ASGI decodes `%2F` before routing, and a picture name ending `/meta` collides with the metadata suffix. Existing descriptive names keep their original `/api/v1/pictures/{name}` path; names containing `/` use `/api/v1/picture?name=` or `/api/v1/picture/meta?name=`.
- `src/strata_python/clients/etch.py`: internal `_picture_endpoint` chooses the path versus query form. `meta`, `svg` and `png` use it, so their signatures and returned raw bytes/result models do not change. URL encoding happens once through `ServiceClient`.
- `tests/unit/test_etch_client.py`: real-loopback tests for `cow/calf` and especially `cow/meta`, for metadata, SVG and PNG; existing name/retry/error tests remain.
- `CHANGELOG.md`: document the protocol fix; `DEVLOG.md`: record why it is needed and the validation. `README.md`: list both ways of addressing a descriptive name.
- Validation before the upstream merge: `scripts/check` passed 1,549 tests, 96.57% coverage, with one existing CAP_SYS_NICE skip; 4 focus tests and 12 real Etch HTTP interoperability tests passed.
- After merging current main without changes to the client implementation: 30 client/template focused tests pass against the new base. The final full gate and PR checks remain those reported on the merge pull request, not an earlier commit's result.

## 2026-12-21 (reusable MEP maths exercise generators)

**Added `strata_python.maths` with nine native `strata.maths.*@1` generators and pure `Verdict` checkers.** Keeps reusable maths generation, unique-solvability verification, and misconception checking in `strata-python` rather than duplicating logic inside individual learning apps.
- `src/strata_python/maths/_common.py` (**new**): strict int/list/tenths parsing and wording helpers.
- `src/strata_python/maths/number_pyramid.py` (**new**): `build_pyramid`, iterative forward/inverse `solve_pyramid`, `check_pyramid`, and `NumberPyramidGenerator` (`given_changed`, `sum_mismatch`).
- `src/strata_python/maths/bar_model.py` (**new**): `check_bar_model` and `BarModelGenerator` matching `strata-react`'s `BarModel` shape.
- `src/strata_python/maths/fact_family.py` (**new**): `expected_fact_family`, `check_fact_family`, and `FactFamilyGenerator`.
- `src/strata_python/maths/column_addition.py` (**new**): `compute_carries`, `sum_without_carries`, `check_column_addition`, and `ColumnAdditionGenerator`.
- `src/strata_python/maths/missing_equation.py` (**new**): `check_missing_equation` and `MissingEquationGenerator` (exact integer division, unique operands).
- `src/strata_python/maths/comparison_signs.py` (**new**): `expected_signs`, `check_comparison_signs`, and `ComparisonSignsGenerator` (with `expected_cardinality` for 2-number pairs).
- `src/strata_python/maths/number_sequence.py` (**new**): `check_number_sequence` and `NumberSequenceGenerator` (whole numbers and exact integer-scaled tenths).
- `src/strata_python/maths/operation_chain.py` (**new**): `run_chain`, `check_operation_chain`, and `OperationChainGenerator` (strictly reversible when `hide_mode="start"`).
- `src/strata_python/maths/fraction_shading.py` (**new**): `check_fraction_shading` and `FractionShadingGenerator` (single or multiple distinct arrangements).
- `src/strata_python/maths/__init__.py` (**new**): `MATHS_GENERATORS`, `register_maths_generators()`, and re-exports.
- `tests/unit/test_maths_families.py` (**new**): draft (200 seeds) and publish (1000 seeds) `verify_template` sweeps plus checker/validation edge cases. Two subtle trap-collision bugs surfaced by the sweep (`fact_family` `wrong_numbers` colliding with `{a, b, w}` and `operation_chain` `off_by_one` colliding with `order_error`) and were fixed.
- `README.md`, `AGENTS.md`, `CHANGELOG.md`: documented `strata_python.maths`.

## 2026-12-21 (immutable Etch asset pins)

**Shared reusable Etch asset snapshot/bundle adapter.** Implements the Etch roadmap's pinned-asset component: keep
real bytes, full regional geometry and spec/licence provenance portable after live approval or content changes.
- `src/strata_python/templates/etch.py` (**new**): named-only `EtchAssetSnapshots` capture/replay through the real
  `EtchClient` and `TemplateStore`; canonical schema/content hashes; SHA-validated binary capture; raw manifest and
  metadata export; strict decoder; full-region `VerificationContext`; portable release import/export. No live service
  URL is used for replay, and public Etch database IDs are not accepted or persisted.
- `src/strata_python/templates/model.py`: backward-compatible full-region dictionaries and ID-keyed mappings on
  `EtchAsset`, with `region()` and `region_ids`. Legacy ID-only values still decode but deliberately carry no geometry;
  migration is to a pinned snapshot context rather than inventing regions. Review follow-up adds `snapshot_pins` to
  retain every hash per source in a composed verification context, without changing existing `snapshots` fields.
- `src/strata_python/templates/verify.py`: report the complete per-source `snapshot_pins` mapping on success and early
  schema/generator failure, including legacy contexts that populate only `snapshots`.
- `tests/conftest.py`: a real loopback FastAPI v1-shaped Etch service fixture plus real SQLite store setup; the shared
  client and project `live_app` fixture remain the only HTTP path.
- `tests/unit/test_templates_etch.py`, `tests/integration/test_etch_snapshot.py` (**new**): live approval/changed
  content immunity, selectors/looks/regions, digests, strict schema, duplicate selectors, legacy region objects,
  real-verifier regional context and offline fresh-SQLite release round trip.
- `README.md`, `CHANGELOG.md`, `AGENTS.md`, `DEVLOG.md`: public usage, full-region migration and development layout.
- **Correction after current-client review** (`src/strata_python/templates/etch.py`, `tests/conftest.py`,
  `tests/unit/test_templates_etch.py`, `README.md`): real `meta()` can omit `regions_hash` and defaulted optional fields;
  capture previously made inconsistent pinned metadata. It now cross-checks any supplied regions hash, uses the manifest
  only for absent catalogue fields, and fills the authoritative typed fields without keeping database IDs. Imports reject
  non-canonical base64 pad bits and excess padding. Snapshot documentation now describes content-addressed append-only
  retention rather than the earlier incorrect last-write-wins row. Follow-up PR review coverage also checks merging base
  contexts without dropping existing Etch assets; binary decoding/digest validation happens only in `decode()`, reusing
  the existing immutable byte cache and consistent error handling for both formats. Composing snapshots retains all
  pictures, with immutable asset/pin mappings; an ambiguous same-name look, SVG digest or region change raises instead
  of silently replacing an asset. Generic verifier tests cover legacy and composed snapshot-pin report fields.
- `tests/integration/test_etch_snapshot.py`: durable direct release-import SVG/PNG corruption regressions, with a
  recomputed outer hash proving that binary validation precedes and prevents a fresh-SQLite store write.

## 2026-12-21 (universal round templates and six-layer verifier)

**Shared `RoundTemplate` schema, `Generator` protocol, programmatic verifier, and `[db]` versioned store (Phase 3A).** Implements the shared-library half of `docs/tech/code/learning-architecture/round-templates.md` and `verification.md` so apps and `strata-agent` share one template contract and fast draft/publish gate.
- `src/strata_python/templates/model.py` (**new**): strict frozen Pydantic `RoundTemplate` envelope, round/context/issue/report shapes, `Generator` protocol (with optional `expected_cardinality`, `sample_responses`, `verify_round`, `picture_refs` hooks), and `GeneratorRegistry` (`capabilities()`).
- `src/strata_python/templates/verify.py` (**new**): `content_hash`, `strip_answer`, and `verify_template` covering all six layers (`schema`, `generator`, `references`, `sweep`, `distribution`, `assets`) and stable issue codes.
- `src/strata_python/templates/store.py` (**new**, `[db]` extra): `templates_tables` and `TemplateStore` (immutable revisions, lifecycle status, content-addressed `input_snapshots`, portable `export_release`).
- `src/strata_python/templates/__init__.py` (**new**): exports `model` and `verify` without importing SQLAlchemy.
- `tests/unit/test_templates.py`, `tests/unit/test_templates_store.py` (**new**): full layer/error-code tests plus SQLite and Postgres store tests. `README.md`, `AGENTS.md`, `CHANGELOG.md` updated.

## 2026-12-20 (strata-etch client and `get_bytes`)

**Shared standard-library client for `strata-etch`'s `/api/v1/` by-name picture contract.** Apps should not carry private urllib wrappers or numeric Etch IDs; every consumer resolves concise descriptive names (`"cow"`, `"bat (animal)"`, `"map:uk-countries"`) through one client.
- `src/strata_python/client.py`: added `ServiceClient.get_bytes` returning `(bytes, media_type)`, sharing `_retry` and `_once_raw` with JSON calls.
- `src/strata_python/clients/etch.py` (**new**): `EtchClient`, frozen dataclasses (`PictureRegion`, `PictureMeta`, `ManifestItem`, `Manifest`, `PictureRequest`), `ENV_URL` (`STRATA_ETCH_URL`, default `http://127.0.0.1:8375`), re-exported `Rejected`/`Unavailable`, and module-level helpers. Standard library only.
- `src/strata_python/clients/__init__.py`, `README.md`, `AGENTS.md`, `CHANGELOG.md`: documented the new module and `get_bytes`.
- `tests/unit/test_client.py`, `tests/unit/test_etch_client.py` (**new**): real loopback FastAPI stand-in tests for binary fetches, retries, refusals, regions, specs, and `STRATA_ETCH_URL` overrides.

## 2026-12-16 (judge preset per score)

**`StoryStore` no longer compares judge readings from different presets** (issue #229). After the judge moved to `story-judge-v5`, re-judging one attempt compared its total with attempts read by v1, and nothing recorded which preset read what.
- `src/strata_python/stories/store.py`: nullable `judge_preset` column on the scores table, `StoredScore.judge_preset`, `judge_preset=` on `save_run`/`add_manual`/`rejudge`, `_eligible` limits the pick to the newest preset present (the preset whose first reading is latest, so a rescore cannot move it), **new** `rejudge_all(story, judge, ...)`. `rescore` keeps each stored reading's preset. Rows with no preset anywhere pick as before.
- `tests/unit/test_stories_store.py`: three tests. `CHANGELOG.md`: Added and Breaking (the migration) lines.

## 2026-12-16 (face montage set)

**Choosing the best N pictures of a person over a date range, for a montage of aligned faces.** Asked for: per person, N pictures between two dates, ages spread evenly, the best faces (resolution, picture around them, frontal, similar pose and light, eyes that line up with the most picture left after the cut), pictures with a wrong date left out by an age model; the search is the shared annealer.
- `src/strata_python/montage.py`: **new** `Face`, `Target`, `Alignment`, `Weights`, `Picked`, `alignment`, `face_score`, `set_parts`, `set_score`, `evenness`, `date_outliers`, `pick`. Pure and stdlib; nothing reads a picture (brightness and warmth are the caller's measurements). The search is `search.anneal_subset` (new: a swap move over `anneal_state` for the best k of n things, so the next app that picks a subset does not rewrite it), started from the best picture of each of N equal slices of the range; one candidate a day.
- Weights are first guesses (a face: 0.35 resolution, 0.25 coverage, 0.25 frontal, 0.15 quality; a set: 0.45 faces, 0.30 ages, 0.25 alike), to be tuned on real people in strata-models.
- `src/strata_python/search.py`: **new** `anneal_subset` (best k of n by a swap move); `tests/unit/test_search.py`: its test.
- `src/strata_python/clients/faces.py`: **new** `check` and `DoubtfulFace` (the client of strata-models `GET /api/identities/{id}/check`); `tests/unit/test_clients_faces.py`.
- Review fixes: one coordinate system per pool (ages only when every picture has one, else dates), undated pictures (`taken_at` None) stay out of the age-bias estimate, and a date before 1970 is a date.
- Not done: the montage-set client call, and the strata-models route that builds the candidates from the face store.
- `tests/unit/test_montage.py`: **new**. `README.md`, `AGENTS.md`, `CHANGELOG.md`: the module and calls listed.

## 2026-12-16 (annealing search)

**A reusable annealing search over combinations, so evals converge on a winner without running the whole grid.** Asked for: for evals, random combinations and a hill-climbing or annealing algorithm instead of exhaustive runs; the search first written inside strata-agent (author, judge and scorer models) belongs here where every app can use it.
- `src/strata_python/search.py`: **new** `Space`, `Result`, `Record`, `Step`, `anneal`, `ranking`. Generic over factors and items; the app supplies `evaluate`.
- `tests/unit/test_search.py`: **new**.
- `README.md`, `AGENTS.md`: the module listed. `CHANGELOG.md`: an Unreleased entry.
- `race`, `rung_sizes`, `race_order`, `clearly_behind` (added after the owner asked for one algorithm every app can use): the racing strata-models' `eval run` does (doubling rungs, clear losers dropped) on the same `Space`/`Record`/`Result` as `anneal`.
- `accept`, `anneal_state` (added after the owner asked that it cover strata-360 too): strata-360's `optimise.anneal` is a noiseless walk over a list of segments with moves that can be refused; its loop is `anneal_state`, draw for draw (linear cooling, `rng.random()` only on a losing move). strata-360 adopts it after the release.
- Not done: strata-models' `eval run` has its own copy of the racing and moves onto this after the release; strata-agent's `diagram-search` likewise for `anneal`.

## 2026-12-15 (character pronouns)

**Pronouns for story characters, so then-and-now reads right for a character.** Asked for: strata-agent's finding on PR 260 (a character change read "Then the Hen was wet. What is it now?"); the owner asked for characters to have pronouns as well as a name.
- `src/strata_python/stories/model.py`: **new** `Pronoun`, `Entity.pronoun`, `Entity.species` and `pronoun_forms`; `problems` refuses a pronoun or species on anything but a character.
- `src/strata_python/stories/rounds.py`: `change_item` words a character by bare name and a pronoun question.
- Tests: `test_stories_rounds.py` (character prompts; the remedy-exclusion test now asserts the other remedy is never a card).
- `CHANGELOG.md`: an Unreleased entry.
- Not done: the `describe-story` prompt (strata-models) does not yet write pronouns.

## 2026-12-15 (lesson specs)

**Lesson specs built from the curriculum export.** Asked for: create many lessons without hand-writing a brief for each, with the judge able to check against the curriculum.
- `src/strata_python/lessonspec.py` (**new**): `load_curriculum` reads `subjects/*/*/nodes.json`, `edges.json` and `mappings/*.json`; `build_spec` makes a `LessonSpec` (skill, band, passages with sources, misconceptions from `misconception-of` edges, transfer forms, limits by band). It holds sources, never claims: the author writes claims and cites a passage, and a claim no passage covers stays unchecked.
- Checked against the five hand-written lessons: bands match, word counts are inside the limits, the claims the programme states cite a source present in the spec; the claim cap at the lowest bands was raised from 3 to 4 because those lessons carry four.
- Review fixes: a missing `subjects/` folder raises, a malformed row names its file, an edge to a missing misconception raises, `also` follows the lesson rule, an objective that is a provenance row gives that row its words, and JSON nulls are empty text.
- `tests/unit/test_lessonspec.py` (**new**), `CHANGELOG.md`, `AGENTS.md`, `README.md`.

## 2026-12-14 (problem and fix, then and now)

**Two relation kinds and their rounds, for the story rounds Flashtap still lacks.** Asked for: start the new story kinds while stories are being written; the 45 approved readings carry cause (74) and feeling (9) links but nothing for problem and fix or then and now, so the reading needs the tags first.
- `src/strata_python/stories/model.py`: `RelationKind` gains `fix` and `change`; `problems` checks their ends; **new** `change_words`.
- `src/strata_python/stories/structure.py`: `structure_checks` holds a fix to be told later than its problem and a change's two words to the text.
- `src/strata_python/stories/rounds.py`: **new** `problem_fix_item`, `change_item`, round types `problem_fix` and `change`, affordances `fixes` and `changes`.
- `src/strata_python/stories/__init__.py`: exports `change_words`.
- Tests: `test_stories_rounds.py` (the example story now has both links; a `PLAIN` copy has neither), `test_stories_model.py`, `test_stories_structure.py`.
- `CHANGELOG.md`: an Unreleased entry for the two links and round types.
- Not done: the `describe-story` model prompt (strata-models) does not yet ask for these links, so no stored reading has them; `ROUND_KINDS` is not extended.

## 2026-12-14 (lesson rounds, shared round kit)

**Lesson round items, and the round kit stories and lessons now share.** Asked for: share code between the two as far as their similarity allows.
- `src/strata_python/readaloud.py`: `Item`, `Card`, `CannotBuild`, `BLANK`, `shuffled`, `edge`, `word_in`, `swap_word` (moved from `stories/rounds.py`) and `cover`/`Cover`, the two-ways-and-one-held-out rule both coverage reports use.
- `src/strata_python/stories/rounds.py`: imports them (names still importable from here); `coverage` calls `cover`.
- `src/strata_python/lessons.py`: `detail_item`, `true_false_item`, `gap_item`, `order_item`, `transfer_item`, `derive_all`; `support` and `coverage` now decide by trying to build, so they cannot disagree with the builders. The `why` round kind is dropped from `ROUND_KINDS` until a cause claim has structure to blank a reason from.
- Review fixes: a gap blanks every copy of its phrase (`swap_word(count=0)`), an order item lists each sentence once and only the steps it keeps count as tested in order, a transfer item asks which claim the new example shows (so the answer depends on the example), a false true-or-false never uses another claim's text, and the changelog records the new items and that `why` is not a kind yet. `stories/rounds.py` lost its dead `TypeVar`.
- `tests/unit/test_lessons.py`, `CHANGELOG.md`, `DEVLOG.md`.

## 2026-12-14 (shared pack rules)

**One set of pack rules for stories and lessons.** Asked for: share code between the two as far as their similarity allows (follow-up to the lessons module review).
- `src/strata_python/readaloud.py`: `pack_schema`, `pack_from_data` (version, duplicate ids, each text checked), `dump_pack_checked` (checked write, `.toml` refused first).
- `src/strata_python/stories/model.py`, `src/strata_python/lessons.py`: `json_schema`, `pack_from_dict` and `dump_pack` now call them with their own names; messages and behaviour are unchanged.

## 2026-12-14 (lessons module)

**`recommend`: a sample mode, for lists that differ from visit to visit.** Asked for: balancing so Tubes' Up next does not always show the same most popular videos. A list is `n` distinct picks, each drawn from what is left, and a channel's videos count as shown more once one is in.
- `src/strata_python/recommend/policy.py` (`_sample`, `mode="sample"`), `model.py` (`Preset.group_exposure`, `Considered.own`, the mode): the draw, each step's chance as the offer's propensity, replay taking an app's own score as logged and the rule made again otherwise.
- `tests/unit/test_recommend.py`: distinct picks, the first pick's chance against 3,000 draws, the group count, replay. `CHANGELOG.md` (Added), `DEVLOG.md`: this entry.

**`recommend`: a discount for what was shown lately.** Asked for: balancing in the engine so Tubes does not always recommend the same, most popular, videos. A video suggested yesterday and again today should give way to the rest.
- `src/strata_python/recommend/policy.py`, `model.py`, `__init__.py`: `decayed_exposure`, `Activity.exposure`, `Preset.fatigue`, `Considered.exposure`; `tests/unit/test_recommend.py`.
- `CHANGELOG.md` (Added): the discount, the helper and the recorded exposure. `DEVLOG.md`: this entry.
- Review (CodeRabbit on #255): a loss grows with exposure instead of shrinking; a slate is discounted too, and values an app's own score as given; `Considered.exposure` goes after `chance`, so positional calls keep their meaning; a record written before exposure was kept replays with none.

**`strata_python.lessons`: the lesson model on the read-aloud base.** Asked for: the lessons design (learning-research `exercises/lessons/README.md`) to be built on the shared base, text side first; the diagram brief is its own task and is not here.
- `src/strata_python/lessons.py` (**new**): `Lesson(ReadAloudText)` with `skill`, `also`, `claims`, `contrasts`, `examples`; `problems` (a source on every claim, each `must_say` phrase in the claim's sentences, every sentence states a claim, contrasts differ from the claim); `supports`/`support` (round kinds `detail`, `truefalse`, `gap`, `why`, `order`, `transfer`); `coverage` (two ways per claim, one on an example never shown, report only); pack read/write/schema through the shared codec.
- `tests/unit/test_lessons.py` (**new**), `README.md`, `AGENTS.md`, `CHANGELOG.md`, `DEVLOG.md`.
- Not done: lesson round derivation (items from claims), the `judge-lesson` role, strata-agent's lessons task.

## 2026-12-14 (story coverage)

**`stories.rounds.coverage`: every fact tested twice, once in a form the text did not use.** Asked for: stories aligned with lessons (learning-research `exercises/stories/align-with-lessons.md`), whose coverage rule is two round types per fact and one held out. The other proposed spec field, `contrasts`, is not added: a story already keeps a fact's wrong answers as `Seed`s, which are the same thing.
- `src/strata_python/stories/rounds.py`: `HELD_OUT`, `FactCover`, `coverage`; a round tests a fact when it names it (`truefalse`, `gap`, `fix`, `clue`) or its evidence sentences overlap the fact's (the story's own questions, event and count rounds).
- `tests/unit/test_stories_rounds.py`: a fact with a held-out round, one with only a clue, one too short for any round, one with only rounds about what was heard (the held-out problem), and a story's own gap question counting as held out.
- `CHANGELOG.md`, `DEVLOG.md`: this entry.
- Not done: a gate in strata-agent's story task (it can call `coverage` after the next release and fold problems into `check`).

## 2026-12-14 (the read-aloud base)

**`recommend`: what Flashtap's own policy has that the engine lacked.** Asked for: move Flashtap onto the engine so that later improvements reach every app. Flashtap's policy scores with its own learner models, spreads its random share across subject areas and logs the chance of every candidate, which its offline check reads. Without these it could not switch without losing them.
- `src/strata_python/recommend/model.py`, `policy.py`: `Activity.utility`, `Activity.group`, `Preset.shortlist=None`, `Considered.group` and `Considered.chance`; replay scores a decision as it was scored.
- `tests/unit/test_recommend.py`: the three, with the chances checked against 6,000 draws.

**`strata_python.readaloud`: the part of a story that a lesson shares, pulled out before the first lesson is written.** The owner decided the shared-base refactor comes before any lesson (learning-research `exercises/lessons/README.md`, decision 2): a lesson is a read-aloud text of true, sourced statements, a story one of invented events, and everything else (header, sentences with word times, the pack codec, checks of the header, the store and review routes) is the same.
- `src/strata_python/readaloud.py` (**new**): `ReadAloudText`, `Sentence`, `WordTiming`, `text_problems`, the codec moved out of `stories/model.py` (renamed `decode`, `encode`, `type_schema`, since a leading underscore no longer fits a public name), `read_pack_file`, `write_pack_file`, `ReadAloudError`.
- `src/strata_python/stories/model.py`: `Story(ReadAloudText)` with its own fields only; `problems` calls `text_problems` for the shared checks; pack loading and dumping use the file helpers; `StoryError = ReadAloudError`, so `except StoryError` also catches what any other kind of text raises. No test of the stories needed changing.
- Left alone on purpose: the store and review routes. `story_tables(metadata, prefix=...)` and `StoryStore` keep any text as a JSON document beside its spec, so a lessons app passes another prefix; making them generic over a type would be speculation before a second kind exists.
- `tests/unit/test_readaloud.py` (**new**): a second kind of text (a note with claims) round-trips through the codec, errors name where, `text_problems` and pack files.
- `CHANGELOG.md`, `AGENTS.md`, `README.md`, `DEVLOG.md`: this entry.

## 2026-12-14 (the svg module)

**`strata_python.svg`: the non-model, non-agent SVG code moved out of strata-agent, with a `text` shape.** The owner asked, while designing lessons (non-fiction read-aloud texts with diagrams drawn to a written brief), for the shape, validation and render code to live in strata-python so a lessons task, a stories task and the redraw task share one drawing model, and for printed labels. strata-agent's redraw drawing model, `svg_guard` and `render` were copied here unchanged, then extended.
- `src/strata_python/svg/drawing.py` (**new**, from strata-agent `redraw/drawing.py`): `Shape`, `Drawing`, validation and `to_svg`; added the `text` kind (a short label, ASCII-safe pattern, size cap, anchor), `Drawing.font_family` (validated, so it cannot carry markup), `words()` and `unlisted_words()`.
- `src/strata_python/svg/guard.py` (**new**, from `vectorise/svg_guard.py`): unchanged.
- `src/strata_python/svg/render.py` (**new**, from `vectorise/render.py`): `render_svg_to_png` gains `font_files`; resvg is called with `skip_system_fonts=True`, so without a font file a label draws nothing, which the test shows.
- `src/strata_python/svg/__init__.py` (**new**): the public names.
- `pyproject.toml`: new `svg` extra (`resvg-py`, `pillow`), added to the dev group.
- `tests/unit/test_svg.py` (**new**): the drawing and guard tests moved from strata-agent plus tests for text, the font behaviour and `unlisted_words`; `tests/data/fonts/Silkscreen-Regular.ttf` and its OFL licence (**new**, a 32 KB open font for the label render test).
- `CHANGELOG.md`, `AGENTS.md`, `DEVLOG.md`: this entry.
- Not done: strata-agent still has its own copies; it adopts this module in a follow-up once released. The image-analysis modules that need a reference picture (colour, overlay, lattice) stay there.

## 2026-12-14 (how many more)

**A `difference` round type, the next maths slice for Flashtap.** The owner asked for more slices of round types built before the bulk story session; the matrix had no subtraction type.
- Review fix: `_difference_pair` pairs only counts with the same `of` and skips an entity counted twice; tests for a zero count, other owners, a doubled count, and the bare-story refusal list (`tests/unit/test_stories_rounds.py`, the shared STORY gained a bag count of five).
- `src/strata_python/stories/rounds.py`: `_difference_pair`, `difference_item`, the `differences` affordance and a `difference` row in `ROUND_TYPES`.
- `tests/unit/test_stories_rounds.py`: the gap, the larger named first, and the refusals (tie, fraction, one thing, over twenty).
- `CHANGELOG.md`, `DEVLOG.md`: this entry.

## 2026-12-13 (hooks kept by structure_story)

**A reading's hooks reach the `Story`.** Flashtap wanted to check every hook's skill ids against its content graph while loading a pack's readings, and found `structure_story` copied every key of a reading but `hooks`.
- `src/strata_python/stories/structure.py`: `hooks` joins the copied keys.
- `tests/unit/test_stories_structure.py`: a reading with a hook loads with it.
- `CHANGELOG.md`: Fixed entry under Unreleased.
- `DEVLOG.md`: this entry.

## 2026-12-13 (story sum round and hook skills)

**A sum round type and `hook_skills`, for Flashtap's subject hooks.** The owner asked for the hooks and round types to be built so stories can be written in bulk later; a hook (`Hook`) was already in the model but nothing read it.
- `src/strata_python/stories/rounds.py`: `sum_item`, `_sum_pair`, the `sums` affordance and a `sum` row in `ROUND_TYPES`; `hook_skills`.
- `tests/unit/test_stories_rounds.py`: tests for both; the example story gets a second count of cakes so the matrix builds `sum` too.
- `CHANGELOG.md`: Added entry under Unreleased.

## 2026-12-13 (frame-exact smart-cut)

**`render.smart_cut` and `render.stream_smart_cut` for frame-exact clip downloads without re-encoding the body.** Stream-copying (`-c copy`) snaps to GOP keyframes (and FFV1 defaults to GOP 12), leaking adjacent frames into downloaded chapters, scenes, and shots. Probing packet keyframe flags with `ffprobe`, stream-copying complete middle GOPs with `-frames:v`, and re-encoding only partial leading/trailing GOPs keeps downloads frame-exact with minimal quality loss.
- `src/strata_python/render.py`: added `SmartCutPlan`, `probe_keyframe_frames`, `plan_smart_cut`, `smart_cut`, and `stream_smart_cut` (with container `start_time` seek normalization, subprocess timeouts, `chunk_size` validation, and automatic fallback to full frame-exact re-encode).
- `tests/unit/test_smart_cut.py` (**new**): planner mode tests and real-ffmpeg tests on 25fps H.264, 30000/1001 NTSC H.264, FFV1 MKV, non-zero container `start_time`, mux-failure fallback, and streaming cleanup.
- `CHANGELOG.md`: added `### Added` entry under Unreleased.

## 2026-12-13 (story round types: gap, fix, clue, ordinal)

**Four more round types derived from a story's reading, so Flashtap and the next app share them.** Asked for by an app that wants many mechanics from the same stories: fill the gap, fix the story, which sentence said it, and what happened second or third, all from facts, seeds, evidence sentences and events already in `Story`, so no new fields and no model change.
- `src/strata_python/stories/rounds.py`: `gap_item`, `fix_item`, `clue_item`, `ordinal_item`, the shared `_swaps` (a wrong answer's difference from its fact, by comparing the texts or by replacing the first `must_say`), four `ROUND_TYPES` rows and their tags in `affordances`.
- `tests/unit/test_stories_rounds.py`: each item, whole-sentence and word-only seeds, the refusals, the matrix with the new rows.
- `CHANGELOG.md`: the Added entry.

## 2026-12-12 (story structure readings)

**`describe_story` and the structure checks, so an app can have stories read into rounds.** Asked for by an app that wants gap, order and cause rounds from stories already stored: strata-models' `describe-story` role (preset `story-structure-v2`) was live, and the checks that hold its reading to the text only existed in that repository's eval code, so they moved here.
- `src/strata_python/stories/structure.py` (**new**): `structure_sentences`, `describe_context`, `structure_checks`, `structure_score`, `structure_supports`, `structure_story` (a reading plus the text as a `model.Story`; a reading that cannot load raises `StoryError`); re-exported from `stories`.
- `src/strata_python/clients/models.py`: the `describe` role in `STORY_ROLES`, `STORY_DESCRIBE_MAX_TOKENS` (6000), `describe_story`; `_story_answer` takes `max_tokens`.
- `tests/unit/test_stories_structure.py` (**new**): every check passing and failing, malformed readings never raising, round support, the `Story` made from a reading, and the call against the stand-in service.
- `CHANGELOG.md`, `AGENTS.md`: the entries and the layout line.

## 2026-12-12 (optional death date on face identities)

**`clients.faces.validate_identity_fields` validates optional `death_date`, `death_precision`, and `death_source`.** Added symmetric date-of-death profile fields alongside `birth_*` for `strata-models` people, with an interval-overlap check rejecting a `death_date` strictly before `birth_date`.
- `src/strata_python/clients/faces.py`: extracted `_validate_dated_field` and `_partial_date_bounds` and wired `death_date`/`death_precision`/`death_source` plus cross-date ordering into `validate_identity_fields`.
- `tests/unit/test_clients_faces.py`: covered `death_*` normalisation, partial-date overlap, clearing, and invalid/reversed dates.
- `CHANGELOG.md`: added an `### Added` entry under Unreleased.

## 2026-12-12 (story judge preset v5)

**`clients.models` judges stories with `story-judge-v5`.** The owner chose v5 as the default judge after strata-models' evals (it caught more faults than v1 on Ember, Iceman and Haiku, and was never worse on clean stories); the preset a caller sends lives here, so the strata-models change alone left every app on v1.
- `src/strata_python/clients/models.py`: `STORY_ROLES["judge"]` names `story-judge-v5`; write and edit stay v1.
- `tests/unit/test_clients_models_stories.py`: the fake service answers the v5 name.
- `CHANGELOG.md`: a `### Changed` line under Unreleased.

## 2026-12-12 (full-pipeline still export and ITU-R BS.1770 loudness)

**`render.frame_step` / `render.render_still` and `loudness`.** Extracted the reusable full-pipeline lossless PNG still rendering helper and pure ITU-R BS.1770 integrated LUFS measurement and normalization math from `strata-reels` so any app can export full-resolution stills through `render()` and share consistent loudness measurement/normalization across preview and export without duplicating ffmpeg `ebur128` wrappers or gain formulas.
- `src/strata_python/render.py`: add `frame_step(probe)` and `render_still(cuts, output, *, offset_s=0.0, timeout_s=120.0)`.
- `src/strata_python/loudness.py` (**new**): add `DEFAULT_TARGET_LUFS`, `MAX_NORMALIZE_BOOST_DB`, `MIN_NORMALIZE_CUT_DB`, `measure_lufs`, `normalize_gain_db`, and `post_subtract_lufs`.
- `tests/unit/test_render_still.py` (**new**), `tests/unit/test_loudness.py` (**new**): unit and real-ffmpeg tests covering full-resolution lossless PNG extraction, `offset_s` seeking, `Gap` handling, empty-frame `ValueError`, `frame_step` edge cases, `ebur128` windowed/silent/unreadable audio measurement, gain clamping, and post-subtraction power interpolation.
- `README.md`, `AGENTS.md`, `CHANGELOG.md`: document the new helpers and module.

## 2026-12-12 (keyset paging for SQLAlchemy)

**`db.keyset`: keyset paging for SQLAlchemy selects (#218).** strata-agent's Reviews page needed a sort-by-any-column list with a stable cursor; `keyset.py` is raw SQL only and the cursor of an app's own copy would differ from the library's.
- `src/strata_python/db/keyset.py`: `order_by`, `after` and `page` (`(key, id)` order, id-only cursor, `source=` for a key from a join, `parse_id` for non-int ids); `page` replaces any ORDER BY already on the query.
- `tests/unit/test_db_keyset.py`: SQLite and Postgres, both directions, ties on the key, NULLs, a bad cursor, a replaced ORDER BY.
- `CHANGELOG.md`, `AGENTS.md`: the release note and the layout line.

## 2026-12-12 (dual-scan native-axis differential destriping)

**`scan.align_and_merge_scans` aggressive orthogonal streak/band removal.** Single-pass `find_streaks` intentionally uses conservative thresholds so real photo edges are not inpainted, leaving subtle 2–10 DN vertical/horizontal sensor lines and 10–15 px scanner glass-smudge bands in merged rotated scans. Because true scene detail cancels out in the signed residual between aligned passes, evaluating a wide 1D high-pass column median (`window=61`) along each scan's own native vertical axis catches both narrow stuck-pixel lines and wide glass bands down to `2.2 DN` (hard-switching to the clean orthogonal scan) while subtracting sub-threshold fixed-pattern banding cleanly.
- `src/strata_python/scan.py`: add `_diff_col_profile` and wire native-axis dual-scan differential destriping into `align_and_merge_scans`.
- `tests/unit/test_scan.py`, `CHANGELOG.md`, `pyproject.toml`: add unit test and bump to `0.7.14`.

## 2026-12-12 (auto-4K base upscale & upscale-proportional film grain restore)

**`tone` low-res photo upscaling and grain restoration.** Visual A/B on low-res phone photos (`Scans3`) showed Lanczos4 is the only base upscaler that preserves real grain (every AI upscaler denoises the base), while stretching a ~1575 px photo 2.4× to 4K halves its flat-area grain sigma compared to a native 600 DPI scan.
- `src/strata_python/tone.py`: add `upscale_base_if_small` (`target_long_side=3840`, `min_ratio=1.6`), `estimate_flat_grain`, and `restore_upscale_grain` (`max_target_sigma=1.4`, no-op for `upscale_ratio <= 1.1`); scale DIS `max_mag` with resolution in `frequency_blend_detail`.
- `tests/unit/test_tone.py`, `CHANGELOG.md`: add unit tests and changelog entry.

## 2026-12-12 (tone v3 ink-deep blacks, rectification confidence & `photo_meta`)

**`tone`, `scan`, and `photo_meta` updates (#217).** Visual review showed `t^0.7` still lifted deep blacks (`L=3..12`) slightly grey and reduced chroma in lifted shadows, while wide-band AI detail blending (`low_sigma=16`) darkened lips and introduced slight shoulder pixel-stepping; camera rectification needed a geometric confidence score for low-confidence fallback retries; and scanned photo backs needed shared normalization, adjacent paired filename formatting, and lossless PNG/ExifIFD metadata embedding.
- `src/strata_python/tone.py`: steeper black toe `t^1.6 * (1-t)^2.8` in `local_tone(pin_blacks=True)`, chroma compensation in `apply_tone` where shadows lift, updated `plan_photo_enhance` defaults (`black_target=0.0`, `vibrance=20`, `look_strength=0.22`), and edge-gated hybrid `frequency_blend_detail` (`sharp_alpha=0.75` on `1.4..6 px` clamped ±8 L, `mid_alpha=0.30` on `6..14 px` clamped ±5 L, edge-gated `grain_keep=0.80`).
- `src/strata_python/scan.py`: add `PhotoRectify.confidence` (`0..1`), reject unsnapped extreme-skew (>12°) edges, and validate convexity/bounds before `warpPerspective`.
- `src/strata_python/photo_meta.py` (**new**), `tests/unit/test_photo_meta.py` (**new**): `PhotoDate`, `PhotoBackMeta`, `normalize_back_meta`, `format_date_slug`, `format_photo_filename`, `build_png_text`, `write_photo_with_metadata`, `read_photo_metadata`.
- `tests/unit/test_tone.py`, `tests/unit/test_scan.py`, `CHANGELOG.md`: updated unit tests and changelog.

## 2026-12-11 (audio_align and audio_split)

**`audio_align` and `audio_split` under the `[audio]` extra (#215).** Extracted the app-independent multi-clip audio alignment and backing-track splitting DSP from `strata-reels` so any app can align recordings to a reference track and decompose bleed without duplicating numpy/ffmpeg code.
- `src/strata_python/audio_align.py` **new**: `align_pair` (GCC-PHAT, Chroma CENS, transcript word-bigram fallback with O(D log D) sliding-window clustering), `measure_sync_curve` (sliding-window drift ppm, Theil-Sen global speed ratio, and piecewise `sync_points`), `chroma_cens`, and `decode_mono` via `media.ffmpeg`.
- `src/strata_python/audio_split.py` **new**: `subtract_reference` and `split_reference` (exact additive `clean + bleed == mic` with `sync_points` + fine-lag alignment, 90 ms reverb envelope, and critical-band Wiener gain), plus `decode_stereo` and stereo-validated atomic `encode_flac` via `media.ffmpeg`.
- `pyproject.toml`, `uv.lock`, `README.md`, `AGENTS.md`, `CHANGELOG.md`, `tests/unit/test_audio_align.py`, `tests/unit/test_audio_split.py`: added the `[audio]` extra (`numpy>=2,<3`) and full unit coverage.
- Left in `strata-reels`: DB-backed timeline alignment orchestration, FLAC disk caching (`ensure_split` / `precompute_all`), and timeline document mutations.

## 2026-12-11 (rectify photographed prints)

**`scan.rectify_photo_quad` / `PhotoRectify` (#214).** Phone pictures of physical prints sit at perspective angles on tables or partially extend to the camera frame edge, where pure edge detectors grab interior curtains/banners.
- `src/strata_python/scan.py`: add `PhotoRectify` and `rectify_photo_quad` taking normalized `0..1000` corners (`tl`, `tr`, `br`, `bl`), snapping non-frame edges to collinear sub-pixel OpenCV LSD segments in original-image coordinates, and warping with `cv2.getPerspectiveTransform` + `INTER_LANCZOS4`.
- `tests/unit/test_scan.py`: add `test_rectify_photo_quad_warps_keystone_and_handles_full_frame` covering tilted trapezoids, full-frame passthrough, high-res frame-flush preservation, `snap_lsd=False`, and small-area fallback.
- `CHANGELOG.md`: document `scan.rectify_photo_quad` / `PhotoRectify`.

## 2026-12-11 (best_of_n follow-ups)

**`best_of_n` limits, n-best, concurrency and choice counts (#201).** The list left over from #195, in the same PR.
- `src/strata_python/stories/checks.py`: the loop's constants are arguments (`stop_total`, `stall`; `stall` counts rounds with no accepted change in all, as before, not in a row); `max_calls` and `budget`/`cost` are checked before each edit call so one round can finish past them (documented), the draft is always judged; n-best treats a list answer as several patches of one round, each scored from the same parent; `concurrent` runs the draft's judge and the first edit together on two threads (the first edit then only knows code blockers, which is why it is opt-in); `Candidate.weights_version`; `_choice_counts` and `DEFAULT_CHOICE_COUNTS` for the per-kind choice counts.
- `tests/unit/test_stories.py`, `test_stories_store.py`, `test_stories_web.py`: the fixtures' sequence question has three cards now, since two is a problem by the new rule.
- Not done: the judge sound-alike prompt conflict (that is in strata-models' `story-judge` presets, #202's repo) and `StoryStore` saving `weights_version` per candidate (scores already carry `weights`).

## 2026-12-11 (round items and matrix)

**`stories.rounds` and three exercise checks (#192).** Asked for with the stories series, built into the same PR.
- `src/strata_python/stories/rounds.py` **new**: derivations from events, relations, quantities and seeds, a round type table, computed affordance tags and the matrix check. Two events in one sentence count once (a sentence cannot tell them apart), a route needs three places, a cause match needs two cause relations (one is nothing to match), a true/false false statement swaps a fact's first `must_say` phrase for its seed's first wrong answer. `check_matrix` is deliberately two-sided: a tag the code cannot back is as much a bug as a builder the tags do not predict.
- `src/strata_python/exercises.py`: `check_scene`, `check_route`, `check_pairs`, beside `check_labels` and `check_order`, whose reasons they reuse.
- `tests/unit/test_stories_rounds.py` **new**: one example story, a test per round type, the matrix and the checks.
- Not done: the matrix of the 13 trial stories (the packs are in learning-research, not reachable from here), per-level offering data (`levels` is empty for every row: the level names are the app's), and a `tag-story` role.

## 2026-12-11 (stories web)

**`stories.web`: the review routes (#191).** Asked for with the stories series, built into the same PR as `stories.build` at Jonathan's word.
- `src/strata_python/stories/web.py` **new**: `add_stories`, shaped like `workflow.web.add_workflow` (lazy store and queue, `ApiModel` answers, a `Page` with a cursor, errors through `add_error_handlers`). The edit route only queues the job: running the `edit-story` role needs the app's weights and known words, so the handler stays the app's.
- `src/strata_python/stories/store.py`: `page`, review marks (`marks` table), soft `delete_candidate` (`deleted` column; candidates stay immutable, they are hidden). The cursor is `at|id`, so stories added while paging neither repeat nor vanish.
- `tests/unit/test_stories_web.py` **new**: a real uvicorn (`live_app`) over real SQLite, a real queue and real HTTP requests, with an app login guarding the routes; `tests/unit/test_stories_store.py`: page, marks, delete.
- Not done: a handler for `EDIT_JOB`, and the per-round review marks are free text targets (`round:gap`), not validated against `ROUND_KINDS`, so an app can mark what it likes.

## 2026-12-11 (stories build)

**`stories.build`: say a story and time its words (#190).** Asked for with the stories series: each sentence needs a clip and word times so a word can be highlighted, a clip cut and the reading checked.
- `src/strata_python/stories/build.py` **new**: `build_story` composes what exists rather than adding a second clip system: `speech.build` makes and keeps the clips (so idempotence, a recording standing over a made clip and per-line failures are its rules), `transcribe` hears each, `wer.word_errors` checks the words, and `_timeline` validates the times (in order, inside the clip, up to 0.1 s of overlap trimmed, more refused). A failing sentence is returned unbuilt and reported, never half kept. `lead_and_last` is the usual `split`; words of the later clip are offset by the earlier clip's length. `build_handler` is the queue handler (a misheard line is in the result, not an exception, so the queue does not retry it).
- `src/strata_python/stories/model.py`: `Sentence.clips` (default empty).
- `tests/unit/test_stories_build.py` **new**: real WAVs and a real ClipStore, the roles through `fake_models` over HTTP, the handler on a real SQLite queue.
- Review (cubic): non-finite word times are refused; `build_handler` saves a failed rebuild too and raises after saving when a call raised (service down), so the queue retries it, while misheard or badly timed lines stay in the result; the docs say `params`/`model` alone are not compared (pass `now`) and no longer claim a web extra (there is none).
- Not done: a clip-length check against the audio itself (the time check uses the stored clip length, which `ClipStore.put` already read from the WAV).

## 2026-12-11 (round support)

**`stories.supports`: which rounds a story can feed, and why not (#199).** The model, its slots and its `support` row came with #194; what was missing was the per-kind answer with a reason.
- `src/strata_python/stories/model.py`: `ROUND_KINDS`, `Support`, `supports(story, kind)`; `support(story)` is now defined from it. Structure, not labels: a gap question needs three choices (the word and two wrong ones), order needs three events in different sentences or a three-choice order question, a cause link must join two events the story has, a quantity must be about an entity it has.
- `tests/unit/test_stories_model.py`: the row agrees with `supports`, each failing case names its reason, an unknown kind raises.
- `tests/unit/test_stories_store.py`: the module docstring names both backends (a review nit from #205).
- Not done: level bounds per round kind (the issue asks for them; the source, learning-research's `rounds.json`, is not reachable from here, and inventing numbers would be worse than leaving them out) and the strata-models preset changes (another repo, #202).

## 2026-12-11 (story candidate store)

**`stories.store`: keep stories, candidates and scores (#200, closes the duplicate #189).** Asked for with the stories series: a `best_of_n` run is lost when it ends, a re-judge costs a model call, and a change of weights should not need one.
- `src/strata_python/stories/store.py` **new**: `story_tables` (stories: the only mutable rows; candidates: immutable; scores: append-only; runs) and `StoryStore`, modelled on `captures.store` (table factory in the app's models, injectable clock, `Conflict` on a changed brief). `rescore` runs `score_candidate` over the stored story and reading, so it cannot drift from a fresh run; `eligible_best` skips unjudged candidates and `rejected` copies and, when any candidate has every key fact, everyone without one. `story.chosen` (a person) and `story.auto` (the machine) are separate, so a new run never overrides a person.
- `tests/unit/test_stories_store.py` **new**: on real scratch databases (SQLite here, Postgres with `STRATA_TEST_PG`).
- Review fixes: `save_run` sets `auto` from the eligible pool (an all-unjudged run leaves it None, not an unjudged candidate), `rescore` materialises `known` once so every candidate gets the same word list, and the tests now fail if rejected or unjudged candidates were allowed to win.
- Second review round: `rejudge` and a whole-story `rescore` re-pick `auto`; a one-candidate `rescore` leaves it, since totals under different weights are not comparable (documented on `rescore`); a score and the re-pick it causes commit in one transaction under a lock on the story row (an UPDATE that changes nothing, as `recommend.store` does), so concurrent writers re-pick one after the other, and a missing story is a `KeyError` for every write.
- Third review round (strata-agent): `add_manual` re-picks `auto`; `create` conflicts on a different band too (not status, which `set_status` moves); `runs(story)` reads the run rows back; the fixture now runs on SQLite and Postgres like `recommend.store` (28 passed locally against a throwaway Postgres); CHANGELOG corrected on how `save_run` sets `auto`.
- Not here: the migrations (the app's, like the captures tables) and moving the app's own store over (#202).

## 2026-12-11 (story client helpers)

**`clients.models`: typed helpers for the strata-models story presets (#198).** Asked for with the stories series: the loop takes callables, so the shortcuts that build the contexts, call the role and parse the answer belong beside the other role shortcuts.
- `src/strata_python/clients/models.py`: `STORY_ROLES`, `write_story`, `judge_story`, `edit_story`, `run_story`; they call `run` with `{"preset", "context", "max_tokens"}` as `ask(None, ..., preset=, context=)` does, take the parsed `json` (or the text when it parses as an object), and return None on `JobFailed`, `Unavailable`, a timeout or a non-object, with a log line.
- `tests/unit/test_clients_models_stories.py` **new**: against the `fake_models` stand-in over real HTTP: each call's role, preset, app, priority and context, failure cases, and `run_story` improving a weak draft through the real `best_of_n`.
- Correction to my first version: I had guessed the presets ran on `write` and `judge-text`; strata-models (read after the project added it) has a role per step (`write-story`, `judge-story`, `edit-story`) and presets `story-*-v1`, with the write context being the spec itself (not wrapped) and `max_tokens` 3500 as its evals pass. `STORY_ROLES` and the tests follow it.

## 2026-12-11 (stories model, joined to the checks)

**`stories`: the story model and pack file (#186, first of the stories series in #193).** Asked for: one typed model of a story and everything a round needs from it, shared because stories may serve other apps; the checks, loop, store, build, web routes and rounds (#187 to #192) build on it.
- `src/strata_python/stories/__init__.py`, `model.py` **new**: frozen dataclasses (`Story`, `Sentence`, `Entity`, `Fact`, `Event`, `Quantity`, `Relation`, `Hook`, `Seed`, `Question`, `Pack`), one codec over the type hints for load, dump and JSON Schema (unknown keys refused), `problems`/`validate` (ids unique and resolving, keys among choices, sequence keys a permutation, slots with an entity, word times in order), `support` (the round-support row), `load_pack` (.json and .toml) and `dump_pack` (JSON).
- `tests/unit/test_stories_model.py` **new**, `tests/utils/stories/hat-reception.json` **new**: a worked pack with invented names; every check with a failing story; TOML and JSON round trips.
- Review fixes (strata-agent on #194): `problems` runs the same codec check `dump_pack` does (so a kind outside its list or a wrong type is a problem), refuses negative word times and a question without choices; a whole number too big for a float is a `StoryError`; the schema pins `version`. Earlier (cubic): `problems` also refuses non-finite quantity values and word times, and `Pack.version` defaults to `PACK_VERSION`; `version` other than 1 is refused; NaN and infinities are refused; a share or comparison needs `of`; a position needs its preposition; slots are checked in question prompts and choices too; `dump_pack` refuses a non-`.json` path instead of writing JSON under a `.toml` name.
- Merge with main (#195 added `stories.py`, the scoring and best-of-N helpers, at the same time): `stories.py` became `stories/checks.py` (`git mv`, so its history stays) and `stories/__init__.py` re-exports both, so every 0.7.4 import still works; `tests/unit/test_stories.py` imports `checks as stories` for its private `_has`.
- Not done: the example is written fresh, not migrated from learning-research (not reachable from here), so its ids may differ from `hat-reception.json` there. `AGENTS.md` layout line added.

## 2026-12-11

**`film_looks` and `tone`: shared OKLab film looks, black-pinned tonal shaping, and frequency-separated AI detail blending** (asked for: shared code across `strata-stills`, `strata-reels`, and `strata-scan` for period-faithful scanned-photo enhancement).
- `src/strata_python/film_looks.py` **new**: pure-Python OKLab/OKLCh analytic looks moved from `strata-reels/src/app/film_looks.py`, plus `LOOKS` registry.
- `src/strata_python/tone.py` **new**: edge-preserving tonal operators extracted from `strata-stills/src/stratastills/look/apply.py` (`guided_base`, `local_tone`, `curve_knots`, `clarity`, `vignette`, `skin_rotation`), black-pinned shadow recovery (`pin_blacks=True`, `anchor_black_white`), `plan_photo_enhance` policy for `photo-context-v1` + `colour-estimate`, fast 3D LUT `apply_film_look`, and `frequency_blend_detail` (DIS optical-flow alignment + 3-band Lab pyramid keeping real film grain & low-frequency colour while blending mid-frequency detail).
- `tests/unit/test_film_looks.py`, `tests/unit/test_tone.py` **new**: unit tests with 96–98% coverage.
- `AGENTS.md`, `CHANGELOG.md`: layout line and release notes.

**`scan`: shared scanner streak removal, photo cropping, rotated-pass pairing, and artifact-masked merging** (asked for: shared code in strata-python for `strata-scan` documents & dual-pass scanned photos, and reusable by `strata-stills`).
- `pyproject.toml`, `uv.lock`: new optional extra `vision` (`opencv-python-headless>=4.10,<6`, `numpy>=2,<3`), included in `dev` so the test gate checks it.
- `src/strata_python/scan.py` **new**: `active_scan_rows`, `find_streaks` (bright stuck-pixel and mid-grey/dark glass-dust vertical streaks on the active scan strip before rotation, ignoring pure-white ADF bottom padding and step edges), `streak_mask`, `remove_streaks`, `crop_scanned_photo` (linear lamp-falloff bed model + shadow edge trim), `estimate_affine`, `pair_rotated_scans` (rotation-invariant SIFT + RANSAC pairing keeping original front/back adjacency), and `align_and_merge_scans` (ECC affine refinement for anisotropic ADF feed stretch, streak + local-median dust/hair outlier masking, feathered merge, Telea intersection inpainting, and common-footprint crop).
- `tests/unit/test_scan.py` **new**: synthetic ADF pages, bright + dust streaks, shadow trimming, 90°-rotated pairing, dual-pass streak/dust removal, grayscale and edge-case coverage.
- `AGENTS.md`, `CHANGELOG.md`: layout line and release note.

**`stories`: the story scoring and best-of-N loop, shared** (asked for: common code in strata-python, used by strata-models and the apps).
- `src/strata_python/stories.py` **new**: the typed, standard-library-only port of strata-models' `stratamodels/stories.py` (jburnhams/strata-models#310) plus `weakest`, `blockers`, `Candidate`/`BestOfN` and `best_of_n`. The word list and the weights are arguments, not files: no path and no config file here (`DEFAULT_SCORING` is replaceable as a whole). The eval-only parts (planted faults, `[score]` params) stay in strata-models.
- `tests/unit/test_stories.py` **new**: checks, score and gate, patches, the loop with plain functions for the judge and editor.
- `AGENTS.md`, `CHANGELOG.md`: layout line and release note.
- Not done: strata-models still has its own copy; it switches to this module after the release.

**`fake_urlopen` reaches `http.Http`.** Found moving Tubes from 0.2.29 to 0.7.2: eight of its tests that go through `Http` (YouTube, iPlayer, related) failed with "could not be reached", because `Http` has opened through its own redirect-safe opener since the redirect-safety change and the fixture only patched `urllib.request.urlopen`.
- `src/strata_python/http.py`: `_OPENER` is now the public `OPENER` (pyright refuses a private name used from the plugin); `mcp_auth` keeps its own private one.
- `src/strata_python/pytest_plugin.py`: the fixture also routes `http.OPENER.open` to the fake.
- `tests/unit/test_testing.py`: an `Http` call is answered by the fixture.
- `CHANGELOG.md`: Fixed line.

## 2026-12-10

**`keyset`: cursor paging under any sort.** Asked for (tubes search filters, jburnhams/tubes#122): sorting a library by views and length while still paging by cursor. Tubes wrote the SQL in `library.videos`; every list app with a sort will need the same, so it lives here.
- `src/strata_python/keyset.py` **new**: `after` (the WHERE for rows after an id, key read from the table by id) and `order_by`. NULL keys are the app's to wrap so unknown sorts last both ways; a cursor row that has gone ends the list.
- `tests/unit/test_keyset.py` **new**: real SQLite, every page size over ties and unknown keys, the SQL text, a gone cursor row.
- `AGENTS.md`, `CHANGELOG.md`: layout line and release note.

## 2026-12-09

**`effects` `camera`: rostrum camera and handheld.** Asked for (reels): a filter that pans and zooms over whatever is under it, keyframed with easing, that records how much of the source it used so a later step can upscale harder, and later a handheld look and the motion of a measured clip. Plan: `ken-burns-plan.md` (the maintainer chose pre-fit and waypoints).
- `src/strata_python/effects/camera.py` **new**: settings (`waypoints`, `interpolation`, `shake`, `shake_rate`, `breath`), schedule (`cx`, `cy`, `zoom` curves; eased, or a monotone cubic through the points with the zoom in logarithms; a seeded wobble of four sines per axis with headroom), `windows` (pixels, kept inside the frame and the output's shape), `summary` (the ratio metadata), and the ffmpeg filters. `zoompan` rounds to whole pixels (measured: groups of four identical frames on a 0.25 px step) and `crop` with a changing size hangs ffmpeg 6.1 after it, so the picture is enlarged first only if the smallest window has under 1.5 pixels per output pixel, and the path is a piecewise-linear expression of the frame number from a few knots. `perspective` is sub-pixel but was 34 dB against 45 dB for `zoompan` on a 2x zoom, so it is not used.
- `src/strata_python/effects/__init__.py`: registered; `stage`, `pre_fit_filters`; the camera refuses the post-fit dispatcher. `params.py`: `waypoints` kind. `render.py`: pre-fit effects go before the fit scale on the cut's display-shaped picture; `Output.effects` refuses them; the manifest gets `camera`.
- `tests/unit/test_camera.py` **new**: settings, ease kinds, smooth path, handheld, windows, summary, knots, and two real renders (a 2x hold on a 4K frame matches the same render of a pre-cropped file above 36 dB and zoom after the fit is 6 dB worse; a slow handheld move changes on every frame).
- Correction to the plan: the first sharpness test compared against a truth made outside the render and read 27 dB for both, because the render also converts colour; the test now compares two renders through the same pipeline.
- Review fixes (strata-agent on #178): `zoompan` takes a window of the picture's own shape, so a source of another shape than the output (the common SD tape into HD) was stretched; the working picture is now padded with black bars to the output's shape before it (the window never reaches them), found by a render test of a 768x576 cut into 16:9 that read 21.6 dB against a pre-cropped truth before and passes at over 30 after. `summary`'s waypoint index ignored the schedule's origin; a late camera reported the last window for each waypoint. Two cameras on one cut are refused (the second would read geometry the first changed). A test assertion that could not fail now checks the ratio.
- Not done: measuring a clip's motion (the track type and its playback, and handheld roll, are done; the measurement is not), video sources longer than a few thousand frames (a long noisy path is written coarser until it fits).

**A look on one cut (`Cut.look`), for reels' colour studio** (requested for an app's per-project look on a source).
- `src/strata_python/grade.py`: `cut_look_filters` (a `lut3d` in the cut's linear chain) and `blended_cube` (strength baked into the table, because a cut's chain is re-run on its own for focus blends and cannot split and `blend` as `look_graph` does). `src/strata_python/render.py`: `Cut.look`, applied after `fix_filters`, named in the cut's manifest entry. Tests in `tests/unit/test_grade.py` and `tests/unit/test_render.py` (a real render: only the looked cut is darker).
- Baked strength matches the blended one only up to rounding; the whole-edit look keeps `look_graph`.

**`effects` `pause`: a paused VHS tape.** Asked for (reels): a filter item that freezes the picture like a paused tape, with a pause sign, judder and tape artifacts, that holds its frame for its whole length even where no clip is under it, and that other filters can stack on. Plan: `paused-vhs-plan.md` (answers: cover what is under it, hold the frame at the start, blocky sign, mute plus hiss, one effect with the VHS preset inside).
- `src/strata_python/effects/pause.py` **new**: settings, schedule (`hold`, `flip`, `sign`, `thump` events plus `vhs.schedule` with a stopped-tape preset whose constant wear scales with `intensity`), video filters (`freezeframes` on a split of the stream, field line-doubling and a one-field-lower copy overlaid in the flip spans, the sign as `drawbox` runs of a 5x7 font, the noise band as a moving crop with `noise` overlaid with a horizontal wobble, then `vhs.video_filters` on the embedded schedule), audio filters (a `volume` expression over the stretch) and the generated stem.
- `src/strata_python/effects/__init__.py`: registered; the dispatchers route `pause`.
- `tests/unit/test_effects.py`: schedule, settings and the word check, the sign inside its corner, sound, a hold over a gap that stays one frame to the end with the frames before it the input's own, the flips and the blinking sign.
- `src/strata_python/effects/sound.py` **new**: `gain` and `hiss` as effects of their own (requested: audio filter items beside the picture ones; a picture effect's sound should be a separate, linked, reorderable item). `hiss_into` is shared with `pause`. `has_sound` is true for a gain and for a pause that mutes, because the render's sound pass is gated on it (a pause with no stem but a mute used to leave the footage's sound untouched: found by the gain test).
- Known limits: the band's strength does not grow over the hold (no per-frame curve yet); the sign's colour goes through ffmpeg's RGB to YUV default matrix. Not yet run on real tape.

**Why a render sometimes differed between identical runs on Windows.** The byte-repeat test (`test_the_same_effects_give_the_same_bytes_...`) failed on the Windows leg only, about one run in four.
- Found by diagnostics run on that runner (draft PR #169, closed): the picture was identical every run (stream md5); the render's audio graph run alone, as PCM and as AAC, and the generated WAV, were identical every run; in the real render the audio stream differed. Taking one filter out at a time: the render repeated (1 distinct of 14) only without `vibrato`; with it, 2 to 5 distinct of 14 in every form (as is, no `enable`, after an `aformat` to double, depth 0), and an AAC "Input contains (near) NaN" error when the limiter was also removed, so it hands on garbage samples. Linux (ffmpeg 9.0.2) was 1 distinct in all of them.
- `src/strata_python/effects/vhs.py`: no `vibrato`; `warble` is applied to the generated sound's tones instead. `tests/unit/test_effects.py`: the byte test renders six times, and a test that no sound filter is `vibrato`.
- Not verified here: that the Windows leg is stable after the fix beyond CI runs (the cause is established by the removal test, 14 runs each, not by reading ffmpeg's source).

**Review fixes on PR 164**

- `src/strata_python/captures/store.py`: SAFE_ID without `:`, put via temp file then row then rename, delete tombstone first, bool-free strokes, docstring example.
- `src/strata_python/exercises.py`: empty-repeat bound, `check_beat` origin, `check_extreme` bounds.
- `tests/unit/test_captures_store.py`, `tests/unit/test_exercises.py`: a test for each.

**`test_gitrepo`: the timeout test no longer races.** `test_a_git_that_runs_too_long_is_stopped` ran `git log` with a zero timeout, so it only raised if git was still running at the first poll; on a fast runner git exited first and it failed intermittently. It now runs a git alias that sleeps and asserts it was stopped quickly. Files: `tests/unit/test_gitrepo.py`.

**`exercises.check_polygon`: the dot grid's check (strata-react `DotGrid`, #510).** Asked for with the remaining Flashtap scenes: a shape copied by its corners needed a server check. Files: `src/strata_python/exercises.py`, `tests/unit/test_exercises.py`, `CHANGELOG.md`.

**`captures.store`: capture-only speech and ink (#162).** Asked for (Flashtap, "yes and yes" to building capture-only speech and ink): a shared store so a child's recording or handwriting is kept, a grown-up rates it, and a model's verdict can be added later (strata-models, deferred), with retention rules because both are personal data.
- Design decisions: bytes in files under `root` with a row to index them, never in a table or git; a tombstone row after `delete` so the outbox's retry cannot restore a deleted capture; ratings and verdicts are separate tables and never merge, so the app chooses which counts; the same table pattern as `recommend.store` (`capture_tables(metadata)` into the app's own models and migrations).
- `src/strata_python/captures/__init__.py`, `src/strata_python/captures/store.py` **new**; `tests/unit/test_captures_store.py` **new** (real SQLite and real files); `AGENTS.md` layout line.

## 2026-12-08

**`effects` `focus`: depth and length from how different the shots are.** Asked for: for two shots that are close together the blur only needs to be deep and long enough for the colours to meet.
- `src/strata_python/effects/blend.py`: `mean_image`, `difference`. First attempt used 4 x 4 cells and a tight chroma scale: a busy synthetic clip measured 0.3 against itself 12 frames on. Recalibrated on real tape (12 x 12 cells; adjacent 0.1, one scene 0.4, same room 0.55, other places 0.65 to 0.95).
- `src/strata_python/effects/focus.py`: `adapt`, `difference`, `min_depth`, `min_length`; `_effective` scales peak blur, lead, ramp, tau, blend and zoom together and is read by the schedule, the filters and the sound, so they cannot disagree.
- `src/strata_python/render.py`: `_picture` (a cut's picture before its effects, shared), `_fit_transitions` and `_measure`: before the cuts are built, the pair's two sides are looked at (six frames each, shrunk to 48 x 36, through the same picture chain) and both halves get the number.
- Caveat: the measure is a heuristic on three numbers; two different rooms with similar light can score low and get a shallow pull, and it can be set by hand.

**`effects` `vhs`: heaviness over time, interlacing, scan lines and resolution.** Asked for after the rework: start, middle and end heaviness so the damage can ease in or out, and VHS interlacing and a scan line and resolution look.
- `src/strata_python/effects/vhs.py`: the envelope (`_base`, `_presence`); schedule version 3. A wait drawn at a quiet start leapt the heavy middle of a short span (no fault for four of six seconds), so where heaviness varies the wait is spent at each moment's rate. Picture settings as filters after the damage: resolution as a scaled copy blended in; interlace as one field taken from the frame before; scan lines on luma only with the light given back (`drawgrid` darkened all three planes and drained the colour).
- Not done: line doubling or loss of resolution that grows with heaviness (only softness does), bloom.
- `src/strata_python/render.py`: `RECIPE` 4. `tests/unit/test_effects.py`: the envelope, faults in the middle of a short ease, clean frames where it is 0 with all wear on, scan lines, detail and line doubling, interlace per field order.

**`exercises`: answer checks for the new strata-react exercise components (#161).** Asked for (Flashtap creative-exercises round): common code goes in strata-python and judging that needs a model goes through strata-models, so every deterministic check the new components need lives here once, for every app. The round's proposal is in the Flashtap project files (`creative-exercises-proposal-2026-12-08.md`); the components are strata-react #496 to #503.
- Design decision: one `Verdict` type with a fixed near-miss word instead of a sentence, so an app counts reasons the way Flashtap reads distractors; GridWorld is judged by running the program here (predict, fix and build rounds share it), and scene rules are pure functions the component draws from, so a picture cannot disagree with its mark.
- `src/strata_python/exercises.py` **new**; `tests/unit/test_exercises.py` **new** (every branch, every reason; the module is at full line coverage).
- Done next: the captures store (#162), below.

**`hwenc` and `Output.encoder`: a hardware encoder where there is one.** Asked for (reels timeline preview; Jonathan: do the same as strata-360, which picks VideoToolbox on macOS and NVENC on Windows and falls back to software). Written fresh here, not copied.
- `src/strata_python/hwenc.py` **new**: `hardware_h264()` (the platform's encoder only if ffmpeg lists it and a one-frame test encode succeeds, since a build lists NVENC with no card), `video_args(encoder, preset, crf, bitrate)`; `STRATA_ENCODER=software` forces software.
- `src/strata_python/render.py`: `Output.encoder` (`software` default, so renders stay bit-exact) and `Output.bitrate`; `to_json` adds them only when asked, so an app's key over it does not move; the x264 VUI parameter only for x264; the manifest records `encoder_used`. Decode acceleration is not touched: the render's filters and frame-exact seeks stay on the CPU path.
- `tests/unit/test_hwenc.py` **new** (platform choice, a listed encoder that does not work, the environment switch, the options; the card is stood in for, the real probes run), `tests/unit/test_render.py` (auto on this machine, the JSON unchanged for software).

**`render.Gap`: a stretch of black and silence between cuts.** Asked for (reels timeline render): a project timeline can leave gaps between shots, and render joined cuts with none, so the file's time would not be the timeline's (and filters placed on the timeline would land late).
- `src/strata_python/render.py`: `Gap(length)`; `render` takes `Cut | Gap`, a gap is a `color` source and `anullsrc` for its frames and samples (rounded once from the edit's start like a cut's), listed in the manifest; the first item must be a cut because it gives the output's size and rate.
- `tests/unit/test_render.py`: a gap between two cuts is black, silent and exactly as long, and the cuts after it are on time; a leading, empty or sub-frame gap is refused.

**`effects`: a focus transition you cannot see the cut in, and VHS damage that goes as far as destruction.** Asked for after running 0.5.11 on real tape: a slower and far more exaggerated breath on both sides of the cut, a blur near absolute that blends into the next shot by how colour is perceived (not through grey); VHS with an intensity, several faults at once, ghosting and colour shifts, usable as a transition that eases away to reveal the next scene. The run on tape had also shown dropouts frozen for a whole event, a tear that was a hard rectangle with a regular comb, no noise along the bottom, and a head-switch band hidden in the capture's black lines.
- `src/strata_python/effects/blend.py` **new**: the crossfade in OKLab's polar form. Hue moves by chroma-weighted progress (a grey takes the other hue at once); one turn direction for the whole picture, fading to a straight OKLab mix near the opposite way round, or neighbouring pixels would take different ways and draw an edge. Plain Python at an eighth of the size: nothing finer survives the blur.
- `src/strata_python/render.py`: pictures are written into the graph after every cut's chain is known; at a focus pair the frames either side are made in a pass of their own and take the place of the cut's (no handles in the source are used: a cut's end is often a scene change). That pass decodes the whole of the first cut again. `RECIPE` 3. The footage's loudness is measured where an effect's sound follows it.
- `src/strata_python/effects/focus.py`: breath as the absolute value of a damped swing, mirrored before the cut; zoom by `perspective` (sub-pixel) ahead of the blur, so the capture's black edges do not smear in.
- `src/strata_python/effects/vhs.py`: rewritten. One `geq` pass an event could not carry ten faults at once, so line shifts go into one `displace` map and everything painted into one layer and mask, written as `.y4m` files (a quarter width, half height; about 4 MB a second of effect at SD).
- Found on the way: a side input of `displace`/`maskedmerge` whose colour tags differ from the picture's is converted to match, which turns a map of shifts into another map (the whole picture moved), so every input is labelled alike. `convolution` in `row` mode left some frames untouched (ffmpeg 9), so ghosts are a shifted copy blended in.
- `tests/unit/test_effects.py`: per fault, frames outside events identical; dropouts move; tracking noise only at the bottom; the same destruction over swapped footage is the same picture at the cut; no step in the recovery; blend colours; no frame-to-frame jump at a focus cut.
- Review of the pull request: stored settings from the last version still load (`cluster` and the old bounds kept); per-frame commands sit right beside the filters they drive (past a multi-input filter they landed on other frames, and not the same ones each run: the Windows leg caught it as different bytes); `perspective` counts every frame from 1, so the zoom is timed from that; side streams are written only when read and start where the effect does; level measured from the sound the cut plays.
- Left for later: how the damage sounds has been measured, not listened to; temporary files grow with an effect's length; roll and tear are still drawn per output line, not per field.

**`effects`: VHS damage and focus pulls, with their timings as data.** Asked for (reels effects thread): a VHS look with exaggerated sync-loss scrolling, static and tearing, and a focus transition (out of focus, a breath, into focus), all configurable and each outputting its timings so matching audio effects can be driven from them. The app (strata-reels) owns the concept of a filter as a timeline item; this is the ffmpeg implementation that is reusable.
- Design decision: every effect is `schedule(params, seed, duration, rate)` (pure: events and per-frame curves) then readers of the schedule: picture filters, generated sound, cue sheet. Picture and sound cannot disagree, timings are testable without pixels, an editor can draw them before rendering.
- Spike first (scratch, ffmpeg only, synthetic footage because the container has none of the tapes): geometry on native YUV planes with `geq` (using each plane's own `W`/`H`) and one `enable`-gated filter per event leaves frames outside events bit-identical to the input (an RGB round trip changed every frame by a level or two) and cost 35 against 208 ms a frame at 720x576; `sendcmd` driving `gblur` from the curve is frame-accurate. The first static sound faded in slowly and began 60 to 75 ms after its event; its attack is now 4 ms. A focus pull's `SSIM` across the cut was a poor check (two unlike pictures), so the test measures sharpness on both sides of the cut instead.
- `src/strata_python/effects/` **new**: `params.py` (settings declared once with label, bounds, unit, choices and group; checked on construction; `schema()`, JSON round trip), `schedule.py` (`Event`, `Schedule` with `shifted`, `cues`, JSON), `vhs.py`, `focus.py`, `__init__.py` (registry, `Applied`, `make_schedule`, `video_filters`, `audio_wav`, `audio_filters`, `has_sound`).
- `src/strata_python/render.py`: `Cut.effects`, `Output.effects`; effects apply after the cut's final scale and pad (so pixels in settings are the output's), generated sound is mixed through `_effect_sound` (processing filters first, then each stem, limited), effect files live in a temporary folder that outlives the ffmpeg run; manifest gains `cuts[].effects` and `effects`. `render` is now a thin wrapper around `_render`. A render with no effects is unchanged.
- `tests/unit/test_effects.py` **new**: settings and schema checks, schedules (seeded, on frames, inside margins, ordered), and against the real ffmpeg: frames outside events identical and every event frame changed, same bytes twice, sound onsets within a frame of events in the rendered file, both sides of a focus cut blurred and sharp again after, the sound softened at the cut.
- CI correction (PR #159): the focus test's blur threshold (a third of the unblurred sharpness) failed by a hair on the runner's ffmpeg (0.36); a blurred frame there still has a third of the edge energy because a 3% lens zoom shifts the picture, so the check is half, which still fails a picture that is not blurred.
- Second CI correction (PR #159): the Python 3.11 leg failed at import because the test file annotated `array.array[float]`, which 3.11 cannot subscript at runtime; it is a string annotation now.
- CodeRabbit review on #159, each checked against the code and fixed: a focus effect on part of a cut left the blur (and the low-pass) at its last value after the span, so the command files now end by putting both back; two uses of the same effect had the same filter name and `sendcmd` hands a command to the first filter of a name, so each use now has a name of its own (`focus-<hash>-<n>`); `gblur=sigma=0` copies 0 into `sigmaV`, so the blur was horizontal only (found by the vertical-sharpness check now in the tests): both sigmas are driven; the lens zoom ignored where the breath is clamped to sharp (now `max(0, ...)`); a temporary folder with an apostrophe in its path made every focus render raise (written unquoted with each special character escaped for both parsers, tested with such a folder); an effect that started inside a cut had its sound start at the cut's start (the stem now runs from time 0 of the cut or edit); `dropout_lines=6.0` from JSON failed later in `range` (whole floats are made ints) and `nan` passed the bounds (non-finite values refused); `Rendered.effects` was inserted before `output`, breaking a positional call (moved after it); an effect-free render no longer needs a temporary folder.
- Left for later, on purpose: a lens-disc blur with bloom (ffmpeg's `gblur` is Gaussian), a GPU renderer, a judged comparison on real tapes, effects on a cut that span a cut boundary (use `Output.effects`), speed-dependent audio effects.


**`grade`: colour for `render`, and the colourspace fixed.** Asked for (reels colour thread): neutralise each shot, then one look chosen for the whole output, with a preview to check it. This is the strata-python half of step 1: the fix and the look as ffmpeg filters, so reels can try a LUT on a real render.
- `src/strata_python/grade.py` **new**: `Grade` (levels, white balance gains, saturation), `Look` (`.cube` or Hald PNG, with a strength), `source_colour`/`to_709`, `.cube` read and write.
- `src/strata_python/render.py`: `Cut.grade`, `Output.look`, the 601 to 709 step per cut, output tagged BT.709, `RECIPE` 2, the look after `concat` (a Hald picture as one more input).
- `tests/unit/test_grade.py` **new**: pure checks, and flat colour patches through the real ffmpeg (HD unchanged and tagged, SD converted, grey unchanged, a grade, an identity look changing nothing, a swap look and its half strength, a Hald picture, one look over two cuts). The Hald test caught a real fault: ffmpeg 6.1's `haldclut` swaps red and blue on planar GBR (`gbrp`), so that branch converts to packed `rgb24`; `lut3d` and the colour filters are fine on `gbrp` (checked).
- Colour work names the matrix on both sides of every RGB step (`scale=in_color_matrix=bt709` ... `out_color_matrix=bt709`), because the default into YUV is 601 and a round trip through a grade would otherwise shift colours; the identity-look test checks it.
- Left for later, on purpose: no estimator (strata-models), no 1D LUTs or other domains, no per-frame grading. The grade runs in 8-bit RGB (`gbrp`), which is enough for an H.264 8-bit output.
- CI correction (PR #157): the first push failed on the runner's ffmpeg, whose output stream carried the matrix and range but not the primaries and curve, though the same flags tagged all four locally. The BT.709 tags are now also passed to x264 (`-x264-params colorprim=...:transfer=...:colormatrix=...:range=tv`), so they are in the H.264 stream whatever the build does with the codec-context flags.
- Second CI correction (Windows leg): a drive letter's colon in the `.cube` path split the `lut3d` option. The path is now single-quoted for the filtergraph with the colon escaped for the option parser (the `subtitles='C\:/...'` form); a path with a single quote is refused when the `Look` is made.
- CodeRabbit review on #157, all checked against the code and fixed: `blend`'s first input is the top layer, so a partial strength had weighted the *ungraded* picture (the 0.5 test could not tell; a 0.25 test does now); odd source heights reached `colorspace` and were refused (the display scale now makes the height even); a full-range source was labelled TV range without being converted (the display scale names `out_range=tv` and `format=yuv420p`, as a `yuvj420p` stream otherwise stays full range); BT.2020 is converted (HDR transfer is refused with a reason); `LUT_3D_INPUT_RANGE` is validated; the look's SHA-256 is taken before the encode.
- `README.md`, `AGENTS.md`, `CHANGELOG.md`.

**`recommend`: a temperature for single picks.** Replaying a first user's logged decisions through the fixed rule showed what a switch would change: its picker draws by softmax for variety, and the rule always took the best.
- `src/strata_python/recommend/model.py`, `policy.py`: `Preset.temperature`; exact propensities with the slice; `tests/unit/test_recommend.py`.
- Review (CodeRabbit on #151): weights or costs large enough to make a score infinite are refused with that reason.

**README: how an app moves onto `recommend`.** Asked for: carry the engine on to its first user. The two steps (record beside the current picker, then switch) keep a child-facing app unchanged until the choices have been compared. Also the first push to main since a GitHub Actions outage left #150's release run unstarted.
- `README.md`: "Choosing what to offer next".

**`ChatToolCall` keeps Gemini's thought signature.** Found when a Gemini review failed its second turn (400, "missing a thought_signature"): the strata-models service returns the signature with each call, but the typed answer dropped it, so apps could not replay the call.
- `src/strata_python/clients/models.py` (`ChatToolCall.thought_signature`, read in `from_json`); test in `tests/unit/test_clients_models.py`; `CHANGELOG.md`.

**`strata_python.recommend`: the central recommender engine, first version.** Asked for: build the engine the recommender research designed, as a library here rather than an app; Flashtap is to be its first user. Simulation (Flashtap's `docs/choosers.md`) found the proposed learned willingness model no better than Flashtap's current picker, so this is the simplest rung: a fixed rule and a complete decision log, which every later model needs to be judged by.
- `src/strata_python/recommend/` **new**: `model.py` (activity, preset, decision), `policy.py` (eligibility, the scoring rule, the uniform slice with exact propensities, slates valued by a choice model with a "none" option, the fixed-order fallback, replay), `store.py` (decisions, events, snapshots; forget a person).
- `tests/unit/test_recommend.py`, `tests/unit/test_recommend_store.py` **new**: the rule and chances (checked against 4,000 draws), slates, fallback, replay, and the store on SQLite and Postgres.
- Review (CodeRabbit on #150): features must be JSON values and are copied all the way down into the record; a slate no longer lifts an acceptance of 0 to the cap's floor; `observe` and `forget` lock the decision rows, so an event arriving while a person is forgotten cannot be left behind (tested in both orders on SQLite and Postgres).
- Left for later, on purpose: no learned models, exploration by sampling, off-policy estimates or planning beyond the next activity.
- `CHANGELOG.md` (Added), `README.md`, `AGENTS.md` (layout).

**`strata_python.groups`: grouping rows for the cloud-spend breakdowns (strata-models).** Asked for: grouping views over a custom period (by app, request size, model) on the Cloud APIs page, with the generic parts in strata-python and strata-react. Every app's breakdown would otherwise hand-write the same loop and the same size bands.
- `src/strata_python/groups.py` **new**: `Bands` (edges to labels, the labels in order) and `aggregate` (keys, `count`, summed measures, first-seen order).
- `tests/unit/test_groups.py` **new**: band edges and labels, own labels, several keys, no keys, empty input.
- Review (CodeRabbit on #148): `aggregate` refuses `count` as a key or measure and a name used as both (a measure named `count` made the count wrong; a key named `count` lost its value); fractional band edges are labelled "under" the upper edge (`1.5 to under 2.5`) instead of "1.5 to 1.5".
- `CHANGELOG.md` (Added), `README.md` (module table).

## 2026-12-06

**CodeRabbit review of the GitHub client and checkout fixed**
On the pull request: token handling (redirects, plain http), the git environment (caller config kept, repository-location variables cleared), output capped while read, timeouts that hold on Windows, diff drivers and textconv off, case-insensitive fork test, example imports.
- `src/strata_python/http.py` (`_SafeRedirects`), `github.py`, `gitrepo.py` (`_run` reads with threads and a cap; `remove_tree` skips symlinks without `follow_symlinks`); tests in `test_http.py`, `test_github.py`, `test_gitrepo.py`.

**`strata_python.github` and `strata_python.gitrepo`: the shared half of reviewing GitHub pull requests (strata-agent).** Asked for: extend strata-python and strata-agent with what the agent-design review pipeline needs for GitHub PRs, and check out the exact head SHA so a review can read other files and run a build.

- `src/strata_python/github.py` **new**: typed `PullRequest`, `ChangedFile`, `ReviewComment`, `Review`, `IssueComment` and `ReviewLineComment`, and `GitHub` over `http.Http`. Lists are read with counted `per_page=100`/`page=N` loops rather than following `Link` headers, so a proxy that drops them cannot cut a list short; `max_items` bounds a runaway. The only write is `post_review`, which sends `commit_id` so comments anchor to the code read (agent-design `spec/review.md` §8). Merge, close and approve are left out on purpose.
- `src/strata_python/gitrepo.py` **new**: `checkout` fetches the head and base commits by SHA with `--filter=blob:none` into an empty directory, checks the head out detached and verifies `rev-parse HEAD`, and computes the merge-base (the start of the diff, `spec/review.md` §2). `Checkout.git` turns off prompts and the pager and disables `core.fsmonitor`, external diff drivers and hooks, since the PR's content is untrusted. Correction made the same day: the first version also set `GIT_CONFIG_GLOBAL` to the null device, which removed the caller's proxy, CA bundle and credential helper and made a real fetch fail (`could not read Username`) where the caller's own git worked. The repository is one the module just created, so there is no repository-supplied config to distrust; the caller's config stays. The token is an `http.extraheader` in `GIT_CONFIG_*` environment variables.
- `tests/unit/test_github.py` **new**: the real client against the scripted loopback server (paging, headers, the review payload, errors). `tests/unit/test_gitrepo.py` **new**: real git repositories fetched over `file://` (exact commit, merge-base, refusals, token handling).
- `README.md`, `AGENTS.md`, `CHANGELOG.md`: the two modules listed.
- Checked by hand against github.com (not part of the suite, which has no network): `checkout_temp` of the head SHAs of merged PRs 32 of strata-agent and 142 of this repository took about a second each and gave the right merge-base and changed files, and `review_comments`/`reviews` returned CodeRabbit's comments with `line` null on merged PRs (hence `original_line`).

**`strata_python.mix`: ordering, planning and rendering a seamless mix (strata-tunes).** Asked for: an app that joins uploaded tracks into one auto-DJ mix with no silence, with shared code here and the models in strata-models.

- `src/strata_python/mix.py` **new**: `Analysis` (tempo, bar lines, Camelot key, LUFS, where sound starts and ends), `order_tracks` (nearest-neighbour from every start plus 2-opt, cost = log tempo gap with half/double time folded + 0.3 per Camelot step + energy jump), `plan_mix` (runs of tracks that share one tempo within `max_stretch`, hand-overs on the outgoing track's last fitting bar and the incoming first bar, overlap halved for short tracks, plain crossfade between runs), `filter_graph`/`render` (atrim, atempo, gain, qsin fades, a 200 Hz bass swap by splitting each track into two bands, amix and alimiter). Time stays float seconds: the analysis is only accurate to a few ms, so `mediatime` rationals would be false precision. The decision to keep analysis out of this module (it needs a model) and the arithmetic in it (so it tests on synthetic tracks) is the split with strata-models.
- `tests/unit/test_mix.py` **new**: ordering, plan invariants (next track begins when the overlap does, entry and exit on bar lines, speeds within the limit), and the render on real ffmpeg with generated tones: the length equals the plan and `silencedetect` finds none.
- `src/strata_python/clients/models.py`: `music_analysis` shortcut and `MusicAnalysis` result (its `to_analysis()` is the bridge into `mix`); `src/strata_python/testing.py`: a `music-analysis` reply in `MODELS_RESULTS`; `tests/unit/test_clients_models.py`: the request and the typed result.
- `README.md`, `AGENTS.md`: module listed.

**Fixes from CodeRabbit's review of the MCP OAuth client (PR 140).** Asked for: address the findings on the PR 3 head (`f08b184`) and keep CodeRabbit triggered on each push.

- `src/strata_python/mcp_auth.py`: `OAuthTokens` gets an `issuer` field, saved with the tokens and set by every sign-in and refresh. `_refresh` takes the stored tokens and refuses to send the refresh token to a discovered server with another issuer; it signs in instead. Before, a 2025-03-26 fallback or a challenge naming another server could receive the refresh token. `handle_unauthorized` resolves the challenge's `resource_metadata` hint before it refreshes, and returns the access token it now holds. New `renew_access_token()` refreshes an expired token and never signs in. `_WWW_AUTH_SCOPE` matches the complete `scope` parameter in both token and quoted forms.
- `src/strata_python/mcp.py`: `_build_headers(token=...)` sends a token given to it, so the 401 retry uses the token just obtained. `_post_once` handles a 401 from its headers and reads the body only for the error message, or for a 403 without the scope in the challenge; a body that cannot be read becomes part of the message (`_read_error_body`), not an exception. `_notify` renews an expiring token, because a notification has no 401 retry.
- `tests/unit/test_mcp_auth.py`: scope parsing by exact name and token form; renew never signs in; a refresh token is not sent to an issuer that did not issue it; a token inside the skew window still reaches the retry.
- `CHANGELOG.md`: a `### Fixed` section under Unreleased for the four app-visible changes.
- Not covered by a new test: the body-read timeout. The 401 path no longer reads the body at all, and the 403 path wraps a failed read, but no test makes a read fail.

## 2026-12-04

**Client ID metadata documents, scope from the challenge and step-up, and 2025-03-26 back-compat for the MCP OAuth client (PR 3).** Asked for: finish the auth work ("do all"): the remaining scenarios from PR 139's notes.

- `src/strata_python/mcp_auth.py`: `client_metadata_url` makes the metadata URL the client ID where the server advertises `client_id_metadata_document_supported`; dynamic registration stays the fallback. `scope_from_challenge` reads the scope; `_scope_for` picks challenge, then caller, then `scopes_supported`. `handle_unauthorized(insufficient_scope=True)` signs in for the challenged scope without a refresh, since a refresh keeps the old scope. `peek_access_token` returns a stored token without signing in. `_NoResourceMetadata` marks a server with no resource metadata, which becomes its own authorization server; `discover_authorization_server(legacy_defaults=True)` fills in the fixed 2025-03-26 endpoints.
- `src/strata_python/mcp.py`: the first request goes out bare when no fresh token is stored, so the 401's challenge (resource metadata and scope) drives the sign-in. A 403 with `insufficient_scope` steps up once, as a 401 does.
- `tests/unit/test_mcp_auth.py`: scope precedence, step-up, metadata-URL client ID and its https rule, the 2025-03-26 origin and default endpoints. The fake's root metadata advertises client ID metadata support.
- `tests/conformance/client_driver.py`: uses the suite's own metadata URL (`https://conformance-test.local/client-metadata.json`), which the suite checks in the authorization request. Scope scenarios call the first tool after `initialize`, because the 403 that drives step-up only comes from a tool call. The retry-limit scenario ends cleanly after its refusal.
- `scripts/mcp-conformance`: adds eight auth scenarios. All pass in the script, bringing the auth total to 14.
- Correction to the PR 2 part 2 entry: it said `auth/basic-cimd` and `auth/scope-from-www-authenticate` were not passing. Both pass now, and the 2025-03-26 back-compat scenarios pass too.
- Not done: nothing in the pinned suite's auth scenarios for 2026-07-28 (the resource-mismatch and iss-* checks) or the extensions (client-credentials JWT, DPoP, enterprise, WIF). Those are the next PR, and the first is `auth/resource-mismatch` and `auth/iss-*`.

**Dynamic client registration for the MCP OAuth client, and three more auth conformance scenarios (PR 2, part 2).** Asked for: continue PR 2 after the pre-registration scenario. Dynamic registration (RFC 7591) is the path the suite's `metadata-default` and `token-endpoint-auth-none` scenarios take.

- `src/strata_python/mcp_auth.py`: `OAuthClient(client_id=None)` registers on first sign-in when no `client_id` is configured. `_client(server)` picks the configured ID, else the stored registration, else registers. The registration is stored in `<token file>.client`, mode 600, next to the tokens. `AuthorizationServer.registration_endpoint` is read from the metadata. `_register_client` asks for `token_endpoint_auth_method: none`, and it ignores any `client_secret` the server returns. The first live run showed why: the suite's server returns a secret with no method echoed, and sending it failed every sign-in.
- `tests/unit/test_mcp_auth.py`: the fake root metadata advertises `/register`, which returns a secret on purpose. Tests cover registration, reuse from the store, no registration endpoint, and `client_secret` without a `client_id`.
- `tests/conformance/client_driver.py`: no longer refuses scenarios without a pre-registered client; it registers.
- `scripts/mcp-conformance`: adds `auth/metadata-default` (17/17) and `auth/token-endpoint-auth-none` (18/18).
- `CHANGELOG.md`: one `### Added` line under Unreleased.
- Correction to the PR 2 part 1 entry: it listed dynamic registration as not done. It is done now.
- Review fixes (CodeRabbit on PR 139). A stored registration now records its issuer and redirect URI, and `_client` reuses it only when both match; otherwise it registers again. Before this, a client that moved to another authorization server, or changed its redirect URI, would have sent an ID the server did not know. The CHANGELOG line for the secret support still said dynamic registration was unsupported; corrected.
- Still not passing, and not in the script: `auth/basic-cimd` passes its 12 checks but warns that the client should use a client ID metadata document (CIMD); this client registers instead. Supporting CIMD needs an HTTPS URL that serves the document, which the project does not have. `auth/scope-from-www-authenticate` passes 11 checks but warns that the client ignores the scope in `WWW-Authenticate`, and it exits with an error after sign-in. `auth/2025-03-26-oauth-metadata-backcompat` fails all four checks; that is the 2025-03-26 back-compat work.

**Pre-registered client secrets for the MCP OAuth client, and the first auth conformance scenario (PR 2, part 1).** Asked for: the auth work continues, with the pinned suite's pre-registration scenario as the first target. That scenario gives the client a client ID and secret, and the server does not support dynamic registration. `OAuthClient` was public-only, so it could not use the secret at all.

- `src/strata_python/mcp_auth.py`: `OAuthClient(client_secret=...)`. `AuthorizationServer.token_endpoint_auth_methods` is read from the metadata (RFC 8414, Basic when absent). `_client_auth` chooses Basic or the form body, never both. `_post_form` takes `basic=` and form-encodes the id and secret before base64 (RFC 6749 section 2.3.1).
- `tests/unit/test_mcp_auth.py`: the fake server gets `/token-secret` (requires the Basic header), `/token-post` (requires the body secret), a `client_credentials` grant and three metadata routes. Tests cover Basic, body, a wrong secret (`invalid_client`), a public client, an unadvertised method and the Basic default.
- `tests/conformance/client_driver.py`: for `auth/*` scenarios, reads the suite's `MCP_CONFORMANCE_CONTEXT`, signs in through the suite's authorization server (one request, then the `Location` is returned, as a browser would), and initializes with the bearer. A scenario without a pre-registered client exits non-zero rather than passing.
- `scripts/mcp-conformance`: adds `auth/pre-registration`. It passes 12 of 12 against the pinned suite.
- `CHANGELOG.md`: one `### Added` line under Unreleased for `client_secret`.
- Correction to the PR 1 entry above: it said `scripts/mcp-conformance` runs only the initialize, tools_call and MRTR scenarios and does not yet cover auth. That was true then and is no longer true. Auth now runs `auth/pre-registration`.
- Not done: dynamic client registration (`auth/metadata-default`, `auth/basic-cimd`, the `token-endpoint-auth-*` scenarios, which need the suite to register a client), client ID metadata documents, and the 2025-03-26 back-compat scenarios.

**OAuth sign-in for the MCP client, PR 1 (discovery, PKCE, refresh).** Asked for: the client had no auth flows, so a hosted MCP server that requires a sign-in could not be reached. The pinned conformance suite (0.2.0-alpha.12) has about 40 client auth scenarios; the first baseline run failed all three that were tried (`auth/basic-cimd`, `auth/metadata-default`, `auth/pre-registration`), because `McpHttpClient` could only send fixed headers. This PR covers the flow every metadata scenario needs. Client registration, the 2025-03-26 back-compat paths, scope step-up, DPoP and the JWT client-auth extensions are PRs 2 and 3.

Design: a browser is not available to a headless service, so the caller passes `redirect_handler`, which takes the authorization URL and returns the URL the server redirected to. The client does the rest: `state` and `iss` checks (RFC 9207), PKCE with S256 only, `resource` set to the MCP URL exactly as the server publishes it. Tokens go in a JSON file written mode 600 (`TokenStore`), so a refresh token never sits in code. Only a public client (no secret) is supported in this PR.

- `src/strata_python/mcp_auth.py` (new): `OAuthTokens`, `TokenStore`, `discover_protected_resource`, `discover_authorization_server`, `pkce_pair`, `OAuthClient` (`access_token`, `handle_unauthorized`, `sign_in`).
- `src/strata_python/mcp.py`: `McpHttpClient` takes `auth=`, adds the bearer on each request, and `_post_once` retries once after a 401 that a sign-in can fix. The 401 retry is on POSTs only; notifications (`_notify`) do not retry, which a later PR should close.
- Review fixes (CodeRabbit on PR 136). The authorization endpoint must pass the same https-or-loopback check as the token endpoint, because the user types credentials into it. The RFC 8414 issuer is required and compared exactly; a trailing-slash match is no longer accepted (an earlier version of this entry said slashes were normalised, which RFC 8414 section 3.3 does not allow). A refused refresh token no longer clears the stored tokens before a sign-in, so a failed sign-in keeps them. The fake server now rotates refresh tokens, and `test_concurrent_refreshes_spend_the_refresh_token_once` fails when the file lock is removed.
- Not fixed here: discovery still follows `resource_metadata` hints and redirects to https or loopback hosts, including private addresses. The hint comes from the MCP server the caller configured, so this is accepted for now; a destination policy for private addresses is a later decision.
- `tests/unit/test_mcp_auth.py` (new): 24 tests against a real local HTTP server that plays both the resource and the authorization server. The fake checks PKCE and the resource, so a client that skips either fails. Covers refusal, forged state, wrong and missing `iss`, refresh (including a refused refresh that falls back to sign-in), and token file permissions.
- `CHANGELOG.md`: an Added line.
- **Review fixes (CodeRabbit on #136).** Every URL from a server must be https, or http to loopback, and redirects are re-checked (`_require_safe_url`, `_SafeRedirect`). The resource and the issuer in metadata must match what was asked for (RFC 9728 section 3.3, RFC 8414 section 3.3). A token endpoint's `invalid_grant` is the only refusal that clears stored tokens (`McpTokenRejected` carries the code); other 4xx and transport errors keep them. A 401 tries the stored refresh token before a full sign-in, and no longer clears first. A corrupt token file is replaced by a sign-in. Refresh and sign-in take the file lock (`oslib.file_lock` on a `.lock` sidecar) and a thread lock, and each save uses its own temp file. A failed sign-in inside `McpHttpClient` raises `McpError`, so callers that catch `McpError` see it. The 401 test now starts from a stored token the server refuses.
- **Discovery fallback:** a failed sign-in (`McpSignInError`, a subclass of `McpError`) now escapes the discovery fallback, so a refused sign-in is not retried as a protocol fallback. The test `test_failed_sign_in_during_discovery_is_not_retried_as_a_protocol_fallback` covers it.
- **Windows CI fix:** the first run failed `test_tokens_are_stored_mode_600_and_reused` on Windows (mode 0o666, not 0o600): Windows ignores POSIX mode bits. The mode check is now a POSIX-only test (`skipif` on `os.name == "nt"`, with the reason), and the reuse check runs everywhere. The 600 claim in `TokenStore` is POSIX-only; on Windows the file relies on the profile ACL.

**Not yet run:** `scripts/mcp-conformance` still runs only initialize, tools_call and the MRTR scenarios. The auth scenarios need a driver that performs the sign-in through the suite's fake servers, so they are not wired into the script yet.

**Worker.stop raced with claim (Windows CI on d2d347a).** `test_worker_threads_run_jobs_and_time_out_and_stop` failed on Windows: after `stop` the shutdown job was still `running`. `claim()` writes `state="running"` to the database before `_claim_and_run` registers the job in `_running`. A `stop` in that gap saw no job to signal, so the `forever` handler, which only ends on `job.stopping`, ran until the 10 s join gave up. The test waits on the database state, so it lands in that window on a slow machine. Fixed in the worker: a job registered while a stop is in progress is signalled at once. The test is unchanged; it still expects `queued` after `stop`.

- `src/strata_python/tasks/queue.py`: `Worker._claim_and_run` sets `job.stop_event` under the lock when `_stop` is already set.

**Lenient version negotiation (prefer 2026-07-28, accept earlier).** 2026-07-28 removes the `initialize` handshake and makes `server/discover` the up-front selection (spec pages read 2026-12-04: changelog and the discover page). The client now tries discover first and uses 2026-07-28 when the server speaks it; any failure of discover (-32601, -32022 with `data.supported`, or an HTTP 400 that refuses the 2026 header, which the suite's tools_call server sends) falls back to `initialize`, proposing the newest version both sides speak, else 2025-11-25. The spec does not define that fallback; it is our design.

- `src/strata_python/mcp.py`: `McpRpcError` (code and data); `McpHttpClient._discover`, `_request_meta` (per-request `_meta` in stateless mode), `initialize` rewritten as the negotiation; `McpServer` answers `server/discover`.
- `tests/unit/test_mcp_negotiation.py` (new): the stateless, legacy, refusing and HTTP 400 shapes over real HTTP, and our own server end to end.
- `tests/conformance/expected-failures.yaml`: emptied; the three client scenarios all pass against 0.2.0-alpha.12 (the MRTR scenario had failed only on the handshake).

**Conformance suite pinned to 0.2.0-alpha.12; the MRTR scenario added.** The suite on npm moved on from 0.1.16. Its latest build adds `sep-2322-client-request-state` (2026-07-28 MRTR: requestState echo, no-state omission, JSON-RPC id, parallel isolation, default resultType), and its `initialize` scenario now passes with our 2026-07-28 proposal, so that baseline entry is gone.

- `scripts/mcp-conformance`: pinned `@modelcontextprotocol/conformance@0.2.0-alpha.12`; runs initialize, tools_call and sep-2322-client-request-state.
- `tests/conformance/client_driver.py`: the MRTR scenario calls its four `test_mrtr_*` tools with a responder that answers every request, so the reissue path runs.
- `tests/conformance/expected-failures.yaml`: `sep-2322-client-request-state` is an expected failure. `McpHttpClient` always sends `initialize` first, and a stateless 2026-07-28 server answers it with "Method not found", so all five MRTR checks fail on the handshake alone. A scratch probe that skipped the handshake passed all five checks (not committed), so the retry logic itself is right; the open item is how the client should skip the handshake against stateless servers.

**Cubic review on #133: the conformance driver checks the tool result.** `tests/conformance/client_driver.py` now requires the `add_numbers` result to contain the scenario's text (`The sum of 1 and 2 is 3`), so a client that drops or corrupts the result fails the `tools_call` run. `scripts/mcp-conformance` still passes against the real suite.

**Cubic review on #133: echo requestState on the retry.** The 2026-07-28 MRTR page (client requirement 2) says the retry MUST echo the exact `requestState` when the input-required result has one, and MUST NOT include it otherwise. Checked against the spec page, not assumed.

- `src/strata_python/mcp.py`: `call_tool` copies `requestState` into the reissue only when the result carried one.
- `tests/unit/test_mcp_input_required.py`: new `test_retry_echoes_the_servers_request_state_exactly`; the existing reissue test asserts no `requestState` when the server sent none.
- `CHANGELOG.md`: reworded the caller-migration line as cubic asked.

**MCP input requests are cancelled by default, answered only by a responder (branch `claude/project-thread-8tgoxr`)**
Jonathan: Keel's MCP client should follow the design's elicitation rule (agent-design `DEC-KEEL-ELICITATION` and `DEC-KEEL-RESPONDER-REISSUE`), and reusable MCP code belongs in this library, not in the app. Before this, a `tools/call` that returned an input-required result was handed to the app as an ordinary result, so an unattended run had no defined outcome for it.
- `src/strata_python/mcp.py`: `input_requests_of`, `input_cancelled_result`, and `McpHttpClient.call_tool(on_input_required=...)`. The reissue sends `inputResponses` in the `tools/call` params, an assumption about the 2026-07-28 wire format that is not yet checked against a real server.
- `tests/unit/test_mcp_input_required.py` **new**: real local HTTP server; cancel without reissue, answer with one reissue, a second request cancelled, both result shapes.
- `CHANGELOG.md`, `DEVLOG.md`.
- `tests/conformance/` **new** (`client_driver.py`, `expected-failures.yaml`) and `scripts/mcp-conformance` **new**: the official suite `@modelcontextprotocol/conformance@0.1.16` against `McpHttpClient`. `tools_call` passes; `initialize` is a known failure (the suite checks that the client proposes 2025-11-25, and this client proposes 2026-07-28 first). The suite's scenarios stop at 2025-11-25 plus `draft` auth, so 2026-07-28 behaviour is still untested by it.
- `.github/workflows/ci.yml`: **new** `mcp-conformance` job (Node 22, the pinned suite).

## 2026-12-03

**`arrange`: where the dots of a counting picture go (branch `claude/project-thread-9bqduy`)**
The owner asked for the gaps between Flashtap and the proposed exercises in learning-research to be closed with shared components. The dot pictures for counting (the arrangement dimension in learning-research's early-number plan, P2) need the same positions every time a round repeats, so the layout is computed on the server from a seed, like the rest of a round, and the browser only draws the points. Only Flashtap uses it so far; it sits here because the rule is the same for any app that draws counted dots, and it is pure Python with no new dependency.
- `src/strata_python/arrange.py` (**new**): `arrange`, `KINDS`, `MAX_COUNT`, `MARGIN`. Array columns are the square root rounded up, so a row is short only at the end; the circle starts at the top and goes clockwise; scattered uses a gap of `0.7 / (sqrt(n) + 1)`, and a run that jams is started again from the seed's next draws (50 runs at most) before it raises.
- `tests/unit/test_arrange.py` (**new**): every kind for counts 0 to 20 stays inside the margin, rows and spacing as a child would see them, the same seed repeats and another differs, reading order, and a count-100 seed whose first run jams, and the refusals (every run jammed, a bad count, an unknown kind).
- `CHANGELOG.md`, `README.md`.

**`clients.models.role_models`: the models a role can be asked for (branch `claude/project-thread-t3xqoh`)**
Jonathan: strata-voice's writer should offer a choice of model, and strata-models should list them (strata-models `GET /api/roles/{role}/models`, same day). Any app with a model picker needs the same call.
- `src/strata_python/clients/models.py`: `RoleModel` and `role_models`.
- `src/strata_python/testing.py`: the stand-in serves the endpoint (`FakeModels.choices`).
- `tests/unit/test_clients_models.py`, `CHANGELOG.md`, `README.md`, `DEVLOG.md`.

## 2026-12-02

**Multi-track `render.AudioStem`, `separate-audio`/`separate-speech` wrappers, and `clients.voices` (branch `feat/audio-stems-render`)**
Stage 4A of the audio decomposition and multi-track remixing pipeline: allows apps (`strata-reels`, `strata-voice`) to separate soundtracks into stems, enroll and identify speakers against `strata-models`' shared voice store, and remix isolated stems per cut in `render.render()` with unity-gain summing and latency-compensated limiting (`alimiter=latency=1`).
- `src/strata_python/render.py`: `AudioStem`, `Cut.audio_stems`, multi-stem ffmpeg filter graph (`amix=normalize=0`, `alimiter=latency=1`).
- `src/strata_python/clients/models.py`, `src/strata_python/testing.py`: `separate-audio` and `separate-speech` roles, `separate_audio()`, `separate_speech()`, `SeparatedAudio`, `SeparatedSpeech`, and `MODELS_RESULTS` fixtures.
- `src/strata_python/clients/voices.py`: stdlib-only voice store client (`StoredVoiceClip`, `VoiceHit`, `VoiceIdentityMatch`, `index`, `clip`, `clips`, `find_clip`, `search`, `identify`, `assign`, `undo`, `identity_voices`).
- `tests/unit/test_render.py`, `tests/unit/test_clients_models.py`, `tests/unit/test_clients_voices.py`, `CHANGELOG.md`, `DEVLOG.md`.

**`clients.models.embed_text` and the `write` / `text-embed` roles (branch `claude/project-thread-t3xqoh`)**
Asked for (strata-voice's written-voice writer, which retrieves a person's own writing by embedding): put what the app would copy in the shared library. strata-voice's pilot and writer each carried the same loop (batch of 64, check one vector per text, keep the model's name).
- `src/strata_python/clients/models.py`: `embed_text`, `TextEmbeddings`; `write` and `text-embed` added to `ROLES` and the module docstring.
- `src/strata_python/testing.py`: `MODELS_RESULTS` has a reply for both roles (the test that every role has one stays true).
- `tests/unit/test_clients_models.py`: batching, order, the empty list and both wrong-count answers.
- `src/strata_python/mcp.py`: `McpServer.tool`, the decorator. Asked for ("improve strata-python") after exposing strata-voice's writer as MCP tools by hand: three hand-written JSON schemas, `args.get(...)` plumbing and an exception-to-`tool_err` wrapper in every tool. A pydantic model already is the schema and the validator, so the app now writes a function and a model. `tests/unit/test_mcp.py`: schema, defaults, validation messages, refusals, a function left callable.
- `CHANGELOG.md`, `DEVLOG.md`.

**`strata_python.mcp`: shared Streamable HTTP MCP 2026-07-28 client and FastAPI server with `io.modelcontextprotocol/tasks` (branch `feat/mcp-2026-tasks`)**
Asked for: put reusable MCP client and server code in `strata-python` using the latest MCP specification (`2026-07-28`, backward-compatible with `2025-11-25` and `2025-03-26`) and making full use of MCP Tasks (`io.modelcontextprotocol/tasks`) for slow model runs.
- `src/strata_python/mcp.py` **new**: `McpHttpClient`, `McpServer`, `McpToolInfo`, `McpTask`, `McpError`, `tool_ok`, `tool_err`, `rpc_ok`, `rpc_err`, `origin_allowed`, `is_json_content_type`. Supports `initialize` capability negotiation, `notifications/initialized`, `Mcp-Session-Id`, paginated `tools/list` with `execution.taskSupport`, automatic task-augmented `tools/call` + `tasks/get` polling + `tasks/result` fallback + `tasks/list` + `tasks/cancel`, strict SSE response-id matching, and localhost `Origin` / `application/json` server guards.
- `tests/unit/test_mcp.py` **new**: unit tests for `McpServer` (FastAPI `TestClient`) and `McpHttpClient` (real `ThreadingHTTPServer`) covering Tasks, SSE, pagination, security guards, and error paths.
- `CHANGELOG.md`, `DEVLOG.md`.

## 2026-12-01

**`clients.models`: HTTP eval push and report helpers (`put_eval_dataset`, `put_eval_spec`, `put_eval_outputs`, `run_eval`, `get_eval`, `get_eval_report`) (branch `feat/models-eval-push-helpers`)**
Asked for: extend `strata-models` evals so external apps (`strata-agent`, `strata-voice`, `strata-scan`, etc.) can push versioned datasets and pre-computed / multi-turn candidate outputs over HTTP without duplicating eval machinery or writing into `strata-models`'s data directory.
- `src/strata_python/clients/models.py`: added `put_eval_dataset()`, `put_eval_spec()`, `put_eval_outputs()`, `run_eval()`, `get_eval()`, and `get_eval_report()`.
- `tests/unit/test_clients_models.py`: HTTP test covering all six helpers plus 404/503/unreachable error paths on `get_eval_report()`.
- `CHANGELOG.md`, `DEVLOG.md`.

**`clients.faces`: chronological age helpers (`age_at`, `age_band`, `AGE_BANDS`) and `set_face_ages` (branch `face-ages-client`)**
Shared chronological age-band math (matching `visual-research` F7 bands `0-5`, `6-12`, `13-19`, `20-39`, `40-59`, `60+`) and append-only face age assertion client (`POST /api/faces/ages`) for `strata-models`, `strata-reels`, and `face-age` evals.
- `src/strata_python/clients/faces.py`: `AGE_BANDS`, `AGE_SOURCES`, `age_at()`, `age_band()`, `set_face_ages()`.
- `src/strata_python/testing.py`: `POST /api/faces/ages` on `FakeFaceStore`.
- `tests/unit/test_clients_faces.py`, `tests/unit/test_testing.py`, `CHANGELOG.md`.

**`clients.models.face_restore_blind`, `face_restore_ref` and `clients.faces.select_references` (branch `face-restore-clients`)**
Milestones 4–5 of longitudinal face composition add blind face restoration (`face-restore-blind`), reference-guided face restoration (`face-restore-ref`), and consent-checked reference selection (`POST /api/identities/{id}/references`). Defining the client helpers, typed result shapes, and `FakeFaceStore` / `MODELS_RESULTS` fixtures here keeps `strata-models`, `strata-reels`, and eval scripts on one shared contract.
- `src/strata_python/clients/models.py`: `"face-restore-blind"` and `"face-restore-ref"` in `ROLES`, `face_restore_blind()`, `face_restore_ref()`, `FaceRestoreAnswer`.
- `src/strata_python/clients/faces.py`: `SelectedReference`, `ReferenceBundle`, `select_references()`.
- `src/strata_python/testing.py`: `MODELS_RESULTS["face-restore-blind"]`, `MODELS_RESULTS["face-restore-ref"]`, and `POST /api/identities/{id}/references` on `FakeFaceStore`.
- `tests/unit/test_clients_faces.py`, `tests/unit/test_testing.py`, `CHANGELOG.md`.

**`clients.models.face_judge`, `clients.faces.save_embeddings` and D23 identity metrics (branch `face-judge-client`)**
Milestone 2 of longitudinal face composition adds the untouched judge recogniser (`face-judge`, AdaFace) and embedding backfill. Sharing the typed role client, backfill client and D23 identity metrics (`id_truth`, `id_copy`, `sibling_margin`, `id_input`) here keeps `strata-models`, `strata-reels` and eval scripts on one contract.
- `src/strata_python/clients/models.py`: `"face-judge"` in `ROLES`, `face_judge()`, `FaceJudgeItem`, `FaceJudgeAnswer`.
- `src/strata_python/clients/faces.py`: `save_embeddings()`, `cosine_similarity()`, `FaceIdentityMetrics`, `face_identity_metrics()`.
- `src/strata_python/testing.py`: `MODELS_RESULTS["face-judge"]` and `POST /api/faces/embeddings` on `FakeFaceStore`.
- `tests/unit/test_clients_faces.py`, `CHANGELOG.md`.

**Streamed `-c copy` clip extraction and download response (`render.stream_copy`, `web.stream_download`, branch `stream-copy`)**
Asked for: streamed direct clip downloads (chapter, scene and shot) in strata-reels with zero re-encoding and preserved A/V sync, with common code placed in strata-python. Any video app that offers direct clip downloads needs the same container selection (fragmented MP4 vs Matroska), sync-safe ffmpeg stream-copy command, startup verification, clean process teardown on client cancel and attachment streaming response.
- `src/strata_python/render.py`: `StreamContainer`, `MP4`, `MKV`, `MP4_VIDEO`, `MP4_AUDIO`, `stream_container`, `stream_copy_command`, `stream_copy`.
- `src/strata_python/web.py`: `content_disposition`, `stream_download`.
- `tests/unit/test_render.py`, `tests/unit/test_web.py`, `CHANGELOG.md`.

**`clients.faces`: preserve positional `StoredFace`/`IndexedImage` constructors (branch `fix-faces-dataclass-compat`)**
Follow-up to Codex review on #107: inserting the new fields before `raw` shifted the positional `raw` argument on both dataclasses.
- `src/strata_python/clients/faces.py`: moved `width_px`/`height_px`/`iod_px` (`StoredFace`) and `taken_at`/`capture_type`/`taken_precision`/`taken_source` (`IndexedImage`) after `raw` as `kw_only=True`.
- `tests/unit/test_clients_faces.py`: regression test constructing both dataclasses with positional `raw`.
- `CHANGELOG.md`.

**`diarize` client and `speakers` (branch `claude/project-thread-8xtijk`)**
Asked for: a video page in strata-reels to judge and correct who speaks on a tape, with "any common code in strata-python". strata-models gained the `diarize` role (strata-models#185, three models compared); strata-reels shows it first and strata-voice's recordings of several people next, so the client, the label tracks a person corrects by ear, and the agreement score are here.
- `src/strata_python/clients/models.py`: `diarize`, `Diarization`, `SpeakerTurn`, `Voice`, `VoiceTrack`; `ROLES`.
- `src/strata_python/speakers.py` **new**: turns, Audacity labels, `compare` (exact, on the turns' edges by one sweep, with a Kuhn-Munkres mapping: the same definition as strata-models' eval, which works on a 10 ms grid).
- `src/strata_python/testing.py`: a `diarize` reply in `MODELS_RESULTS`.
- `tests/unit/test_speakers.py` **new**, `tests/unit/test_clients_models.py`.
- `README.md`, `CHANGELOG.md`.
- `src/strata_python/speakers.py`: `from_diarization` reads a typed `Diarization` by its `turns`, not its `raw` JSON (Codex review on #106: one built or corrected by hand lost its turns); `tests/unit/test_speakers.py`.
**`clients.faces`: capture metadata, face geometry and identity profile validation (branch `face-metadata`)**
Milestone 1 of longitudinal face composition across `strata-models` and `strata-reels` needs typed capture metadata on indexed pictures, native face pixel size / inter-ocular distance on stored faces, and shared validation for partial birth dates, relatives and compose consent on identities.
- `src/strata_python/clients/faces.py`: `CAPTURE_TYPES`, `DATE_PRECISIONS`, `PARTIAL_DATE_PRECISIONS`, `DATE_SOURCES`, `RELATIONS`, `face_geometry()`, `validate_partial_date()`, `validate_identity_fields()`; `width_px`/`height_px`/`iod_px` on `StoredFace`; `taken_at`/`capture_type`/`taken_precision`/`taken_source` on `IndexedImage` and `index()`.
- `src/strata_python/testing.py`: `FakeFaceStore` stores capture metadata and returns computed `width_px`, `height_px`, `iod_px` on faces.
- `tests/unit/test_clients_faces.py`, `CHANGELOG.md`.

## 2026-11-30

**`files.BlobStore`: one content-addressed folder (branch `claude/blob-store`)**
Asked for: shared code in strata-python while deploying strata-agent. strata-agent's artifact store, strata-takeout's mail attachments and listory's covers each wrote `<folder>/<sha[:2]>/<sha><ext>` by hand (takeout with its own temp-file dance); strata-agent's artifacts move onto this first.
- `src/strata_python/files.py`: `BlobStore` (digest and extension checked before any path is built), listed in the module docstring.
- `tests/unit/test_files.py`: layout, write-once, read/has, refused digests and extensions.
- `CHANGELOG.md`, `README.md`.

## 2026-11-29

**Multi-turn `chat`, non-blocking `poll`, and `FakeModels` `/v1/chat/completions` (branch `clients-models-chat`)**
strata-agent's turn engine hand-rolled `urllib` HTTP calls for `POST /v1/chat/completions`, `POST /api/jobs/bulk` (role `chat`), and non-blocking `GET /api/jobs/{id}` polling. Promoting these into `clients.models` and `FakeModels` keeps one stdlib client across all strata apps and lets any app run tool-calling or batchable multi-turn chat without duplicating transport or response parsing.
- `src/strata_python/clients/models.py`: optional `headers=` and `base_url=` on `_call`, `request`, `submit_many`; added `poll(job_id)`, `encode_image_block`, `chat`, `chat_submit`, `"chat"` in `ROLES`, and typed `ChatToolCall`, `ChatUsage`, `ChatAnswer`.
- `src/strata_python/testing.py`: `MODELS_RESULTS["chat"]` and `POST /v1/chat/completions` on `FakeModels`.
- `tests/unit/test_clients_models.py`: sync chat (headers, system, tools, vision blocks, `ChatAnswer`, failure) and async `chat_submit` + non-blocking `poll`.
- `CHANGELOG.md`.

## 2026-11-28

**Several apps in one strata-db declaration (branch `claude/project-thread-gtobw2`)**
Jonathan asked for every app to be on strata_python.db; strata-takeout is the last on the old database package and keeps eleven schemas in one repo through its `[tool.omarchy-db.apps.NAME]` tables, which strata_python.db could not declare. The same design is brought over, so takeout's declaration only changes its table name.
- `src/strata_python/db/project.py`: `entries()`, `Project.load(start, app=)` with `$STRATA_DB_APP`, `Project.all()`; a declaration with only sub-tables refuses to guess.
- `src/strata_python/db/cli.py`: `-p/--project APP` before the command, passed to every `Project.load`.
- `src/strata_python/db/pytest_plugin.py`: `db_app` fixture and marker; `db_project`, `db_backend` and `_db_template` per test, the templates cached on the config per (migrations, app, backend) and dropped by `config.add_cleanup`.
- `tests/unit/test_db.py`: sub-apps in pyproject.toml and in a strata-db.toml, `-p` revision and check, refusing to guess, and a pytester run of two apps' fixtures and standard tests on SQLite and Postgres.
- `README.md`: the sub-table paragraph in section 8.

**Bounded Postgres pools and server-side timeouts (branch `claude/project-thread-bs7oaa`)**
The reels People tab loaded hundreds of face crops at once and ran the shared server's 50 connections out. Jonathan asked for pooling with 1 or 2 idle, about 30 at most per app, 2 min timeouts so hung queries die and their connections come back, and at most a 10 s wait for a connection; the server goes to 100. Counted on the server first: 29 connections from 13 processes, reels alone 10 across 3 processes, each of which could have grown to 15 under SQLAlchemy's defaults. The idle-in-transaction timeout was first put on the request engine only, because reels' pipeline stages hold a session across ffmpeg and model calls for many minutes; Jonathan: jobs should give their connection back instead, so it applies everywhere and reels' stages commit before slow work (reels PR).
- `src/strata_python/db/engine.py`: `POOL`, `pool_settings` (defaults, `STRATA_DB_*` variables, arguments), `make_engine`, and `postgres_timeouts`, which sets the timeouts with a SET on each new connection instead of libpq `options` in the URL, so `engine.url` (handed to job processes) stays the app's URL.
- `src/strata_python/db/migrations.py`: `_prepare` lifts `statement_timeout` for the migration's transaction, before the advisory lock it may wait on.
- `src/strata_python/db/project.py`: `Project.open(**kw)` passes on to `connect`.
- `src/strata_python/db/web.py`: `sqlalchemy.exc.TimeoutError` answers 503 with `Retry-After: 2` as an `ErrorBody`.
- `src/strata_python/tasks/child.py`: the job process's queue engine through `make_engine`, so it is bounded too.
- `tests/unit/test_db.py`: the settings, the pool's shape, the timeouts and a pool wait on a real Postgres, a transaction left open ended by the server, a migration slower than the statement timeout, and the 503.
- `README.md`, `CHANGELOG.md`.

**Signed links to files on disk (branch `claude/project-thread-bs7oaa`)**
Jonathan: fetching pictures for a page should not need Postgres when they are on disk; make the URL a resolvable path with a secret hash so it is not enumerable. Each reels crop request looked up the face's row before reading the file, so a page of crops was a page of connections. The check moves to where the URL is written (an answer that already read the database), and the URL carries an HMAC of the path.
- `src/strata_python/links.py` (**new**): `Links` (sign, url, check; the key made once by an exclusive link so processes starting together agree, mode 0600, never itself linked) and `clean`.
- `src/strata_python/web.py`: `add_files`, the route that checks the signature and serves the file, with `fill` for a missing one.
- `tests/unit/test_links.py` (**new**).
- `README.md`, `AGENTS.md` (layout), `CHANGELOG.md`.
- `tests/unit/test_live.py`: the not-up-in-time test gives the server a start-up slower than its timeout; with an instant one and `timeout=0` the ubuntu runner had it up before the first check and nothing was raised.

**`set_tag(share_named=)` (branch `claude/project-thread-l890x5`)**
An app wants the faces named on a reels tape to help recognise those people in other apps; the face store learned `share_named` for opt-in tags in strata-models PR #165, and this passes it through.
- `src/strata_python/clients/faces.py`: `set_tag(..., share_named=None)`, sent only when given.
- `src/strata_python/testing.py`: `FakeFaceStore.shared`, set by the tags route.
- `tests/unit/test_clients_faces.py`, `tests/unit/test_testing.py`.

## 2026-11-27

**The fake face store's undo, batch ids and `find_identity`, from review of PR #93 (branch `claude/project-thread-l890x5`)**
Codex found three places where the fake disagreed with the real store; each was real.
- `src/strata_python/testing.py`: batch ids come from a counter, so undoing one never lets the next reuse its id; each face keeps its history of decisions not undone, so undoing an older batch leaves a newer decision standing, as the real store reads the newest one left; `GET /api/identities` filters by `app_ref` within the app, so `find_identity` finds the right person or none.
- `tests/unit/test_testing.py`: both undo orders, the ids, and `find_identity` for a known and an unknown reference.

**Clients for face tracks and grouping them into people, and a fake face store (branch `claude/project-thread-l890x5`)**
strata-reels gets a people stage (a tape's faces followed, grouped, named by the person, then fed to the scene describer); the service's side is strata-models' `POST /api/faces/group-tracks` and the role `face-tracks`, and the typed clients every app uses belong here (strata-360 is the other user of face-tracks).
- `src/strata_python/clients/models.py`: `face_tracks` (absolute `path` and `out_dir`), `FaceTracks`, `FaceTrack`, `TrackStill`; `face-tracks` added to `ROLES`.
- `src/strata_python/clients/faces.py`: `group_tracks` (each track's stored stills as `faces`, so the store can hide a track under its bar), `TrackGroups`, `TrackGroup`, `Suggested`; `images` (paged by `before`); `index` sends `width` and `height`, which the service already took.
- `src/strata_python/testing.py`: **new** `FakeFaceStore`, mounted on `FakeModels` as `.faces`: index with faces given (detection is the service's, so a picture without faces stores none), list by app, ref and tag, assign and undo by batch, people, opt-in tags, a 1x1 PNG crop, and `group-tracks` by cosine to each group's first track with `apart` kept apart and `suggest` naming a person per key. `MODELS_RESULTS["face-tracks"]` in the service's shape.
- Tests: `tests/unit/test_clients_models.py` (paths made absolute, the typed answer), `tests/unit/test_clients_faces.py` (group-tracks body and groups, every page of images, the size sent), `tests/unit/test_testing.py` (the fake store through the real client).

**`render`: the sound trimmed to the first frame, and each file's interlacing measured once (review of PR #91)**

Two findings from the review. The input seek starts half a frame before a cut's first frame and drops the frame before it, but the sound kept that half frame, so it ran 20 ms early at 25 fps (measured: the onset of a tone that starts on the cut's first frame came 964 samples late in the output). And a file's interlacing was measured once per cut, not per file, because `setdefault` evaluates its default every time.

- `src/strata_python/render.py`: `atrim=start_sample` of the preroll (the first frame's time less the seek point) before the sound's timestamps are reset; a cut with no `interlace` of its own reads the file's from a cache filled on the first miss. `RECIPE` stays 1, since 1 was never released.
- `tests/unit/test_render.py`: a tone that starts on frame 25, cut from that frame, is heard from the output's first samples.

**An edit rendered to one file (`render`)**

strata-reels' next step (its spec S8) is a reel rendered from the tape without changing the tape: deterministic, frame exact, with a manifest of what made it. Cutting stretches of files and joining them is what strata-360 and any later app need too, so the ffmpeg side lives here and reels keeps only its table, job and manifest's own part (which reel and revision).

- `src/strata_python/render.py` **new**: one ffmpeg run, one input per cut sought half a frame before its first frame (input seeking decodes from the keyframe before and drops what precedes the seek point, so the first kept frame is the cut's and a cut near a tape's end does not decode the tape from its start), `trim=end_frame` to the cut's frame count, `setpts` and `fps` to the output rate, the first file's display shape at the output height (other shapes letterboxed), and per cut audio resampled, padded and trimmed to the samples its frames own, rounded once from the edit's start so nothing drifts. Bitexact flags, no metadata, x264 at a fixed 4 threads (its output depends on the count). Constant frame rate assumed.
- `tests/unit/test_render.py` **new**: sources whose frames carry their number in their brightness, read back with signalstats, so the tests check exactly which frames each cut kept (inside a GOP, on a keyframe, from the start, off-frame bounds); sound length, a file with no audio and one interlaced at another size; the same bytes twice and the manifest; height never above the source and a rate change; refusals and a failed run leaving nothing.
- `README.md` module table, `AGENTS.md` layout, `CHANGELOG.md` Unreleased.

## 2026-11-26

**A client for strata-models' speaker-embedding role**

strata-voice is getting an Upload screen for found recordings of its speaker, which hold other voices; it keeps the sentences that sound like the speaker's studio takes. strata-models now serves `speaker-embedding` (ECAPA in a worker venv of its own, same day), so its contract and client belong here.

- `src/strata_python/clients/models.py`: `speaker_embeddings` (items of path and optional clip, made absolute, in one job so a recording is decoded once) and `SpeakerEmbeddings` (a null in place of a stretch too short to place); the role joins `ROLES`.
- `src/strata_python/testing.py`: `MODELS_RESULTS["speaker-embedding"]`, in the worker's own shape.
- `tests/unit/test_clients_models.py`: the params sent and the typed result.
- `README.md` (section 5b): `speaker_embeddings` and `SpeakerEmbeddings` listed; speaker-embedding no longer among the roles without a runtime (review, Codex).

**images reads HEIC, JPEG XL and camera raw files**

The owner asked for strata-models' face store to take any picture format, HEIC first. The face store opens pictures through `images` (the kept medium copy, crops, a picture's size), so the readers belong here, where strata-stills and strata-360 get them too. Pillow 13 already reads AVIF, WebP, TIFF, PNG, GIF and BMP.

- `pyproject.toml`, `uv.lock`: the `[images]` extra adds `pillow-heif` (HEIC/HEIF, registered with Pillow), `pillow-jxl-plugin` (JPEG XL, registers on import) and `rawpy` (LibRaw), all with wheels for Linux, macOS and Windows.
- `src/strata_python/images.py`: `open_upright` registers the two Pillow plugins once and develops a raw file with rawpy (`open_raw`: camera white balance, 8-bit, LibRaw's own turn by the camera's orientation; at half size for a `draft` that leaves it big enough). It develops the raw data rather than taking the embedded preview, whose size differs between cameras, because a face found on one copy must land on the same pixels in every copy. New `extensions()`, `is_raw`, and `size_upright`, which reads a photo's size from its header with the sides swapped for EXIF orientations 5 to 8. strata-models read the stored size, so a phone photo taken upright had its width and height the wrong way round against boxes found on the upright picture.
- `src/strata_python/testing.py`: **new** `tiny_dng`, a linear-raw DNG written byte by byte (no camera's file can be committed to a public repo, and LibRaw reads this one). Being linear, LibRaw does not halve it, so the half-size path is exercised but not measured.
- `tests/unit/test_images.py`: HEIC, AVIF, JPEG XL, WebP, TIFF and PNG through `open_upright` and `size_upright`; a raw file developed and turned; a draft and a thumbnail of one; unreadable files as `OSError`; swapped sizes for orientation 6.
- `CHANGELOG.md`, `README.md`.
- Then macOS CI failed twice in `test_oslib`'s priority tests: pytest itself was at nice 19, so its children could not set a lower value. Cause, traced with strace: libheif's x265 encoder calls `setpriority(PRIO_PROCESS, 0, 10)` in each worker thread. On Linux that changes only the thread; on macOS it changes the process. Saving a HEIC in the test process did it. `testing.py`: **new** `tiny_picture`, which encodes in a child; `tests/unit/test_images.py` uses it and checks this process's nice is unchanged. It also imports `rawpy` at the top, because a pytester run that loads numpy (pgvector) removes it from `sys.modules` afterwards, and numpy cannot load twice (3 raw tests failed in a fixed-order local run). `tests/unit/test_oslib.py`: a priority child that fails shows its stderr and the parent's nice value; `README.md`, `CHANGELOG.md`: `tiny_picture`.

## 2026-11-25

**Windows CI installs ffmpeg even when the Chocolatey feed refuses it**

The Windows leg failed twice on the same head: the Chocolatey community feed answered an error for `ffmpeg` 9.1.0, `choco` reported "installed 0/0 packages" and exited 0, and 28 media and derive tests then failed for want of ffmpeg.

- `.github/workflows/ci.yml`: on Windows, when `choco` does not leave `ffmpeg.exe` behind, download the static win64 build from BtbN/FFmpeg-Builds and put its `bin` on the path; a new step checks `ffmpeg` and `ffprobe` run on every OS, so a missing tool fails at install, not as test errors.

**strata-models' bulk endpoint in the models client: normal and low work goes there (branch `claude/models-bulk`)**

The owner asked strata-models to stop holding Claude jobs for a possible batch (no app ever sent a burst, and every call waited 10 to 15 s), to keep `POST /api/jobs` for one high priority job and to move all other work to the bulk endpoint. Every app reaches the service through this client, so it moves them all.

- `src/strata_python/clients/models.py`: `submit` sends a `high` job to `/api/jobs` (without a priority, the only one there) and anything else to `/api/jobs/bulk` as a call of one, then reads the row back; `submit_many` and `run_many` are new.
- `src/strata_python/testing.py`: `FakeModels` has the bulk endpoint, refuses a normal or low single job (400, as the service), and a poll without `?wait=` no longer moves a job on (the real service only reads it; `submit` now reads the row back, which made a fresh job run).
- `tests/unit/test_clients_models.py`: the new routes, failures in `run_many`.


**The PyPI upload installs pgvector too (branch `claude/project-thread-2fs8bi`)**

v0.2.20 (#81, `db.vectors`) was tagged and released on GitHub but refused by `pypi-publish.yml`: its gate found the runner's Postgres, ran the vector tests against it, and `CREATE EXTENSION vector` failed, because only `ci.yml` installed pgvector.

- `.github/workflows/pypi-publish.yml`: installs `postgresql-<v>-pgvector` for the runner's newest server before the gate, as `ci.yml` does.

**Embeddings, crops and the face store client, for strata-models' one face database (branch `claude/project-thread-2fs8bi`)**

The owner decided that strata-models owns one face database for every app (faces, an embedding per model, people with per-app fields over global ones, opt-in tags left out of default search), and asked for common code to go here so other apps can build their own face screens. Three apps already keep embeddings in pgvector, each with `pgvector.sqlalchemy.Vector`, which has no SQLite form, so none of their unit tests could store one; review screens in three apps cut face crops by hand.

- `src/strata_python/db/vectors.py` **new** (the type, operator and operator class are named with the extension's schema, `public`, because an app's connection searches only its own schema: bright-horizons sets `search_path TO brighthorizons, public` before every vector query instead): `Vector` (a `TypeDecorator`: `vector(dim)` on Postgres through a small `UserDefinedType` speaking pgvector's text form, JSON text elsewhere; the length is checked at the write), `hnsw_index`, `cosine_distance` (a zero vector is at distance 1, where pgvector answers NaN), `nearest` (Postgres orders by `<=>` and turns on `hnsw.iterative_scan` when the installed pgvector has it, 0.8+, since an older one refuses the name; SQLite reads the matching rows and orders them in Python).
- `src/strata_python/images.py`: `webp_bytes`, `FORMATS`, `thumbnail(fmt=)`, `crop`, and `_cached` (the made-once logic `thumbnail` had inline, now shared).
- `src/strata_python/clients/faces.py` **new**: the face store's endpoints as typed calls; `clients/models.py`: `request`, a public door to `_call` for it.
- `tests/unit/test_db_vectors.py` **new** (SQLite and Postgres with pgvector), `tests/unit/test_images.py` (WebP thumbnails, crops: padding, squaring, clipping, refusals, the app's reader), `tests/unit/test_clients_faces.py` **new** (a scripted server over real HTTP).
- `.github/workflows/ci.yml`: installs pgvector for the installed Postgres on Linux, so the Postgres vector tests run there.
- `tests/unit/test_db_vectors.py`: the Postgres cases skip on Windows, with a reason: the Windows runner's Postgres has no pgvector package (CI failed there on `CREATE EXTENSION vector`); Linux CI still requires them.
- `src/strata_python/db/vectors.py`: `nearest` on Postgres leaves out rows with no vector (review finding): their NULL distance sorted last, filled `k` when there were fewer real matches, and crashed on `float(None)`; the test now asks for more than there are.

**`wer.find`: the prompt inside a longer take (branch `claude/project-thread-cvjjmf`)**

strata-voice's hands-free studio cuts takes out of an always-open microphone, so a take can hold a false start or a word to someone else before or after the prompt. The owner asked for a quick way to "extract the relevant bit for the prompt". Finding a known text inside a transcript is the same word alignment `word_errors` does, so it lives beside it.

- `src/strata_python/wer.py`: `find` and `Found`. It uses a fitting alignment, which is Levenshtein with free words heard before and after the run. Ties go to the later end and then the later start, so "the quick, sorry, the quick brown fox" keeps the second reading. Heard words are taken one by one, as a recogniser gives them with timings. Each keeps its index through `normalise`, so a word that splits ("well-known") or vanishes ("—") still maps back to its timing.
- `tests/unit/test_wer.py`: 3 tests (a restart, chatter, two full readings, a misreading inside chatter, split and empty words, nothing heard).
- Review (Codex): a run could start or end inside a heard word that normalised to several, then be handed back whole, so `find("known", ["known", "well-known"])` chose the second word with an error. Runs now start and end only between heard words.

## 2026-11-24

**`derive.frames` past 100 frames on ffmpeg 9 (branch `derive-frames-many`)**

Found by strata-reels on a real 21-minute tape on omarchy (ffmpeg 9.0.2), once it asked for a keyframe every six seconds: 209 frames, and ffmpeg stopped with "Cannot allocate memory" while setting up `select`. A plain `eq(n,a)+eq(n,b)+...` parses into a tree as deep as it has terms, and ffmpeg 9 refuses a depth over 100 (100 terms pass, 101 fail, 400 in sums of 20 pass). Any tape with over 100 shots would have had no keyframes. `FRAMES_PER_RUN` stays 400, so a tape is still decoded once or twice.

- `src/strata_python/derive.py`: `TERMS_PER_SUM`, `_pick`, used by `frames`.
- `tests/unit/test_derive.py`: 401 frames of a real clip (the one test fails on ffmpeg 9 without the change).

**Spoken clips and the outbox's server half, from Flashtap (branch `claude/project-thread-5rvxef`, issues #73 and #74)**

Asked to fix the open issues. Both were raised from Flashtap, which built each by hand: its voice (`voice.py` `Store` and `build`, `server/app.py` `add_voice_routes`) and its answer log (`learners/store.py` `record`, `_same`, `hold`). Read both and kept their rules: a made clip never replaces a recording, decided under the manifest's lock so a recording taken while `build` runs stands; a duplicate is found before the app does its own work on a write, and compared with what the client sent, not with a row rebuilt now.

Decisions: `insert_once` takes a `make` callable rather than a ready row (the issue's sketch), because the check has to come before the app's work and the row is that work's result; a ready row is `make=lambda: row`. It also answers two tries of one id at once as a duplicate (the second's insert fails on the key once the first commits; the session is rolled back and the stored row read), which Flashtap avoided only by holding the learner's lock first. `lock_row` is `SELECT ... FOR UPDATE` on Postgres and Flashtap's no-op `UPDATE` on SQLite (which ignores FOR UPDATE), and returns the row read under the lock with `populate_existing`, so a row already in the session is not served stale. `ConflictingWrite` subclasses `tasks.Conflict` so `add_error_handlers` already answers 409. In `speech`, what Flashtap kept about phonics became two hooks: `per_line` adds a line's own parameters (its `phonemes`) or returns None for a line a person records (Flashtap's consonants, listed as `skipped`, was `to_record`); the speak role's model goes as the client's `model` argument, not a parameter. The list route returns line -> URL only (`ClipsOut`), the shape strata-react #318's clip list reads; Flashtap's sounds list stays its own route. A recording's body is refused while it streams in once past `max_bytes`, instead of after it is read. `path_of` serves any clip file the store wrote, by a name checked to be a content hash, not only the manifest's current ones (Flashtap's rule): a review on the PR pointed out that a URL listed before its line was remade would otherwise 404, which also made `remove`'s promise false.

- `src/strata_python/speech.py` **new**: `Clip`, `Manifest`, `ClipStore` (`read`, `clip`, `path_of`, `urls`, `put`, `remove`), `clip_url`, `Built`, `Speak`, `speak_with_models`, `stale`, `build`, `ClipsOut`, `ClipOut`, `add_clip_routes`.
- `src/strata_python/db/writes.py` **new**: `ConflictingWrite`, `insert_once`, `lock_row`.
- `src/strata_python/db/__init__.py`: the three names, loaded lazily like the rest.
- `tests/unit/test_speech.py` **new**: the store, a recording winning (also while `build` runs), twelve threads editing the manifest, `build`'s made, kept, skipped, failed and remade lines, the speak role through the real client on `fake_models`, every route.
- `tests/unit/test_db_writes.py` **new**: once by id, a retry, changed contents, two tries at once, a failing `make`, two sessions queued on `lock_row`, composite keys, the 409 and 404, on SQLite and Postgres.
- `README.md`, `AGENTS.md`, `CHANGELOG.md`: the module rows, the 5b and 8 sections, the layout, the Unreleased lines.

**`workflow`: stages, gates and state machines the apps had each built (branch `claude/project-thread-daa05w`)**

Asked to find what strata-listory, strata-stills and strata-reels share in their workflow, pipeline and state-machine code and to make one module they could all adopt. Read listory's ingest (`ingest/pipeline.py`, `ingest/store.py`: eleven stages, append-only events with metrics and data, resume, three review gates whose approval is bound to a signature of the evidence and can be given by policy) and its processing plan (`catalogue.PLAN_STATES`, `claim_plan`'s conditional UPDATE); stills' develop pipeline (`pipeline.py`: ordered stages with settings and versions, a key of all of them that finds a picture already made, timing per stage, rules that list what is missing); reels' `jobs.py`/`derived.py`/`results.py` (hash, then three assets keyed on the hash, the recipe's version and the parameters, each job queueing the next). reels' overview names strata-360's stage runner as the one to generalise "if it generalises cleanly", so that was read too (`pipeline/stages.py`, `runner.py`: stage version, config keys and dependencies in the key, `clear` with dependents, a state matrix) and is the model here. What differs per app (what a stage does, where heavy files go, stills' in-memory picture between stages) stays in the app.

Decisions: a need's answer enters its dependents' keys with its key (not the answer alone), so a stage that writes files and returns little cannot leave the stages after it on old files; a stage whose need is not done is `blocked`, never run, even if its own record still matches; one queue job advances one subject through every stage it can, rather than a job per stage, because every reels job holds `disk` (they ran one at a time anyway) and listory ran its stages in one process; a failed stage lets the stages that do not need it run (strata-360's fail-soft) and then raises, so the queue's backoff and programming-error rules apply unchanged. Standard library apart from `workflow.store`, which uses the db extra as `tasks.queue` does.

Jonathan then asked that storage be abstracted so stills could keep its run in memory or use its own key: `Store` was already a protocol (`MemoryStore`, `DbStore`, or the app's own), so `Pipeline` gained `key=` (a `KeyFn`, `default_key` otherwise; stills keeps its 10-character picture keys, which name its files, and regenerates nothing) and `json=False` (answers kept as returned, so a stage hands the next one the picture itself and stills' `State` object can go). An answer JSON cannot hold is compared by its record's key alone.

He also asked how this sits with the job queue, which overlaps, and for common endpoints so strata-react can have one UI. The split kept: the queue is how work runs (one attempt, retry and backoff, resources, cancel, progress), the pipeline is what has been done to a subject (which stages hold for which inputs, which approvals stand); a pipeline never retries or schedules, and a queue job never knows about stages beyond its progress `stage` and its result. They meet in three places: `enqueue` (kind `workflow:<pipeline>`, domain `<pipeline>:<subject>`, the stages' resources), the progress stage, and `WorkflowRun.job`, found by that domain. No app had shared job routes (each spelled its own), so `tasks.web.add_jobs` adds them with `add_workflow` beside it; the contracts carry the state words so the generated TypeScript names them.

- `src/strata_python/tasks/web.py` **new**: `add_jobs`, `job_task`.
- `src/strata_python/workflow/web.py` **new**: `add_workflow`, `workflow_run`, `event`.
- `src/strata_python/contracts.py`: `StageState`, `WorkflowState`, `StageEvent`, `StageRun`, `WorkflowRun`; `workflow.pipeline` takes its state words from here.
- `tests/unit/test_workflow_web.py` **new**: every route through TestClient on a real SQLite queue and store.
- `src/strata_python/workflow/__init__.py` **new**: the package's exports and where each rule came from.
- `src/strata_python/workflow/pipeline.py` **new**: `Stage`, `step`, `gate`, `Context`, `Record`, `Store`, `MemoryStore`, `Outcome`, `Pipeline` (`key`, `states`, `advance`, `approve`, `clear`, `status`, `dependents`, `upto`), `request_key`.
- `src/strata_python/workflow/machine.py` **new**: `StateMachine`, `InvalidTransition`.
- `src/strata_python/workflow/store.py` **new**: `workflow_table`, `DbStore`, `enqueue`, `move`.
- `tests/unit/test_workflow.py` **new**: keys, resume, fail-soft, gates (by hand and by policy), out-of-date approvals, clears, states, stopping, progress, the machine.
- `tests/unit/test_workflow_store.py` **new**: the store, a queue job advancing a subject and `move`, on SQLite and Postgres.
- `README.md`, `CHANGELOG.md`, `AGENTS.md`: the module row, the 6b migration note, the Unreleased line, the layout.

**Frames by number and a typed shot-boundaries client, for strata-reels' scenes (branch `claude/project-thread-36vaj1`)**

strata-reels' plan step 2 splits a tape into shots (strata-models' `shot-boundaries`) and groups them into scenes by how alike neighbouring shots look (CLIP, `image-embed`), which needs one picture per shot. A VHS shot is often shorter than the thumbnails' 10 s step, so the pictures are picked by frame number, and both pieces are general: any app that cuts footage into shots wants them.

- `src/strata_python/derive.py`: `frames` and `Frame`; `RECIPE["frames"]`. A `select` of `eq(n,k)` terms after the deinterlacer (bwdif reads the frames either side, so it runs before the pick), `-frames:v` so ffmpeg stops after the last one. Runs of `FRAMES_PER_RUN` (400) numbers, each decoding from the start: the filter is about 16 characters a frame and Windows caps a command line at 32,767, and a tape's few hundred shots are one or two runs. Seeking each run to its first frame was not used, as a frame count after an input seek is not the frame number. A number past the end is a `MediaError` naming it, and the old folder is kept.
- `src/strata_python/clients/models.py`: `shot_boundaries`, `Shots`, `Cut`, `Stretch`; `ROLES` names `shot-boundaries` (strata-models serves it since its #102).
- `src/strata_python/testing.py`: `MODELS_RESULTS["shot-boundaries"]`, in the runtime's shape.
- `tests/unit/test_derive.py`: frames of a ramp whose brightness is 40 times the frame number, so each picture is checked to be its frame (read by shrinking it to one grey pixel: a lavfi `movie=` source failed on Windows, whose paths have a colon); several runs; past the end; negative numbers. `tests/unit/test_clients_models.py`: the shortcut's request and the typed answer.

**`wav.measure` and `wer` for scoring recorded takes (branch `claude/project-thread-cvjjmf`)**

strata-voice's step 2 scores each take of a prompt (clipping, level, noise floor, and the word error rate of its transcript against the prompt). The owner wants shared audio code in the libraries, and strata-models' transcription evals compute the same word error rate, so both live here.

- `src/strata_python/wav.py`: `measure` and `WavLevels`. Standard library only: `array` holds the samples and `map(operator.mul, w, w)` squares a window in C, about 0.2 s for a minute at 48 kHz, so no numpy for an app that only judges takes. 24-bit is widened by slicing the bytes into the top three of four (scaled by 256, sign kept). Noise is the 10th percentile and speech the 95th of 20 ms window RMS, so pauses are the floor and one cough is not the voice. A sample within 0.1 % of full scale counts as clipped; the count is skipped when the peak is below that, the usual case.
- `src/strata_python/wer.py` (**new**): `normalise` (the same rules as strata-models' eval metrics, so the numbers compare) and `word_errors`, a Levenshtein alignment that keeps its edits, so an app can name the words missed rather than give a bare rate.
- `src/strata_python/testing.py`: `sine_wav` takes `lead`, `tail` and a seeded `noise`, and clamps above full scale, so tests can make a take with pauses, a room and clipping.
- Review (Codex on #65): `measure` refuses a header with a sample rate of 0 as a `WavError` (it divided by it); `normalise` drops characters by Unicode category instead of `[^\w]`, which split Devanagari words at their combining vowel signs and scored different words as equal.
- `tests/unit/test_wav.py`, `tests/unit/test_wer.py` (**new**): levels of a known tone, clipping, 24-bit, silence, refusals; each kind of edit.
- `README.md`, `AGENTS.md`, `CHANGELOG.md`: the new names.

**`media.configure`: the app's own setting says where ffmpeg and ffprobe are (#60, branch `claude/project-thread-wov55p`)**

Tubes declares `ffmpeg` on its `Settings` and its doctor checks that path, but `media` only read `STRATA_FFMPEG` and the PATH, so Tubes kept its own `subprocess` call and the setting and the variable could name two programs. The issue offered an `exe=` keyword or a resolver set once; the resolver was chosen, because every call site (including `derive`, which calls `media` itself) would otherwise have to pass it.

- `src/strata_python/media.py`: `configure()` and `_from_app()`; `tool()` asks the app first, then the environment, then the PATH. The function is read on every lookup so `app set ffmpeg` takes effect while the server runs. A configured value that is not runnable raises instead of falling back, so the doctor row and the run never disagree about which program is used.
- `tests/unit/test_media.py`: the order of the lookup and a changing setting, and a real probe and ffmpeg run found only through `configure` with the environment variables pointing elsewhere.
- `README.md`: the module row and the migration note.

**The publish workflow installs ffmpeg (branch `claude/project-thread-42bdk4`)**

v0.2.11 was tagged and released on GitHub but not uploaded: `pypi-publish.yml` runs `strata-check` on the tag, and with no ffmpeg on its runner the `media` and `derive` tests skip, which put unit coverage under the 95% floor. `ci.yml` installs ffmpeg and sets `STRATA_TEST_FFMPEG=1`; the publish job now does the same. v0.2.11 then needs publishing by hand (the workflow's `tag` input), since the tag's own run has failed.

- `.github/workflows/pypi-publish.yml`: an ffmpeg step and `STRATA_TEST_FFMPEG=1`.

## 2026-11-23

**Main's CI red on a Ticker test; `derive` listed under the wrong release (branch `claude/project-thread-42bdk4`)**

After #56 merged, CI on main failed on Windows in `test_ticker_fn_chooses_the_next_wait_and_poke_wakes_it` (from #58), so no release ran and `derive` is not on PyPI. The test waited for `next_at` to be set after the second run, which it also is for the 1 ms wait between the second and third runs; Windows' coarse clock made that moment long enough to be read. It now waits for the long wait itself.

- `tests/unit/test_tasks.py`: the wait condition. No library code changes.
- `CHANGELOG.md`: a correction. 0.2.10 was released from #58 while #56 was open, and merging main into #56 put its two lines under the 0.2.10 heading; `derive` and `media.ffmpeg(sink=)` are not in 0.2.10, so they move back to Unreleased, for the next release.

**`derive`: proxies, thumbnails and audio peaks beside `media.probe` (branch `claude/project-thread-42bdk4`)**

strata-reels' first step (ingest) needs a browser proxy, thumbnails and audio peaks for every tape, and its plan puts them here because every app that shows footage needs the same three. The owner set that ingest starts from the raw footage: restoration is a strata-models job later in reels' pipeline, so the proxy only deinterlaces for display and changes nothing else.

- `src/strata_python/derive.py` (**new**): `interlacing`, `proxy`, `thumbnails`, `Thumb`, `peaks`, `Peaks`, `RECIPE`. The proxy keeps the source's frames at their times (`-fps_mode passthrough`, bwdif `send_frame`), so a time chosen on it is the time in the source; the digitised VHS tapes are interlaced but do not say so (strata-models' VHS work had to force top field first), so a stream's "progressive" is checked with `idet` rather than believed, and an even split between the two field orders (fine detail in progressive footage) counts as progressive. Thumbnails use a `select` on each frame's time rather than the `fps` filter, which drops the picture for the last stretch (a 12 s clip at 10 s steps gave one thumbnail, not two). Each thumbnail run stages in its own temporary folder (Codex on #56: two runs into one folder shared a fixed `.part` name and deleted each other's). Peaks are min/max pairs because that is what strata-react's `Waveform` draws.
- `src/strata_python/media.py`: `ffmpeg(sink=...)`, and the progress reader and the new stdout reader share one `_piped` runner (stderr drained on a thread, timeout kill, a reader that raises stops ffmpeg).
- `tests/unit/test_derive.py` (**new**): on generated PAL-shaped interlaced clips (with and without a field order), progressive clips and a square tone; `tests/unit/test_media.py`: the sink.
- README (module row), AGENTS.md (layout), CHANGELOG.

**Issues #52 to #55, from tubes moving onto 0.2.7 (branch `claude/project-thread-w34kcw`)**

The owner asked for the four issues tubes (tubes#89) raised; each one was a workaround it had to carry.

- `src/strata_python/settings.py`: `Setting.parse` reads a JSON number for `number_between`/`whole_between` and a bool for `boolean` (#52). Only there: elsewhere `str(5)` would still pass a hand-edited number off as a deliberate string, so a number for a path is still refused. An int is written with `str` (a float of 1e16 would come back as `1e+16`), a float through `_num`, so `4.0` reads as `"4"` for a whole number. `Settings.value` logs an ignored value once per key, place and value (it is read on every `get`, so once per read would flood the log). `number_between` takes `hi=None` and `lo_open`, `whole_between` takes `hi=None`, and `positive(hi)` is the open-at-0 case (#53); a flag on the existing class rather than a new one, so `model()` keeps recognising it and an app's `number_between(lo, hi)` is untouched. The schema says `exclusiveMinimum` for an open bound and leaves `maximum` out when there is none.
- `src/strata_python/tasks/ticker.py`: `fn`'s number is the next wait (a bool and NaN are not, a negative one means now, `inf` waits for a poke), `poke()` sets a second Event so a wake does not stop the loop, and the Event is cleared before the run so a poke during a run runs it again straight after instead of being lost (#54). `next_at` is wall-clock, for a status page.
- `src/strata_python/web.py`: `Status = int | Callable[[Exception], int]`, called in the one handler (#55).
- `tests/unit/test_settings.py`, `tests/unit/test_tasks.py`, `tests/unit/test_web.py`: each case above, with the prefetcher's shape for the Ticker and a 502/503 by cause through a live server.
- `README.md`, `CHANGELOG.md`: the settings, Ticker and error-handler notes.

**`wav.read_wav` and `testing.sine_wav`, from strata-voice's studio (branch `claude/project-thread-cvjjmf`)**

The owner asked for the recording studio's common code to live in the shared libraries. strata-voice checked each uploaded take's header with `wave` before keeping it; any app that takes recorded speech (or imports old recordings) needs the same check and the same test WAVs, so both move here. strata-react gets the browser half (capture, WAV writer, level meter) in the same change.

- `src/strata_python/wav.py` (**new**): `read_wav`, `WavInfo`, `WavError`, `SPEECH_RATE`. Only the header is read; nothing is decoded, so the cost does not grow with the file. The limits are keyword arguments with the speech defaults (mono, 16/24-bit, 16 kHz) because each app's are its own. A correction to the studio's copy: it wrote `{e or 'it ends early'}`, but an exception instance is always truthy, so a truncated file read "()" instead of "it ends early"; here it is `str(e) or ...`, with a test.
- Review fixes (Codex on #50): a path is opened, not read whole, and the last frame is looked for, because `wave` takes `getnframes()` from the data chunk's declared size: a one-second WAV cut to its 44-byte header passed as one second long. Both checks cost the same at any length.
- `src/strata_python/testing.py`: `sine_wav` (8, 16, 24 and 32-bit, any channel count, silence at amplitude 0).
- `tests/unit/test_wav.py` (**new**): every refusal sentence, bytes and paths, a chunk that claims more than follows, and the tone's amplitude.
- `README.md`, `AGENTS.md`, `CHANGELOG.md`: the module row, the layout line and the Unreleased entry.

**Provenance for model results: `run_with_provenance`, `role_settings` (branch `claude/project-thread-3e79cp`)**
strata-models issue #103: strata-reels stores every analysis result with the model, version and config that made it, and keys its cache on them. `role_model()` gives only the key, which stays the same when the service's models.toml changes a model's options, and `run()` dropped which model served the job. strata-models now records `options` and `settings_hash` on each job when it starts and shows `settings_hash` per role in `/api/registry`; this is the typed client side.
- `src/strata_python/clients/models.py`: `Provenance` (`from_job`), `run_with_provenance`, `RoleSettings`, `role_settings`. New names rather than a flag on `run`/`role_model`, so their return types stay exact and existing callers are untouched.
- `src/strata_python/testing.py`: `FakeModels.options` (role -> load options); a job records `model`, `options` (merged with the submit's own) and `settings_hash` when it starts, `null` while queued as on the service; the registry's roles carry `settings_hash`.
- `tests/unit/test_clients_models.py`: the result with its provenance, the hash changing when the options change under the same key, a variant's options, a row from an older service.
- README (clients row), CHANGELOG.

**Issues #45 and #46: the shared responses and `/api/system`'s own fields, exact in the schema (branch `claude/project-thread-xzb4kc`)**

The owner asked for the two issues raised while moving python-app-template onto 0.2.6. PR #42 had left the contracts on `BaseModel` so apps' generated types would not move; the template showed the move is what apps want (its `page.next ?? null`), and a field turning from optional to required only removes a `?`.

- `src/strata_python/contracts.py`: `Health`, `Folder`, `ServiceStatus`, `SystemInfo`, `ErrorBody`, `Progress`, `Task` and `Page` on `ApiModel` (#45); `extra="allow"` merges with the inherited config. `FileRef` and `Judgment` stay on `BaseModel`: an app may take them as a request body, where `ApiModel` would split the component into `-Input` and `-Output`.
- `src/strata_python/web.py`: `add_system` takes `extra_model`, or reads the model from `extra`'s return annotation, and declares a `SystemInfo` subclass with those fields named `<App>SystemInfo` after the app's title, as `Settings.model()` names `<App>Settings` (#46). A distinct name, not `SystemInfo` again: two components of one name make FastAPI fall back to long module-path names. `extra` may return the model itself.
- `tests/unit/test_contracts.py`: every response shape lists all its fields as required, and `Page[Task]` in a served schema; `tests/unit/test_web.py`: the extra fields in the served schema, inferred and named, and the plain mapping unchanged.
- README (server section), CHANGELOG.

**Exact media time: `mediatime` (branch `claude/project-thread-1p0er6`)**
strata-reels, the new video editor (milestone R1 of its plan: a digitised tape in, a highlight reel out), needs time that does not drift: source, edit and render time kept apart, frame-exact on 25 fps PAL and 30000/1001 NTSC, with the map from an edit back to its sources. strata-360 had its own (float seconds plus a UTC map); strata-vid keeps float seconds and its cuts drift. Both are apps that need the same thing, so it lives here. Rationals (the standard library's `Fraction`) rather than integer ticks: a tick base has to be chosen to fit every rate at once, a Fraction fits any, and the numbers here are small.
- `src/strata_python/mediatime.py`: **new**. `rational`, `text`, `Rate`, `Span`, `Piece`, `TimeMap`. Spans are half-open, so two shots that meet share no frame; snapping goes to the earlier frame at exactly halfway, so a cut never moves past the frame it was in; a float is read by its shortest repr, so 0.1 is 1/10.
- `tests/unit/test_mediatime.py`: **new**; includes 300 random edits at five rates where output, source and output again land on the same time exactly, and the float drift it replaces (0.04 added a thousand times lands a frame early).
- `CHANGELOG.md` (Unreleased, Added), `README.md` (the module table).
- Review: `Span.overlaps` said an empty span inside another overlapped it while `&` said they share nothing; it is now `&`'s answer (`mediatime.py`, a test in `test_mediatime.py`).

**Issues #36 to #41: public-check for web apps, an openapi command, settings enums, and a server's records (branch `claude/project-thread-xzb4kc`)**

The owner asked for the six issues flashtap raised. Each came from code flashtap wrote around a gap here.

- `src/strata_python/public_check.py`: the web suffixes and `.env.example` are read, `storybook-static` and `baselines` skipped (#37). A folder in a git checkout is listed with `git ls-files -co --exclude-standard`, so `.coverage` after `pytest --cov` is not read; a folder git ignores is walked in full when named, since `strata-public-check dist` asks for exactly that; no git or no checkout falls back to the walk. A suffixless file with a NUL byte in its first 8 KiB is skipped, for `.coverage` outside a checkout. `[tool.strata-public-check] deny` (#38): strings or `{pattern, kind}` tables, compiled case-insensitive, checked with the built-ins (so an exclude and the ignore comment apply, and the match is printed: the pattern is public already). The issue's "scan any UTF-8 file" option was not taken: it would read `uv.lock` and every unknown format, and the suffix list is what reviewers can see.
- `src/strata_python/web.py`: `openapi_text` (#36); `PUT /api/settings` takes numbers, so a web app on `numbers=True` can send back what it got.
- `src/strata_python/cli.py`: `add_openapi`, writing with `\n` line ends on Windows too, or `--check` would never agree with a checkout; `set` shows a setting's choices.
- `src/strata_python/testing.py`: `assert_openapi_current`, importing FastAPI only when called.
- `src/strata_python/contracts.py`: `ApiModel` (`json_schema_serialization_defaults_required`), from the issue's note on flashtap's response model. The existing contracts are left as they are: changing them would change every app's generated types.
- `src/strata_python/settings.py`: `one_of`, `Setting.choices` (applied after `normalise`), `allowed()`, and `model()` emitting a `Literal` (#41). `whole_between` and `number_between` became frozen dataclasses so `model()` can read their range. Numbers in the schema are behind `Settings(numbers=True)`: by default the wire stays strings, because turning `"2"` into `2` breaks every web app that reads the setting as text, and that should be the app's change, not a library upgrade's.
- `src/strata_python/db/project.py`: `find_table` takes a `strata-db.toml` (top level keys) before a pyproject.toml and follows `file = ...` from `[tool.strata-db]` (#40); `migrations` is relative to the file's folder; a declaration inside a package puts the folder above its top package on `sys.path`, not the package itself. Of the issue's three options this is the one strata-db, the pytest plugin and the service all read; `Project.for_package` would have been a second declaration in Python. `Project.open` (#39).
- `src/strata_python/db/cli.py`: `init --package DIR`; `revision` prints the file relative to the working folder.
- `src/strata_python/db/config.py`: `local_url`, and `default=` on `resolve_url`/`url_for`, used only when no URL variable and no shared database is set (#39).
- `src/strata_python/db/engine.py`: `connect` makes a SQLite file's folder.
- `src/strata_python/db/web.py` **new**: `Database` (lazy, locked, retried after a failure), `add_database` wrapping the app's lifespan so the engine is disposed after it, `db_session` and `DbSession` (#39). In `db/` rather than `web.py`, so `web` never imports SQLAlchemy.
- Tests: `test_public_check.py` (web suffixes, a real git checkout with ignored, untracked and deleted files, no git, repo patterns through `main`, bad entries), `test_cli.py` (the openapi command and its check, choices in `set`), `test_contracts.py`, `test_settings.py`, `test_web.py` (the enum and the numbers over real HTTP), `test_db.py` (a package declaration copied to a site-packages folder with no pyproject.toml and migrated from there; `local_url`; `open`; `add_database` over real HTTP with the app's own lifespan).
- README (module table, settings, CLI, database), AGENTS.md layout, CHANGELOG.

**Files, a polite HTTP client, ffprobe and ffmpeg, thumbnails and pairwise statistics (branch `claude/project-thread-8zfbch`)**

The owner asked for the rest of the shared modules, prioritised by how many apps duplicate the code. A new survey of the apps' current code (cloned from GitHub) ranked what was left after the job queue: the HTTP client (listory, 360, takeout, tubes, planning and models' scripts, about ten copies), atomic writes and hashing (360, listory, stills, takeout, filecat, models), ffprobe and ffmpeg (360, listory, models: eight wrappers), thumbnails (360, stills, bright-horizons, scan) and pairwise statistics (stills' arena, models' evals). All five are here. Decision records stay out until an app needs them (candidate 10 of the plan).

- `src/strata_python/files.py` **new**: from 360's and stills' temp-then-replace writes, which mostly put the temp file beside the target but shared one temp name between threads and lost the extension ffmpeg needs. `atomic_path` keeps the extension and a random part. `inside` is the check a file route needs and none of the apps had in one place. `DiskCache` is 360's places cache and listory's `match_cache` without the database: one file per key, the time it was stored in its first line.
- `src/strata_python/tasks/status.py`, `tasks/__init__.py`: `write_json_atomic` moved to `files` and is re-exported, so status files and the rest share one writer.
- `src/strata_python/http.py` **new**: listory's `covers/net.py` rules (per-host gap, Retry-After as seconds or a date, cool-down, errors as a reply), its providers' rule that only reads are retried after a reset, and 360's `places._throttle` lock file for a gap shared across processes. One change from listory: concurrent threads take slots under a lock, so they queue `min_interval` apart instead of all starting after one gap. A 503 with Retry-After is waited out as a 429 is. `sleep` defaults to `time.sleep` looked up per call, so the plugin's `no_sleep` applies.
- `src/strata_python/media.py` **new**: listory's `process/probe.py` command (`-v warning`, so its "estimating duration from bitrate" check can read `Probe.warnings`), models' `ffmpeg` flags, and a `-progress` reader with stderr drained on a thread. `STRATA_FFMPEG`/`STRATA_FFPROBE` pick another build.
- `src/strata_python/images.py` **new** and the `[images]` extra in `pyproject.toml` (Pillow 13, as `[pdf]`): stills' `browser.cached` (stat key, a semaphore, a second request waiting for the first) and 360's `photos.thumb` flattening of alpha and 16-bit greys.
- `src/strata_python/stats.py` **new**: models' `evals/stats.py` (Wilson, McNemar, Holm) and stills' `arena._fit` (votes summed per pair, the left-side advantage), in pure Python. The numpy bootstraps over items stay in models until another app needs them.
- `tests/unit/test_files.py`, `test_http.py`, `test_media.py`, `test_images.py`, `test_stats.py` **new**: real files (a reader process that never sees a half-written file), the `http_server` fixture for every HTTP rule (one fake opener, for a reset while reading an error body), the real ffmpeg on a generated two-second clip with chapters, real pictures with EXIF orientation, and Bradley-Terry recovering the strengths it simulated from.
- `.github/workflows/ci.yml`: installs ffmpeg on Linux, macOS and Windows and sets `STRATA_TEST_FFMPEG=1`, so the media tests fail rather than skip in CI. Elsewhere they skip with that reason.
- README (module table, step 6c), AGENTS.md layout, CHANGELOG.
- From the Codex review of PR #34, each with a test that fails without the fix: a 503 with Retry-After is retried only for an idempotent request (it does not say the write was not applied, unlike a 429); the cache key includes the headers sent, so two callers with different credentials never share a cached answer; `bradley_terry(side=True)` stops only when the side advantage has settled too (equal strengths at the start stopped it after one step); `ffmpeg(input=..., progress=...)` now feeds the input instead of dropping it.
- Windows CI: `test_timeouts` hung for five minutes. Chocolatey's `ffmpeg.exe` is a shim that starts the real ffmpeg, and `subprocess.run`'s timeout killed only the shim, so the real ffmpeg kept the pipes open and the read never ended. `media` now stops ffmpeg with `oslib.kill_tree`. Two `test_files` tests also failed there; the run was cut off before it printed why. The likely cause is that Windows refuses to replace a file another process has open, and refuses to open one while it is being replaced. So `atomic_path`'s replace, `read_json` and `DiskCache.get` now retry a `PermissionError` for up to 2 s on Windows. This is unconfirmed until the next Windows run.
- The next Windows run confirmed it: the writer's retries held, and the one failure left was the test's own reader subprocess, which opened the file with a bare `open` and got the same `PermissionError` mid-replace. That is a refused open, not a half-written read, so the reader in `test_a_reader_never_sees_a_half_written_file` now retries it, as `read_json` does. It still counts every read that is not whole JSON.

**Issues #27 and #28: `rasterise` at the scan's size, `lower_priority` sets the nice value (branch `claude/project-thread-u9wgtq`)**

The two open issues, both reported from apps that had worked around them.

- `src/strata_python/oslib.py`: `lower_priority` used `os.nice`, which adds to the current value. A macOS runner starts at -10, so listory's worker ended at 9 and its tools did not get idle priority (#28). It now reads the current value and `setpriority`s to `nice` when that is higher, as the docstring always said.
- `src/strata_python/pages/render.py`: pypdfium2 sizes the bitmap with `ceil(points * scale)`. A 2660 px page at 500 dpi is 383.04 pt, stored a hair over, so it came back 2661 px (#27; strata-models#75 pasted it onto a white canvas). `rasterise` now crops to `round(points * scale)`; ceil is at most a pixel over round, so this only ever trims a sliver. pdfium's page sizes already follow `/Rotate`, so no swap is needed.
- `tests/unit/test_oslib.py`: the nice value set absolutely from 5, kept from 15, and reaching 19 from -10. Each fails on the old code. Starting below 0 needs root with CAP_SYS_NICE, so that last case asks the kernel in a child first and skips with its reason where it is refused (CI is not root). `tests/unit/test_pages.py`: three scan sizes at 500 dpi and at half the dpi, and a rotated PDF.
- `tests/unit/test_tasks.py`: CI on this branch caught a race in the `Detached` test that was already there. The child writes "done" and only then prints "finished", so the log could still be empty. The test now waits for the line.
- `tests/unit/test_oslib.py`: the in-process test called `lower_priority(0)` to change nothing. Once the value is absolute, that raised the pytest process from -10 to 0 on the macOS runner, so the below-zero test's child could not start at -10. It now passes -20.

## 2026-11-14

**Every queue job in a supervised process, from a pool that is reused: listory's supervisor in `oslib` and `tasks.child` (branch `claude/project-thread-aefumh`)**

Jonathan asked whether listory's process-group supervisor applied to every job. It does: a thread can only be asked to stop, so the queue's cancel and timeout were cooperative and a handler that never checked `job.stopping` ran to the end. The first version started a new interpreter per job, as listory does, which cost about 0.3 s a job. He asked for processes to be reused, like a thread pool, so quick jobs stay cheap. Each worker thread now keeps one job process that runs job after job. Measured on SQLite over 300 trivial jobs: 3.5 ms a job in job processes, against 2.9 ms on threads. Only a kill starts a new process.

- `src/strata_python/oslib.py`: `start_supervised`, `watch_supervisor`, `terminate_own_group`, `kill_group`, from listory's `job_process`, `start_job`, `watch_supervisor`, `terminate_job_group` and `kill_job`. The child is started in its own session (a new process group on Windows) with a pipe on stdin that the parent never writes to. `watch_supervisor` reads it until EOF and then kills the group, so a parent that crashes takes its jobs with it. It pops `STRATA_SUPERVISED` so the job's own children do not think they are supervised.
- `src/strata_python/tasks/child.py` **new**: the job process and `JobProcess`, the parent's end of it. The process imports handlers by `module:qualname` (cached), connects once with the same URL (passed in the environment, not argv, because it can hold a password), and reads one job a line on stdin, answering a line each on its original stdout. Its fd 1 is pointed at stderr, so prints and tools' output go to the log and not into the answers. A thread reads stdin, so the parent closing it (or dying) kills the group even mid-job. Before running an attempt it checks the claim token and skips a replaced one. Errors cross the process boundary as a type name, their builtin base class and a message. The parent rebuilds them so `next_state` treats them as it would in-process: a `TypeError` still fails at once, a `RetryLater` keeps its pause, and `KeyError('x')` still reads `KeyError: 'x'`. `JobProcess` starts the process when its thread starts, reuses it, kills it on cancel, timeout or stop, and replaces it on the next job, or after `max_jobs`.
- `src/strata_python/tasks/queue.py`: `Worker(isolate=True, lower_priority=False, max_jobs=None)`, with one `JobProcess` per thread (`worker.slots`). `_run_isolated` sends the job and waits for the answer while it watches the cancel flag, the timeout and the stop event. It records cancelled, `TimeoutError`, released, `WorkerLost` (the process died without answering) or the process's own result or error. Handlers are checked at construction, so a lambda fails at start-up instead of on the first job.
- `src/strata_python/oslib.py`: `start_supervised(..., text=True)` also pipes stdout, as text, for the answers.
- Windows CI caught a hang: a tool the handler starts inherits the job process's real stdout handle on Windows, because `dup2` on fd 1 does not move the Win32 handle. Its output reached the answer pipe, the parent could not parse it, and the worker thread died. Answers now start with a marker (`child.MARK`), and any other line on the pipe goes to the log (`child.route`). A worker thread that hits its own error now fails that job, replaces its process and carries on.
- The next Windows run still hung on that job, which waits on a tool from inside the job process. `oslib.stdout_to_stderr()` **new** now also moves the Win32 standard output handle (`SetStdHandle`), so the tools a handler starts write to the log on Windows too. The test's tool call has a timeout, so a hang shows up as the job's error rather than a stuck wait. Its own test checks that what the process and a tool print reaches stderr and only the answer reaches stdout. The Windows behaviour is still unconfirmed until CI runs it.
- **Correction:** that was not the cause. With the timeout in place, CI showed the tool itself never exiting on Windows. The job loop's thread blocks reading the command pipe on stdin, a synchronous pipe serialises I/O, and the tool inherited that pipe as its stdin and blocked starting up. `oslib.stdin_from_devnull()` **new** moves the commands to a private fd and gives fd 0 (and the Win32 standard input handle) to the null device, so tools get an empty stdin. The oslib test now holds a thread blocked on the pipe while a tool runs and reads its stdin.
- `tests/unit/job_handlers.py` **new** (module-level handlers a process can import). `tests/unit/test_queue.py`: one worker running seven kinds of outcome; cancel, timeout and stop each killing the job and the tool it started (pids checked); 40 jobs in one process under 0.25 s a job, a printing handler leaving the protocol intact, and a cancel replacing the process; `max_jobs`; handlers that cannot be imported refused; the job loop run in-process for coverage, including a replaced attempt; rebuilt errors. The existing thread-worker test now passes `isolate=False`. `tests/unit/test_oslib.py`: closing the lifeline kills the child and its tool.
- README (oslib row, migration note, the queue section), AGENTS.md layout, CHANGELOG.

**Queue and `Detached` fixes from the review of PR #25 (branch `claude/project-thread-aefumh`)**

The Codex review of PR #25 found four real races; each fix has a test that fails without it.

- `src/strata_python/tasks/queue.py`: a `claim_token` column, new per claim; heartbeat, report, finish, fail and release update only the row with this attempt's token, so a worker whose job was recovered and claimed again writes nothing over the new attempt (and `on_fail` does not run for it), and its heartbeat tells it to stop. `claim` reads candidates `batch` (200) at a time and goes on past the batch, keyed on (priority, id), so jobs waiting for a held resource no longer hide the rest. On SQLite the claim starts with a write that changes nothing, which takes the database's write lock, so another process or `Queue` waits before reading which resources are held (the earlier entry's "two workers cannot start two jobs that share a resource" held only within one `Queue` on SQLite).
- `src/strata_python/tasks/status.py`: `StatusFile.locked()` (`<path>.lock`, `oslib.file_lock`); `write` and `update` hold it, and `Detached.start` holds it from before the child exists until its "running" is written, so a child that finishes at once is no longer written over and then read as died.
- `tests/unit/test_queue.py`: blocked jobs beyond a batch, a second `Queue` waiting on a claim in progress (both backends), a recovered attempt that cannot touch its replacement. `tests/unit/test_tasks.py`: a child that finishes at once, an update in another process waiting for the lock.

**A durable job queue: `strata_python.tasks.queue` (branch `claude/project-thread-aefumh`)**

The plan's last step before the later modules: one queue for the seven job systems. It follows the survey's design: listory's schema and claim loop on SQLAlchemy Core, the strata-models store's style (injectable clock, conditional-UPDATE claim, cursor paging, `recover`, `prune`, `step`), and `tasks.retry`. The first adopter the plan names is strata-scan, with listory replacing its own queue as the proof; neither has moved yet.

- `src/strata_python/tasks/queue.py` **new**: `jobs_table`, `Job`, `Queue`, `Worker`, `WorkerLost`, `JobCancelled`, `dedupe_key`. Times are float epochs in the table so both backends store them the same; `Task` turns them into aware datetimes. Claims hold a lock in the process and, on Postgres, `pg_advisory_xact_lock`, so two workers cannot start two jobs that share a resource. Cancel and timeout are cooperative (`job.stopping`): killing a thread is not possible, and work that must be killable is a `Detached` process. Subprocess isolation per job, which listory has, is not here yet.
- The method that lists jobs is `page`, not `list`: inside the class `list` would shadow the builtin in its own annotations (ty refuses `list[str]` there).
- `tests/unit/test_queue.py` **new**: every case on a SQLite file and on the throwaway Postgres: paging, priority and delay, dedupe, resources, backoff then failure with `on_fail`, `RetryLater` and progress resetting the count, cancel (queued, running, raising), recovery of a dead pid and of a stale heartbeat (another host's job only when stale), prune, and real worker threads with a timeout and a shutdown that releases its job.
- `README.md` (module table, step 6b), `CHANGELOG.md`.


**Contracts, a service client base, web extras and the task primitives (branch `claude/project-thread-aefumh`)**

The owner asked for the rest of the library work in the move-out plan while the apps move onto 0.2.x. These are its steps 3 to 5 (web extras, contracts and `ServiceClient`, task primitives), designed from the survey's notes on each app's copy. The models client stays standard library only and keeps its own calls (decided earlier today); only its `Unavailable` now subclasses the shared one, so `add_error_handlers` answers it as 503.

- `src/strata_python/contracts.py` **new**: `Health`, `SystemInfo`, `Folder`, `ServiceStatus`, `ErrorBody`, `Task`, `TaskState`, `FINISHED`, `Progress`, `Page[T]` (written with `Generic[T]`, since 3.11 is supported), `FileRef`, `Judgment`, `utc`.
- `src/strata_python/client.py` **new**: `ServiceClient`, `Rejected`, `Unavailable`, `env_url`. Only idempotent methods retry, because a retried POST can submit a job twice.
- `src/strata_python/web.py`: `add_error_handlers` and `DEFAULT_ERRORS`, `add_system`, `source_commit`, `base_app(commit=)`, and the settings routes declare `Settings.model()` as their response. The PUT body stays an untyped dict on purpose: a typed body would answer an unknown key with 422 instead of the 400 apps and their tests expect.
- `src/strata_python/settings.py`: `Settings.model()` (pydantic imported inside it, so the CLI's settings reads stay light).
- `src/strata_python/tasks/` **new**: `retry.py` (after strata-360's `pipeline/retry.py` as the survey describes it: programming errors fail at once, progress resets the count, `RetryLater` names its pause), `progress.py`, `flight.py` (`SingleFlight`, `Flight`, `Conflict`), `status.py` (`StatusFile`, `Detached`, `write_json_atomic`; `Detached` reaps its own exited child, since a zombie still passes `pid_alive`), `ticker.py`, `__init__.py`.
- `src/strata_python/oslib.py`: `detached_kwargs`, `load_average`. listory's process-group supervisor is not here yet: its code was not read in this pass.
- `src/strata_python/clients/models.py`: `Unavailable` subclasses `client.Unavailable`.
- `tests/unit/test_contracts.py`, `tests/unit/test_client.py`, `tests/unit/test_tasks.py` **new**; `tests/unit/test_web.py` (error bodies, `/api/system` with a real service up, one down and one not ok, `source_commit` on a made-up checkout and worktree, the settings schema in OpenAPI), `tests/unit/test_oslib.py` (`detached_kwargs` and `load_average` checked on each platform: a new session on POSIX, a detached child that still runs and no load average on Windows, which the first CI run caught). All over real HTTP, real threads, real files and real child processes.
- `README.md` (module table, step 4, step 6, new step 6b), `AGENTS.md` (layout), `src/strata_python/__init__.py`, `CHANGELOG.md`.


**A stand-in strata-models for the apps' tests (branch `claude/project-thread-aefumh`)**

The move-out plan's next step for the models client: every app that calls strata-models would otherwise write its own fake service or mock the client. The stand-in that tested the client here becomes public, so apps test their own calls against the same service steps over real HTTP.

- `src/strata_python/testing.py`: `FakeModels` (FastAPI, imported inside the constructor so importing the fakes stays light) with the job, lease, heartbeat, release, registry and health endpoints, scripted results and failures, `busy`, `refuse` and `down`; `MODELS_RESULTS`, the example replies that were in the test, with output paths under `/out/` (ruff's S108 refuses `/tmp` in `src`).
- `src/strata_python/pytest_plugin.py`: the `fake_models` fixture (served by `live_server`, `STRATA_MODELS_URL` set).
- `tests/unit/test_clients_models.py`: uses the fixture instead of its own `Service` class. `tests/unit/test_testing.py`: scripted results, a failure for one role, a missing job and lease, an unknown role, an outage, `running_polls=0`.
- `README.md` (module table, step 5b, fixture table), `CHANGELOG.md`.


**Pillow 13 as the `[pdf]` extra's floor (branch `claude/project-thread-aefumh`)**

The audit job failed on main after `strata_python.pages` landed: the lock held Pillow 12.3.0, which has eight advisories fixed in 13.0.0. Dependabot's PR #23 raised the cap and the lock; this raises the floor too, so an app that installs `[pdf]` cannot resolve to a vulnerable Pillow either.

- `pyproject.toml`: `pillow>=13,<14`. `uv.lock`.
- `CHANGELOG.md`.


**The strata-models client moves in as `strata_python.clients.models` (issue #18; branch `claude/project-thread-vzy9v6`)**

Apps installed strata-models' client from a path or a git URL into their own venvs. The library rules say a strata service's client belongs here. The owner chose standard library and dataclasses for it, with no pydantic and no `[models]` extra, because the client is called from code and does not validate requests. That replaces the morning's note about `strata_python.services.models` on pydantic.

- `src/strata_python/clients/__init__.py`, `src/strata_python/clients/models.py` **new**: the client's code as it is in strata-models' `client/` (same names, defaults, long-poll and lease steps), fully annotated, with typed result shapes for the roles apps call today: `ocr`, `transcribe`, `faces` and `speak`, read from the service's runtimes (`runtimes/tesseract.py`, `workers/whisper.py`, `runtimes/faces.py`, `workers/tts.py`). The shortcuts still return the JSON, so a move is one import line, and each shape keeps the whole reply in `raw`. The issue also named `image-describe`, `font-match` and `page-build`, but the service has no `image-describe` role (that is `vision-language`) and the other two do not exist yet, so they are left until it serves them.
- `tests/unit/test_clients_models.py` **new**: a stand-in service in FastAPI over real HTTP (`live_app`), covering the shortcuts' requests, the typed shapes, a failed job, a refused request, a 503, no service, a wait that times out, a lease with heartbeats and release, a queued lease withdrawn after its timeout, and `gpu_lease` with no service.
- `README.md` (module table, step 5b), `AGENTS.md` (layout), `CHANGELOG.md`.
- Every role the service runs, as the owner asked after the first version: the roles in `models.toml` whose runtime is in `runtimes.RUNTIMES` (16 of 22), with params and result shapes from each runtime's docstring (`runtimes/llama.py` and `runtimes/cloud.py` for `ask`, `sdcpp.py`, `clip.py`, `facekind.py`, `workers/audio.py`, `workers/audio_quality.py`, `workers/video.py`). The other six (sound-events, speaker-embedding, detect-people, upscale, denoise, nsfw) have models listed but no runtime (`transformers`, `speechbrain`, `ultralytics`, `spandrel`, `nudenet` are not in `RUNTIMES`), so they are left out until the service serves them. A test keeps `ROLES` and the stand-in's results the same set.
- Left for strata-models: test the client against its real API in its integration suite, then delete `client/`.


**Settings: typed values, lists and a pluggable store (issues #10, #16; branch `claude/project-thread-vzy9v6`)**

strata-stills could not adopt `Settings` because two of its settings are lists, and strata-models because its settings move into a database table and it has numbers, ranges and dates. Both kept a copy of `settings.py`. Typed int, float and bool settings were left as normalisers plus getters, not new kinds. The values stay canonical strings, so the file is still hand-editable and every existing app reads the same. Only lists needed a new kind.

- `src/strata_python/settings.py`: `number_between`, `whole_between`, `iso_date`, `boolean`; `get_int`, `get_float`, `get_bool`, `get_list` and `value`; `ListSetting`; `SettingsStore` (a protocol: `load`, `update`), `JsonFileStore`, which is the old file code moved as it was, lock and atomic replace included, and `Settings(store=)`, `Settings.file` and `bind(store, import_file=True)`, which copies the file's valid values in once and leaves a marker row. Each kind parses through one `parse` method, so the environment, the store and `save` agree on what a value is.
- `src/strata_python/db/settings.py` **new**: `settings_table(metadata)` (key, value as JSON text, the same on both backends) and `TableStore`, an upsert per key in one transaction so concurrent saves of different keys keep both.
- `src/strata_python/web.py`: the settings routes carry lists.
- `tests/unit/test_settings.py`: each normaliser and getter, lists from the file, the environment and `save`, a hand-edited list file, `bind` copying once and not again. `tests/unit/test_db.py`: the table store on SQLite and Postgres with concurrent saves. `tests/unit/test_web.py`: lists over real HTTP. `tests/unit/test_cli.py`: `set` on a list.
- `README.md` (module table, step 3), `AGENTS.md` (layout), `CHANGELOG.md`.


**Doctor checks and health fields an app can add (issues #15, #17; branch `claude/project-thread-vzy9v6`)**

strata-stills and strata-models each kept their own `doctor`, and strata-models its own `/api/health`, because the shared ones could not be extended. The two issues asked for the same doctor hook in two shapes (`(ok | None, line)` and a four-word status); this takes the four-word one, which says more, with `optional=` for the "not available, not a failure" case.

- `src/strata_python/cli.py`: `Module`, `Check`, `Status`, `program()` and `doctor()`; `add_doctor` takes `checks` and `hint`. Rows keep the existing columns (a failing row is upper case, as `MISSING` was), and a check that raises is a `broken` row rather than a crashed doctor. Shared GPU checks (torch present, a device, a kernel runs) are left for when an app moves its doctor here and shows the exact checks it needs.
- `src/strata_python/web.py`: `base_app(health=...)`, merged after `ok` and `version`, called per request.
- `tests/unit/test_cli.py`, `tests/unit/test_web.py`: labels, optional modules, each status, a crashing check, a missing program with its hint, `add_doctor` passing them through; health fields over real HTTP, including `ok` turned false.
- `README.md` (module table, steps 4 and 5), `CHANGELOG.md`.


**Models: declare the base class, since ty cannot subclass `make_base()` (issue #20; branch `claude/project-thread-vzy9v6`)**

strata-stills found that ty reports `unsupported-base` on `class Photo(Base)` when `Base = make_base()`, and the gate fails on ty's warnings. Reproduced with this repo's ty: a value typed `type[DataclassBase]` has no MRO ty can know. pyright accepts it, which is why PR #7's checks passed.

- Considered a shared base class to subclass instead (the issue's second option): it cannot work, because SQLAlchemy gives a registry and MetaData only to a *direct* subclass of DeclarativeBase, so every app's tables would share one MetaData. So the docs show the two-line class with `NAMING_CONVENTION` (the issue's first option) and `make_base()` stays for run-time use.
- `src/strata_python/db/models.py`, `src/strata_python/db/__init__.py`: docstrings show the class and say why.
- `tests/unit/test_db.py`: ty and pyright run on a models file written the documented way; both pass it, and both fail a misspelt constructor argument, so the check sees through the base.
- `README.md` (module table, step 8), `CHANGELOG.md`.


**`oslib.lower_priority(io=True)` (issue #12; branch `claude/project-thread-vzy9v6`)**

Three strata-stills scripts each carry `os.nice(15)` plus `ionice -c3 -p <pid>`; it moved the CPU half to `lower_priority` and kept the I/O half, which belongs here.

- `src/strata_python/oslib.py`: `io=True` calls `ioprio_set` (idle class) through `ctypes` on the Linux architectures in a small syscall table, falling back to `ionice` elsewhere or when refused; `PROCESS_MODE_BACKGROUND_BEGIN` on Windows (this process only: Windows does not pass background mode on); `setiopolicy_np` throttling on macOS, excluded from coverage since no CI leg counts it. All best effort, as the CPU part was.
- `tests/unit/test_oslib.py`: each path aimed at a child process (the internal helper takes a pid, so the test process keeps its own priority) and read back with `ionice`, the syscall path with `ionice` hidden so a fallback cannot pass for it; and the public call in a child, whose own child inherits the class. They failed before the change.
- `README.md` (step for `oslib`), `CHANGELOG.md`.


**Release workflow: check the token before pushing anything (issue #8; branch `claude/project-thread-vzy9v6`)**

The release after #7 pushed its bump branch and then failed at the first `gh` call with "invalid header field value for Authorization", most likely a trailing newline in the pasted `RELEASE_TOKEN` (git base64-encodes it, `gh` sends it raw). The secret was re-saved and 0.2.1 is on PyPI; this makes a bad token fail first, with a message saying what to fix.

- `.github/workflows/release.yml`: a first step that fails when the secret is empty or holds whitespace, then reads the repository with it. It does not trim the token, as the issue offered: the checkout and release actions take the secret as it is, so a trimmed copy would only move the failure later.


**`strata-public-check`: versions are not addresses, and a way to silence what is left (issue #13; branch `claude/project-thread-vzy9v6`)**

An app with a web front end got 28 findings, most of them npm versions (`10.0.0`, `10.4.2`) matched as private IPv4 addresses, because the pattern took two or three parts after the prefix. It also found real home-folder paths in two of that app's files, so the check is worth having there once it is quiet.

- `src/strata_python/public_check.py`: the address pattern takes exactly four parts and not inside a longer run of digits and dots; `exclude` globs from `[tool.strata-public-check]` in ./pyproject.toml and `--exclude`, matched against a path or its end (an sdist's member path carries the sdist's folder); `strata-public-check: ignore` on a line skips the built-in patterns there. Both deliberately leave the owner's `STRATA_PUBLIC_DENY` patterns alone, so an excluded file is still checked against them (a review finding on the first version, which skipped it whole): they live in a secret, and an exception for one would have to be written in the public repo.
- `tests/unit/test_public_check.py`: versions and longer dotted numbers, an address before a full stop, the ignore marker (and that it does not cover deny patterns), excludes from pyproject.toml, the command line and inside an sdist.
- `README.md` (the module table), `CHANGELOG.md`.


**The db pytest plugin switches on only for apps that use it, and its `--pg` no longer clashes (issues #11, #19; branch `claude/project-thread-vzy9v6`)**

Two apps reported that with 0.2.1 installed pytest would not start when the old database package was installed too: both plugins add `--pg`, and a second `addoption` for a name raises. The plugin also switched its guard on whenever SQLAlchemy and Alembic were importable, which refuses the old package's throwaway databases in the same run. So an app could not take 0.2.x first and move its database later, the order README step 8 suggests.

- `src/strata_python/db/pytest_plugin.py`: "on" now means the extra is installed and the project asks (`[tool.strata-db]` from the rootdir up, or the new `strata_db` ini option, which wins either way). The guard starts in `pytest_load_initial_conftests` (still before conftest.py and the app's modules; `pytest_configure` when the plugin is loaded from a conftest.py, as here) instead of at import. `pytest_addoption` adds only names of our own (`--strata-pg`, the ini option); `--pg` is added once on, after every entry-point plugin has added its options, and a `ValueError` there means another plugin owns `--pg`, whose value `db_backend` reads. The state is in `config.stash`, since pytester runs nested sessions in one process. A fixture used while the plugin is off fails saying what turns it on, rather than running unguarded.
- `src/strata_python/db/project.py`: `find_table()`, the standard-library half of `Project.load`, so the plugin can ask without SQLAlchemy.
- `pyproject.toml`: `strata_db = true` for this repo's own tests.
- `tests/unit/test_db.py`: a stand-in plugin that adds `--pg` first; `--pg` and `--strata-pg` offered once on; the plugin off (guard not started, drivers not wrapped, `--pg` left to the other plugin, fixtures failing with the reason) with no table and with `strata_db = false`, in a subprocess since the guard is per process. All four failed before the change.
- `README.md` (step 8, tests), `AGENTS.md` (the db plugin rule), `CHANGELOG.md`.

**Scanned pages drawn as PDFs: `strata_python.pages` (branch `claude/project-thread-dvu0cz`, issue #9)**

The owner wants evals of how close a rebuilt PDF of a scanned book page gets to the cleaned scan (layout, figures, typefaces), with strata-models owning the models and the scoring, and the rendering here so the apps that print rebuilt books (strata-scan first) draw with the code that was scored.

- `src/strata_python/pages/model.py` **new**: the description, plain dataclasses with no third-party import so an app can build and send one without the extra. Boxes are `(x, y, w, h)` in scan pixels like Tesseract's; styles, roles, alignments and figure kinds are closed sets checked on construction (`PageError`); `to_dict` leaves defaults out. `Span` carries a font matcher's per-word fit (`x`, `baseline_y`, `size_pt`, `tracking_em`, `hscale`, `stroke_em`), the shape agreed with the strata-models font-match role.
- `src/strata_python/pages/render.py` **new**: ReportLab writes (BSD), pdfium reads back (BSD/Apache); PyMuPDF was ruled out for its AGPL licence. One text object a run, because ReportLab's text cursor ignores tracking and horizontal scale, so positions are worked out here. A line is fitted to its box by glyph spacing only, at most 0.1 em a glyph, so a near face lands where the print was without stretching glyphs; placed words are never refitted. Small capitals are synthesised at 0.78 unless the face is a small-caps cut; extra weight is a stroke round the glyphs (render mode 2). `invariant=1` makes the bytes depend only on the input. Faces are registered once a process under a name from their path, because ReportLab's font registry is global. Both libraries are untyped, so they are reached through `Any`; this module's own signatures are complete (pyright strict, ty).
- `tests/unit/test_pages.py` **new**: real renders read back by pdfium (no mocks): ink inside the line box, fitting within its limit, alignment, size, baseline, tracking, scale, weight, placed words, small capitals, an embedded TrueType face (ReportLab's own Vera), figures, several pages, the text read back, and the description's JSON round trip and refusals.
- `pyproject.toml`: the `pdf` extra, in this repo's dev group so its tests run. `README.md`, `AGENTS.md`: module table and layout.

**The shared database code moves in as `strata_python.db` (branch `claude/project-thread-t4kvbv`)**

The owner asked whether the Python client in the database repo should move here, since the apps pull it from that repo by git commit, and agreed it was worth doing for the SQLite test databases as well. The inventory found eight apps on it at five different commits (four of them from before scratch databases moved off the live cluster), the names carrying a machine's name throughout (package, environment variables, database prefixes, the advisory-lock key, the pyproject table), untyped code, f-string SQL, and a test server that only ran on POSIX. The owner chose `STRATA_DB_*` and `[tool.strata-db]` as the new names.

- `src/strata_python/db/` **new**: `config`, `guard`, `engine`, `models`, `project`, `migrations`, `scratch`, `testserver`, `testing`, `cli`, `pytest_plugin`, `_alembic/env.py` and the revision template, ported and typed (pyright strict, ty). Behaviour is the same except for what follows.
- Names: `STRATA_DB_*` variables, `[tool.strata-db]`, `strata_db_*` throwaway databases, `strata-db-pg-*` server folders, the `strata_db` lock namespace, the `strata-db` command. **Correction to the plan posted to the owner:** it said the old names would keep working here. They cannot: they contain the machine's name, which rule 4 keeps out of this public repo. Apps rename when they move instead (README step 8), and the old package stays where it is for apps that have not moved.
- The shared database has no default name (it was the machine's name). `STRATA_DB_DATABASE` names it, `DatabaseNotConfigured` says what to set, and `new-app` takes `--database` or the variable. `refuse_real_server` checks only when a name is set; the guard keeps tests on throwaway names either way.
- Identifiers in DDL (schemas, roles, databases) go through the dialect's `quote_identifier`, not hand-written quotes.
- `testserver`: binaries also from `PGBIN` and the Windows install folder; on Windows the server listens on loopback on a free port (no Unix socket); the watchdog is a Python process using `oslib.pid_alive` instead of `sh` and `kill -0`, so it works on both.
- `pytest_plugin`: a second entry point (`strata_python_db`). It is registered with every install and imports SQLAlchemy only inside fixtures; the guard is switched on only when SQLAlchemy and Alembic are installed. `strata_python/db/__init__.py` loads its names on first use, so importing the guard needs nothing else.
- `make_base()` is typed as returning a dataclass declarative base (a `TYPE_CHECKING`-only class), so an app's `Note(text=...)` is checked against its annotations.
- Review findings fixed: a failed SQLite migration kept the tables it had created, since pysqlite begins a transaction only before DML (true of the old package too; `_run` now issues `BEGIN`); `new-app` run by a CREATEROLE login that is not superuser could not create the schema it owns, since that login gets only ADMIN on the role (it now grants itself membership). Both have a test that failed first. A third finding, that the plugin imports psycopg as it loads, is the guard working as designed: AGENTS.md now says so instead of claiming the plugin imports nothing.
- Left for later: strata-models' store helpers (`connect(migrate=...)`, `StaleDatabase`, `revisions`, `fast_commits`), which come with the strata-models client; the database repo's `app-db.yml` and docs, which belong to that repo.
- `tests/unit/test_db.py` **new** (the old suite, in-process with `run_cli`, plus the guard outside tests, async and psycopg2 connections, the fixtures on SQLite in this run and on Postgres through `pytester` three ways), `tests/integration/test_db_cli.py` **new** (the flows that rewrite models between steps, as `python -m strata_python.db`). The Postgres tests no longer skip silently: CI sets `STRATA_TEST_PG=1` on Linux and Windows, where a missing server fails them; they skip on macOS, which has no server binaries, and say why.
- `pyproject.toml`: the `db` extra (in this repo's dev group so its tests run), the `strata-db` script, the second plugin entry point (disabled in addopts like the first), `S608` allowed in tests (SQL naming generated test schemas), `__main__.py` omitted from coverage. `tests/conftest.py` loads both plugins.
- `.github/workflows/ci.yml`: PostgreSQL server binaries on Linux, `STRATA_TEST_PG`.
- `README.md` (step 8 and the module table), `CHANGELOG.md`, `AGENTS.md` (layout, plugins).

**A shared testing module and an app-facing changelog (branch `claude/project-thread-t4kvbv`)**

The owner asked for a test module so every app uses the same testing code, and for a changelog apps can read to see what each release adds. The survey found `tests/utils/fakes.py` in seven apps in five versions whose behaviour is the same (only docstrings, formatting and one app's torch mocks differ), the same three fixtures in every root conftest, the same integration auto-marker, and `cli`/`cli_subprocess` fixtures that differ only in a docstring.

- `src/strata_python/testing.py` **new**: the fakes, typed, with three fixes over the copies: `FakePopen.fresh()` gives each test its own `instances` (the copies shared a class list that each fixture reset); `FakeRun.check_output` raises on a non-zero `.code` like the real one; `FakeUrlopen.calls` holds `Call` objects that keep `call["url"]` working. `run_cli` and `run_module` replace the integration conftests' `cli` and `cli_subprocess`, with the app's `main` and module passed in. Torch and transformers mocks stay in the one app that uses them.
- Review findings fixed: `FakeResponse.read(n)` now consumes its body, so a chunked read loop reaches EOF (the copies returned the first chunk forever); the integration marker looks at the path relative to the pytest root, so a checkout under a folder called `integration` is not all marked.
- `src/strata_python/pytest_plugin.py`: `fake_urlopen`, `fake_popen`, `fake_run`, `no_sleep` fixtures; `strata_env` ini option (KEY=VALUE, `{env}` for the isolated dir), which covers what the apps' own `isolated_env` copies added; the `integration` marker registered and added under `tests/integration` (`strata_auto_integration`).
- `tests/unit/test_testing.py` **new**, `tests/unit/test_plugin.py`: the fakes through real `urllib` and `subprocess` calls; the runners against a real module; the new ini options in a child pytest.
- `CHANGELOG.md` **new** (app-facing, by version, `Unreleased` first) and `DEVLOG.md` (this file, the old `CHANGELOG.md` renamed): apps had only a dated development log to read. `release.yml` turns `## Unreleased` into the version heading in its bump PR and uses that section as the GitHub release notes; the sdist ships `CHANGELOG.md`.
- `pyproject.toml`: a `dev` extra with the tools and pytest plugins (this repo's own dev group is now `strata-python[dev]`, so it tests the same set the apps get); caps on the runtime dependencies. The owner asked whether the library could hold every app's dependencies so dependabot stops raising a PR per package per app: the shared ones live here now, but each app's `uv.lock` still needs its own bumps, so the README gives apps a dependabot config that groups them into one weekly PR. Exact pins (`==`) were rejected: every app would move in lockstep and one app's need would block the rest.
- `README.md`: rewritten as the guide to moving an app onto the library (asked for by the owner): dependency, gate, settings, server, CLI, oslib, tests, a done-when check and how to keep current, each step saying what the app deletes.
- `AGENTS.md`: the two logs, the testing module, and that additive releases are patches while 0.x (a "feat" commit would release 0.3.0, which apps capped at `<0.3` do not get).

**Publish to PyPI, licence, and an opinionated scope (branch `claude/project-thread-t4kvbv`)**

A survey of the strata apps found none pinning a tag (none exists; they track main at six different commits), and the owner asked to publish to PyPI and to make the library opinionated for the strata apps, with nothing personal or machine-specific in it since the repo is public. A PyPI upload is permanent, so the clean-up and a check come before the first release.

- `LICENSE` **new**: MIT, as the npm libraries use. The repo had no licence, so it was all rights reserved.
- `pyproject.toml`: version 0.2.0 (not 0.1.0, so the first release cannot be confused with the untagged commits apps use today); `license`, `license-files`, `authors` (a handle, no email), `urls`, `classifiers`; `hatchling>=1.27` for SPDX licences; an sdist `include` list, because Hatch put every tracked file (agent notes, CI, `uv.lock`) in it; the `strata-public-check` script.
- `src/strata_python/public_check.py` **new**, `tests/unit/test_public_check.py` **new**: `strata-public-check` scans folders, sdists and wheels for email addresses (noreply addresses allowed), private IPv4 addresses, home-folder paths (placeholder users allowed) and the owner's own regexes from `STRATA_PUBLIC_DENY`. Those come from a secret so the names never enter the repo, and their matches are printed as "(hidden)" because CI logs are public.
- `.github/workflows/release.yml` **new**: leaflet-node's release flow (bump PR, merge, tag, GitHub release) with `uv version` in place of `npm version`. With no tag yet the first release is exactly the version in `pyproject.toml`; dependabot's `update-type: version-update:semver-major` trailers are ignored when choosing the bump, since `\bmajor\b` matches them (leaflet-node's copy has the same problem).
- `.github/workflows/pypi-publish.yml` **new**: on a published release (or by hand for a tag), checks the tag matches the version, runs the gate and integration tests, builds, runs `strata-public-check` on the sdist and wheel, and uploads with PyPI trusted publishing.
- `.github/workflows/ci.yml`: runs `strata-public-check` on the tree and a fresh build.
- `AGENTS.md`: "Generic or not here" becomes "Opinionated, for the strata apps" (strata service contracts and clients belong here; naming an app is fine, a person or machine is not); rule 4 widened to names, emails and port maps, enforced by the check; apps depend on a version range; the release flow; layout.
- `README.md`: install from PyPI with a version range (it told apps to pin tag `v0.1.0`, which never existed); a git `rev` only to try an unreleased commit; `strata-public-check`; releases.
- `src/strata_python/__init__.py`: neutral module docstring (it named the owner); lists `public_check`.
- `CHANGELOG.md`: the 2026-11-09 entry no longer names the owner (correction for rule 4, not a change of fact).

## 2026-11-09

**`Settings(prefix=...)` (branch `claude/project-thread-iw7199`)**
An app that moves onto the library may already run as a service with short environment variables (`MA_*`); the default prefix (`MY_APP_`) would silently ignore them.

- `src/strata_python/settings.py`: optional keyword `prefix` names the environment variables; default unchanged. `tests/unit/test_settings.py`: test for it.

**Create the library (branch `claude/project-thread-iw7199`)**

The owner asked for a `strata-python` project holding the server code the template and the strata apps were duplicating (six drifted copies of `oslib.py`, five of `settings.py`, copies of the server skeleton, CLI commands, hermetic test fixtures and `scripts/check.py`). This is its first version, built from the template's typed modules and made generic. The apps and the template have not been moved onto it yet.

- `src/strata_python/oslib.py` **new**: from the template; `cli_command(module)` is now generic and no longer edits `PYTHONPATH`/`PYTHONWARNINGS` in the environment (the template's did, and assumed its own source layout).
- `src/strata_python/settings.py` **new**: `Settings`/`Setting` replace the per-app `settings.py` (fixed keys, `APP_*` variables, hand-written getters). Validation lives in the setting; a bad stored value falls back to the default instead of crashing. `save` holds a thread lock and a file lock around the whole read-merge-write and writes through a unique temp file (found in review: concurrent PUTs lost updates or hit a missing temp file), and an empty string is a value, not "unset".
- `src/strata_python/web.py` **new**: `with_base`, `static_file`, health and settings routes, `add_web` and `serve`, from the template's `server/app.py`. The settings routes are generic (`PUT /api/settings` takes any declared key; unknown key or invalid value is a 400).
- `src/strata_python/cli.py` **new**: `doctor`, `set` and `serve` subcommands.
- `src/strata_python/http_server.py`, `live.py`, `pytest_plugin.py` **new**: the scripted loopback HTTP server, a real uvicorn-on-loopback helper, and the pytest plugin (hermetic environment, no-network guard, `http_server` and `live_app` fixtures). The template's `fake_urlopen`, `fake_popen` and `fake_run` fixtures are deliberately **not** carried over (see AGENTS.md, Testing policy).
- `src/strata_python/check.py` **new**: `strata-check`, the template's `scripts/check.py` with configurable paths. `--fix` applies safe fixes only.
- `pyproject.toml`, `uv.lock`, `scripts/check`, `.github/workflows/ci.yml`, `.github/dependabot.yml`, `AGENTS.md`, `CLAUDE.md`, `README.md` **new**: uv, ruff + `ruff format` at 120, pyright strict and ty, CI on Linux (Python 3.11-3.13), macOS and Windows.
- CI gates the coverage floor on Linux only: oslib has a branch per platform, so each other OS covers a different half of it.
- Tests: 59 unit tests (96.6% coverage; Windows-only branches excluded, and `kill_tree`/`file_lock`/`lower_priority` are exercised with real processes) and 5 integration tests (the gate on a tiny project, `serve` in a separate process).
