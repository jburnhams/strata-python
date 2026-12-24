# Repository Guidelines

This file is for people and coding agents (`CLAUDE.md` imports it).

## What this is

The shared Python server code for the strata apps: the modules every app copied from [python-app-template](https://github.com/jburnhams/python-app-template) (`oslib`, `settings`, the server skeleton, the CLI commands, the hermetic test fixtures and the `scripts/check` gate), and the components, data shapes and service clients those apps have in common. Apps depend on it from PyPI with a version range (see the README). The repo is public and every release is uploaded to PyPI, where an upload is permanent.

## Rules for every change

1. **Run `scripts/check` before every commit** (`--fast` skips the tests, `--fix` applies safe ruff fixes), and `uv run pytest tests/integration`. CI runs the same. Never skip, disable or quarantine a test or a check to get green. Never use `ruff --unsafe-fixes`: it rewrites code in ways only tests can catch.
2. **Changelog, development log and docs in the same commit**: `CHANGELOG.md` is for the apps: a line under `## Unreleased` in `### Added`, `### Changed`, `### Fixed` or `### Breaking` for anything an app can see, written as what an app can now do or must do (a breaking line ends with the one-line migration); the release workflow turns `Unreleased` into the version heading and uses that section as the GitHub release notes. `DEVLOG.md` is for us: newest day first; a bold one-line title, what was asked, then bullets naming each file touched and what changed; **new** for new files; call out corrections to earlier claims. Update the README and this file where they stop being true.
3. **Write the why**: dense code with comments that say why, not what. Link instead of repeating.
4. **No secrets, no personal or machine-specific details**: people's names, email addresses, hostnames, addresses, user names, local paths, port maps and the owner's infrastructure never appear here, in code, docs, tests or the changelog (examples use placeholders such as `/home/ada/...`, `myapp`). Ports, URLs and service locations come from settings or the environment. `strata-public-check` enforces what it can in CI and before every upload; the owner's own names are in the `STRATA_PUBLIC_DENY` secret, never in the repo.
5. **Types are not optional**: everything in `src/` passes `pyright` (strict) and `ty`, is fully annotated and ships `py.typed`. Style is `ruff format`, line length 120.
6. **Tests come with the change**, and follow the policy below.
7. **Say what you ran**: list the commands and their results; name what you could not run.

## Library rules

- **Opinionated, for the strata apps.** This is not a general-purpose library: it is built for the strata apps and should cater for them directly. A module belongs here when two or more apps need the same thing, or when it is a strata service's contract and client (the shapes a service's endpoints return and the typed client every app gets for free). Each app should be a thin layer of plumbing and business logic over what lives here. Naming a strata app or service is fine; naming a machine or a person is not (rule 4). Behaviour that differs per app is still passed in (a `Settings` declaration, an import list, a `run` callback), never configured by editing this package.
- **Backward compatibility matters**: apps depend on a version range (`strata-python>=0.2,<0.3`) and upgrade deliberately. Breaking a public name, a function signature or a fixture needs a major (or, while 0.x, a minor) version bump, a `### Breaking` line in CHANGELOG.md that ends with the migration in one sentence. The version lives only in `pyproject.toml`.
- **Windows is supported**: OS differences live in `oslib`; do not import `fcntl` or call `os.kill(pid, 0)` elsewhere. Windows-only branches (`if WIN:`) are excluded from the coverage number but run on the Windows CI leg.
- **The pytest plugin changes every app's tests**: its autouse fixtures must stay cheap and safe to have installed (`isolated_env` only touches the app prefix when `strata_env_prefix` is set). This repo loads both plugins from `tests/conftest.py` and disables their entry points (`-p no:strata_python -p no:strata_python_db`) so coverage sees their lines. The db plugin is registered in every app: until the app asks for it (the db extra and `[tool.strata-db]`, or `strata_db = true`) it must import nothing beyond the standard library and pytest and add no option another plugin may also add (`--pg` is added only once it is on). Once on, it imports the installed Postgres drivers in `pytest_load_initial_conftests`, on purpose: the guard has to wrap them before conftest.py and the app's modules can open a connection, so it cannot wait for a fixture. This repo sets `strata_db = true`, since it has no `[tool.strata-db]` of its own. SQLAlchemy and Alembic still load only when a fixture runs.

## Dependencies: stay current

**Updating needs no permission: stay current, major versions included.** A third-party release must be 48 hours old before we take it, in case it was hijacked; our own packages are exempt. `[tool.uv]` `exclude-newer`, `.npmrc` `min-release-age` and the Dependabot `cooldown` enforce this where the repo has them. Override it only with the owner's permission, per package, with a comment saying why (`exclude-newer-package` in `pyproject.toml`; `min-release-age-exclude[]` in `.npmrc`; and `cooldown.exclude` in `.github/dependabot.yml`, or Dependabot keeps holding it). Dependabot security updates skip the cooldown, and one can fail on a fix younger than 48 hours: that needs the same override.

## Testing policy

Prefer real code over mocks. A test that runs the real thing finds the bugs that matter; a mock only proves the code agrees with the test.

- Real databases: SQLite files and a throwaway Postgres (the private test server; CI sets `STRATA_TEST_PG=1` so a missing server fails instead of skipping).
- Real HTTP requests against real servers (`live_app`, `http_server`), real subprocesses (`kill_tree`, `file_lock` across processes, `serve`, the `strata-check` gate on a tiny project), real files in `tmp_path`.
- Mocks only for a true external, in quick unit tests, and never for this package's own modules. The apps' fakes for those edges (`strata_python.testing`, exposed as the plugin's `fake_*` fixtures) live here so every app uses the same ones; they are tested here against real `urllib` and `subprocess` calls. The one stdlib patch here is `importlib.metadata.version` (the uninstalled-source-tree fallback).
- No silent skips and no swallowed errors; `pytest.importorskip` is banned (ruff). A deliberate skip is a marker or `skipif` with a reason and an explicit switch; any new skip is mentioned in the PR.
- Unit tests (`tests/unit`, the coverage number, `fail_under` in `pyproject.toml`, only ratchets up) are fast; `tests/integration` runs processes end to end.

## Layout

```
src/strata_python/   oslib, settings, web, cli, contracts, client, files, links, keyset (cursor paging under any sort), tags (curated tag types and values: folding, aliases, colour slots, answer models), http, github, gitrepo, media, derive, arrange, exercises (answer checks for the exercise components), stories (read-aloud stories: checks, score, patch validation, best-of-N), render, hwenc, grade, effects (`vhs`, `focus`; schedule first, then filters and sound), mediatime, mix, loudness (ITU-R BS.1770 integrated LUFS measurement and normalization math), audio_align (the [audio] extra: GCC-PHAT, Chroma CENS, transcript bigrams, multi-point drift/speed sync), audio_split (the [audio] extra: critical-band Wiener reference bleed suppression and exact additive clean/bleed split), wav, wer, speech, images (the [images] extra), scan (the [vision] extra: streak detection/repair, scanned-photo cropping, rotated-pass pairing and artifact-masked merge), film_looks (stdlib OKLab/OKLCh analytic film looks), tone (the [vision] extra: guided-filter tonal shaping, black-pinned shadows, skin guard, period-faithful enhancement and frequency-separated AI detail blending), stats, search (simulated annealing over combinations), montage (best N faces of a person over a date range, aligned), http_server, live, testing, pytest_plugin, check, public_check; py.typed
  tasks/             retry, progress, flight (SingleFlight), status (StatusFile, Detached), ticker; queue, child and web (the [db] extra: a job per process; add_jobs routes)
  workflow/          pipeline (stages, gates, keys, MemoryStore) and machine (StateMachine); store (the [db] extra: DbStore, enqueue, move); web (add_workflow routes)
  clients/           one typed, standard-library-only client per strata service: models (strata-models), faces (its face store), voices (its voice store), etch (strata-etch)
  db/                the [db] extra: config, guard, engine, models, project, migrations, scratch, settings, testserver, testing, web (FastAPI), writes (insert_once, lock_row), keyset (cursor paging under any sort, SQLAlchemy), vectors (Vector, nearest), cli, pytest_plugin, _alembic/
  readaloud          the header, sentences and codec a story and a lesson share (`ReadAloudText`, `Sentence`, `text_problems`, `decode`/`encode`/`type_schema`, pack file helpers and rules, the round kit `Item`/`Card`/`CannotBuild` and `cover`; stdlib only)
  lessonspec         a lesson spec read from a curriculum export (skill, passages with sources, misconceptions, limits by band); stdlib only
  lessons            the lesson model (`Lesson`, claims with sources, contrasts, examples), `problems`, `support`, `coverage`, pack files; stdlib only
  stories/           model (the story, its facts, events and questions, and the pack file; stdlib only); checks (scores, gate, patches, best_of_n); store (the [db] extra: StoryStore, candidates and append-only scores); structure (a describe-story reading held to the text: checks, round support, the reading as a `Story`; stdlib only); build (speak and transcribe a story: clips and word times, imported by name); web (the [db] extra: add_stories review routes); rounds (items derived from a story, the round matrix; stdlib only, imported by name)
  ink_recording      the raw pen recording strata-react makes (`strata.ink`: samples, undo, rubbing out), validated and replayed; stdlib and pydantic
  svg/               drawing (a picture as named shapes with ids, `text` labels, validated edits, `to_svg`; stdlib and pydantic), guard (safety check and complexity of an untrusted SVG; stdlib), render (the [svg] extra: resvg-py, no system fonts; imported by name)
  captures/          store (the [db] extra: CaptureStore, rated speech and ink, retention)
  recommend/         model, policy (the decision engine, stdlib only) and store (the [db] extra: DecisionLog, snapshots)
  templates/         model (RoundTemplate envelope, STATUSES including trial, BuiltClock/BuiltOption.clock, Generator protocol, GeneratorRegistry), overlay (TemplateOverlay, OverlayBinding, bind_overlay, affordance computation, overlay_manifest, verify_overlay), trial (pure WIP-capped, easiest-first canary policy: is_perfect_review, select_trial_slots, evaluate_trial_progress, initial_trial_meta), verify (six-layer programmatic verifier, VerificationReport, content_hash, strip_answer, overlay-aware checks), runtime (RuntimeTemplate, candidate_key/split_candidate_key, load_runtime_templates, expand_candidates, build_template_round, check_template_response, blind_built_round, built_round_to_key/api), api (DTOs, trial/rollback endpoints, verification_summary, TemplateService, TemplateConflictError, make_templates_router), export (export_release_bundle, import_release_bundle), store (the [db] extra: templates_tables, TemplateStore, overlay_tables, OverlayStore, trial/rollback lifecycle, release export), and etch (the [db] extra: reusable immutable Etch asset snapshots, full-region contexts and portable release import)
  maths/             product-neutral MEP maths exercise generators (57 `strata.maths.*@1` generators: ruler, draw_cut, arrange_pieces, chance_lists, own_sort, heard_count, mark_correct, basket_additions, number_crossword, round_route, product_puzzles, growing_pattern, combinations, mirror_fold, grid_work, number_pyramid, bar_model, fact_family, column_addition, missing_equation, comparison_signs, number_sequence, operation_chain, fraction_shading, number_grid, place_value, number_order, classification, branching_arrows, missing_digit, measurement_conversion, roman_numerals, factor_list, prime_list, shape_properties, fold_lines, pen_canvas, comparison_count, number_line_marking, equation_from_picture, position_ordinal, rubric_marker, inequality_set, pattern_continue, word_problem_story, measure_compare, manipulatives, arrow_diagram, rule_rewrite, calendar_days, shape_attributes, part_whole, sequence_rule, spoken_answer, game_engine, coin_model, path_count), pure Verdict checkers, `maths_feedback` (sentence, highlights and demonstration after a marked round), `all_generators()`, and `register_maths_generators()`
  geography, sound_desk  marks for the globe and sound mixer boards (stdlib only)
  science            circuit bench, food web, branching key and particle model: rules and marks (stdlib only)
  clock              a settable clock face judged on its final hands (stdlib and pydantic)
  scene, pen_canvas, equations, manipulatives, building, rubric, rubric_drawing, games/   pure engines behind the picture and open maths families (stdlib and pydantic)
  pages/             model (the page description, plain data) and render (the [pdf] extra: ReportLab writes, pdfium reads back)
tests/unit/          one test module per module; tests/conftest.py loads the plugin and holds the tiny_project fixture
tests/integration/   the gate on a tiny project; serve in a separate process
scripts/check        the gate (uv run --locked strata-check)
.github/workflows/   ci.yml; release.yml (bump PR, tag, GitHub release); pypi-publish.yml (check, build, public check, upload)
```

## Tooling (uv)

`uv sync` builds `.venv` from `uv.lock`; `uv add <pkg>` / `uv add --group dev <pkg>` change dependencies (commit `pyproject.toml` and `uv.lock` together). CI installs with `uv sync --locked`. Releases are automatic: after CI passes on main, `release.yml` opens and merges a version-bump PR (major for a commit saying major or breaking, minor for minor or feat, else patch; while 0.x, an additive change is a patch so apps on `>=0.N,<0.N+1` get it, so keep "feat" and "minor" out of its commit messages and PR title; mark a breaking change "minor", since "breaking" or "major" releases 1.0.0), tags it `vX.Y.Z` and creates the GitHub release, and `pypi-publish.yml` checks, builds, runs `strata-public-check` on the sdist and wheel, and uploads to PyPI with trusted publishing.

## Before you say it is done

`scripts/check` passes, the integration tests pass, the changelog has its entry, the docs match the code. Report the commands and their results.
