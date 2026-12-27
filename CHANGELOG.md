# Changelog

## [0.4.0] - 2026-12-27

### Security
- Everyone who had the link of a finished asset could also download the uploaded photo from `/storage`, because both addresses contain the same id. The photos also stayed on disk, although `/create` said that they are deleted. Each generation now works in a private folder that is never served and is deleted when the generation ends. If the server is killed first, the next start or generation deletes it, unless another generation is still running.
- From 0.2.0 on, `/storage/..%2fstats.db` returned the database with the visitor statistics. It lists the ids of the assets that people made or opened in the web app, so strangers could find the photos without a link. `/storage` now returns finished `.splattie` files only.
- `/generate` opened any picture on the server when it got its path, and `/storage` then served a copy of it. It now takes uploaded files only.

The [advisory](https://github.com/affromero/splattie/security/advisories/GHSA-p2gq-wh5x-mqx7) says how to test your copy and how to see whether somebody used these holes.

### Upgrading
- The generation pipelines last ran on a GPU on August 28, 2026, before many packages changed. If a generation fails after the update, please open an issue. Before you go back to your old version, read "If you cannot update" in the advisory.
- The `find` commands below delete every file in `data/uploads` and `data/generations` except the finished assets, also files that you put there yourself. Run them while no generation is running.

**With Docker**, in the root folder of the repository. If your compose files are still in this folder (versions before 0.3.1), read the next part first, because it changes these steps. The commands are for `deploy/docker-compose.gpu.yml`. If you use another compose file, name it in step 4 and write `deploy-backend-1` instead of `deploy-gpu-backend-1`.

1. If strangers could reach your backend, save its log, because Docker deletes it together with the old container. With the compose files, everyone in your network can reach the backend. So can the internet if the computer has a public address, as rented servers do, or if your router forwards port 8000.

   ```bash
   docker logs -t deploy-gpu-backend-1 > backend.log 2>&1
   ```

   If `backend.log` only says `No such container`, take the name from `docker ps -a`.
2. Get the new version:

   ```bash
   git checkout -- package-lock.json
   git fetch --tags
   git checkout v0.4.0
   git submodule update --init --recursive packages/splattie-widget backend/vendor/LAM backend/vendor/LHM backend/vendor/TRELLIS backend/vendor/TripoSplat backend/vendor/Puppeteer
   git describe --tags
   ```

   The first command undoes a change that `npm install` makes in older versions. The last one must print `v0.4.0`. If it prints an older version, you still have the old code, and `git checkout` names the files that stand in its way.

   If you changed a compose file, run `git stash` after the first command and `git stash pop` after the last one. If `git stash pop` reports a conflict, open the file. Between the marks, keep each setting once, with your own value, and keep the new line `NEXT_PUBLIC_SITE_URL`. Then delete the lines that start with `<<<<<<<`, `=======` and `>>>>>>>`, and run `git add` on the file. If you committed your change to a branch, run `git merge v0.4.0` on that branch instead of `git checkout v0.4.0`. The last command then prints a name that starts with `v0.4.0-`.
3. Add `NEXT_PUBLIC_SITE_URL` where you set `ADMIN_PASSWORD`, for example in front of `docker compose` or in `deploy/.env`. It holds the address of your web app, such as `http://192.168.1.20:4001`. Without it, pages, `robots.txt` and the sitemap give `http://localhost:4001`. Change `ADMIN_PASSWORD`, `SESSION_SECRET` and `ADMIN_API_TOKEN` if they still have the value `change-me` from the README.
4. Build and start with these settings: `docker compose -f deploy/docker-compose.gpu.yml up -d --build`. Then run the test from the advisory. It must print 422.
5. Delete the old photos:

   ```bash
   docker exec deploy-gpu-backend-1 find -H data/uploads data/generations -type f ! -name '*.splattie' ! -name '*.zip' -delete
   ```

   If you ever used Docker with a version before 0.3.1, delete the photos in the old volume too. The next part has the command.
6. Replace the visitor ids in the old statistics, see below.

**From a version before 0.3.1 with Docker.** The compose files were in the root folder then, so Docker used other names: usually `splattie-gpu-backend-1` for the container and `splattie_gpu-backend-data` for the volume with the files, on 0.1 `splattie-backend-1` and `splattie_backend-data`. `docker ps -a` and `docker volume ls` show yours. Follow the steps above with these changes:

- Step 1: save the log of the old container. Then stop the old copy with the compose file and the settings that you used before, for example `docker compose -f docker-compose.gpu.yml down`. Do not add `-v`, because it deletes your assets.
- Step 2: `git stash pop` cannot bring back your changes to a compose file, because the file moved. Leave it out. `git stash show -p` prints the changes, so you can enter them in `deploy/docker-compose.gpu.yml` by hand.
- Step 3: 0.1 had no settings. The new version does not start without `ADMIN_PASSWORD`, `SESSION_SECRET` and `ADMIN_API_TOKEN`.
- Step 4: from 0.1, use `deploy/docker-compose.gpu.yml`, whichever compose file you had, because the other ones now start a backend without a GPU. If your settings are in a file `.env` in the root folder, Docker Compose no longer finds it there. Name the file: `docker compose --env-file .env -f deploy/docker-compose.gpu.yml up -d --build`
- Steps 5 and 6: the new copy starts with a new volume. The old assets, photos and statistics stay in the old one, so links to your old assets answer 404. Delete the old photos and statistics, then copy the assets:

  ```bash
  docker run --rm -v splattie_gpu-backend-data:/old deploy-gpu-backend find -H /old/uploads /old/generations /old/stats.db -type f ! -name '*.splattie' ! -name '*.zip' -delete
  docker run --rm -v splattie_gpu-backend-data:/old -v deploy_gpu-backend-data:/new deploy-gpu-backend cp -a /old/generations /new/
  ```

  If `find` reports `/old/generations` as missing, your volume has another name and nothing was deleted. On 0.1 it always reports `/old/stats.db`, because 0.1 had no statistics.

**Without Docker:**

1. If strangers could reach your backend, copy its log from the terminal. Then stop the backend and the web app.
2. Get the new version with the commands above, then run `npm install` in the root folder. The web app needs Node 20.9 or later.
3. Run `bash scripts/setup-gpu.sh` in `backend`. It needs a Linux with glibc 2.35 or later, such as Ubuntu 22.04.
4. If your `.env.local` is in the root folder and `apps/web` has none, move it there. If both exist, keep the one in `apps/web`, because only that one was in use. Set `NEXT_PUBLIC_SELF_HOST=true` in it, otherwise `/create` answers 404. Set `NEXT_PUBLIC_SITE_URL` to the address of your web app. Otherwise `npm run dev` works only at `http://localhost:4001`, and pages, `robots.txt` and the sitemap give `https://splattie.app`. Change `ADMIN_PASSWORD` if it still has the value from the example.
5. Start both again as before. Then run the test from the advisory. It must print 422.
6. Delete the old photos. In `backend`, run `find -H data/uploads data/generations -type f ! -name '*.splattie' ! -name '*.zip' -delete`.
7. Replace the visitor ids in the old statistics, see below.

**The old statistics** hold visitor ids that can be traced back to IP addresses, unless the backend ran with a `STATS_SALT`. A salt in `.env.local` had no effect, and with Docker neither had one in `backend/.env`. This replaces the ids and keeps the counts. Run it in `backend`. With Docker, put `docker exec deploy-gpu-backend-1` in front of it. If it says `no such table: events`, there are no statistics.

```bash
python3 -c "
import sqlite3
db = sqlite3.connect('data/stats.db')
db.execute('UPDATE events SET visitor = first FROM (SELECT visitor AS old, min(id) AS first FROM events GROUP BY visitor) WHERE visitor = old')
db.commit()
db.execute('VACUUM')
"
```

**Older assets.** Assets made with 0.3.3 keep working. Older `.splattie` files open only after `splattie add-manifest` has written the new format version into them, as before. Run it in `backend` once for each of them, with `head`, `body`, `object` or `quadruped_mammal` as the type. With Docker, write `docker exec deploy-gpu-backend-1` instead of `uv run`.

```bash
uv run splattie add-manifest --splatties-dir data/generations/<id> --thumbs-dir data/generations/<id> --asset-type head
```

If strangers could reach your backend, they may know the ids of your assets. The advisory says what to do then.

### Changed
- `/create` answers 404 unless the web app is built with `NEXT_PUBLIC_SELF_HOST=true`, which `deploy/docker-compose.gpu.yml` does.
- `/storage` answers 404 for `.zip` files from 0.1 and for `.ply`, mask and picture files. Old links to them stop working.
- `/segment` returns the mask and the preview inside its answer, as `data:` URLs, and stores nothing.
- `/generate` takes the photo and its mask as form files (`image`, `mask`), with `assetType` and `backend` in the query like `/generate-from-upload`. It no longer takes JSON with `image_url` and `mask_url`, and no longer reports the stage `loading_image`.
- `deploy/Caddyfile` answers 404 for `/generate`, `/generate-from-upload` and `/segment`, because splattie.app has no GPU. In front of a GPU backend, take `/generate-from-upload` out of that rule. The API has no login, so everyone who reaches the proxy can then use your GPU.
- The backend runs on Python 3.11 only, on Linux or macOS. `requirements_cpu.txt` and `requirements_gpu.txt` are gone. In `backend`, install with `uv sync --extra cpu` (no GPU) or `bash scripts/setup-gpu.sh` (GPU).
- Many Python packages have newer versions, but PyTorch stays at 2.3.0, NumPy at 1.26.4 and SciPy at 1.11.4. PyTorch, Transformers, Diffusers, Accelerate, flash-attention and PyTables now come from patched builds under github.com/affromero.
- Heads and bodies stop with an error when a required model file is missing or a checked file differs from the pinned version.
- Pages under `/view/` tell search engines not to list them.
- The old viewer at `/demo/viewer.html` is gone. It opened only the `.zip` files from 0.1, so nothing in the web app opens them now.

### Added
- `splattie downsample` shrinks a finished head for slow connections. From a head made with `bundle-gnm-head` it also drops the file `expression_basis.bin`, unless you add `--keep-expression-basis`.
- `splattie bundle-gnm-head` makes a `.splattie` from a calibrated GNM head. This repository has no code that makes such a head. `/models` and `/health` list the method as `gnm-bound-3dgs`, but no request can choose it. Neither command needs the GPU packages.
- Container images of the web app and the CPU backend: `ghcr.io/affromero/splattie-web` and `ghcr.io/affromero/splattie-backend`. The tag is the short commit for AMD64 and the full commit with `-arm64` for ARM64. They are built for splattie.app: the web app has no `/create` page and calls `api.splattie.app`. Build your own for a self-hosted copy.

### Fixed
- `/view/<id>`, where `/create` leads after a generation, opens the asset in the state editor. Since 0.2.0 the page had stayed empty.
- The editor page of a self-hosted copy no longer reports each visit to splattie.app.
- The 12 animal demos load again. In 0.3.3 they stayed on "Loading...". If you stamped your own animals with `splattie add-manifest --asset-type quadruped_mammal`, stamp them again.
- Heads in the web app turn toward the cursor without tearing when a joint does not sit at the origin. The widget on npm does not have this fix yet.
- The backend answers other requests while it generates. Until now health checks, downloads and page counts waited until the asset was finished.
- When a generation fails, `/create` says why. A photo that a method cannot use answers 422 with the reason, for example that it shows no face, several people or no four-legged mammal. Any other failure while the asset is made answers 500 and points to the log of the server. Until now the page only said "Failed to fetch". `/generate` ends its stream with the event `error`.
- Photos from phones arrive upright, on `/create`, in `generate-splattie-batch` and in the demo commands. Phones store many photos sideways and note the rotation in the EXIF data, which was ignored.
- 16-bit gray pictures keep their tones. Until now they turned almost white.
- Without `STATS_SALT` the visitor hashes in the statistics use a random salt. Until now they had none, so anyone with the database could find the IP address behind a hash by trying addresses together with common user agents. A restart counts the visitors of that day again. To avoid that, set `STATS_SALT` in `backend/.env`, or with Docker in the environment of `docker compose`.
- The `splattie` commands start without PyTorch. Until now even `add-manifest`, which stamps older assets, needed the GPU packages.
- A missing file in `/storage` answers 404 instead of 500. An upload that is not a picture answers 400 instead of 500.
- `/openapi.json` and `/docs` show the real version. They said 0.1.0 in every release.
- The self-host steps in the README put `.env.local` into `apps/web`, where `npm run dev` reads it. In the root folder it had no effect.

## [0.3.3] - 2026-08-14

### Fixed
- **Touch input on the widget** (widget v0.3.3): taps now register via `pointerdown`, drags are no longer stolen by page scroll (`touch-action: none`), a click grace period keeps quick taps from being dropped, and the iOS gyro permission request runs inside a user gesture. splattie.app demos are tap- and drag-interactive on phones.

### Changed
- Root, web app, and widget versions align on `0.3.3`; all 48 demo bundles are re-stamped to `formatVersion` 0.3.3 through the canonical rebundle tool (schema unchanged; pre-1.0 bundles stay version-locked to the runtime).

## [0.3.2] - 2026-08-13

### Added
- Method landscape moved to `docs/METHODS.md` with a last-verified date, corrected venues, expanded coverage, and dead links fixed; README links to it and credits Puppeteer correctly.
- Documentation of demo splat counts and compression.

### Changed
- Safari-compatible Spark renderer.
- Rigged demo bundles compressed to PlayCanvas compressed PLY (~2.6x smaller downloads) with per-splat rig weights preserved; an earlier pass that broke per-splat rigging was reverted before this landed.
- Widget submodule bumped: How It Works / Mobile sections cover all asset types, creation links point to the repo.
- Backend tests reorganized into subfolders mirroring `src/`.

### Fixed
- Expression basis is preserved when rebundling.
- Landing page attribution includes TripoSplat; landing copy includes Animals / `quadruped_mammal`.
- Quadruped module imports on CPU-only installs (GPU deps loaded lazily); `scipy` included in the `cpu` extra.

## [0.3.1] - 2026-06-05

### Added
- **Quadruped-mammal asset category** (`asset_type=quadruped_mammal`): single image → rigged 3D Gaussian-splat animal with a SMAL skeleton and cursor head-follow. Pipeline = image → gaussian splat → 16 internal views (up-axis from a chamfer SMAL fit) → SuperAnimal-Quadruped (DeepLabCut, isolated venv) keypoints → multi-view triangulation → keypoint-anchored SMAL fit → LBS bind → gaze-enabled `.splattie`. Registered as `trellis-smal-quadruped`; "Animal" create-page option.
- **TripoSplat reconstruction backend** (VAST-AI), the default for animals — reconstructs muzzles/faces far more cleanly than TRELLIS. Selectable per request via the `ReconstructBackend` enum: the **Reconstruction model** toggle on `/create`, the `?backend=triposplat|trellis` API param, and the `--backend` CLI flag.
- **12 demos per category** (heads, bodies, objects, quadruped mammals = 48 total) with more diverse subjects and a mix of frontal/three-quarter people poses.
- `scripts/download_smal.py` (MPI session-login SMAL download) + a setup-gpu step provisioning SMAL, TripoSplat weights, and the isolated DeepLabCut/SuperAnimal venv.
- CI now enforces the full pre-commit hook suite (jaxtyping array annotations, no-`dict`-typing, 1000-line file cap, getattr/`sys.path` bans, and a new `__all__`-only-in-`__init__.py` hook).

### Changed
- All project versions align on **`0.3.1`**: root package, web app, backend package, widget package, and `.splattie` `formatVersion`.
- The quadruped reconstruction backend is a per-request `ReconstructBackend` enum (no env var); `require_quadruped_runtime` is backend-aware.
- The quadruped pipeline's array/tensor signatures use jaxtyping + `@jaxtyped(typechecker=beartype)` for runtime shape-checking.
- Object and quadruped demo bundles now use rig-aware PlayCanvas compressed PLY: the gaussian PLY is compressed and the per-splat LBSW payload is re-permuted to the compressed splat order. Heads and bodies remain uncompressed for this pass.

### Fixed
- **Cursor head-follow on rigged objects + quadrupeds** (widget v0.3.1): bones now rotate about their joint pivot (not the splat origin) and drive a split neck/head gaze chain, so heads visibly turn toward the cursor without tearing. The head also sits centered at rest so tracking is symmetric, and capped gaze weights stop short-necked animals (e.g. capybara) tearing.

### Notes
- Detection-gated, no fallback: non-mammals raise `NotAQuadrupedMammalError`. Validated on cat/dog/horse/cow/deer and the 12 demo animals; out-of-family megafauna (e.g. elephant) are in-scope-but-degraded (`|betas|` does not separate them, so there is no shape gate). The bundle's widget `assetType` stays `object` (renderer selector); quadruped identity rides on `generatorMethod` + `metadata.category`.

## [0.3.0] - 2026-05-31

### Added
- General-purpose object `.splattie` generation through TRELLIS reconstruction, Puppeteer skeleton/weight generation, object binding, and `.splattie` bundle export.
- Object demos: 8 Gemini-generated source objects, public object `.splattie` bundles, landing-page object carousel, and Playwright coverage for object rendering and editor controls.
- Object editor support with object-specific follow sliders, rig joint controls, skeleton overlay, edit-pose mode, and drag-to-pose terminal handles.
- Forked TRELLIS and Puppeteer submodules on Splattie's branches so runtime patches stay tracked with the main pipeline.

### Changed
- All project versions now align on `0.3.0`: root package, web app, backend package, widget package, `.splattie` `formatVersion`, and release notes.
- Public web copy and README positioning now describe rigged Gaussian assets, not only avatars.
- Backend first-party logging now uses `klogr`, and Python typing hooks forbid `dict`/`Dict` annotations and stdlib dataclasses outside vendor code.

### Fixed
- Object bundle orientation now exports with the production viewer transform so generated objects render upright in the widget.
- Object editor categories no longer show head-only smile/jaw controls, and sliders reflect object rig state.

## [0.2.0] - 2026-05-31

### Added
- Full body avatar support alongside heads: LHM/SMPL-X generation, body `.splattie` bundles with skeleton and LBS weights, body-aware API/model metadata, and head/body category selection.
- Body editing in the web experience: separate head/body demo carousels, body-aware inline editor, full-body framing, body pose controls, and Playwright coverage for body rendering and IK handle dragging.
- GPU-backed test coverage for head and body generation, with `RUN_GPU_TESTS=1` running the full inference path and normal pytest runs keeping GPU checks explicitly opt-in.
- Release-aligned CLI commands for demo generation, batch `.splattie` generation, manifest updates, expression-basis shrinking, and FLAME/ARKit basis exports.

### Changed
- All project versions now align on `0.2.0`: root package, web app, backend package, widget package, `.splattie` `formatVersion`, and release tags.
- `.splattie` format `0.2.0` requires `assetType` so bundles can represent heads, bodies, and future general-purpose objects.
- Demo assets were regenerated and compressed for the bodies release, including compressed PLY bundles, smaller expression basis assets, updated thumbnails, and cache-busted public assets.
- Backend script entrypoints were folded into the typed `splattie` CLI so release tooling runs in-process on Python 3.11.

### Fixed
- Body pose/export issues that caused stretched arms, T-pose fallback behavior, inconsistent per-state poses, and incorrect full-body framing.
- Reduced-motion and stale widget-bundle issues that could leave the inline body editor blank or hide body IK handles.
- API and deployment rough edges around camelCase responses, asset-type query parsing, CPU/GPU backend split, and reproducible frozen uv installs.

## [0.1.1] - 2026-05-28

### Added
- `.splattie` format now requires `manifest.json` with strict format-version locking. See [`@afromero/splattie-widget` v0.1.1 CHANGELOG](https://github.com/affromero/splattie-widget/blob/main/CHANGELOG.md).
- `NEXT_PUBLIC_SELF_HOST` env var: when `true`, exposes the `/create` upload flow for users running their own GPU backend. Default (unset/false) shows the "Coming soon" placeholder used for splattie.app.
- `gsplat` (Apache 2.0) replaces `diff-gaussian-rasterization` (INRIA, non-commercial) as the rasterizer in the LAM fork. Output is byte-identical for our use case.
- `cpu` and `gpu` uv extras in `backend/pyproject.toml`. `uv sync --extra cpu` for the FastAPI server, `uv sync --extra gpu` for the full LAM pipeline.
- Root `LICENSE` (MIT), `NOTICE` (third-party attribution + commercial-use paths), `CONTRIBUTING.md`.
- Repo is open source.

### Changed
- All 6 demo `.splattie` files re-bundled to `formatVersion: 0.1.1` to match the widget version.
- `.gitmodules` uses HTTPS URLs so anonymous clones work out of the box.

### Fixed
- README links to widget repo files now use absolute GitHub URLs (relative paths to submodule files don't render on GitHub).

### Notes
- **Editor design — cursor-driven, do not regress.** `apps/web/public/editor.html` does NOT set `editor-mode` on the widget. State transitions are driven by the actual cursor (hover the head → hover state, click → click state, leave → idle). The state tab is purely an editing selector — clicking a tab changes which state's sliders are shown, but does not transition the widget. Effects of edits are visible only when the widget is actually in that state. Adding `editor-mode` or force-transitioning on tab click breaks the testing flow.

## [0.1.0] - 2026-05-27

### Added
- Landing page at splattie.app with 6 interactive 3D demo faces from Pexels
- Gallery with inline editor expand (expression sliders, camera, ghost, rotation, tracking)
- Download .splattie button for customized avatars
- Dark/light theme toggle with localStorage persistence
- OG image and social meta tags for link previews
- GPU batch pipeline (`backend/scripts/generate_splattie_batch.py`) for generating .splattie files from photos via LAM
- Dockerfile for frontend deployment
- Caddy config for splattie.app deployment
- Shared expression basis (50 FLAME PCA blendshapes) as a separate asset
- Mobile gyroscope support for head tracking
- `<splattie-widget>` web component with FLAME SplatSkinning, eye tracking, state machine

### Fixed
- Missing FLAME expr + pose params in LAM method.py (caused KeyError on inference)
- Widget expression-basis attribute fallback when .splattie ZIP omits it
