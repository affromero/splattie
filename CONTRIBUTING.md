# Contributing to Splattie

Thanks for your interest! Splattie has three main pieces:

- `apps/web/` - Next.js landing page + editor at [splattie.app](https://splattie.app)
- `packages/splattie-widget/` - the `<splattie-widget>` web component (published as [@afromero/splattie-widget](https://www.npmjs.com/package/@afromero/splattie-widget))
- `backend/` - FastAPI GPU service and batch command that make `.splattie` files with GNM, LAM, LHM, TRELLIS, TripoSplat and Puppeteer

## Quick start

```bash
git clone https://github.com/affromero/splattie.git
cd splattie
git submodule update --init packages/splattie-widget
npm install
npm run dev
```

Open [http://localhost:4001](http://localhost:4001) - you'll see the landing page with 48 demos working out of the box. No GPU needed.

## Where to file issues

- **Widget bugs** (rendering, sliders, format) - issues on the [splattie-widget repo](https://github.com/affromero/splattie-widget)
- **Web app, backend, GPU pipeline** - issues here
- **Format spec** - link to the relevant section in [`packages/splattie-widget/FORMAT.md`](packages/splattie-widget/FORMAT.md)

## Coding rules

See [`CLAUDE.md`](CLAUDE.md) for the full set. The big ones:

- TypeScript strict, no `any`
- CSS Modules only (no Tailwind, no inline styles)
- Python: `uv` only, never `pip`
- No `TODO` / `FIXME` / `HACK` comments - implement, remove, or open an issue
- No backward-compat shims - change formats directly
- Self-review before opening a PR: typos, logic errors, edge cases

## Pull requests

Small, focused PRs land fastest. Run before pushing:

```bash
npm run ci  # lint + type-check + test + build for the web app

cd packages/splattie-widget && npm run build && npx vitest run

cd backend && uv run pytest && uv run ruff check src/ tests/
```

If the change touches the `.splattie` format, update [`FORMAT.md`](packages/splattie-widget/FORMAT.md) and bump `packages/splattie-widget/package.json` version (the format version is locked to the widget version - see `formatVersion` in `manifest.json`).

## Adding a new head generation method

The API makes heads with `GNMBoundHeadMethod`, the batch command with `LAMMethod`. To add another method (e.g. DreamGaussian, InstantSplat):

1. Implement it under `backend/src/splattie/methods/<your-method>/`
2. Register it with `@registry.register_variant` (mirror `backend/src/splattie/methods/lam/method.py`) and add the class to `_REGISTERED_METHOD_CLASSES` in `backend/src/splattie/api/app.py`
3. Choose where it runs. The batch command takes the method that `_method_for` in `backend/src/splattie/cli/batch.py` returns. The API takes the head method with `@registry.register`, so swap the two decorators to make yours the default
4. Make sure your generator emits a valid `manifest.json` (see `FORMAT.md`)
5. Open a PR with a sample `.splattie` and a brief description

## License

MIT for the Splattie source (this repo and the widget). Third-party components - notably **LAM** and **FLAME** - have their own non-commercial terms. See [`NOTICE`](NOTICE).
