# Contributing to Skemora

Thank you for your interest in contributing to **Skemora**. Skemora turns Hugging Face model configurations and SafeTensors header metadata into 2D vector architecture diagrams, an interactive Three.js WebGL2 3D tensor atlas, and synchronized forward-pass walkthroughs directly in the browser, alongside an optional FastAPI parity backend.

> **Before opening a PR:** Always check existing issues and pull requests first, **open an issue (or pick an open one) and ask to be assigned before writing code**, and keep each PR focused on a single assigned issue.

---

## Contents

- [Contribution Workflow (Issue First)](#contribution-workflow-issue-first)
- [Types of Contributions](#types-of-contributions)
- [Prerequisites](#prerequisites)
- [Local Setup](#local-setup)
- [Running Locally](#running-locally)
- [Architecture & Project Map](#architecture--project-map)
- [Where to Make Changes](#where-to-make-changes)
- [Coding Conventions](#coding-conventions)
- [Verification & Pre-PR Checks](#verification--pre-pr-checks)
- [Pull Request & Commit Guidelines](#pull-request--commit-guidelines)
- [Governance, Previews & Community Policies](#governance-previews--community-policies)

---

## Contribution Workflow (Issue First)

To prevent duplicate effort and keep reviews fast, follow this sequence for every non-trivial change:

1. **Search first.** Browse [open issues](https://github.com/kaushikharsh99/skemora/issues) and [open pull requests](https://github.com/kaushikharsh99/skemora/pulls) to make sure nobody is already working on the same bug or feature.
2. **Open or select an issue.**
   - **Found a bug or inaccuracy?** Open a [Bug Report](https://github.com/kaushikharsh99/skemora/issues/new?template=bug_report.md) with the model ID, view (`2D` / `3D` / `Walkthrough`), detail preset, layer, verification badge, and expected shape/behavior.
   - **Want to add an architecture or subfamily?** Open a [Request for a Subfamily](https://github.com/kaushikharsh99/skemora/issues/new?template=request_subfamily.md) with an ungated public Hugging Face repo ID and sample config/tensor keys.
   - **Have an enhancement idea?** Open a [Feature Request](https://github.com/kaushikharsh99/skemora/issues/new?template=feature_request.md).
   - **New here?** Filter by [`good first issue`](https://github.com/kaushikharsh99/skemora/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22) or [`good-first-bug`](https://github.com/kaushikharsh99/skemora/issues?q=is%3Aissue%20is%3Aopen%20label%3Agood-first-bug).
3. **Ask to be assigned.** Leave a brief comment on the issue explaining how you plan to solve it and **ask a maintainer to assign it to you before starting work**. Unassigned PRs targeting an issue that someone else has claimed may be closed.
4. **Wait for assignment / scope check.** Once assigned (or a maintainer confirms the approach), branch off the latest `main`. For small typo fixes, feel free to open a PR directly and note it clearly.
5. **If you get stuck or step away.** Comment on the issue so maintainers can help or unassign it for another contributor. Issues with no update for more than 14 days may be reassigned.
6. **Keep PRs focused and link the issue.** Use `Closes #<number>` in your PR summary, include test evidence, and update relevant docs in the same PR.

---

## Types of Contributions

- **Architecture & model support:** New `model_type` aliases, SafeTensors weight-name regexes, hybrid/MoE layer schedules, subfamilies, `defineArchitecture()` compositions, vertical `BlockPlugin`s, or sparse flagship showcases.
- **2D & 3D visualization fixes:** Layout clarity, overlapping labels, SVG export formatting, dark/light contrast, WebGL2 shaders, camera/orbit/pan ergonomics, or head/GQA isolation.
- **Walkthrough accuracy:** Better tensor shape formulas, step visuals, narration clarity, and verified vs. derived provenance labels.
- **Frontend/backend parity & tests:** Mirroring parser/mapping updates between `frontend/src/` and `backend/app/`, plus offline unit/integration/E2E fixtures.
- **Documentation & accessibility:** Setup clarity, keyboard focus handling, mobile layout, screen-reader labels, and keeping guides in sync with code.

---

## Prerequisites

| Tool | Required | Notes |
| --- | --- | --- |
| **Node.js 20+** & **npm** | Yes | CI runs Node.js 20; frontend uses React 18, TypeScript 5.5, Vite 5, Vitest 2, Three.js (`0.187`). |
| **Python 3.11+** | For backend & checks | Required by `backend/pyproject.toml` (`>=3.11`) and `scripts/check_repo_hygiene.py` (`tomllib`). |
| **Git** | Yes | Fork + feature branch workflow. |
| **Bash** | For `npm run check` | Native on Linux/macOS; Git Bash or WSL on Windows. |
| **Ruff** | Optional (CI uses it) | `python -m pip install ruff` for syntax/undefined-name lint checks (`E9,F63,F7,F82`). |
| **Playwright + Chromium** | Optional (for E2E) | `python -m pip install playwright && python -m playwright install chromium --with-deps` (`--with-deps` installs Linux shared libs and may need admin rights). |
| **Cairo / Pango libs** | Optional (PNG export) | `libcairo2`, `libpango-1.0-0`, `libgdk-pixbuf-2.0-0` on Debian/Ubuntu for FastAPI `cairosvg` PNG exports. |

---

## Local Setup

1. **Fork** [kaushikharsh99/skemora](https://github.com/kaushikharsh99/skemora) on GitHub.

2. **Clone your fork and add the `upstream` remote:**

```bash
git clone https://github.com/<your-username>/skemora.git
cd skemora
git remote add upstream https://github.com/kaushikharsh99/skemora.git
```

3. **Install frontend dependencies:**

```bash
npm --prefix frontend ci
```

4. **Set up the optional Python backend environment** (required if editing `backend/` or running `npm run check` / `npm run check:all`):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e "./backend[dev]"
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e "./backend[dev]"
```

5. **Optional backend environment variables:**

Copy `.env.example` to `.env` if you need custom backend settings:

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `HF_TOKEN` | _(empty)_ | Optional Hugging Face token for gated/private models accessed through the FastAPI server. Never commit tokens. |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost:4173` (`.env.example`: `http://localhost:5173`) | Comma-separated allowed origins for FastAPI CORS headers. |
| `CACHE_TTL` | `3600` | In-memory backend response cache TTL in seconds. |
| `RATE_LIMIT_PER_MIN` | `120` | Maximum `/api/` requests per client IP per minute. |

6. **Keep your fork synced with `upstream/main` before branching:**

```bash
git fetch upstream
git checkout main
git merge --ff-only upstream/main
git checkout -b fix/<issue-number>-short-description
```

---

## Running Locally

### Frontend (Recommended for most work)

```bash
npm run dev
```

`predev` automatically regenerates `frontend/src/modular/subfamilies/index.generated.ts`, `backend/app/engine/subfamilies.generated.json`, and `frontend/src/modular/custom/index.generated.ts`, then starts Vite at [http://localhost:5173](http://localhost:5173). No Python backend is needed — the browser fetches Hugging Face metadata and bounded SafeTensors headers directly.

### Optional FastAPI Parity Backend

In a second terminal with `.venv` activated:

```bash
PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH="backend"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Health check: [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)
- OpenAPI docs: [http://localhost:8000/docs](http://localhost:8000/docs)

### Combined Startup Script or Docker Compose

```bash
# Linux / macOS / Git Bash / WSL (starts backend :8000 + frontend :5173)
./start.sh

# Or Docker Compose (frontend Nginx :8080 proxying /api/ -> backend :8000)
docker compose up --build
```

In local `npm run dev`, the frontend talks to Hugging Face directly rather than calling `:8000`. In Docker Compose, `frontend/nginx.conf` serves the production build on `:8080` and proxies `/api/` to `http://backend:8000` with `CORS_ORIGINS=http://localhost:8080`.

---

## Architecture & Project Map

Skemora uses a modular, strictly layered compilation pipeline so new Hugging Face checkpoints work on Day 0 without duplicating 2D/3D renderers:

```text
ModelEvidence (config.json + SafeTensors headers via bounded Range / File.slice)
  -> Shape Algebra (topology.ts)
  -> Vertical BlockPlugins (14 self-contained folders) & 24 Foundation Primitives
  -> BlockGraphIR + 10 Archetypes / 268 Subfamilies / 9 Sparse Showcases
  -> 5 2D Layout Solvers (spine, cycle, dual_column, multi_branch, hourglass)
  -> Flat Non-Gradient SVG  +  3D WebGL2 Tensor Atlas  +  DataProbe Walkthrough
```

```text
skemora/
├── .github/                  # CI & Vercel preview workflows, PR template, issue templates
├── backend/                  # Optional FastAPI parity server & Pytest suite
│   ├── app/
│   │   ├── engine/           # HF fetcher, ArchSpec parser (spec.py), domain classifier, SVG renderer
│   │   ├── graph/            # SafeTensors inventory, tensor mapper, topology, JSON/DOT/SVG export
│   │   └── main.py           # FastAPI app, CORS, rate limiting, /api/v1/* endpoints
│   ├── tests/                # Pytest suite + shared offline fixtures/
│   ├── Dockerfile
│   └── pyproject.toml        # Requires Python >=3.11
├── docs/                     # Architecture guides, 2D/3D docs, checklists & docs/media/
├── frontend/                 # Client-side React + TypeScript + Vite web app
│   ├── public/favicon.svg    # Theme-adaptive Glass-Box Cutaway SVG favicon
│   ├── src/
│   │   ├── data/             # Curated ungated homepage presets (curatedModels.ts)
│   │   ├── engine/           # spec.ts, families/, domains/, semantic/, render/, structural/, inference/
│   │   ├── graph/            # Browser SafeTensors Range loader, tensor mapper & multi-container discovery
│   │   ├── modular/          # evidence/, primitives/, archetypes/, blocks/, solvers/, graph/,
│   │   │                     # choreography/, grammar/, subfamilies/ (268), custom/ (9 showcases)
│   │   ├── shared/           # HF API cache (api.ts), shared types, SVG icons (Icons.tsx)
│   │   ├── visualization/    # DiagramView, Scene3DCanvas, atlas/, InferenceWalkthrough, step visuals
│   │   ├── App.tsx           # Landing page, search/filters, header/footer shell
│   │   └── style.css         # Light/dark design tokens & responsive layout
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   └── vite.config.ts        # Lazy Three.js chunking + Vitest jsdom setup
├── scripts/                  # Hygiene, pre-PR check, index generators, 268-subfamily & E2E gates
├── .env.example
├── AGENTS.md                 # Concise contributor/agent map & doc-sync rules
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── docker-compose.yml
├── LICENSE                   # Apache License 2.0
├── NOTICE                    # Upstream attribution details
├── package.json              # Root scripts (dev, build, test, check, check:all)
├── README.md
├── SECURITY.md
└── vercel.json               # Production Vite build config & legacy host 308 redirect
```

---

## Where to Make Changes

| Task | Primary Files | Docs to Read / Update |
| --- | --- | --- |
| Add/fix LLM, Vision, Encoder-Decoder, or VLM config parsing | `frontend/src/engine/families/*`, `spec.ts`, `traits.json`, `backend/app/engine/spec.py` | [SUPPORTED_ARCHITECTURES.md](docs/SUPPORTED_ARCHITECTURES.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md), [VISION_AND_VLM.md](docs/VISION_AND_VLM.md) |
| Add/fix SafeTensors weight-name regexes | `frontend/src/engine/families/*` (`tensorRules`), `frontend/src/graph/mapping.ts`, `backend/app/graph/mapping.py` | [SUPPORTED_ARCHITECTURES.md](docs/SUPPORTED_ARCHITECTURES.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Add a declarative subfamily (268+) | `frontend/src/modular/subfamilies/<domain>/subfamilies.ts` + `vite-node scripts/build_subfamily_index.ts` | [ADDING_ARCHITECTURES.md](docs/ADDING_ARCHITECTURES.md), [DETAILED_SUBFAMILY_CHECKLIST.md](docs/DETAILED_SUBFAMILY_CHECKLIST.md) |
| Compose a new architecture or side branch | `frontend/src/modular/grammar/` (`defineArchitecture()`) | [ADDING_ARCHITECTURES.md](docs/ADDING_ARCHITECTURES.md) |
| Add a new neural mechanism end-to-end | New folder under `frontend/src/modular/blocks/<name>/` (`detect`, `build2d`, `choreography`, `atlas3d`, `index`) | [ADDING_ARCHITECTURES.md](docs/ADDING_ARCHITECTURES.md), [DIAGRAMS_2D.md](docs/DIAGRAMS_2D.md), [DIAGRAMS_3D_AND_TOUR.md](docs/DIAGRAMS_3D_AND_TOUR.md) |
| Add a sparse flagship showcase | `npm --prefix frontend run new:model -- <hf-repo-id>` -> `frontend/src/modular/custom/showcases/` | [ADDING_CURATED_MODELS.md](docs/ADDING_CURATED_MODELS.md) |
| Edit 2D layout, colors, or SVG export | `frontend/src/modular/solvers/*`, `engine/semantic/{layout,render,tree}.ts`, `engine/render/` | [DIAGRAMS_2D.md](docs/DIAGRAMS_2D.md) |
| Edit 3D shaders, camera, Atlas, or Walkthrough | `frontend/src/visualization/diagram/{Scene3DCanvas.tsx,atlas/*}`, `visualization/inference/*` | [DIAGRAMS_3D_AND_TOUR.md](docs/DIAGRAMS_3D_AND_TOUR.md), [atlas/README.md](frontend/src/visualization/diagram/atlas/README.md) |
| Update UI shell, icons, or theme tokens | `frontend/src/styles/theme.css`, `frontend/src/components/{HomePage,GalleryPage,ThemePage}.tsx`, `frontend/src/data/galleryModels.ts`, `frontend/src/App.tsx`, `frontend/src/style.css`, `frontend/src/shared/ui/Icons.tsx`, `frontend/public/favicon.svg` | [DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md), [README.md](README.md) |

---

## Coding Conventions

1. **Zero Fabrication.** Never invent tensor shapes, hidden dimensions, parameter counts, attention masks, or benchmark numbers when metadata is missing. Preserve provenance badges (`SafeTensors Verified`, `Partial Shards`, `Config Estimate`, `Mismatch Warning`) and mark unrecognized keys as `unknown`.
2. **Frontend / Backend Parity.** Changes to model parsing, normalization mode, QK-Norm, projector kinds, parameter/KV math, or SafeTensors mapping in `frontend/src/engine/spec.ts` or `frontend/src/graph/mapping.ts` must be mirrored in `backend/app/engine/spec.py` and `backend/app/graph/mapping.py`, with shared fixtures in `backend/tests/fixtures/`. Keep `traits.json` 1:1 with Python (`backend/tests/test_family_traits_sync.py`).
3. **Flat, Non-Gradient Visuals.** 2D diagrams, icons, logos, and Step Card visuals use flat solid matte fills with zero `<linearGradient>` / `<radialGradient>` fills, adapting cleanly to light and dark modes.
4. **Zero Unicode Emojis in Source.** Do not put Unicode emojis, pictographs, or dingbats in `frontend/src/**` or `backend/app/**` (enforced by `scripts/check_repo_hygiene.py` and `frontend/src/App.test.tsx`). Use crisp SVG icons from `frontend/src/shared/ui/Icons.tsx`. Keep docs free of emoji clutter as well.
5. **Lazy Three.js & Bundle Budget.** Never import `three` or `visualization/` from non-`atlas3d.ts` files inside `frontend/src/modular/`. Keep every JS chunk in `frontend/dist/assets/*.js` at or below **750 kB** (`check_repo_hygiene.py --verify-dist`).
6. **Zero Personal Paths or Secrets.** Never commit absolute local home paths, `.env` files, or API tokens.
7. **Ungated Curated Examples.** Every preset in `frontend/src/data/curatedModels.ts` (`EXAMPLES`) must remain publicly accessible without a Hugging Face token.

---

## Verification & Pre-PR Checks

### Required Before Every PR: `npm run check`

Runs `bash scripts/pre_pr_check.sh --quick`:

1. **Hygiene & Config Integrity** (`scripts/check_repo_hygiene.py`): emoji scan, personal paths, git conflict markers, JSON & `pyproject.toml` validation.
2. **TypeScript Typecheck** (`tsc -b` in `frontend/`).
3. **Frontend Tests** (`vitest run` in `frontend/` — 25 test files covering parser, mapping, semantics, solvers, vertical blocks, all 268 subfamilies, showcases, themes, and UI hygiene).
4. **Production Build & Bundle Budget** (`vite build` + `check_repo_hygiene.py --verify-dist`, enforcing `<= 750 kB` per JS chunk).
5. **Backend Compile, Lint, Pytest & Subfamily Gate**: `compileall`, `ruff` (when installed), offline `pytest backend/tests -q -k "not live"`, and `python3 scripts/test_detailed_subfamilies.py --all` (`268/268`).

### Recommended for UI, 2D/3D, Shader & Camera Changes: `npm run check:all`

Runs everything in `npm run check` plus:

6. **Headless Chromium WebGL2 E2E Smoke Test** (`python3 scripts/e2e_webgl_smoke.py`): serves `frontend/dist/` and verifies zero page/console/shader errors, 3D head/GQA isolation, camera shortcuts, and tour dialog invariants using offline fixtures.

### Individual Commands

| Command | Purpose |
| --- | --- |
| `npm run test:hygiene` | Run `scripts/check_repo_hygiene.py` |
| `npm run typecheck` | Run `tsc -b` in `frontend/` |
| `npm test` | Run Vitest unit & integration tests |
| `npm run build` | Regenerate indices and build `frontend/dist/` |
| `npm run test:backend` | Run offline backend Pytest suite |
| `npm run test:e2e` | Run Chromium WebGL2 E2E smoke test (after `npm run build`) |
| `python3 scripts/test_detailed_subfamilies.py --all` | Audit all 268 subfamilies end-to-end |

---

## Pull Request & Commit Guidelines

1. **Branch naming:** `fix/<issue>-short-desc`, `feat/<issue>-short-desc`, `docs/<issue>-short-desc`, or `chore/<short-desc>`.
2. **Commit messages:** Use clear Conventional Commit style (`fix:`, `feat:`, `docs:`, `test:`, `refactor:`, `chore:`), matching the scope of the change.
3. **One issue per PR:** Keep diffs tight — avoid unrelated formatting churn or drive-by refactors.
4. **Sync docs in the same PR:** Follow the doc-sync table in [AGENTS.md](AGENTS.md#6-mandatory-post-task-documentation-sync-protocol).
5. **Complete the PR template:** Fill out `.github/pull_request_template.md`, link `Closes #<issue>`, attach before/after screenshots for UI or diagram changes, and paste real test output.
6. **External CI note:** First-time external contributor workflows pause with `action_required` until a maintainer clicks **Approve and run**. The external-fork `Vercel` status check fails by default because Vercel requires team auth — maintainers run isolated preview deploys separately (see below).

---

## Governance, Previews & Community Policies

- **Protected `main` branch:** The active `Protect main` ruleset enforces three safeguards:
  - No direct commits to `main` (changes must land via Pull Request).
  - No force-pushing (`non_fast_forward`).
  - No branch deletion on `main`.
- **Maintainers:** Collaborators with `write` access (currently `@Manu-2717`) can triage issues, assign contributors, review and merge PRs, approve GitHub Actions CI runs on external PRs, and trigger Vercel preview deployments. Repository settings, secrets, rulesets, and Admin bypass remain with the owner (`@kaushikharsh99`).
- **Vercel preview deploys for external PRs:** Approving GitHub Actions CI does **not** automatically deploy a Vercel preview. Maintainers can add the **`deploy-preview`** label to a PR — or run **Actions -> Vercel Preview -> Run workflow** with the PR number — to build `frontend/dist/` in a secret-free job and deploy only the static bundle using repository secrets (`VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`).
- **Community & security:** Participation is governed by our [Code of Conduct](CODE_OF_CONDUCT.md). Report security vulnerabilities privately following [SECURITY.md](SECURITY.md).
