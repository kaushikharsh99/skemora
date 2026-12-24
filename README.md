<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/media/logo-light.svg">
    <img alt="Skemora" src="docs/media/logo-light.svg" width="232">
  </picture>
  <p>Explore neural network architectures in 2D and 3D, then follow a forward pass one step at a time.</p>
  <p>
    <a href="https://github.com/kaushikharsh99/skemora/actions/workflows/ci.yml"><img src="https://github.com/kaushikharsh99/skemora/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status on main"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-334155?style=flat" alt="Apache License 2.0"></a>
    <a href="https://skemora.vercel.app/"><img src="https://img.shields.io/badge/Execution-100%25_Client--Side-0B7285?style=flat" alt="100% client-side execution"></a>
    <a href="#verification-badges"><img src="https://img.shields.io/badge/Shapes-SafeTensors_Verified-1D5BD6?style=flat" alt="SafeTensors verified shapes"></a>
    <a href="docs/DETAILED_SUBFAMILY_CHECKLIST.md"><img src="https://img.shields.io/badge/Coverage-18_Families_%C2%B7_268_Subfamilies-B45309?style=flat" alt="18 families and 268 subfamilies"></a>
  </p>
  <p>
    <a href="https://skemora.vercel.app/"><strong>Open Skemora</strong></a> ·
    <a href="docs/media/demo.mp4">Watch Legacy Demo Video</a> ·
    <a href="#run-locally">Run Locally</a> ·
    <a href="#documentation">Documentation</a> ·
    <a href="CONTRIBUTING.md">Contributing</a>
  </p>
</div>

---

Skemora turns Hugging Face model configurations and SafeTensors headers into interactive 2D architecture diagrams, a WebGL2 3D tensor atlas, and step-by-step forward-pass walkthroughs. Trace residual rails, inspect exact projection dimensions, or compare two models side by side without downloading weights or running a Python server.

Everything runs directly in your browser. Start from a public Hugging Face repo ID or drop in local `.safetensors` files for private header-only inspection.

## Core Capabilities

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Interactive 2D Diagrams</strong><br>
      Switch between <em>Overview</em>, <em>Modules</em>, and <em>Deep</em> presets across residual rails, MoE routing insets, multimodal projectors, diffusion U-Nets/DiTs, and hybrid SSM blocks. Export crisp SVG or PNG diagrams for slides and docs.
    </td>
    <td width="50%" valign="top">
      <strong>WebGL2 3D Tensor Atlas</strong><br>
      Inspect true relative tensor shapes and weight/activation volumes in an interactive Three.js WebGL2 viewport with orbit/pan/zoom controls, depth spacing modes, and per-stage camera framing. Shared 3D links preserve the selected tensor spacing; older links open with Standard spacing.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Live Forward-Pass Walkthrough</strong><br>
      Step through simulated computation with synchronized 3D shader sweeps, data-probe shape pills, interactive step visuals, attention highlights, and plain-English narration driven by parsed dimensions.
    </td>
    <td width="50%" valign="top">
      <strong>Private Local Inspection</strong><br>
      Select local <code>.safetensors</code> shards plus <code>config.json</code> or <code>model_index.json</code> right in your browser. Headers are read in memory via file slicing—zero weights leave your machine.
    </td>
  </tr>
</table>

## Architecture Showcase

<table>
  <tr>
    <th colspan="2" align="center">Interactive Deep Zoom Homepage (Real Qwen3-0.6B Weights)</th>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <a href="docs/media/showcase-home.jpg">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/media/showcase-home-dark.jpg">
          <source media="(prefers-color-scheme: light)" srcset="docs/media/showcase-home.jpg">
          <img alt="Skemora homepage showing the standing 3D Qwen3-0.6B Deep Zoom film in Tungsten Optical Observatory theme" src="docs/media/showcase-home.jpg" width="100%">
        </picture>
      </a>
      <sub><em>Scroll-driven homepage zooming into real <code>Qwen3-0.6B</code> weights, down to individual BF16 bits, before launching into the full studio.</em></sub>
    </td>
  </tr>
  <tr>
    <th width="50%" align="center">2D Architecture Diagram (Qwen3 0.6B)</th>
    <th width="50%" align="center">3D Tensor Atlas (Qwen3 0.6B)</th>
  </tr>
  <tr>
    <td align="center">
      <a href="docs/media/showcase-2d.jpg">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/media/showcase-2d-dark.jpg">
          <source media="(prefers-color-scheme: light)" srcset="docs/media/showcase-2d.jpg">
          <img alt="Qwen3 0.6B 2D architecture diagram showing residual rails, attention, and verified dimensions" src="docs/media/showcase-2d.jpg" width="100%">
        </picture>
      </a>
    </td>
    <td align="center">
      <a href="docs/media/showcase-3d.jpg">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/media/showcase-3d-dark.jpg">
          <source media="(prefers-color-scheme: light)" srcset="docs/media/showcase-3d.jpg">
          <img alt="Qwen3 0.6B 3D WebGL2 tensor atlas showing proportional attention, MLP, and residual blocks" src="docs/media/showcase-3d.jpg" width="100%">
        </picture>
      </a>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <a href="docs/media/showcase-tour.jpg">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/media/showcase-tour-dark.jpg">
          <source media="(prefers-color-scheme: light)" srcset="docs/media/showcase-tour.jpg">
          <img alt="Live Explanation walkthrough for Qwen3 0.6B showing step-by-step attention and causal masking in 3D" src="docs/media/showcase-tour.jpg" width="100%">
        </picture>
      </a>
      <sub><em>Live Explanation Walkthrough (Qwen3 0.6B · Step 9) — <a href="docs/media/demo.mp4">Watch Legacy Demo Video</a></em></sub>
    </td>
  </tr>
</table>

## Explore a Model

Pick an example below, or paste any public Hugging Face model ID or URL into [skemora.vercel.app](https://skemora.vercel.app/).

| Example | Domain | What to inspect | Action |
| --- | --- | --- | --- |
| `Qwen/Qwen3-0.6B` | Language | Search for `q_proj` and compare query, key, and value projection dimensions in Deep view. | [Open&nbsp;Studio](https://skemora.vercel.app/?model=Qwen%2FQwen3-0.6B&preset=3) |
| `google/vit-base-patch16-224` | Vision | Follow a 224×224 image through 16×16 patchification into 196 patch tokens in 3D. | [Open&nbsp;Studio](https://skemora.vercel.app/?model=google%2Fvit-base-patch16-224&view=3d&preset=2) |
| `Qwen/Qwen2.5-VL-7B-Instruct` | Multimodal | Switch between **Vision**, **Projector**, and **Text** to trace visual token fusion. | [Open&nbsp;Studio](https://skemora.vercel.app/?model=Qwen%2FQwen2.5-VL-7B-Instruct&preset=2) |

Start with **Overview** for macro topology, switch to **Modules** to inspect a single block, or use **Deep** to check tensor shapes, masks, and norms. **Compare** places compatible models side by side. The 3D view requires WebGL2; walkthrough animations illustrate the forward pass using simulated activations rather than executing model weights.

> [!NOTE]
> **Inspect a local checkpoint:** Choose **Inspect local .safetensors** on the home page and select your checkpoint shards together with `config.json` or `model_index.json`. The browser parses headers locally in memory—reloading the tab clears them, and shared URLs never upload local files.

## Verification Badges

For remote models, Skemora fetches configuration files and issues HTTP `Range` requests to read SafeTensors headers without downloading full weight files.

| Badge | Meaning |
| --- | --- |
| **SafeTensors Verified** | Tensor metadata was read from SafeTensors headers and passed consistency checks. |
| **Partial Shards** | Only a subset of shards was inspected; treat verified parameter counts as a subtotal. |
| **Config Estimate** | Dimensions and parameter counts were derived from configuration files alone. |
| **Mismatch Warning** | A tensor shape disagrees with the configuration; inspect the flagged tensor directly. |

Coverage spans **18 domain families and 268 subfamilies** verified by automated checks. See [Supported Architectures](docs/SUPPORTED_ARCHITECTURES.md) for current gaps and the [Subfamily Checklist](docs/DETAILED_SUBFAMILY_CHECKLIST.md) for domain-by-domain status.

## Run Locally

Install **Node.js 20+** and **npm**, then run:

```bash
git clone https://github.com/kaushikharsh99/skemora.git
cd skemora
npm --prefix frontend ci
npm run dev
```

Open [localhost:5173](http://localhost:5173) (or the URL printed by Vite). Run `npm run build` to emit the static bundle to `frontend/dist/`.

<details>
<summary><strong>Optional FastAPI server (Python API)</strong></summary>

Use the Python backend (Python 3.11+) for programmatic access to parsed specs, tensor inventories, graphs, and SVG/PNG exports:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e "./backend[dev]"
python -m uvicorn app.main:app --app-dir backend --port 8000
```

Browse [localhost:8000/docs](http://localhost:8000/docs) or [health](http://localhost:8000/api/v1/health). PNG export requires Cairo system libraries. See [CONTRIBUTING.md](CONTRIBUTING.md) for Windows setup.

</details>

<details>
<summary><strong>Run both services with Docker Compose</strong></summary>

```bash
docker compose up --build
```

Open the studio at [localhost:8080](http://localhost:8080) and the API at [localhost:8000/docs](http://localhost:8000/docs).

</details>

## Development Checks

Run from the repository root (`npm run check` and `npm run check:all` use the Python environment above):

| Command | Checks |
| --- | --- |
| `npm run typecheck` | TypeScript strict compilation (`tsc -b`) |
| `npm test` | Frontend unit and modular engine tests (Vitest) |
| `npm run test:backend` | Offline backend tests (Pytest, excluding `live`) |
| `npm run check` | Hygiene, types, tests, build, bundle budget, Python compile, Ruff, and 268-subfamily check |
| `npm run check:all` | Everything above plus the headless Chromium WebGL2 smoke test |

For `npm run check:all`, install Playwright and Chromium first:

```bash
python -m pip install ruff playwright
python -m playwright install chromium --with-deps
npm run check:all
```

## Documentation

| Area | Guides |
| --- | --- |
| Model support | [Supported Architectures](docs/SUPPORTED_ARCHITECTURES.md) · [Model Checklist](docs/MODEL_SUPPORT_CHECKLIST.md) · [Subfamily Checklist](docs/DETAILED_SUBFAMILY_CHECKLIST.md) · [Taxonomy & Roadmap](docs/ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md) |
| Architecture engine | [Engine Architecture](docs/ARCHITECTURE.md) · [Migration Notes](docs/ARCHITECTURE_MIGRATION.md) · [Vision & VLM](docs/VISION_AND_VLM.md) |
| Visualization | [Design System & Theme](docs/DESIGN_SYSTEM.md) · [2D Diagram Layout](docs/DIAGRAMS_2D.md) · [3D Tensor Atlas & Tour](docs/DIAGRAMS_3D_AND_TOUR.md) |
| Extending Skemora | [Add an Architecture or Block](docs/ADDING_ARCHITECTURES.md) · [Add a Curated Showcase](docs/ADDING_CURATED_MODELS.md) |

## Contributing

We follow an **issue-first** workflow: [search existing issues](https://github.com/kaushikharsh99/skemora/issues) or open a new one, and **ask to be assigned** before starting work. Browse [good first issues](https://github.com/kaushikharsh99/skemora/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22) for starter tasks.

- Read [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, architecture boundaries, PR review, and preview labels.
- Use [AGENTS.md](AGENTS.md) as the subsystem and test file map.
- Review [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).

To report an incorrect diagram, click **Report Error** inside the studio (or open an issue with the model ID, view, preset, layer, verification badge, screenshot, and expected tensor shape).

## License

Skemora is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party notices and license details.
