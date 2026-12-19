<h1 align="center">Skemora</h1>

<p align="center">
  Explore neural network architectures in 2D and 3D, then follow a forward pass one step at a time.
</p>

<p align="center">
  <a href="https://skemora.vercel.app/"><strong>Open Skemora</strong></a> ·
  <a href="docs/media/demo.mp4">Watch the demo</a> ·
  <a href="#run-locally">Run locally</a> ·
  <a href="#documentation">Documentation</a>
</p>

<p align="center">
  <a href="https://github.com/kaushikharsh99/skemora/actions/workflows/ci.yml"><img src="https://github.com/kaushikharsh99/skemora/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status on main"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-334155" alt="Apache License 2.0"></a>
</p>

Skemora builds interactive diagrams from Hugging Face model configurations and SafeTensors metadata. Use it to trace a residual connection, inspect the dimensions of an attention head, or compare how two models process the same kind of input.

The studio runs in your browser. You can start with a public model or inspect a local checkpoint without setting up a Python server.

| 2D architecture diagram | 3D tensor atlas |
| :---: | :---: |
| [![Qwen4 diagram showing the repeated transformer block and its connections](docs/media/showcase-2d.jpg)](docs/media/showcase-2d.jpg) | [![Qwen4 tensor atlas showing the relative sizes and positions of model components](docs/media/showcase-3d.jpg)](docs/media/showcase-3d.jpg) |

## Explore a model

Choose a starting point below, or paste a public Hugging Face model ID or URL into the [studio](https://skemora.vercel.app/).

| Open an example | What to look for |
| --- | --- |
| [Qwen3 0.6B · Language](https://skemora.vercel.app/?model=Qwen%2FQwen3-0.6B&preset=3) | Search for `q_proj` and compare the query projection with the key and value projections. |
| [ViT-Base · Vision](https://skemora.vercel.app/?model=google%2Fvit-base-patch16-224&view=3d&preset=2) | Follow a 224 × 224 image through the patch embedding. Each 16 × 16 patch becomes one of 196 patch tokens. |
| [Qwen2.5-VL · Vision and language](https://skemora.vercel.app/?model=Qwen%2FQwen2.5-VL-7B-Instruct&preset=2) | Switch between **Vision**, **Projector**, and **Text** to see how visual features enter the language model. |

Start with **Overview** to see the whole model. Switch to **Modules** to inspect a block, or **Deep** to examine tensor shapes, attention masks, and normalization. The 3D view requires WebGL2.

- **Watch Live Explanation** walks through the computation. Switch between the 3D walkthrough and step cards without losing your place.
- **Compare** shows compatible architectures side by side, including layer counts, hidden dimensions, and attention settings.
- **Share view link** preserves the selected tensor spacing in 3D. Older links open with **Standard** spacing.
- **Export** saves a diagram as SVG for editing or PNG for a slide or document.

The walkthrough simulates the forward pass. Its animations and example attention scores illustrate how the architecture works. They do not measure activations from a running checkpoint.

### Inspect a local checkpoint

Choose **Inspect local .safetensors** on the home page. Select the checkpoint files together with `config.json` or `model_index.json` when available. For a sharded checkpoint, select every shard. The browser reads the file headers locally.

Local imports stay in memory only—reloading the same tab clears them, so you will need to select the files again. A shared link cannot transfer those files to another browser. Use an exported diagram to share the result.

### Read the verification badges

For remote models, the browser requests configuration files and uses HTTP range requests to inspect SafeTensors headers. The inspector distinguishes information read from the checkpoint from estimates derived from the configuration.

| Badge | How to interpret it |
| --- | --- |
| **SafeTensors Verified** | The studio found tensor metadata and its checks passed. The badge does not certify every architectural detail or the weight values. |
| **Partial Shards** | Only part of the checkpoint was inspected. Treat the verified parameter count as a subtotal. |
| **Config Estimate** | The studio used the model configuration to estimate dimensions or parameter counts. |
| **Mismatch Warning** | A tensor shape conflicts with the configuration. Check the reported tensor before relying on the diagram. |

The catalog covers **18 model families and 268 subfamilies**. Detail varies by architecture and available metadata. See the [support matrix](docs/SUPPORTED_ARCHITECTURES.md) for known gaps and the [subfamily checklist](docs/DETAILED_SUBFAMILY_CHECKLIST.md) for coverage by domain.

## Run locally

Install **Node.js 20 or later** and **npm**, then run the following commands.

```bash
git clone https://github.com/kaushikharsh99/skemora.git
cd skemora
npm --prefix frontend ci
npm run dev
```

Open [localhost:5173](http://localhost:5173) or the address printed by Vite. To build the static site, run `npm run build`. Vite writes the result to `frontend/dist/`.

<details>
<summary><strong>Optional FastAPI server</strong></summary>

Use the Python API for programmatic access to architecture data, tensor inventories, graphs, and diagram exports. From the repository root, use Python 3.11 or later. The commands below use a macOS or Linux shell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e "./backend[dev]"
python -m uvicorn app.main:app --app-dir backend --port 8000
```

Browse the [API reference](http://localhost:8000/docs) or check [server health](http://localhost:8000/api/v1/health). PNG export requires the Cairo system libraries. See the [contributor guide](CONTRIBUTING.md) for prerequisites and Windows setup.

</details>

<details>
<summary><strong>Run both services with Docker Compose</strong></summary>

```bash
docker compose up --build
```

Open the [studio on port 8080](http://localhost:8080) and the [API on port 8000](http://localhost:8000/docs).

</details>

## Development checks

Run these commands from the repository root. The backend and combined checks use the Python environment described above.

| Command | What it checks |
| --- | --- |
| `npm run typecheck` | TypeScript types |
| `npm test` | Frontend unit and integration tests |
| `npm run test:backend` | Backend tests excluding cases marked as live |
| `npm run check` | Repository hygiene, types, tests, production build, bundle size, Python compilation, Ruff when installed, and the subfamily checklist |
| `npm run check:all` | All of the above plus the Chromium WebGL2 smoke test |

For the full suite, install the browser test dependencies in the active Python environment (on Linux, `--with-deps` installs required Chromium system libraries and may require administrator rights).

```bash
python -m pip install ruff playwright
python -m playwright install chromium --with-deps
npm run check:all
```

## Documentation

| Topic | Guides |
| --- | --- |
| Model support | [Supported architectures](docs/SUPPORTED_ARCHITECTURES.md) · [Model checklist](docs/MODEL_SUPPORT_CHECKLIST.md) · [Taxonomy and roadmap](docs/ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md) |
| Architecture engine | [Configuration and tensor mapping](docs/ARCHITECTURE.md) · [Vision and multimodal models](docs/VISION_AND_VLM.md) |
| Visualization | [2D diagram layout](docs/DIAGRAMS_2D.md) · [3D rendering and walkthroughs](docs/DIAGRAMS_3D_AND_TOUR.md) |
| Extending the catalog | [Add an architecture](docs/ADDING_ARCHITECTURES.md) · [Add a curated model](docs/ADDING_CURATED_MODELS.md) |

## Contributing

Browse [good first issues](https://github.com/kaushikharsh99/skemora/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22) or [search existing reports](https://github.com/kaushikharsh99/skemora/issues) before starting work. The [contributor guide](CONTRIBUTING.md) covers setup and review. The [repository map](AGENTS.md) points to the files and tests for each subsystem.

To report an incorrect diagram, include the model ID, view, detail preset, layer, and verification badge. A screenshot and the expected tensor shape help maintainers reproduce the discrepancy.

## License and attribution

Skemora is licensed under [Apache 2.0](LICENSE). Parts of the Python engine adapt [llmviz by Hesham Haroon](https://github.com/h9-tec/llmviz). See [NOTICE](NOTICE) for attribution and modification details.
