# Adding Architectures & Blocks to Skemora

Skemora compiles models through a strictly layered modular pipeline (`ModelEvidence -> Shape Algebra -> Vertical BlockPlugins -> BlockGraphIR -> Layout Solvers -> DataProbe + 3D Atlas`) so almost every new Hugging Face checkpoint resolves automatically on Day 0 via SafeTensors + `config.json`.

Before opening a pull request, read [CONTRIBUTING.md](../CONTRIBUTING.md) (open an issue and ask to be assigned before starting work). When extending the catalog or introducing brand-new mechanisms, choose the smallest matching recipe below.

---

## Recipe 1: Adding a New Sub-Family (~30 lines, pure data)

Use when an architecture reuses existing neural mechanisms (`attention`, `mla`, `ssm`, `mlp`, `moe`, `norm`, `io`, `vision-tower`, `projector`, `vae`, `dit`, `unet`, `audio`, `specialized`).

1. Add a declarative entry inside `frontend/src/modular/subfamilies/<domain>/subfamilies.ts` (one `subfamilies.ts` per domain folder such as `text`, `vision`, `audio`, `multimodal`, etc.):
   - Specify `id` (e.g. `text.causal_new_hybrid`), `domainFamily`, `title`, and `detection` signatures (`modelTypes`, `architectures`, `tensorPatterns`, `configKeys`).
   - Declare reusable topology nodes (`opKind`, `componentKind`, `shapeStr`, `formula`, `subSteps`) or native transformer flags (`usesNativeTransformerRenderer: true`).
2. Rebuild the generated subfamily indices and verify coverage:

```bash
./frontend/node_modules/.bin/vite-node scripts/build_subfamily_index.ts
python3 scripts/test_detailed_subfamilies.py --all
npm --prefix frontend test
```

The generated files `frontend/src/modular/subfamilies/index.generated.ts` and `backend/app/engine/subfamilies.generated.json` also refresh automatically during `npm run dev` and `npm run build` (`predev` / `prebuild` hooks).

---

## Recipe 2: Adding a Flagship Architecture or Side Branches via `defineArchitecture()` (~40 lines)

Use when composing existing Layout Solvers (`spine`, `cycle`, `dual_column`, `multi_branch`, `hourglass`) and vertical `BlockPlugin`s, optionally mounting **side branches** (`MTP Head`, `N-Gram Memory`, auxiliary heads) cleanly in BOTH 2D and 3D without editing solvers or WebGL code:

```ts
// frontend/src/modular/grammar/<arch-slug>.ts
import { defineArchitecture } from './define'

export const MY_NEW_ARCH = defineArchitecture({
  id: 'my-hybrid-mtp',
  displayName: 'Hybrid DeltaNet + MoE + MTP',
  familyId: 'text',
  solverId: 'cycle',
  match: {
    modelTypes: ['my_hybrid_moe'],
    requiredTensors: ['mtp_head\\.weight'],
  },
  stem: 'block.io',
  backbone: {
    blocks: ['block.norm', 'block.ssm', 'block.attention', 'block.moe'],
    cyclePattern: 'periodic',
  },
  head: ['block.norm', 'block.io'],
  branches: [
    {
      id: 'mtp_head',
      attachTo: 'head',
      placement: 'side_branch',
      blockId: 'block.io',
      label: 'MTP Lookahead Head',
      badge: 'MTP',
      sublabel: 'Speculates t+2 token from final hidden state',
      narration: 'Predicts future token t+2 for speculative decoding.',
    },
  ],
  storyOverrides: {
    highlightBlockIds: ['block.ssm', 'block.moe', 'mtp_head'],
  },
})
```

For single-repo editorial showcases (badges, callouts, `stageOverrides`, `narrationOverrides`, `branches`), add a sparse file in `frontend/src/modular/custom/showcases/<slug>.ts` and run `./frontend/node_modules/.bin/vite-node scripts/build_catalog_index.ts`. See [ADDING_CURATED_MODELS.md](./ADDING_CURATED_MODELS.md).

---

## Recipe 3: Adding a Brand-New Mechanism as a Self-Contained Vertical `BlockPlugin`

Use **only** when introducing a genuinely new neural block whose 2D internals, 3D geometry, or Live Explanation beats do not exist in any of the 14 folders under `frontend/src/modular/blocks/`.

Create ONE folder `frontend/src/modular/blocks/<block_name>/`:

| File | Responsibility | Rules |
| --- | --- | --- |
| `detect.ts` | Detect mechanism & typed dimensions from `ArchSpec` / `BlockDetectContext` | Zero `three`, `react`, `visualization/`, `api.ts`, or `any` |
| `build2d.ts` | Build Preset 1/2/3 `SemanticNode` subtree | Zero layout coordinates or SVG rendering |
| `choreography.ts` | Emit `FlowStage[]`, `WalkthroughStep[]`, `narrateStage()`, and optional `composableBlueprints` | Quantitative + contrastive narration; set `noveltyScore: 3` for flagship innovations |
| `atlas3d.ts` | Register `BlockPlugin3D` via `registerBlock3D()` owning matching 3D meshes & `ownedFlowIds` | Imported ONLY by `visualization/diagram/atlas/` so `vendor-three` stays lazy |
| `index.ts` | Export and wire `BlockPlugin<Detected>` | Register once in `frontend/src/modular/blocks/index.ts` |

Finally, run the full repository verification gate before opening a pull request:

```bash
npm run check:all
```

(`npm run check:all` runs `bash scripts/pre_pr_check.sh --all`, including `scripts/test_detailed_subfamilies.py --all` and the Chromium WebGL2 smoke test.)
