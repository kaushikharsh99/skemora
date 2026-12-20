# Adding Curated Showcases, Primitives & Sub-Families

Skemora resolves any Hugging Face checkpoint automatically through its 4-tier cascade (`Level 0 Foundation Primitives` -> `Level 1 Archetypes` -> `Level 2 268 Sub-Families` -> `Level 3 Sparse Flagship Showcases`) by fusing `config.json` + SafeTensors manifests.

Before opening a pull request, read [CONTRIBUTING.md](../CONTRIBUTING.md) (open an issue and ask to be assigned first). For declarative `defineArchitecture()` specs and vertical `BlockPlugin`s, see [ADDING_ARCHITECTURES.md](./ADDING_ARCHITECTURES.md).

Because every standard Hugging Face checkpoint renders out-of-the-box without a catalog entry, **only add a Level-3 Showcase when adding genuine non-weight value** that SafeTensors and `config.json` alone cannot express.

## 1. Scaffolding a New Level-3 Showcase

```bash
npm --prefix frontend run new:model -- <hf-repo-id>
```

This creates `frontend/src/modular/custom/showcases/<slug>.ts` after probing dual-source evidence and prints the resolved `archetypeId`, `subfamilyId`, and live `Stage IDs`.

Every file under `frontend/src/modular/custom/showcases/*.ts` is enforced by `frontend/src/modular/__tests__/custom-showcases.test.ts`:
- Must declare unique `repoIds`, a valid `subfamilyId` from the 268 sub-families, `architectureSummary` (> 20 chars), and >= 2 `distinctiveMechanisms`.
- Must include at least one real customization (`stageOverrides`, `narrationOverrides`, `customBuild`, or detailed `liveExplanationFocus`). Metadata-only stubs fail CI.
- Keep zero raw SVG, JSX, or hardcoded coordinates inside Level-3 showcase modules.

### Choosing `mode: 'polish' | 'bespoke'`
- `mode: 'polish'`: Inherits 100% from its Level-1 Archetype & Level-2 Sub-Family, adding quantitative callouts, `stageOverrides` (`label`, `badge`, `formula`, `summary`, `innerBlocks`), or `narrationOverrides` keyed by `FlowStage.id` (exact match or prefix match, e.g. `flow_mmdit_joint`).
- `mode: 'bespoke'`: Also routes the repo explicitly to its designated `subfamilyId` / `archetypeId` (e.g., `2Noise/ChatTTS` routing to `audio_cascade` / `audio.flow_diffusion_tts`) and optionally runs `customBuild(ctx)` to refine `ArchSpec`.

Indices rebuild automatically on `npm run dev` / `npm run build` (`predev` / `prebuild`), or explicitly via:

```bash
./frontend/node_modules/.bin/vite-node scripts/build_catalog_index.ts
```

## 2. Adding a Reusable Mechanism (Level-0 Primitive)

If a model introduces a reusable architectural block (new attention mechanism, norm, state mixer, or head):
1. Add a `ComponentPrimitive` in `frontend/src/modular/primitives/` matching real tensor patterns & config scalars.
2. Declare its canonical 3D `atlasFlowIds`, `enrichFlowStage` metadata, and contrastive quantitative `narrate`.
3. Register it in `frontend/src/modular/primitives/index.ts`.

If the mechanism also needs bespoke 2D subtree geometry and 3D Atlas blocks, create a vertical `BlockPlugin` under `frontend/src/modular/blocks/` instead (see [ADDING_ARCHITECTURES.md](./ADDING_ARCHITECTURES.md#recipe-3-adding-a-brand-new-mechanism-as-a-self-contained-vertical-blockplugin)).

## 3. Adding or Updating a Sub-Family (Level-2)

1. Edit the appropriate domain module in `frontend/src/modular/subfamilies/<domain>/subfamilies.ts`.
2. Refresh `frontend/src/modular/subfamilies/index.generated.ts` and `backend/app/engine/subfamilies.generated.json`:

```bash
./frontend/node_modules/.bin/vite-node scripts/build_subfamily_index.ts
```

3. Verify `python3 scripts/test_detailed_subfamilies.py --all` (`268+` passing) and `npm --prefix frontend test`.
