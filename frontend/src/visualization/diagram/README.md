# Diagram Workspace (`visualization/diagram/`)

Unified client-side interactive workspace rendering synchronized **2D SVG architecture diagrams**, **Three.js WebGL2 3D Tensor Atlas** scenes, and the **Watch Live Explanation** launch card.

- `DiagramView.tsx` & `CustomModelRequestModal.tsx`: Orchestrates dual-source fetching (`shared/api/api.ts` + `modular/evidence/loader.ts` fusing `config.json` and SafeTensors headers), 2D/3D switching, Presets `1..3`, VLM stage filters (`All | Vision | Projector | Text`), Vision/Text layer pickers, full-tree search, Focus Mode, Compare modal, high-DPI SVG/PNG export, `Architecture Unavailable` error recovery (`Retry` + secondary `Request Architecture` button opening GitHub's `Request for a Subfamily` template), and a unified `Report Error` workflow. Passes `paused={showInference}` to the background `Scene3DCanvas` while the Live Explanation dialog is open.
- `Scene3DCanvas.tsx`, `scene3dModels.ts`, `scene3dNarration.ts`, & `studioLighting.ts`: WebGL2 `GLSL3` renderer powered by the modular plugin system in `atlas/` and lazy `BlockPlugin3D` modules (`modular/blocks/*/atlas3d.ts`), Orbit / Right-or-Shift Pan / Zoom controls, and the `stepTourClock` playback state machine.
- `FamilyRepresentation.tsx` & `SubfamilyRepresentation.tsx`: Domain family (Tier 1) and subfamily (Tier 2) overview cards and trait previews.
- `atlas/`: Modular 3D layout & animation plugin registries (`plugins.ts`, `builtins.ts`, `animators.ts`, `topologies.ts`, `composableAtlas.ts`, `structuralAtlas.ts`, `domainFamilies/`).

See [docs/DIAGRAMS_2D.md](../../../../docs/DIAGRAMS_2D.md) and [docs/DIAGRAMS_3D_AND_TOUR.md](../../../../docs/DIAGRAMS_3D_AND_TOUR.md) for architecture details and extension guidelines.
