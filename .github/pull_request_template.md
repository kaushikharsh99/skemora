## Summary

Describe what this pull request changes and why.

- **Related issue:** `Closes #<issue-number>` (contributors should open or claim an issue and be assigned before starting work; see [CONTRIBUTING.md](../CONTRIBUTING.md))

## Changes Made

- ...

## Scope & Subsystems Touched

- [ ] Modular Engine (`frontend/src/modular/{evidence,blocks,primitives,archetypes,solvers,graph,choreography,subfamilies,custom,grammar}/`)
- [ ] Core Spec, Families & SafeTensors (`frontend/src/engine/spec.ts`, `families/*`, `structural/*`, `graph/*`, `shared/api/*`)
- [ ] 2D Semantic & Composable Rendering (`frontend/src/engine/semantic/*`, `engine/render/*`, `engine/domains/*`)
- [ ] 3D WebGL2 Canvas, Atlas & Live Explanation (`frontend/src/visualization/diagram/*`, `visualization/inference/*`)
- [ ] App Shell, Theme, Icons & UI (`frontend/index.html`, `frontend/public/*`, `App.tsx`, `style.css`, `shared/ui/Icons.tsx`)
- [ ] Optional Backend Parity (`backend/app/*`, `backend/tests/*`)
- [ ] Documentation, Scripts, Build or CI

## Verification Checklist

- [ ] `npm run check` passes locally (hygiene, `tsc -b`, `vitest run`, `vite build`, bundle budget, backend `compileall`/`ruff`/`pytest`, subfamily gate)
- [ ] `npm run check:all` passes when UI, 2D/3D engines, shaders, or camera flow changed (includes Playwright WebGL2 E2E smoke test)
- [ ] Relevant documentation updated (see `AGENTS.md` Section 6)
- [ ] Zero fabricated dimensions, parameter counts, or masks (provenance badges preserved)
- [ ] Zero Unicode emojis in `frontend/src/**` and `backend/app/**`
