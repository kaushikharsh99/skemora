# Visual Baselines, Accessibility Audit & Bundle Trend Guide

Skemora tracks UI stability across Desktop (`1440x900`), Tablet (`768x1024`), and Mobile (`390x844`) in both Light and Dark themes using offline Playwright captures against mocked Hugging Face fixtures.

## Running Locally

```bash
npm run build
npm run bundle:report   # Compare dist/assets against tests/bundle-baseline.json
npm run test:visual     # Run visual regression, axe-core contrast, and keyboard audit
npm run canary:hf       # Probe representative live Hugging Face configs and headers
```

## Updating Baselines Intentionally

When an intentional visual redesign or layout improvement changes rendered screenshots or bundle sizes:

```bash
npm run build
python3 scripts/visual_a11y_audit.py --update-baselines
node scripts/bundle_size_report.mjs --write-baseline
```

Inspect the updated PNG thumbnails in `tests/visual-baselines/` and `tests/bundle-baseline.json` carefully before committing them alongside your UI pull request.

## Diff Artifacts & Thresholds

- `scripts/visual_a11y_audit.py` writes `tests/visual-artifacts/*_diff.png`, `*_actual.png`, and `audit-report.json` (gitignored) when drift occurs.
- Default pixel-drift tolerances: `3.5%` on DOM views (`home`, `gallery`, `studio2d`) and `8.0%` on WebGL2 views (`studio3d`, `tour3d`) to absorb minor CPU SwiftShader variance across environments.
- Accessibility runs bundled `axe-core` offline (zero CDN calls) for WCAG 2.1 AA contrast, labels, button names, ARIA validity, and keyboard `Tab` traversal.

## Nightly Live Hugging Face Canary

`.github/workflows/hf-canary.yml` runs nightly (`04:17 UTC`) and via manual dispatch as a non-blocking workflow. It verifies `config.json` / `model_index.json` availability and SafeTensors `Range: bytes=0-65535` header framing without downloading model weights.
