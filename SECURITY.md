# Security Policy

## Supported Versions

Skemora is continuously deployed from `main` to [skemora.vercel.app](https://skemora.vercel.app/). Security fixes are applied directly to `main`.

| Version / Branch | Supported |
| --- | --- |
| `main` (live deployment) | Yes |
| Older commits / forks | No |

## Security Model

Skemora is designed to minimize attack surface:

- **Client-side execution:** Model inspection runs directly in the browser with no backend server required for normal use.
- **Header-only SafeTensors reads:** Remote checkpoint inspection uses bounded HTTP `Range` requests for the 8-byte length prefix and JSON header only. If an upstream server ignores `Range` and responds with HTTP `200`, the stream is aborted immediately so multi-GB weight files are not downloaded.
- **Local checkpoint privacy:** Local `.safetensors` and `config.json` files stay in browser memory (`File.slice`) and are never uploaded.
- **Optional FastAPI backend:** Enforces `org/model` validation, per-IP rate limiting (`RATE_LIMIT_PER_MIN`), bounded in-memory caching (`CACHE_TTL`), strict CORS origins (`CORS_ORIGINS`), and SVG sanitization (`sanitize_svg` stripping `<script>`, `<foreignObject>`, inline `on*` handlers, and `javascript:` links).
- **CI & Vercel preview isolation:** External pull requests build inside an isolated GitHub Actions job with **zero secrets** (`.github/workflows/vercel-preview.yml`). Only a maintainer with `write` / `admin` access can trigger deployment of the static `frontend/dist` artifact using repository secrets (`VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`).

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately using **GitHub Security Advisories** at:

`https://github.com/kaushikharsh99/skemora/security/advisories/new`

Include:

1. A concise description of the vulnerability and its impact.
2. Minimal steps to reproduce (or a proof-of-concept URL, config, or SafeTensors header fixture).
3. Affected component (`frontend/`, `backend/`, `.github/workflows/`, or deployment config).

Maintainers aim to acknowledge reports within **72 hours** and coordinate a fix before public disclosure.

## Secret Hygiene

- Never commit `.env` files, `HF_TOKEN`, `VERCEL_TOKEN`, or local filesystem paths.
- Use `.env.example` as a template for optional backend environment variables.
