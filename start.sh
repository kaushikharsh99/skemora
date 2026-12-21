#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'kill 0' EXIT INT TERM
pip install -q -e ./backend
npm --prefix frontend install
uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 &
npm --prefix frontend run dev -- --host 0.0.0.0 --port 5173
