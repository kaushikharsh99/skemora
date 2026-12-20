---
name: Request for a Subfamily
about: Request support for a missing model architecture or subfamily when a Hugging Face repository is unavailable or unsupported
title: "[Request for a Subfamily]: "
labels: model-support, enhancement
---

## Model Repository

- **Public Hugging Face Model ID**: (e.g. `org/model-name` — ungated repos allow unauthenticated header checks)
- **Status / Error**: (e.g. `Architecture Unavailable`, `HTTP 401 / 403 / 404`, `Unsupported config`)

## Requested Subfamily / Architecture

- **Suspected Domain / Modality**: `LLM` | `Vision` | `Multimodal / VLM` | `Diffusion / Video` | `Spatial 3D` | `Audio` | `Other`
- **Config Hints**: (`model_type`, `architectures`, or `_class_name` from `config.json` / `model_index.json` if available)
- **Requested Scope**: `New Subfamily` | `Config / Pipeline Adapter` | `Vertical BlockPlugin` | `Flagship Showcase`

## Additional Context

Describe the distinctive components, tensor key patterns (from `model.safetensors.index.json`), shapes, or live explanation steps to support.
