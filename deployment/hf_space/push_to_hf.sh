#!/usr/bin/env bash
# Stage the API code + inference weights and upload them to a Hugging Face Space.
#
# Docker Spaces and CPU Basic hardware are paid on HF now, so this targets a free
# Gradio-SDK Space on ZeroGPU hardware: app.py (this folder) serves the FastAPI app.
# For any other Docker host use the Dockerfile at the project root instead.
#
# One-time setup:
#   1. Create a Space at https://huggingface.co/new-space  (SDK: Gradio, Blank, ZeroGPU)
#   2. hf auth login            (token with write access)
#   3. In the Space -> Settings -> Variables and secrets, add secrets:
#        PLANT_API_KEY      (the key you will type into the app's Settings screen)
#        ENVIRONMENT=production
#        OPENROUTER_API_KEY (optional, enables the RAG / LLM reasoning step)
#
# Usage: deployment/hf_space/push_to_hf.sh <hf-username>/<space-name>
set -euo pipefail

SPACE="${1:?usage: $0 <hf-username>/<space-name>}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HF="${HF_CLI:-$ROOT/.venv/bin/hf}"
command -v "$HF" >/dev/null 2>&1 || HF=hf

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cd "$ROOT"

# Same file set the Dockerfile COPYs, plus the Space entry point
mkdir -p "$STAGE/deployment" "$STAGE/models/crop_classifier" "$STAGE/data/processed"
cp deployment/hf_space/app.py deployment/hf_space/requirements.txt "$STAGE/"
cp -r config training "$STAGE/"
for d in api agents rag db; do
  [ -d "deployment/$d" ] && cp -r "deployment/$d" "$STAGE/deployment/"
done
rm -rf "$STAGE/deployment/rag/vector_store"
find "$STAGE" -name __pycache__ -type d -prune -exec rm -rf {} +
cp models/crop_classifier/best.pt models/crop_classifier/class_to_idx.json "$STAGE/models/crop_classifier/"
for crop_dir in models/disease_classifier/*/; do
  crop="$(basename "$crop_dir")"
  mkdir -p "$STAGE/models/disease_classifier/$crop"
  cp "$crop_dir/best.pt" "$crop_dir/class_to_idx.json" "$STAGE/models/disease_classifier/$crop/"
done
cp data/processed/manifest.csv "$STAGE/data/processed/"

# Space card: Gradio SDK runs app.py, which serves the API on port 7860
cat > "$STAGE/README.md" <<'EOF'
---
title: Agrishield Plant Api
emoji: 🌿
colorFrom: green
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: AgriShield plant disease detection API
---

FastAPI backend for the AgriShield plant disease detection app. Health check: `/health`.
EOF

echo "Staged $(du -sh "$STAGE" | cut -f1) -> uploading to Space $SPACE"
"$HF" upload "$SPACE" "$STAGE" . --repo-type space --commit-message "Deploy plant disease API"
echo "Done. The Space builds in a few minutes; API URL: https://$(echo "$SPACE" | tr '/_' '--' | tr 'A-Z' 'a-z').hf.space"
