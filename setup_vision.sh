#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
base_python="${1:-python3.10}"
vision_env=envs/text_perception
"$base_python" -m venv "$vision_env"
"$vision_env/bin/python" -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
"$vision_env/bin/python" -m pip install -r requirements-vision.txt
"$vision_env/bin/python" -c 'import cv2, numpy, scipy, skimage, torch; import transformers; print("Vision dependencies OK. CUDA available:", torch.cuda.is_available())'
