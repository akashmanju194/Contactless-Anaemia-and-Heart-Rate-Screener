#!/usr/bin/env bash
# Downloads MediaPipe's Face Landmarker model (468-point Face Mesh, ~3.7 MB, Apache-2.0)
set -euo pipefail
cd "$(dirname "$0")/.."
curl -fL -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
echo "Saved models/face_landmarker.task"
