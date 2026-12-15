#!/usr/bin/env bash
set -euo pipefail

echo "[setup_vm] Preparing Ubuntu 24.04 VM for Pure Blender 4.2 LTS Cycles Render Farm..."

NEED_APT=0
command -v ffmpeg >/dev/null 2>&1 || NEED_APT=1
command -v xvfb-run >/dev/null 2>&1 || NEED_APT=1

if [ "$NEED_APT" -eq 1 ]; then
  sudo apt-get clean
  sudo apt-get \
    -o Acquire::http::Pipeline-Depth=0 \
    -o Acquire::http::No-Cache=true \
    -o Acquire::BrokenProxy=true \
    update -qq
  sudo apt-get \
    -o Acquire::http::Pipeline-Depth=0 \
    -o Acquire::http::No-Cache=true \
    -o Acquire::BrokenProxy=true \
    install -y -qq --fix-missing ffmpeg xvfb libxrender1 libxi6 libxkbcommon0 libsm6 libice6 libgl1
fi

BLENDER42_BIN="/home/antigravity/tools/blender42/blender"
if [ ! -x "$BLENDER42_BIN" ]; then
  echo "[setup_vm] Installing Official Blender 4.2 LTS (Cycles + AgX + Intel OpenImageDenoise)..."
  BLENDER_TAR="$(curl -fsSL https://download.blender.org/release/Blender4.2/ | grep -oE 'blender-4\.2\.[0-9]+-linux-x64\.tar\.xz' | sort -V | tail -n 1)"
  curl -fsSL "https://download.blender.org/release/Blender4.2/$BLENDER_TAR" -o /tmp/blender42.tar.xz
  mkdir -p /home/antigravity/tools/blender42
  tar -xJf /tmp/blender42.tar.xz -C /home/antigravity/tools/blender42 --strip-components=1
  rm -f /tmp/blender42.tar.xz
fi

BLENDER_PY="$(ls /home/antigravity/tools/blender42/4.2/python/bin/python3* | head -n 1)"
"$BLENDER_PY" -c "import PIL, scipy" >/dev/null 2>&1 || {
  "$BLENDER_PY" -m ensurepip >/dev/null 2>&1 || true
  "$BLENDER_PY" -m pip install -q pillow scipy
}

python3 -c "import numpy, scipy, PIL" >/dev/null 2>&1 || pip install -q numpy scipy pillow imageio-ffmpeg

echo "[setup_vm] Ready! $($BLENDER42_BIN --version | head -n 1) | $(ffmpeg -version | head -n 1)"
