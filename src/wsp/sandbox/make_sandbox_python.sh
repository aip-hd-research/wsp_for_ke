#!/bin/bash
# Stripped Python 3.10 for the agent's ./py: numpy, safetensors, tokenizers only; with "gpu" also cupy, CUDA 12 runtime and shim/libnocomm.so.
#   make_sandbox_python.sh <python3.10 prefix> <target dir> [gpu]; then set WSP_SANDBOX_PY (or WSP_SANDBOX_PY_GPU) to the target dir.
set -euo pipefail
SRC=$(realpath "$1"); DST=$2; GPU=${3:-}
mkdir -p "$DST/bin" "$DST/lib"
cp "$SRC/bin/python3.10" "$DST/bin/"; ln -sf python3.10 "$DST/bin/python"
rsync -a --exclude site-packages --exclude __pycache__ "$SRC/lib/python3.10" "$DST/lib/"
mkdir -p "$DST/lib/python3.10/site-packages"
# shared libraries of the interpreter and its extension modules that live in the source prefix
for f in "$SRC/bin/python3.10" "$SRC"/lib/python3.10/lib-dynload/*.so; do
  ldd "$f" 2>/dev/null | awk '{print $3}' | grep "^$SRC/lib/" || true
done | sort -u | xargs -r -I{} cp -L {} "$DST/lib/"
PKGS="numpy==2.2.6 safetensors==0.8.0 tokenizers==0.23.3"
if [ "$GPU" = gpu ]; then
  PKGS="$PKGS cupy-cuda12x==13.6.0 fastrlock==0.8.4 nvidia-cuda-runtime-cu12==12.9.79 nvidia-cublas-cu12==12.9.3.13
        nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cufft-cu12==11.4.1.4 nvidia-curand-cu12==10.3.10.19
        nvidia-cusolver-cu12==11.7.5.82 nvidia-cusparse-cu12==12.5.10.65 nvidia-nvjitlink-cu12==12.9.86"
  mkdir -p "$DST/shim"
  gcc -shared -fPIC -O2 -o "$DST/shim/libnocomm.so" "$(dirname "$0")/nocomm.c" -ldl
fi
"$SRC/bin/python" -m pip install --no-deps --no-compile --target "$DST/lib/python3.10/site-packages" $PKGS
rm -rf "$DST/lib/python3.10/site-packages/bin"
"$DST/bin/python" -I -c "import ctypes, lzma, bz2, ssl, numpy, safetensors, tokenizers; print('sandbox python ok', numpy.__version__)"
