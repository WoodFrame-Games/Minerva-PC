#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
MINERVA_HOME="${MINERVA_HOME:-$HOME/minerva}"
PIN="${LLAMA_CPP_COMMIT:-e087c6c4e7bf6b773a6d3cf6c5bdd41fa6d9e2c1}"
cd "$MINERVA_HOME"

if ! command -v cmake >/dev/null 2>&1; then
  pkg install -y cmake
fi
if [ ! -d llama.cpp/.git ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git llama.cpp
fi

# Pin the third-party source without destroying local edits.
if [ "$(git -C llama.cpp rev-parse HEAD)" != "$PIN" ]; then
  git -C llama.cpp fetch --depth 1 origin "$PIN"
  git -C llama.cpp checkout "$PIN"
fi

# Local-only patch: avoid bionic static-destructor segfault on exit.
PATCH_FILE="$MINERVA_HOME/patches/llama_cli_exit.patch"
if grep -q '_exit(rc)' llama.cpp/tools/cli/main.cpp; then
  echo "PATCH_OK (already applied)"
elif git -C llama.cpp apply --check "$PATCH_FILE"; then
  git -C llama.cpp apply "$PATCH_FILE"
  echo "PATCH_OK (applied)"
else
  echo "FATAL: local patch does not apply - refusing to build unpatched tree" >&2
  exit 1
fi

CFLAGS_ARM="-march=armv8.2-a+fp16+dotprod"
rm -rf llama.cpp/build
cmake -S llama.cpp -B llama.cpp/build \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DCMAKE_C_FLAGS="$CFLAGS_ARM" \
  -DCMAKE_CXX_FLAGS="$CFLAGS_ARM" \
  -DLLAMA_CURL=OFF \
  -DGGML_OPENCL=OFF \
  -DGGML_VULKAN=OFF
cmake --build llama.cpp/build -j8 --target llama-cli llama-server
echo "BUILD_OK (llama.cpp pinned at $PIN)"
ls -lh llama.cpp/build/bin/llama-cli llama.cpp/build/bin/llama-server
