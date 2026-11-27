#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd "$HOME/minerva"
if ! command -v cmake >/dev/null 2>&1; then
  pkg install -y cmake
fi
if [ ! -d llama.cpp/.git ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git llama.cpp
fi
# Android/bionic crashes in static destructors after llama.cpp teardown.
# Use _exit in the local launcher only; this is not an upstream patch.
if ! grep -q '_exit(rc)' llama.cpp/tools/cli/main.cpp; then
  cat > llama.cpp/tools/cli/main.cpp <<'EOF'
#include <cstdio>
#include <unistd.h>

int llama_cli(int argc, char ** argv);

int main(int argc, char ** argv) {
    int rc = llama_cli(argc, argv);
    std::fflush(nullptr);
    _exit(rc);
}
EOF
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
echo "BUILD_OK"
ls -lh llama.cpp/build/bin/llama-cli llama.cpp/build/bin/llama-server
