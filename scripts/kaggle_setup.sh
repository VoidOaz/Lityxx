#!/usr/bin/env bash
set -euo pipefail

# Lityx (LAI1) Kaggle / Linux Installer — pulls from https://github.com/VoidOaz/Lityxx
# Auto-enables all available CUDA GPUs (e.g. 2x T4 on Kaggle) + CPU AVX2+FMA hybrid (incl. i5-13420H).

REPO_URL="https://github.com/VoidOaz/Lityxx.git"
REPO_API="https://api.github.com/repos/VoidOaz/Lityxx/releases/latest"
LITYX_ROOT="/opt/lityx"
LX_HOME="${HOME}/.lityx"
WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

echo "[Lityx] Preparing directories..."
mkdir -p "$LITYX_ROOT" "$LX_HOME/bin"

# 1. Try downloading the latest .vsix release asset first; fall back to cloning the GitHub repo
GOT_VSIX=0
if command -v curl >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
  VSIX_URL="$(curl -fsSL "$REPO_API" 2>/dev/null | python3 -c '
import sys, json
try:
    d = json.load(sys.stdin)
    for a in d.get("assets", []):
        if a.get("name", "").endswith(".vsix"):
            print(a.get("browser_download_url", ""))
            break
except Exception:
    pass
' || true)"
  if [[ -n "$VSIX_URL" ]]; then
    echo "[Lityx] Downloading release VSIX: $VSIX_URL"
    if curl -fsSL "$VSIX_URL" -o "$WORKDIR/Lityx.vsix"; then
      python3 -c '
import zipfile, sys
with zipfile.ZipFile(sys.argv[1], "r") as z:
    z.extractall(sys.argv[2])
' "$WORKDIR/Lityx.vsix" "$WORKDIR/vsix_out"
      rm -rf "$LITYX_ROOT"/*
      cp -r "$WORKDIR/vsix_out/extension/"* "$LITYX_ROOT/"
      GOT_VSIX=1
    fi
  fi
fi

if [[ "$GOT_VSIX" == "0" ]]; then
  echo "[Lityx] Cloning $REPO_URL ..."
  git clone --depth 1 "$REPO_URL" "$WORKDIR/repo"
  if ls "$WORKDIR/repo"/*.vsix >/dev/null 2>&1; then
    VSIX_FILE="$(ls "$WORKDIR/repo"/*.vsix | head -n 1)"
    echo "[Lityx] Extracting repository VSIX: $(basename "$VSIX_FILE")"
    python3 -c '
import zipfile, sys
with zipfile.ZipFile(sys.argv[1], "r") as z:
    z.extractall(sys.argv[2])
' "$VSIX_FILE" "$WORKDIR/vsix_out"
    rm -rf "$LITYX_ROOT"/*
    cp -r "$WORKDIR/vsix_out/extension/"* "$LITYX_ROOT/"
  elif [[ -d "$WORKDIR/repo/vscode-lityx" ]]; then
    rm -rf "$LITYX_ROOT"/*
    cp -r "$WORKDIR/repo/vscode-lityx/"* "$LITYX_ROOT/"
    if [[ -d "$WORKDIR/repo/compiler" && ! -d "$LITYX_ROOT/compiler" ]]; then
      cp -r "$WORKDIR/repo/compiler" "$LITYX_ROOT/compiler"
    fi
  elif [[ -d "$WORKDIR/repo/compiler" ]]; then
    rm -rf "$LITYX_ROOT"/*
    cp -r "$WORKDIR/repo/compiler" "$LITYX_ROOT/compiler"
  else
    echo "[Lityx] ERROR: Repository layout not recognized (no .vsix, vscode-lityx/, or compiler/)." >&2
    exit 1
  fi
fi

COMPILER_DIR="$LITYX_ROOT/compiler"
if [[ ! -f "$COMPILER_DIR/cpp-vm/lityx_fast_vm.cpp" ]]; then
  echo "[Lityx] ERROR: compiler/cpp-vm/lityx_fast_vm.cpp not found under $LITYX_ROOT" >&2
  exit 1
fi

# 2. Ensure C++17 compiler is present
if ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
  echo "[Lityx] Installing g++..."
  apt-get update -qq && apt-get install -y -qq g++ >/dev/null
fi
CXX="g++"
command -v clang++ >/dev/null 2>&1 && CXX="clang++"

# 3. Compile native lx-fast (includes LAI1, CUDA/cuBLAS multi-GPU + CPU AVX2+FMA hybrid)
echo "[Lityx] Compiling native lx-fast with $CXX (-O3 -funroll-loops)..."
"$CXX" -std=c++17 -O3 -funroll-loops \
  -I"$COMPILER_DIR/cpp-runtime/include" \
  "$COMPILER_DIR/cpp-vm/lityx_fast_vm.cpp" \
  -o "$LITYX_ROOT/lx-fast" \
  -lpthread -ldl

# 3b. Compile optional resident Multi-GPU CUDA + cuBLAS trainer (liblityx_cuda.so) when nvcc is available
NVCC_BIN=""
if command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
fi
if [[ -n "$NVCC_BIN" && -f "$COMPILER_DIR/cpp-runtime/src/lityx_cuda_trainer.cu" ]]; then
  GPU_ARCH=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' || true)"
    if [[ "$CC_RAW" =~ ^[0-9]+$ ]]; then
      GPU_ARCH="-arch=sm_${CC_RAW}"
    fi
  fi
  echo "[Lityx] Compiling resident Multi-GPU CUDA engine (liblityx_cuda.so) with $NVCC_BIN ${GPU_ARCH:-multi-arch}..."
  NVCC_OK=0
  if [[ -n "$GPU_ARCH" ]]; then
    if "$NVCC_BIN" -O3 -std=c++17 "$GPU_ARCH" --shared -Xcompiler -fPIC \
      "$COMPILER_DIR/cpp-runtime/src/lityx_cuda_trainer.cu" \
      -o "$LITYX_ROOT/liblityx_cuda.so" -lcublas -lcudart; then
      NVCC_OK=1
    fi
  else
    if "$NVCC_BIN" -O3 -std=c++17 \
      -gencode arch=compute_75,code=sm_75 \
      -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_86,code=sm_86 \
      -gencode arch=compute_89,code=sm_89 \
      --shared -Xcompiler -fPIC \
      "$COMPILER_DIR/cpp-runtime/src/lityx_cuda_trainer.cu" \
      -o "$LITYX_ROOT/liblityx_cuda.so" -lcublas -lcudart; then
      NVCC_OK=1
    fi
  fi
  if [[ "$NVCC_OK" == "1" ]]; then
    cp "$LITYX_ROOT/liblityx_cuda.so" "$LX_HOME/bin/liblityx_cuda.so"
    echo "[Lityx] Resident CUDA engine ready: $LITYX_ROOT/liblityx_cuda.so"
  else
    rm -f "$LITYX_ROOT/liblityx_cuda.so"
    echo "[Lityx] WARNING: nvcc build failed; falling back to built-in CUDA/cuBLAS GEMM engine." >&2
  fi
fi

# Sync revision stamp if bin/lx exists
if [[ -f "$LITYX_ROOT/bin/lx" ]]; then
  chmod +x "$LITYX_ROOT/bin/lx"
  REV="$(grep -m1 'LX_REV=' "$LITYX_ROOT/bin/lx" | cut -d'"' -f2 || echo "kaggle")"
  cp "$LITYX_ROOT/lx-fast" "$LX_HOME/bin/lx-fast"
  echo "$REV" >"$LX_HOME/.fast_rev"
fi

# 4. Collect all CUDA / NVIDIA driver library paths (Kaggle 2x T4, Colab, Ubuntu CUDA 11/12)
CUDA_LD=""
add_ld() {
  local d="$1"
  if [[ -d "$d" ]]; then
    case ":${CUDA_LD}:" in
      *":${d}:"*) ;;
      *) CUDA_LD="${CUDA_LD:+${CUDA_LD}:}${d}" ;;
    esac
  fi
}
add_ld "/usr/local/nvidia/lib64"
add_ld "/usr/local/nvidia/lib"
add_ld "/usr/local/cuda/lib64"
add_ld "/usr/local/cuda/lib"
for d in /usr/local/cuda-*/lib64 /usr/local/cuda-*/lib; do add_ld "$d"; done
add_ld "/usr/lib/x86_64-linux-gnu"
add_ld "/usr/lib64"
# Include pip-installed nvidia/*/lib (e.g. nvidia-cublas-cu12) if present
if command -v python3 >/dev/null 2>&1; then
  while IFS= read -r nd; do
    add_ld "$nd"
  done < <(python3 -c '
import glob, site
roots = set(site.getsitepackages() + [site.getusersitepackages()])
for r in roots:
    for p in glob.glob(r + "/nvidia/*/lib"):
        print(p)
' 2>/dev/null || true)
fi

# 5. Install global /usr/local/bin/lx wrapper with CUDA library discovery
cat > /usr/local/bin/lx <<EOF
#!/usr/bin/env bash
export LITYX_EXT_ROOT="$LITYX_ROOT"
if [[ -n "$CUDA_LD" ]]; then
  export LD_LIBRARY_PATH="$CUDA_LD\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
fi
if command -v stdbuf >/dev/null 2>&1; then
  exec stdbuf -oL -eL "$LITYX_ROOT/lx-fast" "\$@"
fi
exec "$LITYX_ROOT/lx-fast" "\$@"
EOF
chmod +x /usr/local/bin/lx

echo "[Lityx] Installed successfully at /usr/local/bin/lx"
echo "[Lityx] Running hardware probe via Lityx (lai.hw() / lai.devices())..."
cat > "$WORKDIR/hw_check.lx" <<'LXEOF'
package hw_check;
import lai;
print("HW: " + lai.hw());
print("DEVICES: " + lai.devices());
LXEOF
lx run "$WORKDIR/hw_check.lx"
