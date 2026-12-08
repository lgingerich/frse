#!/usr/bin/env bash
# Fetch and build the pinned upstream C++ baselines into `.bench_vendor/` for
# `cargo bench --bench frse`.
#
# Prerequisites: git, cmake, a C++20 compiler (clang++ or g++), and network access.
# Safe to re-run: existing checkouts are reset to the pinned commits and rebuilt.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${ROOT_DIR}/.bench_vendor"

# Pinned upstream revisions for reproducible benchmarks.
FSST_REPO="https://github.com/cwida/fsst.git"
FSST_COMMIT="e638d4cf8c26129d73c242a4127b42b975de5b63"

OPTFSST_REPO="https://github.com/Hedi-Chehaidar/optfsst.git"
OPTFSST_COMMIT="be06199760288005e2ebdc11fbd0f087903c0476"

ONPAIR_REPO="https://github.com/gargiulofrancesco/onpair_cpp.git"
ONPAIR_COMMIT="f8ecc64fa7786cfa6fc46d46564135ee99a8ba49"

mkdir -p "${VENDOR_DIR}"

clone_and_pin() {
    local name="$1"
    local repo="$2"
    local commit="$3"
    local dest="${VENDOR_DIR}/${name}"

    if [[ ! -d "${dest}/.git" ]]; then
        echo "==> Cloning ${name} from ${repo}"
        git clone "${repo}" "${dest}"
    fi
    echo "==> Pinning ${name} to ${commit}"
    git -C "${dest}" fetch --quiet origin || true
    git -C "${dest}" checkout --quiet "${commit}"
}

JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

# 1. Upstream cwida/fsst (used by scripts/fetch_real92.py for dbtext/)
clone_and_pin "fsst" "${FSST_REPO}" "${FSST_COMMIT}"

# 2. OptFSST (provides both FSST-8/12 and OptFSST-8/12 libraries)
clone_and_pin "optfsst" "${OPTFSST_REPO}" "${OPTFSST_COMMIT}"
echo "==> Building optfsst (libfsst.a, libfsst12.a)"
cmake -S "${VENDOR_DIR}/optfsst" -B "${VENDOR_DIR}/build_optfsst" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-Wno-c++11-narrowing"
cmake --build "${VENDOR_DIR}/build_optfsst" --target fsst fsst12 --parallel "${JOBS}"

# 3. OnPair C++ (libonpair.a + fetched Boost headers)
clone_and_pin "onpair_cpp" "${ONPAIR_REPO}" "${ONPAIR_COMMIT}"
echo "==> Building onpair_cpp (libonpair.a)"
cmake -S "${VENDOR_DIR}/onpair_cpp" -B "${VENDOR_DIR}/build_onpair" \
    -DCMAKE_BUILD_TYPE=Release \
    -DONPAIR_BUILD_TESTS=OFF \
    -DONPAIR_BUILD_EXAMPLES=OFF \
    -DONPAIR_NATIVE_ARCH=ON
cmake --build "${VENDOR_DIR}/build_onpair" --target onpair --parallel "${JOBS}"

echo "==> Done. Run benchmarks with: cargo bench --bench frse -- official_synth"
