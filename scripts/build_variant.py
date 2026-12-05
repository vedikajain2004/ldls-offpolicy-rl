#!/usr/bin/env python3
"""A second build of our sampler with one CMake setting changed, for the C1 diagnostics (finding 9): does the
batch-shape dependence of llama.cpp's log-probs come from a particular CPU code path?

    python scripts/build_variant.py nolf     # without the llamafile GEMM kernels  (-DGGML_LLAMAFILE=OFF)
    python scripts/build_variant.py avx2     # generic AVX2 build instead of -march=native (no AVX-VNNI / AVX-512)

Builds into third_party/llama.cpp/build-<name>/ from the tree scripts/build_llamacpp.py prepared (run that first);
use it with RL_SAMPLER_BIN=third_party/llama.cpp/build-<name>/bin/llama-rl-sampler.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from scripts.build_llamacpp import CMAKE_FLAGS  # noqa: E402

VARIANTS = {
    "nolf": ["-DGGML_LLAMAFILE=OFF"],
    "avx2": ["-DGGML_NATIVE=OFF", "-DGGML_AVX=ON", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON",
             "-DGGML_AVX_VNNI=OFF", "-DGGML_AVX512=OFF"],
}


def main() -> None:
    name = sys.argv[1]
    lc = config.LLAMA_CPP_DIR
    if not (lc / "examples" / "rl_sampler" / "rl_sampler.cpp").exists():
        sys.exit("run scripts/build_llamacpp.py first (it registers our sampler in the llama.cpp tree)")
    b = lc / f"build-{name}"
    subprocess.run(["cmake", "-S", str(lc), "-B", str(b), *CMAKE_FLAGS, *VARIANTS[name]], check=True)
    import os
    subprocess.run(["cmake", "--build", str(b), "--config", "Release", "-j", str(os.cpu_count() or 4),
                    "--target", "llama-rl-sampler"], check=True)
    print("built", b / "bin" / "llama-rl-sampler")


if __name__ == "__main__":
    main()
