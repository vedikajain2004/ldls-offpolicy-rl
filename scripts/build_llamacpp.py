#!/usr/bin/env python3
"""Clone llama.cpp at the pinned commit (the same one as Project 1), add our sampler, build CPU-only.

    python scripts/build_llamacpp.py               # clone if needed, build
    python scripts/build_llamacpp.py --jobs 8

Targets: llama-rl-sampler (ours), llama-quantize, llama-perplexity, llama-tokenize, llama-bench.
GPU backends are off; Metal is off on Apple Silicon (project rule).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

TARGETS = ["llama-rl-sampler", "llama-quantize", "llama-perplexity", "llama-tokenize", "llama-bench"]


def sh(cmd, cwd=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.check_call([str(c) for c in cmd], cwd=cwd)


CMAKE_FLAGS = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF",
               "-DGGML_HIP=OFF", "-DGGML_SYCL=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
               "-DLLAMA_BUILD_SERVER=OFF",
               # one self-contained executable: no libllama.so, and the C++ runtime of the (newer) compiler linked
               # in, so jobs run it without loading the compiler module (Rudra's system libstdc++ is gcc 8's)
               "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc"]
STAMP = config.BIN_DIR / "SAMPLER_SOURCE_SHA256"


def sampler_source_hash() -> str:
    import hashlib
    h = hashlib.sha256()
    for f in ("rl_sampler.cpp", "CMakeLists.txt"):
        h.update((config.ROOT / "sampler" / f).read_bytes())
    h.update(config.LLAMA_CPP_COMMIT.encode())
    h.update(" ".join(CMAKE_FLAGS).encode())          # the build flags are part of mu's definition too
    return h.hexdigest()


def up_to_date() -> bool:
    """Built from the current sampler source, and runnable without the compiler that built it."""
    for b in ("llama-rl-sampler", "llama-quantize"):
        exe = config.BIN_DIR / b
        if not exe.exists():
            return False
        ldd = subprocess.run(["ldd", str(exe)], capture_output=True, text=True).stdout
        if "not found" in ldd or "libllama" in ldd or "libggml" in ldd:
            return False
    return STAMP.exists() and STAMP.read_text().strip() == sampler_source_hash()


KEEP = ("build", "convert_hf_to_gguf.py", "convert_lora_to_gguf.py", "conversion", "gguf-py", "LICENSE",
        "PRUNED_FROM_COMMIT", "FETCHED_COMMIT")


def prune(lc: Path, marker: Path) -> None:
    """Delete the source tree, git data and build intermediates; the runs need only these files."""
    import shutil
    if not config.SAMPLER_BIN.exists():
        sys.exit("refusing to prune: the sampler is not built")
    marker.write_text(config.LLAMA_CPP_COMMIT + "\n")
    for p in lc.iterdir():
        if p.name not in KEEP:
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    for p in (lc / "build").iterdir():
        if p.name != "bin":         # (bin keeps SAMPLER_SOURCE_SHA256)
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    print(f"pruned {lc}: kept {', '.join(KEEP)} (build/bin only)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--no-clone", action="store_true")
    ap.add_argument("--fetch-only", action="store_true",
                    help="get the pinned source and stop (Param Rudra: on the login node, which has the network; "
                         "the build then runs in a CPU job)")
    ap.add_argument("--up-to-date", action="store_true",
                    help="exit 0 if the binaries exist, are self-contained and were built from the current sampler/")
    ap.add_argument("--prune", action="store_true",
                    help="after building: keep only build/bin, the two convert scripts and gguf-py (minimal data)")
    args = ap.parse_args()

    lc = config.LLAMA_CPP_DIR
    marker = lc / "PRUNED_FROM_COMMIT"
    if args.up_to_date:
        sys.exit(0 if up_to_date() else 1)
    if args.prune:
        return prune(lc, marker)
    if marker.exists() and marker.read_text().strip() == config.LLAMA_CPP_COMMIT and config.SAMPLER_BIN.exists():
        print(f"llama.cpp {config.LLAMA_CPP_COMMIT[:12]} is built and pruned; nothing to do")
        return
    fetched = lc / "FETCHED_COMMIT"           # written after checkout: compute nodes may have no git at all
    if fetched.exists() and fetched.read_text().strip() == config.LLAMA_CPP_COMMIT:
        have, checked_out = True, True
    else:
        checked_out = False
        have = lc.exists() and shutil.which("git") is not None and subprocess.run(
            ["git", "-C", str(lc), "cat-file", "-e", config.LLAMA_CPP_COMMIT + "^{commit}"], capture_output=True).returncode == 0
    if not have:
        if args.no_clone:
            sys.exit(f"{lc} does not have commit {config.LLAMA_CPP_COMMIT}")
        # only the pinned commit, no history (minimal data on the cluster)
        lc.mkdir(parents=True, exist_ok=True)
        if not (lc / ".git").exists():
            sh(["git", "init", "--quiet", lc])
            sh(["git", "-C", lc, "remote", "add", "origin", "https://github.com/ggml-org/llama.cpp"])
        sh(["git", "-C", lc, "fetch", "--quiet", "--depth", "1", "origin", config.LLAMA_CPP_COMMIT])
    if not checked_out:
        sh(["git", "-C", lc, "-c", "advice.detachedHead=false", "checkout", "--quiet", config.LLAMA_CPP_COMMIT])
        fetched.write_text(config.LLAMA_CPP_COMMIT + "\n")
    if args.fetch_only:
        print(f"llama.cpp {config.LLAMA_CPP_COMMIT[:12]} is in {lc}")
        return

    # our sampler lives in sampler/; register it as an example of the pinned tree
    dst = lc / "examples" / "rl_sampler"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("rl_sampler.cpp", "CMakeLists.txt"):
        shutil.copy2(config.ROOT / "sampler" / f, dst / f)
    cm = lc / "examples" / "CMakeLists.txt"
    text = cm.read_text()
    if "add_subdirectory(rl_sampler)" not in text:
        text = text.replace("add_subdirectory(batched)", "add_subdirectory(batched)\n    add_subdirectory(rl_sampler)", 1)
        cm.write_text(text)

    sh(["cmake", "-S", lc, "-B", lc / "build", *CMAKE_FLAGS])
    sh(["cmake", "--build", lc / "build", "--config", "Release", "-j", str(args.jobs), "--target", *TARGETS])
    STAMP.write_text(sampler_source_hash() + "\n")
    print(f"\nbuilt: {config.SAMPLER_BIN}")


if __name__ == "__main__":
    main()
