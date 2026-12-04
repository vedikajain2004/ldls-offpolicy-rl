#!/usr/bin/env python3
"""Bhaskera's exporter (bhaskera.launcher.export), unchanged, made to run on torch 2.6.

The exporter loads the sharded checkpoint with torch.distributed.checkpoint.load(..., no_dist=True). torch 2.6,
which the course environment has used since 4 Dec, has no `no_dist` argument; without a process group it
loads without one anyway. This drops the argument and hands every command-line argument to Bhaskera:

    python scripts/bhaskera_export.py --config runs/sft_r1/bhaskera.yaml --latest --out runs/sft_r1/adapter --lora adapter
"""
import sys

import torch.distributed.checkpoint as dcp

_load = dcp.load


def _load_compat(*args, no_dist=None, **kwargs):
    return _load(*args, **kwargs)


dcp.load = _load_compat

from bhaskera.launcher import export  # noqa: E402

sys.exit(export.main(sys.argv[1:]))
