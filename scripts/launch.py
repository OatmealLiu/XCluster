#!/usr/bin/env python3
"""Thin wrapper around the X-Cluster launcher for running from a source checkout
without installing the package. Equivalent to the `xcluster` console command.

    python scripts/launch.py --method caption_hier --query-mode s1_vlm --dataset-name clevr4 ...
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xcluster.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
