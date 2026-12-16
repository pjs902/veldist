#!/bin/bash
# omega Cen RVS blending-cut rebuild: 3 veldist fits (no-cut validation, excess<0.6, excess<0.4), ~7 min, <2 GB, 4 cores.
source /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/env.sh
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/pylib:/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/src
export XLA_FLAGS=--xla_force_host_platform_device_count=4
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/rvs_blend
nice -n 19 /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -W ignore blend_rebuild.py --variants all,blend06,blend04 --out /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/rvs_blend
