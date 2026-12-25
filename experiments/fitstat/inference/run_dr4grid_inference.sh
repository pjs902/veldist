#!/usr/bin/env bash
# Launch the 4-Phase Active-GP (log1p-BAPE) + Surrogate pocoMC + Verification
# inference pipeline on astro-node-12 (or any 64-128 core node).
#
# Usage:
#   # 1. Dry-run preview on existing dr4grid all_models.ecsv (safe anytime, ~30s):
#   bash run_dr4grid_inference.sh --dry-run
#
#   # 2. Full active inference (resumes existing all_models.ecsv; ~17-24h @ 64c):
#   #    WAIT until live dr4grid on astro-node-11 is stopped or finished before
#   #    pointing at the shared NGC5139_output directory!
#   bash run_dr4grid_inference.sh --live
#
#   # 3. Custom config / output dir (e.g., no-IMBH comparison from scratch, ~1.3d @ 64c):
#   bash run_dr4grid_inference.sh --live /path/to/config.yaml /path/to/out_dir
set -euo pipefail

W="/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
PY="/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python"
INF_DIR="${W}/dr4std/inference"

MODE="${1:---dry-run}"
CFG="${2:-${W}/dr4std/grid/config_turbo_v3.yaml}"
OUT_DIR="${3:-${INF_DIR}/dr4grid_posterior}"

export PYTHONPATH="${W}/pocomc_pkgs:${W}/dynamite-turbo:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
unset KMP_AFFINITY OMP_PROC_BIND || true

EXTRA_ARGS=()
if [[ "${MODE}" == "--dry-run" ]]; then
    EXTRA_ARGS+=(--dry-run)
    echo "[run_dr4grid_inference] DRY-RUN mode (read-only on all_models.ecsv; no Fortran launched)"
elif [[ "${MODE}" == "--live" ]]; then
    # Safety guard: refuse to write to live dr4grid output if another grid/orblib process is active
    if [[ "${CFG}" == *"dr4std/grid/config_turbo_v3.yaml"* ]]; then
        if pgrep -u "${USER}" -f "[g]rid_run\.py|[o]rblib_new_mirror" >/dev/null 2>&1; then
            echo "ERROR: Detected active dr4grid/orblib process on $(hostname). Stop live grid first!" >&2
            exit 1
        fi
    fi
    echo "[run_dr4grid_inference] LIVE mode: config=${CFG}, out=${OUT_DIR}"
else
    echo "Usage: $0 [--dry-run|--live] [config.yaml] [out_dir]" >&2
    exit 2
fi

"${PY}" "${INF_DIR}/active_gp_inference.py" \
    --config "${CFG}" \
    --out-dir "${OUT_DIR}" \
    --which-chi2 kinchi2 \
    --escape-mode auto \
    --gp-warp log1p \
    --warp-scale 2000.0 \
    --chi2-temp 2000.0 \
    --n-phase1 48 \
    --batch-size 12 \
    --max-refine-rounds 8 \
    --max-models 168 \
    --n-verify 24 \
    "${EXTRA_ARGS[@]}"

"${PY}" "${INF_DIR}/plot_inference_diagnostics.py" "${OUT_DIR}"
echo "[run_dr4grid_inference] Done. Outputs in ${OUT_DIR}"
