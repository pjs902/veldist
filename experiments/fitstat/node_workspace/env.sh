# Sourced by every job (run_job.sh) and every interactive shell for this project.
# Keeps all caches, temp files and tool installs inside the project workspace W, never in ~ or /tmp.
export W=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SESSION=${SESSION:-$(basename "$W")}   # tmux session of this project
export WORKDIR=${WORKDIR:-$W}                  # where jobs start; set to a subfolder if the project needs it
export UV_CACHE_DIR=$W/.cache/uv
export UV_PYTHON_INSTALL_DIR=$W/.uv-python
export UV_TOOL_DIR=$W/.uv-tools
export TMPDIR=$W/tmp
export MPLCONFIGDIR=$W/.mpl
export XDG_CACHE_HOME=$W/.cache
export XDG_CONFIG_HOME=$W/.config
export PIP_CACHE_DIR=$W/.cache/pip
export ASTROPY_CACHE_DIR=$W/.astropy/cache
export ASTROPY_CONFIG_DIR=$W/.astropy/config
export JULIA_DEPOT_PATH=$W/julia/depot
# one BLAS thread per process: parallelism comes from our own workers, and threaded BLAS on a loaded box oversubscribes it
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH=/opt/julia/bin:$HOME/.local/bin:$PATH
mkdir -p "$TMPDIR"
