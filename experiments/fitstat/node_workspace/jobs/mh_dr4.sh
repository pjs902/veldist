# dr4 model-vs-data histograms and velocity-ellipsoid: model_hists + model_aniso on the finished dr4 model (rhs-only reads, no new models).
# Reads the private copy dr4/priv/NGC5139_output via dr4/priv/config.yaml; weights = the model's own orbit_weights.ecsv ('v4' tag).
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat
mkdir -p $W/dr4/plots
python3 -u $F/model_hists.py $W/dr4/priv/config.yaml orblib_000_000/ml02.60 $W/dr4/plots/model_hists_dr4.npz || exit 1
python3 -u $F/model_aniso.py $W/dr4/priv/config.yaml orblib_000_000/ml02.60 $W/dr4/plots/model_aniso_dr4.npz
