cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3
MODELS=$(grep -v -F -f <(ls rescore_*.npz | sed 's/rescore_//;s/\.npz//;s/_ml/\/ml/') done_models.txt | tr '\n' ' ')
echo $MODELS | wc -w
bash /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/c3_private_copy.sh /nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/v4priv $MODELS
