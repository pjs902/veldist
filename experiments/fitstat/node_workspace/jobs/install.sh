set -e
git clone -q https://github.com/pjs902/veldist $W/veldist
git -C $W/veldist checkout -q 99739bf
uv venv -q --python 3.12 $W/.venv
uv pip install -q --python $W/.venv/bin/python -e $W/veldist scikit-learn
$W/.venv/bin/python -c "import veldist,jax,sklearn;print(\"ok\",jax.__version__)"
