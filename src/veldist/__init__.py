"""Non-parametric velocity distribution inference and fit statistics."""

import importlib

from .analysis import *  # noqa: F403
from .baseline import *  # noqa: F403
from .binning import *  # noqa: F403

_VELDIST_EXPORTS = (
    "GG_LOG_BETA_PRIOR_SCALE",
    "GG_LOG_BETA_CLIP",
    "GG_CORE_EPS",
    "SIGMA3_RATE",
    "TARGET_ACCEPT_PROB",
    "DENSE_MASS",
    "NUM_CHAINS",
    "set_host_devices",
    "precompute_design_matrix",
    "generate_smooth_curve",
    "generate_gaussian_core_curve",
    "generate_gg_core_curve",
    "model",
    "model_gaussian_core",
    "model_gg_core",
    "apply_multinomial_floor",
    "KinematicSolver",
    "aggregate_to_output_grid",
    "fit_all_bins",
    "write_dynamite_kinematics",
)


def __getattr__(name: str):
    if name in _VELDIST_EXPORTS or name == "veldist":
        mod = importlib.import_module(".veldist", __name__)
        if name == "veldist":
            globals()["veldist"] = mod
            return mod
        val = getattr(mod, name)
        globals()[name] = val
        return val
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_VELDIST_EXPORTS) | {"veldist"})

