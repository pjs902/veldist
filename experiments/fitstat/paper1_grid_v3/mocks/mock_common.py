"""Scratch solve-dir construction shared by h-capture and mock refits (never touches the real model dir)."""

from __future__ import annotations

from pathlib import Path
import re
import shutil


def prepare_solve_dir(
    config: str | Path, real_model_dir: Path, mid: str, rdir: Path, mock_pack: Path | None
) -> tuple[Path, Path]:
    """Create rdir/{config.yaml,out/models/<mid>/{datfil->real,infil,weights}}; return (config, model dir)."""
    real_model_dir, rdir = real_model_dir.resolve(), rdir.resolve()
    if rdir == real_model_dir or real_model_dir in rdir.parents:
        msg = f"refusing to write inside the real model dir {real_model_dir}"
        raise ValueError(msg)
    text = Path(config).read_text()
    out = rdir / "out"
    reps = {"output_directory": f"{out}/"}
    if mock_pack is not None:
        reps["input_directory"] = f"{Path(mock_pack).resolve()}/"
    for key, val in reps.items():
        text, n = re.subn(rf"(?m)^(\s*{key}:).*$", lambda m, v=val: f"{m.group(1)} {v}", text)
        if n != 1:
            msg = f"expected exactly one '{key}:' line in {config}, found {n}"
            raise ValueError(msg)
    mdir = out / "models" / mid
    mdir.mkdir(parents=True, exist_ok=True)
    cfg_path = rdir / "config.yaml"
    cfg_path.write_text(text)
    src = real_model_dir / "datfil"
    if not src.is_dir():  # solver also accepts a library shared one level up
        src = real_model_dir.parent / "datfil"
    if not (mdir / "datfil").exists():
        (mdir / "datfil").symlink_to(src)
    if (real_model_dir / "infil").is_dir() and not (mdir / "infil").exists():
        shutil.copytree(real_model_dir / "infil", mdir / "infil")  # ~300 kB
    shutil.copy2(real_model_dir / "orbit_weights_exact_ll.ecsv", mdir / "orbit_weights_exact_ll.ecsv")
    return cfg_path, mdir
