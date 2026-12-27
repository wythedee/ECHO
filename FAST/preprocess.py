"""Run one ECHO dataset converter in an isolated output directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset_metadata import DATASET_BASIC_TASKS

HERE = Path(__file__).resolve().parent
DATASETS = {d.h5_name: d for d in DATASET_BASIC_TASKS.values() if d.h5_name != "MI_Default"}


def module_name(name):
    if name == "MI_01_KoreaU":
        return "MI_01_SSVEP_KoreaU"
    if name.startswith(("MI_10_", "MI_11_", "SLEEP_05_")):
        return name.rsplit("_", 1)[0]
    return name.replace("-", "_")


def validate(path, name):
    import h5py
    import numpy as np

    classes = DATASETS[name].classes
    with h5py.File(path, "r+") as f:
        if not len(f):
            raise ValueError(f"No subjects in {name}")
        for key, group in f.items():
            x = group["X"]
            y = group["Y"][:]
            if (
                x.ndim != 3
                or x.shape[1] != 75
                or min(x.shape) < 1
                or x.dtype != np.float32
                or y.shape != (x.shape[0],)
            ):
                raise ValueError(f"{name}/{key}: invalid X {x.shape} {x.dtype} or Y {y.shape}")
            if not (
                np.isfinite(y).all() and (y == np.floor(y)).all() and y.min() >= 0 and y.max() < len(classes)
            ):
                raise ValueError(f"{name}/{key}: expected class IDs 0..{len(classes) - 1}")
            if y.dtype.kind not in "iu":
                del group["Y"]
                group.create_dataset("Y", data=y.astype(np.int64))
            for start in range(0, len(x), 32):
                if not np.isfinite(x[start : start + 32]).all():
                    raise ValueError(f"{name}/{key}: nonfinite EEG")
        print(f"{name}: validated {len(f)} subject groups")


def convert(name, raw, output, workers):
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    task = name.split("_")[0]
    folder = output / task
    folder.mkdir(parents=True, exist_ok=True)
    module = module_name(name)
    names = [n for n in DATASETS if module_name(n) == module] if task == "MI" else [name]
    targets = {n: folder / (n + ".h5") for n in names}
    for target in targets.values():
        if target.exists():
            raise FileExistsError(f"Choose a fresh output directory: {target}")
    with TemporaryDirectory(dir=output, prefix=".echo-") as temp:
        stage = Path(temp) / task
        stage.mkdir()
        env = dict(
            os.environ,
            ECHO_RAW_ROOT=str(raw.resolve()),
            ECHO_OUTPUT_ROOT=str(stage.parent.resolve()),
            ECHO_WORKERS=str(workers),
            ECHO_ISRUC_GROUP=name.rsplit("_", 1)[-1],
        )
        subprocess.run([sys.executable, "-m", "EEG_Dataset." + module], cwd=HERE, env=env, check=True)
        for n, target in targets.items():
            validate(stage / target.name, n)
        for target in targets.values():
            # Same filesystem. Refuse concurrent writes to an existing file.
            os.link(stage / target.name, target)
            print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=sorted(DATASETS))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.list:
        print("\n".join(sorted(DATASETS)))
        return
    if not (args.dataset and args.raw_root and args.output_root and args.workers > 0):
        parser.error("Specify a dataset, --raw-root, --output-root and a positive worker count")
    convert(args.dataset, args.raw_root, args.output_root, args.workers)


if __name__ == "__main__":
    main()
