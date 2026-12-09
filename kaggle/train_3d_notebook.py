"""Train the main model (src/train_3d.py) on a Kaggle GPU.

Owner: Can

Started from the terminal with kaggle/push_train_3d.py, which fills in ARGS and pushes this file as a
Kaggle script with the competition data, group11-code and group11-volumes as inputs and a T4 GPU.
It can also be pasted into one cell of a Kaggle Notebook with the same inputs (set ARGS by hand).

Output in /kaggle/working (download with: kaggle kernels output <user>/<slug> -p <folder>):
    oof_<name>.csv, <name>_log.csv, <name>_args.json, models/<name>_fold<k>.pt
"""
import glob
import os
import shutil
import subprocess
import sys

ARGS = []  # arguments of src.train_3d, e.g. ["--folds", "0"]; push_train_3d.py writes them here

OUT = "/kaggle/working"
CODE = "/tmp/code"


def find_one(patterns):
    for pattern in patterns:
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"nothing matches {patterns}, is the dataset added as input?")


def find_competition():
    """Folder of the competition data. Kaggle has used several layouts, so look for train_localizers.csv
    next to a series/ folder instead of trusting one path."""
    for pattern in ["/kaggle/input/*/train_localizers.csv", "/kaggle/input/*/*/train_localizers.csv",
                    "/kaggle/input/*/*/*/train_localizers.csv"]:
        for hit in sorted(glob.glob(pattern)):
            if os.path.isdir(os.path.join(os.path.dirname(hit), "series")):
                return os.path.dirname(hit)
    print("Inputs found:", *sorted(glob.glob("/kaggle/input/*/*")), sep="\n  ")
    raise FileNotFoundError("competition data not found: add RSNA Intracranial Aneurysm Detection as input")


def scratch_dir(name):
    """A folder that is not saved with the notebook: /kaggle/temp, or /tmp if that is not writable."""
    for base in ["/kaggle/temp", "/tmp"]:
        try:
            os.makedirs(f"{base}/{name}", exist_ok=True)
            return f"{base}/{name}"
        except OSError:
            pass
    raise OSError("no writable scratch folder")


def setup_code():
    """Copy the flat files of the group11-code dataset back into src/ and splits/."""
    folder = os.path.dirname(find_one(["/kaggle/input/*/train_3d.py", "/kaggle/input/datasets/*/*/train_3d.py"]))
    os.makedirs(f"{CODE}/src", exist_ok=True)
    os.makedirs(f"{CODE}/splits", exist_ok=True)
    for f in glob.glob(f"{folder}/*.py"):
        shutil.copy(f, f"{CODE}/src/")
    shutil.copy(f"{folder}/folds.csv", f"{CODE}/splits/")
    print(f"Code from {folder}")


def run(cmd):
    """Run a command and show its output while it runs."""
    proc = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for line in proc.stdout:
        print(line, end="")
    if proc.wait() != 0:
        raise RuntimeError(f"failed: {' '.join(cmd)}")


subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
setup_code()
train_csv = f"{find_competition()}/train.csv"
volumes = os.path.dirname(find_one(["/kaggle/input/*/volumes_meta.csv", "/kaggle/input/datasets/*/*/volumes_meta.csv"]))
print(f"Volumes from {volumes}\nArguments: {ARGS}")

run([sys.executable, "-m", "src.train_3d", "--volumes", volumes, "--extract-to", scratch_dir("volumes"),
     "--train-csv", train_csv, "--out", OUT, *ARGS])
