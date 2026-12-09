"""Start a training run of the main model on a Kaggle GPU from the terminal.

Owner: Can

Puts kaggle/train_3d_notebook.py (with the given arguments of src.train_3d) and a kernel-metadata.json
into build/kaggle_train_3d/ and pushes it with the Kaggle CLI. Kaggle runs it as a private script with
a T4 GPU and the competition data, <user>/group11-code and <user>/group11-volumes as inputs.

Upload the current code first (python kaggle/push_code.py --user <user> -m "...") and wait until that
dataset version is ready; the run uses the code in group11-code, not the files on this computer.

Run from the repo root. Every argument that this script does not know goes to src.train_3d:
    python kaggle/push_train_3d.py --user ahmetcan0 --limit 300 --epochs 1          # test, a few minutes
    python kaggle/push_train_3d.py --user ahmetcan0 --folds 0                       # one fold
    python kaggle/push_train_3d.py --user ahmetcan0                                 # all 5 folds
    python kaggle/push_train_3d.py --user ahmetcan0 --slug group11-train-3d-noaux --aux-weight 0 --name 3d_noaux

Then:
    kaggle kernels status ahmetcan0/group11-train-3d                    # queued / running / complete / error
    kaggle kernels output ahmetcan0/group11-train-3d -p results/kaggle_3d   # outputs and the log
Each push makes a new version of the same script (the same --slug); its output replaces the old one.
"""
import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "kaggle" / "train_3d_notebook.py"
COMPETITION = "rsna-intracranial-aneurysm-detection"


def main():
    parser = argparse.ArgumentParser(description="Push a src.train_3d run to Kaggle (T4 GPU).")
    parser.add_argument("--user", required=True, help="Kaggle username (owner of group11-code and group11-volumes)")
    parser.add_argument("--slug", default="group11-train-3d", help="name of the Kaggle script")
    parser.add_argument("--dry-run", action="store_true", help="only write build/kaggle_train_3d/, do not push")
    args, train_args = parser.parse_known_args()

    code = TEMPLATE.read_text(encoding="utf-8")
    marker = "ARGS = []"
    assert code.count(marker) == 1, f"{TEMPLATE.name} must contain exactly one line starting with '{marker}'"
    code = code.replace(marker, f"ARGS = {train_args!r}")

    build = REPO / "build" / "kaggle_train_3d"
    build.mkdir(parents=True, exist_ok=True)
    (build / f"{args.slug}.py").write_text(code, encoding="utf-8")
    metadata = {
        "id": f"{args.user}/{args.slug}",
        "title": args.slug,
        "code_file": f"{args.slug}.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,  # nothing to download: no pretrained weights
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{args.user}/group11-code", f"{args.user}/group11-volumes"],
        "competition_sources": [COMPETITION],
        "kernel_sources": [],
    }
    (build / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Arguments of src.train_3d: {train_args}\nWritten to {build}")

    if not args.dry_run:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(build)], check=True)
        print(f"\nStatus: kaggle kernels status {args.user}/{args.slug}\n"
              f"Output: kaggle kernels output {args.user}/{args.slug} -p results/kaggle_3d")


if __name__ == "__main__":
    main()
