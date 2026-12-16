"""Kaggle (late) submission of the main model: 3D CNN with localizer heatmap (src/train_3d.py).

Owner: Taha

Every test series goes through the same steps as in training: src.data.preprocess_series (1 mm volume
of the head) -> src.train_3d.pool_volume (2 mm, mean and max channels) -> the 5 fold models of the
group11-train-3d run, each on the volume and on its left-right mirror (labels swapped back), averaged.

Setup:
1. New Notebook -> Add Input:
   - Competitions: RSNA Intracranial Aneurysm Detection
   - Datasets: ahmetcan0/group11-code (our src/ files)
   - Notebooks: ahmetcan0/group11-train-3d (its output has models/3d_fold0.pt ... 3d_fold4.pt)
   Accelerator: GPU T4 x2 or P100. Internet: OFF (required for submissions).
2. Paste this file into one cell and run it with TIMING_ONLY = True. It preprocesses TIMING_SERIES
   training series of every modality, prints the seconds per series and how many series fit in the
   time limit, and stops before the inference server.
3. If the time is fine, set TIMING_ONLY = False and use Save Version -> Save & Run All.
   Then on the competition page: Submit Prediction -> this notebook and version -> Submit.
   The public and private score appear under My Submissions (screenshot -> submissions/).

Time limit: Kaggle stops the scoring run after 12 hours (our first B1-DICOM submission failed that way).
The hidden test set has roughly 2,500-2,900 series (7,202 series in the RSNA-ICA dataset paper minus
4,348 in train), so a series may take about 13 s on average. Reading the DICOM files one after the other
took 38 s per series on Kaggle (0.15 s per file), so the files are read by READ_THREADS threads at the
same time (ParallelReader). After TIME_BUDGET_H hours, predict() stops preprocessing
and returns the training mean for the remaining series, so the run finishes with a (weaker) score instead
of failing.

We wrote this ourselves. Only the inference server calls at the end follow the competition's
Evaluation API (kaggle_evaluation package that comes with the competition data).
"""
import glob
import os
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

TIMING_ONLY = True  # True: only measure the time per series; False: run the submission
TIMING_SERIES = 3  # training series per modality for the time measurement (plus the 2 longest CTAs)
TIME_BUDGET_H = 11.0  # after this many hours predict() returns the training mean (limit: 12 h)
READ_THREADS = 16  # DICOM files of a series read at the same time (see ParallelReader)

OUT = "/kaggle/working"
CODE = "/tmp/code"
IS_RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))  # set by Kaggle when it scores the notebook
START = time.time()


def find_one(patterns):
    for pattern in patterns:
        hits = sorted(glob.glob(pattern, recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"nothing matches {patterns}, is the input added?")


def find_competition():
    """Folder of the competition data: train_localizers.csv next to a series/ folder."""
    for pattern in ["/kaggle/input/*/train_localizers.csv", "/kaggle/input/*/*/train_localizers.csv",
                    "/kaggle/input/*/*/*/train_localizers.csv"]:
        for hit in sorted(glob.glob(pattern)):
            if os.path.isdir(os.path.join(os.path.dirname(hit), "series")):
                return os.path.dirname(hit)
    print("Inputs found:", *sorted(glob.glob("/kaggle/input/*/*")), sep="\n  ")
    raise FileNotFoundError("competition data not found: Add Input -> Competitions -> RSNA Intracranial Aneurysm Detection")


def setup_code():
    """Copy the flat files of the group11-code dataset back into src/ and splits/."""
    folder = os.path.dirname(find_one(["/kaggle/input/*/data.py", "/kaggle/input/*/*/data.py",
                                       "/kaggle/input/datasets/*/*/data.py"]))
    os.makedirs(f"{CODE}/src", exist_ok=True)
    os.makedirs(f"{CODE}/splits", exist_ok=True)
    for f in glob.glob(f"{folder}/*.py"):
        shutil.copy(f, f"{CODE}/src/")
    if os.path.exists(f"{folder}/folds.csv"):
        shutil.copy(f"{folder}/folds.csv", f"{CODE}/splits/")
    sys.path.insert(0, CODE)
    print(f"Code from {folder}")


def find_weights(folder="/kaggle/input"):
    """The 5 fold models of the group11-train-3d run (in its models/ folder), in fold order.
    The folder name "models" is written out instead of a wildcard: the competition data under
    /kaggle/input has 4,348 series folders with about a million files, and a wildcard at that depth
    would list all of them (that took more than 30 minutes on Kaggle)."""
    paths = []
    for depth in range(0, 4):
        paths = sorted(glob.glob(f"{folder}{'/*' * depth}/models/3d_fold[0-9].pt"))
        if paths:
            break
    if len(paths) != 5:
        raise FileNotFoundError(f"expected 5 fold models (3d_fold0.pt ... 3d_fold4.pt) under {folder}, found {paths}: "
                                "Add Input -> Notebooks -> group11-train-3d")
    return paths


def load_models(weight_paths, device):
    """Net3D models with the weights of every fold, ready for inference.
    Net3D() defaults (heat_peaks=True) are the settings of the group11-train-3d run (3d_args.json)."""
    from src.models import Net3D
    models = []
    for path in weight_paths:
        model = Net3D()
        model.load_state_dict(torch.load(path, map_location=device))
        models.append(model.to(device).eval())
    return models


class ParallelReader:
    """Runs src.data.preprocess_series with the DICOM files of a series read by READ_THREADS threads.

    On Kaggle almost all preprocessing time is file reading: each file of /kaggle/input (and of the
    test series the gateway mounts for predict()) takes about 0.15 s to arrive, while parsing it takes
    a few ms. src.data reads the files one after the other. Here all files are read at the same time
    first, and src.data._read_file is replaced by a lookup of those results, so the volume is built
    exactly as in training (same code, same file order)."""

    def __init__(self, threads):
        import src.data as data
        from concurrent.futures import ThreadPoolExecutor
        self.data = data
        self.read_one = data._read_file
        self.pool = ThreadPoolExecutor(max_workers=threads)
        self.cache = {}
        data._read_file = self._cached_read

    def _cached_read(self, path):
        hit = self.cache.pop(str(path), None)
        return hit if hit is not None else self.read_one(path)

    def read(self, series_dir):
        """Read all files of the series into the cache. Returns the number of files."""
        from pathlib import Path
        files = sorted(Path(series_dir).glob("*.dcm"))
        self.cache = dict(zip(map(str, files), self.pool.map(self.read_one, files)))
        return len(files)

    def preprocess(self, series_dir):
        """Same output as src.data.preprocess_series(series_dir)."""
        try:
            self.read(series_dir)
            return self.data.preprocess_series(series_dir)
        finally:
            self.cache = {}


@torch.no_grad()
def predict_volume(models, volume, device):
    """14 probabilities (LABEL_COLS order) for one volume of src.data.preprocess_series.

    Same as src.train_3d.predict: the volume and its left-right mirror, labels of the mirror swapped
    back, averaged; then averaged over the fold models. Both views go through a model as one batch of 2
    (BatchNorm is in eval mode, so this gives the same result as two separate calls)."""
    from src.train_3d import LR_SWAP, pool_volume
    x = torch.from_numpy(pool_volume(volume))[None].to(device)
    x = torch.cat([x, x.flip(-1)])
    probs = []
    for model in models:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits, _ = model(x)
        p = torch.sigmoid(logits.float())
        probs.append((p[0] + p[1][LR_SWAP]) / 2)
    return torch.stack(probs).mean(dim=0).cpu().numpy()


def measure_time(root, train, models, device, reader):
    """Seconds per series (file reading, rest of the preprocessing, models) on training series of every modality."""
    from src.utils import ID_COL
    sample = train.groupby("Modality").sample(TIMING_SERIES, random_state=0)
    random_uids = set(sample[ID_COL])
    # Long CTAs (many slices) are the slowest kind: the 2 longest of 30 random CTAs.
    # Only 30 folders are listed; listing all 4,348 series folders is very slow on Kaggle.
    ctas = train[train["Modality"] == "CTA"]
    ctas = ctas.sample(min(30, len(ctas)), random_state=1)
    ctas = ctas.assign(n=[len(os.listdir(f"{root}/series/{uid}")) for uid in ctas[ID_COL]])
    sample = pd.concat([sample, ctas.nlargest(2, "n").drop(columns="n")])
    print(f"Measuring {len(sample)} series")

    predict_volume(models, np.zeros((160, 192, 192), np.uint8), device)  # warm up the GPU
    rows = []
    for uid, modality in zip(sample[ID_COL], sample["Modality"]):
        series_dir = f"{root}/series/{uid}"
        t0 = time.time()
        n_files = reader.read(series_dir)  # the same steps as reader.preprocess, timed one by one
        t1 = time.time()
        volume = reader.data.preprocess_series(series_dir)[0]
        reader.cache = {}
        t2 = time.time()
        predict_volume(models, volume, device)
        t3 = time.time()
        rows.append({"modality": modality, "random": uid in random_uids, "files": n_files,
                     "read_s": t1 - t0, "rest_s": t2 - t1, "models_s": t3 - t2, "total_s": t3 - t0})
        print(f"{modality:10s} {n_files:5d} files: read {t1 - t0:5.1f} s, "
              f"rest of preprocessing {t2 - t1:4.1f} s, models {t3 - t2:4.2f} s")
    times = pd.DataFrame(rows)
    # Typical test series: mean of the random series of each modality, weighted by how common the
    # modality is in train.csv (the 2 longest CTAs are only there to show the slowest case)
    share = train["Modality"].value_counts(normalize=True)
    per_modality = times[times["random"]].groupby("modality")["total_s"].mean()
    per_series = float((per_modality * share.reindex(per_modality.index)).sum() / share.reindex(per_modality.index).sum())
    print(f"\nPer modality (random series): " + ", ".join(f"{m} {s:.1f} s" for m, s in per_modality.items()))
    print(f"Typical series: {per_series:.1f} s (weighted by modality share), slowest {times['total_s'].max():.1f} s")
    print(f"Series that fit in {TIME_BUDGET_H:.0f} h at this speed: about {TIME_BUDGET_H * 3600 / per_series:.0f} "
          "(the hidden test set has roughly 2,500-2,900 series)")
    return times


def main():
    setup_code()
    from src.utils import LABEL_COLS
    reader = ParallelReader(READ_THREADS)
    print(f"{os.cpu_count()} CPUs, files read by {READ_THREADS} threads")

    root = find_competition()
    train = pd.read_csv(f"{root}/train.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (turn the GPU on!)")
    weights = find_weights()
    print("Weights:", *weights, sep="\n  ")
    models = load_models(weights, device)
    print(f"{len(models)} models loaded, {time.time() - START:.0f} s since start")
    fallback = train[LABEL_COLS].mean().to_numpy()  # used if a series cannot be read or time runs out

    if not IS_RERUN:
        measure_time(root, train, models, device, reader)
        if TIMING_ONLY:
            print("\nTIMING_ONLY = True: stopping before the inference server.")
            return

    timing = {"n": 0, "seconds": 0.0, "fallback": 0}

    def predict(series_path):
        """Called by the gateway once per test series. Returns one row with the 14 LABEL_COLS probabilities."""
        t0 = time.time()
        if t0 - START > TIME_BUDGET_H * 3600:
            probs = fallback  # out of time: finish the run instead of failing it
            timing["fallback"] += 1
        else:
            try:
                probs = predict_volume(models, reader.preprocess(series_path)[0], device)
            except Exception:  # one unreadable series should not fail the whole submission
                traceback.print_exc()
                probs = fallback
                timing["fallback"] += 1
        # The gateway puts each test series under /kaggle/shared; remove only this series afterwards
        shutil.rmtree(series_path, ignore_errors=True)
        timing["n"] += 1
        timing["seconds"] += time.time() - t0
        if timing["n"] % 50 == 0:
            print(f"{timing['n']} series, {timing['seconds'] / timing['n']:.1f} s each, "
                  f"{timing['fallback']} fallbacks, {(time.time() - START) / 3600:.2f} h since start")
        return pd.DataFrame({col: [float(p)] for col, p in zip(LABEL_COLS, probs)})

    # Inference server (Evaluation API of the competition)
    if root not in sys.path:
        sys.path.insert(0, root)  # the kaggle_evaluation package is in the competition data folder
    import kaggle_evaluation.rsna_inference_server

    inference_server = kaggle_evaluation.rsna_inference_server.RSNAInferenceServer(predict)
    if IS_RERUN:
        inference_server.serve()
    else:
        try:
            inference_server.run_local_gateway()
            print("Local gateway finished:", os.listdir(OUT), timing)
        except Exception:
            # Only a local check; the scoring run uses serve() above
            traceback.print_exc()


if __name__ == "__main__":
    main()
