from pathlib import Path
import hashlib
import json

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "sp_clean": ("single_pendulum/damped0.3_clean", [2], 5.),
    "dp_weak": ("double_pendulum/weak/clean", [2, 5], 5.),
    "dp_moderate": ("double_pendulum/moderate/clean", [2, 5], 5.),
    "dp_strong": ("double_pendulum/strong/clean", [2, 5], 5.),
    "vt": ("VT/clean", [2, 5, 8], .05),
}


def case_path(case, category="data"):
    path = ROOT / category / CASES[case][0]
    if path.exists():
        return path
    alias = {"dp_weak": "double_pendulum/moremoderate/clean", "dp_strong": "double_pendulum/chaotic/clean"}
    return ROOT / category / alias[case] if case in alias else path


def load_split(case, split):
    path = case_path(case)
    times = np.loadtxt(path / f"input_{split}.txt", skiprows=1).reshape(-1)
    values = np.loadtxt(path / f"output_{split}.txt", skiprows=1)
    return times, values


def read_anchor(case, index):
    path = case_path(case) / "output_test.txt"
    with path.open() as stream:
        next(stream)
        for j, line in enumerate(stream):
            if j == index:
                return np.fromstring(line, sep=" ")
    raise IndexError(index)


def scaler(case):
    path = case_path(case) / "scaler.pkl"
    return joblib.load(path) if path.exists() else None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_json(value):
    if isinstance(value, (np.floating, float)) and not np.isfinite(value):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(item) for item in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(finite_json(value), indent=2) + "\n")


def nrms(prediction, reference):
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if not len(reference):
        return None
    if reference.ndim == 1:
        reference = reference[:, None]
        prediction = prediction[:, None]
    error = prediction - reference
    return {
        "joint": float(np.linalg.norm(error) / np.linalg.norm(reference)),
        "per_component": (np.linalg.norm(error, axis=0) / np.linalg.norm(reference, axis=0)).tolist(),
    }
