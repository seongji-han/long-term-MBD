import argparse
import time

import numpy as np
import torch

from methods.lstm import LSTM
from .common import CASES, ROOT, case_path, digest, load_split, scaler, write_json


def metrics(pred, ref):
    pred, ref = np.asarray(pred, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    if not len(ref):
        return None
    if not np.isfinite(pred).all():
        return {"all_finite": False, "vector_nrmse": "nonfinite",
                "component_nrmse": ["nonfinite"] * ref.shape[1],
                "success_vector_nrmse_le_0_10": False,
                "success_all_components_le_0_10": False}
    err = pred - ref
    denom = np.sqrt(np.mean(np.sum(ref ** 2, axis=1)))
    rmse = np.sqrt(np.mean(np.sum(err ** 2, axis=1)))
    cd = np.sqrt(np.mean(ref ** 2, axis=0))
    cr = np.sqrt(np.mean(err ** 2, axis=0))
    value = float(rmse / denom) if denom > 0 else float("nan")
    component = np.divide(cr, cd, out=np.full_like(cr, np.nan), where=cd > 0)
    return {"all_finite": True, "vector_nrmse": value,
            "component_nrmse": component.tolist(), "vector_rmse_physical": float(rmse),
            "reference_vector_rms_physical": float(denom),
            "component_rmse_physical": cr.tolist(), "component_reference_rms_physical": cd.tolist(),
            "success_vector_nrmse_le_0_10": bool(np.isfinite(value) and value <= .10),
            "success_all_components_le_0_10": bool(np.isfinite(component).all() and (component <= .10).all())}


def load_model(case):
    checkpoint = case_path(case, "model") / "LSTM.pt"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    input_size = weights["lstm.weight_ih_l0"].shape[1]
    hidden_size = weights["lstm.weight_hh_l0"].shape[1]
    output_size = weights["fc.weight"].shape[0]
    num_layers = sum(key.startswith("lstm.weight_ih_l") for key in weights)
    model = LSTM(input_size, hidden_size, output_size, num_layers)
    model.load_state_dict(weights)
    model.eval()
    return model, checkpoint, {"input_size": input_size, "hidden_size": hidden_size,
                               "output_size": output_size, "num_layers": num_layers, "seq_len": 20}


def run_case(case, output_dir, smoke=False):
    torch.set_num_threads(1)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    times, raw = load_split(case, "test")
    train_time = np.loadtxt(case_path(case) / "input_train.txt", skiprows=1).reshape(-1)
    columns, nominal = CASES[case][1:]
    model_values = raw[:, columns]
    dim = len(columns)
    mean, std = np.zeros(dim), np.ones(dim)
    scale = scaler(case)
    if scale is not None:
        mean = np.asarray(scale["Acc"]["mean"])
        std = np.asarray(scale["Acc"]["std"]) + 1e-8
    physical = lambda value: np.asarray(value, dtype=np.float64) * std + mean
    model, checkpoint, architecture = load_model(case)
    seq = architecture["seq_len"]
    cutoff = float(train_time[-1])
    anchor = int(np.searchsorted(times, cutoff, side="right") - 1)
    first = anchor + 1
    assert first >= seq and times[anchor] <= cutoff < times[first]
    assert np.allclose(np.diff(times), np.median(np.diff(times)), rtol=1e-10, atol=1e-14)
    seed = model_values[first-seq:first].astype(np.float32)
    required = len(times) - first
    count = min(2, required) if smoke else required
    selected_time = times[first:first+count]
    pred_norm = np.full((count, dim), np.nan, dtype=np.float32)
    failure = None
    with torch.inference_mode():
        window = torch.from_numpy(seed.copy()[None])
        for index in range(count):
            nxt = model(window)
            pred_norm[index] = nxt.numpy()[0]
            if not torch.isfinite(nxt).all():
                failure = {"forecast_index": index, "time": float(selected_time[index])}
                break
            window = torch.cat((window[:, 1:, :], nxt[:, None, :]), dim=1)
    pred = physical(pred_norm)
    ref = physical(model_values[first:first+count])
    primary = selected_time >= nominal
    complete = count == required and failure is None
    record = {
        "case": case, "checkpoint_sha256": digest(checkpoint), "model": architecture,
        "refitting_performed": False, "smoke_test": smoke,
        "cutoff_last_training_time": cutoff, "anchor_last_observed_test_index": anchor,
        "anchor_last_observed_test_time": float(times[anchor]),
        "seed_first_time": float(times[first-seq]), "seed_last_time": float(times[anchor]),
        "first_autonomous_prediction_time": float(selected_time[0]),
        "last_prediction_time": float(selected_time[-1]),
        "requested_final_time": float(times[-1]), "nominal_primary_cutoff": nominal,
        "primary_sample_count": int(primary.sum()), "required_samples": required,
        "completed_full_horizon": complete, "time_step": float(np.median(np.diff(times))),
        "acceleration_source_columns_zero_based": columns,
        "prediction_units": "mm/s^2" if case == "vt" else "rad/s^2",
        "normalization_mean": mean.tolist(), "normalization_std_plus_epsilon": std.tolist(),
        "normalization_scope": "original full 0-0.5 s record; retained without refit" if case == "vt" else "none",
        "primary": {"autonomous": metrics(pred[primary], ref[primary])} if complete else None,
        "secondary": {"autonomous": metrics(pred, ref)} if complete else None,
        "completed_prefix_only": metrics(pred[primary], ref[primary]),
        "nonfinite_failure": failure, "elapsed_seconds": time.perf_counter() - started,
    }
    np.savez_compressed(output_dir / f"{case}.npz", time=selected_time, reference=ref,
                        autonomous=pred, primary_mask=primary, seed_time=times[first-seq:first],
                        seed_model_space=seed, seed_physical=physical(model_values[first-seq:first]),
                        autonomous_model_space=pred_norm, normalization_mean=mean,
                        normalization_std_plus_epsilon=std)
    write_json(output_dir / f"{case}.json", record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output-dir", "--output", type=__import__("pathlib").Path, default=ROOT / "results/lstm_autonomous")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    output = args.output_dir / "smoke" if args.smoke else args.output_dir
    records = [run_case(case, output, args.smoke) for case in args.cases]
    write_json(output / "summary.json", {"success_criterion_vector_nrmse": .10, "cases": records})
    return records


if __name__ == "__main__":
    main()
