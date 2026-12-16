"""Release-blocking model-quality qualification for Sthen T5 conversion.

The evaluator requires a labeled NPZ dataset with:
  inputs: float64 array [N, input_size]
  labels: integer array [N]

A conversion passes only if the converted model stays within the configured
accuracy-loss budget and meets prediction/logit agreement thresholds.
"""
import argparse
import ctypes as ct
import hashlib
import json
import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings" / "python"))
from sthen_native import SthenNative


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_model(sthen, model, inputs, output_size):
    fn = sthen.lib.sthen_run_nqnx_file
    outputs = np.empty((inputs.shape[0], output_size), dtype=np.float64)
    for i, row in enumerate(inputs):
        out_len = ct.c_size_t(0)
        out = outputs[i]
        rc = fn(
            str(model).encode("utf-8"),
            row.ctypes.data_as(ct.POINTER(ct.c_double)),
            row.size,
            out.ctypes.data_as(ct.POINTER(ct.c_double)),
            output_size,
            ct.byref(out_len),
        )
        if rc != 0 or out_len.value != output_size:
            raise RuntimeError(f"{model}: sample {i} failed rc={rc}, out_len={out_len.value}")
    return outputs


def mean_cosine(a, b):
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    denom = np.maximum(denom, 1e-12)
    return float(np.mean(np.sum(a * b, axis=1) / denom))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=pathlib.Path, required=True)
    p.add_argument("--converted", type=pathlib.Path, required=True)
    p.add_argument("--dataset", type=pathlib.Path, required=True,
                   help="Labeled .npz with inputs[N,D] and labels[N]")
    p.add_argument("--library", type=pathlib.Path, default=ROOT / "build" / "libsthen.so")
    p.add_argument("--output-size", type=int, required=True)
    p.add_argument("--max-accuracy-drop", type=float, default=0.02)
    p.add_argument("--min-top1-agreement", type=float, default=0.95)
    p.add_argument("--min-mean-cosine", type=float, default=0.98)
    p.add_argument("--report", type=pathlib.Path)
    args = p.parse_args()

    data = np.load(args.dataset)
    if "inputs" not in data or "labels" not in data:
        raise SystemExit("dataset must contain inputs and labels arrays")
    x = np.ascontiguousarray(data["inputs"], dtype=np.float64)
    y = np.asarray(data["labels"], dtype=np.int64).reshape(-1)
    if x.ndim != 2 or y.shape[0] != x.shape[0] or x.shape[0] < 32:
        raise SystemExit("quality qualification requires at least 32 labeled samples")

    sthen = SthenNative(args.library)
    base = run_model(sthen, args.baseline, x, args.output_size)
    conv = run_model(sthen, args.converted, x, args.output_size)

    base_pred = np.argmax(base, axis=1)
    conv_pred = np.argmax(conv, axis=1)
    base_acc = float(np.mean(base_pred == y))
    conv_acc = float(np.mean(conv_pred == y))
    acc_drop = base_acc - conv_acc
    agreement = float(np.mean(base_pred == conv_pred))
    cosine = mean_cosine(base, conv)
    rms = float(np.sqrt(np.mean(np.square(base))))
    nrmse = float(np.sqrt(np.mean(np.square(base - conv))) / max(rms, 1e-12))

    passed = (
        acc_drop <= args.max_accuracy_drop
        and agreement >= args.min_top1_agreement
        and cosine >= args.min_mean_cosine
    )
    report = {
        "schema": "sthen-quality-v1",
        "status": "pass" if passed else "fail",
        "samples": int(x.shape[0]),
        "baseline": {"path": str(args.baseline), "sha256": sha256(args.baseline), "accuracy": base_acc},
        "converted": {"path": str(args.converted), "sha256": sha256(args.converted), "accuracy": conv_acc},
        "metrics": {
            "accuracy_drop": acc_drop,
            "top1_agreement": agreement,
            "mean_cosine": cosine,
            "normalized_rmse": nrmse,
        },
        "thresholds": {
            "max_accuracy_drop": args.max_accuracy_drop,
            "min_top1_agreement": args.min_top1_agreement,
            "min_mean_cosine": args.min_mean_cosine,
        },
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
