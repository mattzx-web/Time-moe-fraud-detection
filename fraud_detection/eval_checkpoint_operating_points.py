#!/usr/bin/env python3
"""
Evaluate anti-fraud checkpoints at business operating points.

This script compares saved Time-MoE anti-fraud checkpoints on the same test set
and reports ranking metrics plus low-FPR and top-rate operating points.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for candidate in (SCRIPT_DIR, PROJECT_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import train_timemoe_antifraud_v2 as train_v2  # noqa: E402


DEFAULT_CHECKPOINTS = (
    "best_model_auc.pt",
    "best_model_ap.pt",
    "best_model_tpr_at_fpr1.pt",
)


def safe_auc(labels: np.ndarray, preds: np.ndarray) -> float:
    try:
        return float(roc_auc_score(labels, preds))
    except Exception:
        return 0.5


def safe_ap(labels: np.ndarray, preds: np.ndarray) -> float:
    try:
        return float(average_precision_score(labels, preds))
    except Exception:
        return 0.0


def ranked_arrays(labels: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
    order = np.argsort(preds)[::-1]
    sorted_labels = labels[order].astype(np.float64)
    sorted_preds = preds[order]
    cum_pos = np.cumsum(sorted_labels)
    cum_neg = np.cumsum(1.0 - sorted_labels)
    total_pos = max(float(cum_pos[-1]), 1e-10)
    total_neg = max(float(cum_neg[-1]), 1e-10)
    return {
        "labels": sorted_labels,
        "preds": sorted_preds,
        "tpr": cum_pos / total_pos,
        "fpr": cum_neg / total_neg,
        "precision": cum_pos / (np.arange(len(sorted_labels)) + 1),
        "total_pos": total_pos,
        "total_neg": total_neg,
    }


def compute_operating_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    fpr_points: tuple[float, ...],
    top_rates: tuple[float, ...],
) -> dict[str, Any]:
    ranked = ranked_arrays(labels, preds)
    sorted_labels = ranked["labels"]
    sorted_preds = ranked["preds"]
    tpr = ranked["tpr"]
    fpr = ranked["fpr"]
    precision = ranked["precision"]
    total_pos = ranked["total_pos"]
    total_neg = ranked["total_neg"]

    metrics: dict[str, Any] = {
        "auc": safe_auc(labels, preds),
        "ap": safe_ap(labels, preds),
        "ks": float(np.max(np.abs(tpr - fpr))),
        "pred_mean": float(np.mean(preds)),
        "pred_std": float(np.std(preds)),
        "pred_min": float(np.min(preds)),
        "pred_max": float(np.max(preds)),
        "n": int(len(labels)),
        "positives": int(np.sum(labels)),
        "fraud_rate": float(np.mean(labels)),
    }

    for point in fpr_points:
        idxs = np.where(fpr >= point)[0]
        idx = int(idxs[0]) if len(idxs) else len(sorted_labels) - 1
        key = f"{point:g}"
        metrics[f"tpr_at_fpr{key}"] = float(tpr[idx])
        metrics[f"precision_at_fpr{key}"] = float(precision[idx])
        metrics[f"threshold_at_fpr{key}"] = float(sorted_preds[idx])
        metrics[f"predicted_positive_rate_at_fpr{key}"] = float((idx + 1) / len(sorted_labels))
        metrics[f"fp_count_at_fpr{key}"] = int(round(fpr[idx] * total_neg))
        metrics[f"tp_count_at_fpr{key}"] = int(round(tpr[idx] * total_pos))

    for rate in top_rates:
        k = max(1, int(round(len(sorted_labels) * rate)))
        tp = float(np.sum(sorted_labels[:k]))
        key = f"{rate:g}"
        metrics[f"precision_at_top{key}"] = float(tp / k)
        metrics[f"recall_at_top{key}"] = float(tp / total_pos)
        metrics[f"threshold_at_top{key}"] = float(sorted_preds[k - 1])
        metrics[f"k_at_top{key}"] = int(k)

    return metrics


def restored_router_state(train_config: dict[str, Any], metric_epoch: int) -> tuple[float, int]:
    epoch0 = max(int(metric_epoch) - 1, 0)
    warmup = int(train_config.get("router_temp_warmup_epochs", 10))
    cooldown = max(int(train_config.get("router_temp_cooldown_epochs", 30)), warmup + 1)
    high = float(train_config.get("router_temp_high", 2.0))
    low = float(train_config.get("router_temp_low", 0.5))

    if epoch0 < warmup:
        temperature = high
    elif epoch0 < cooldown:
        progress = (epoch0 - warmup) / (cooldown - warmup)
        temperature = high - (high - low) * progress
    else:
        temperature = low

    switch_epoch = int(train_config.get("top_k_switch_epoch", 20))
    before = int(train_config.get("top_k_before_switch", 2))
    after = int(train_config.get("top_k_after_switch", 1))
    top_k = before if epoch0 < switch_epoch else after
    return temperature, top_k


def parse_run(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, path = value.split("=", 1)
        return name, Path(path)
    path = Path(value)
    return path.name, path


def evaluate_checkpoint(
    checkpoint_path: Path,
    run_name: str,
    data_metadata: dict[str, Any],
    dataloader: DataLoader,
    device: torch.device,
    fpr_points: tuple[float, ...],
    top_rates: tuple[float, ...],
) -> dict[str, Any]:
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    config = checkpoint.get("config", {})
    model_config = dict(config.get("model", train_v2.MODEL_CONFIG))
    train_config = dict(config.get("train", train_v2.TRAIN_CONFIG))

    model_config["input_dim"] = int(data_metadata["n_features"])
    model_config["num_experts"] = int(model_config.get("num_experts", 8))
    model_config["expert_capacity_factor"] = float(model_config.get("expert_capacity_factor", 1.25))

    metric_epoch = int(checkpoint.get("metrics", {}).get("epoch", checkpoint.get("epoch", 0) + 1))
    temperature, top_k = restored_router_state(train_config, metric_epoch)
    model_config["top_k"] = min(top_k, model_config["num_experts"])

    model = train_v2.TimeMoEAntiFraudV2(model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    if hasattr(model, "moe_router"):
        model.moe_router.set_temperature(temperature)
        model.moe_router.top_k = min(top_k, model_config["num_experts"])
    model.eval()

    preds = []
    labels = []
    with torch.no_grad():
        for features, attention_mask, batch_labels, _time_deltas in dataloader:
            features = features.to(device)
            attention_mask = attention_mask.to(device)
            output = model(features, attention_mask)
            preds.append(output.detach().cpu().numpy())
            labels.append(batch_labels.numpy())

    all_preds = np.concatenate(preds)
    all_labels = np.concatenate(labels)
    metrics = compute_operating_metrics(all_labels, all_preds, fpr_points, top_rates)
    metrics.update(
        {
            "run": run_name,
            "checkpoint": checkpoint_path.name,
            "checkpoint_path": str(checkpoint_path),
            "exists": True,
            "source_epoch": metric_epoch,
            "restored_temperature": float(temperature),
            "restored_top_k": int(top_k),
            "checkpoint_metrics": checkpoint.get("metrics", {}),
            "primary_metric": checkpoint.get("primary_metric"),
        }
    )
    return metrics


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            if row.get("exists"):
                writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--timestamp", default="seq_v1")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--run", action="append", default=[], help="name=/path/to/output_dir or /path/to/output_dir")
    parser.add_argument("--checkpoint", action="append", default=list(DEFAULT_CHECKPOINTS))
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--fpr_points", default="0.005,0.01,0.02,0.05")
    parser.add_argument("--top_rates", default="0.001,0.005,0.01,0.02,0.05")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fpr_points = tuple(float(x) for x in args.fpr_points.split(",") if x)
    top_rates = tuple(float(x) for x in args.top_rates.split(",") if x)

    _, x_test, _, y_test, _, time_delta_test, metadata, timestamp = train_v2.load_data(
        args.data_dir,
        args.timestamp,
    )
    seq_len = int(metadata.get("seq_len", x_test.shape[1]))
    n_features = int(metadata.get("n_features", x_test.shape[-1]))
    dataset = train_v2.AntiFraudDataset(x_test, y_test, time_delta_test, seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    runs = [parse_run(run) for run in args.run]
    if not runs:
        raise SystemExit("At least one --run is required")

    results: list[dict[str, Any]] = []
    for run_name, run_dir in runs:
        for checkpoint_name in args.checkpoint:
            checkpoint_path = run_dir / checkpoint_name
            if not checkpoint_path.exists():
                results.append(
                    {
                        "run": run_name,
                        "checkpoint": checkpoint_name,
                        "checkpoint_path": str(checkpoint_path),
                        "exists": False,
                    }
                )
                continue
            print(f"Evaluating {run_name}/{checkpoint_name}", flush=True)
            results.append(
                evaluate_checkpoint(
                    checkpoint_path,
                    run_name,
                    {"n_features": n_features},
                    dataloader,
                    device,
                    fpr_points,
                    top_rates,
                )
            )

    payload = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_dir": str(args.data_dir),
        "data_timestamp": timestamp,
        "test_n": int(len(y_test)),
        "test_fraud_rate": float(np.mean(y_test)),
        "fpr_points": fpr_points,
        "top_rates": top_rates,
        "results": results,
    }
    json_path = output_dir / f"checkpoint_operating_points_{timestamp}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    columns = [
        "run",
        "checkpoint",
        "source_epoch",
        "restored_top_k",
        "auc",
        "ap",
        "ks",
    ]
    columns.extend(f"tpr_at_fpr{point:g}" for point in fpr_points)
    columns.extend(f"precision_at_fpr{point:g}" for point in fpr_points)
    for rate in top_rates:
        columns.extend([f"precision_at_top{rate:g}", f"recall_at_top{rate:g}", f"k_at_top{rate:g}"])
    csv_path = output_dir / f"checkpoint_operating_points_{timestamp}.csv"
    write_csv(csv_path, results, columns)

    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")
    valid = [row for row in results if row.get("exists")]
    print("Top by AP:")
    for row in sorted(valid, key=lambda item: item["ap"], reverse=True)[:5]:
        print(
            json.dumps(
                {
                    "run": row["run"],
                    "checkpoint": row["checkpoint"],
                    "auc": row["auc"],
                    "ap": row["ap"],
                    "ks": row["ks"],
                    "tpr_at_fpr0.01": row.get("tpr_at_fpr0.01"),
                },
                ensure_ascii=False,
            )
        )
    print("Top by TPR@1%FPR:")
    for row in sorted(valid, key=lambda item: item.get("tpr_at_fpr0.01", 0.0), reverse=True)[:5]:
        print(
            json.dumps(
                {
                    "run": row["run"],
                    "checkpoint": row["checkpoint"],
                    "auc": row["auc"],
                    "ap": row["ap"],
                    "ks": row["ks"],
                    "tpr_at_fpr0.01": row.get("tpr_at_fpr0.01"),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
