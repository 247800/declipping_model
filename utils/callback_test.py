import wandb
import soundfile as sf
from pathlib import Path
import torch
import re
from datetime import datetime
import json
import math
import numpy as np
import pandas as pd


def create_run_dirs(root, label, uuid_code, thresholds):
    """
    Create exclusive directory for one testing run. Label refers to dataset used for testing.
    Uuid code is passed from corresponding training run to identify checkpoint version.
    """
    thresholds = list(thresholds)
    if not thresholds:
        raise ValueError("At least one clipping threshold is required.")
    if any(not math.isfinite(threshold) or threshold <= 0 for threshold in thresholds):
        raise ValueError("Clipping thresholds must be finite positive numbers.")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("Clipping thresholds must be unique.")

    safe_label = re.sub(r"[^A-Za-z0-9_-]+", "-", label).strip("-")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    while True:
        run_name = f"{datetime.now():%Y%m%d_%H%M%S}_{safe_label}_{uuid_code}"
        run_dir = root / run_name
        try:
            run_dir.mkdir(exist_ok=False)
            break
        except FileExistsError:
            continue
    paths = {"run": run_dir}
    for name in ("audio", "logs", "metadata"):
        paths[name] = run_dir / name
        paths[name].mkdir()

    paths["checkpoints"] = {}
    for checkpoint_name in (
            "best-avg",
            "best-delta",
            "last",
            "final",
            "epoch010",
            "epoch020",
            "epoch030",
            "epoch040",
            "epoch050",
            "epoch060",
            "epoch070",
            "epoch080",
            "epoch090",
            "epoch100",
    ):
        checkpoint_paths = {}
        paths["checkpoints"][checkpoint_name] = checkpoint_paths

        for threshold in thresholds:
            threshold_name = (f"thr_{str(threshold).replace('.', 'p')}")
            audio_dir = (paths["audio"] / f"ckpt_{checkpoint_name}" / threshold_name)
            metadata_dir = (paths["metadata"] / f"ckpt_{checkpoint_name}" / threshold_name)
            metadata_dir.mkdir(parents=True, exist_ok=False)
            threshold_paths = {"metadata": metadata_dir}

            for audio_type in ("original", "clipped", "reconstructed","masked"):
                audio_path = audio_dir / audio_type
                audio_path.mkdir(parents=True, exist_ok=False)
                threshold_paths[audio_type] = audio_path

            checkpoint_paths[threshold] = threshold_paths
    return run_name, uuid_code, paths

def get_sr(directory, expected_sr=None):
    files = sorted(p for p in Path(directory).rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    if not files:
        raise FileNotFoundError(f"No WAV files found in {directory!r}")
    loaded_sr = sf.info(str(files[0])).samplerate
    if expected_sr is not None and loaded_sr != expected_sr:
        raise ValueError(f"{files[0]}: expected sample rate of {expected_sr} but got {loaded_sr} instead")
    return loaded_sr

def wb_run_test(run_name, batch_size, thresholds, dataset, logs_dir):
    wandb.login()
    run = wandb.init(
        project="declipping-unet-test",
        name=run_name,
        job_type="test",
        dir=str(logs_dir),
        config={
            "batch_size": batch_size,
            "thresholds": thresholds,
            "num_segments": len(dataset),
            "split_seed": dataset.seed,
            "torch_seed": 0,
        },
    )
    return run

def thr_tag(threshold):
    return f"thr_{str(threshold).replace('.', 'p')}"

class EvalRecorder:
    """Collect per-batch curves and per-(checkpoint, threshold) averages."""
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.rows = []      # one row per (checkpoint, threshold)
        self.curves = {}    # (metric, threshold) -> {checkpoint: [values per batch]}

    def add(self, checkpoint, epoch, threshold, batch_metrics, extra=None):
        """batch_metrics: dict metric_name -> list of per-batch values."""
        for metric, values in batch_metrics.items():
            self.curves.setdefault((metric, threshold), {})[checkpoint] = list(values)
        row = {"checkpoint": checkpoint, "epoch": epoch, "threshold": threshold}
        row.update(extra or {})
        for metric, values in batch_metrics.items():
            row[metric] = float(np.mean(values))
        self.rows.append(row)
        self.to_dataframe().to_csv(self.csv_path, index=False, encoding="utf-8")

    def to_dataframe(self):
        return pd.DataFrame(self.rows)

    def log_to_wandb(self, run):
        df = self.to_dataframe()
        payload = {"results/table": wandb.Table(dataframe=df)}

        metrics = sorted({m for m, _ in self.curves})
        thresholds = sorted({t for _, t in self.curves})

        for metric in metrics:
            for thr in thresholds:
                per_ckpt = self.curves.get((metric, thr))
                if not per_ckpt:
                    continue
                keys = list(per_ckpt.keys())
                n = min(len(v) for v in per_ckpt.values())
                xs = list(range(n))
                ys = [per_ckpt[k][:n] for k in keys]
                payload[f"{metric}/{thr_tag(thr)}"] = wandb.plot.line_series(
                    xs=xs, ys=ys, keys=keys,
                    title=f"{metric} | threshold {thr}", xname="batch")

                # Average per checkpoint as a bar chart
                sub = df[df["threshold"] == thr][["checkpoint", metric]]
                tbl = wandb.Table(dataframe=sub)
                payload[f"{metric}_avg/{thr_tag(thr)}"] = wandb.plot.bar(
                    tbl, "checkpoint", metric,
                    title=f"avg {metric} | threshold {thr}")

        run.log(payload)
        art = wandb.Artifact(f"{run.name}-results", type="test-results")
        art.add_file(str(self.csv_path))
        run.log_artifact(art)


def export_audio(output_dir, wf, sr, threshold, ckpt, uuid_code, name="reconstructed"):
    if wf.ndim == 1:
        wf = wf.unsqueeze(0)
    elif wf.ndim != 2:
        raise ValueError("Expected waveform with shape [samples] or [channels, samples], got {tuple(wf.shape)}.")

    audio = wf.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(audio).all().item():
        raise ValueError("Cannot export non-finite audio samples.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = (f"{uuid_code}_ckpt{ckpt}_threshold{threshold}_{name}.wav")
    path = output_dir / filename

    with path.open("xb") as stream:
        sf.write(
            stream,
            audio.transpose(0, 1).numpy(),
            sr,
            format="WAV",
            subtype="FLOAT"
        )

    print(f"Audio exported: {path}")
    return path

def save_json(path, data):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)


