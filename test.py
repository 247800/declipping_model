import numpy as np
import pandas as pd
import soundfile as sf
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torchmetrics.functional.audio import signal_noise_ratio

from dataset import AudioDataset
from unet import DeclippingUNet, center_crop_1d, prepare_unet_input
from utils import callback_test as cbt
from utils.masking import apply_mask
from utils.lsd_metrics import lsd_and_mrlsd
from utils.test_utils import load_checkpoint, get_checkpoints


def main():
    training_run = "20261120_200140_gtzan-all_unet-io-16ch_ei-sum_lw01_e78f"
    wandb_run_id = "g5lgmzzz"
    thresholds = [0.01, 0.05, 0.1, 0.3, 0.5]
    label = "gtzan-unet2-rl"  # adjust the label according to the specific test run

    export_checkpoints = None   # None = export for every checkpoint, or a list such as ["best-avg", "final"]

    # WAV export only for these checkpoints and audio types
    export_types = ["original", "clipped", "masked", "reconstructed"]

    score_col = "sdr_db"           # "sdr_db" = masked output, "sdr_db_rec" = raw network output
    export_compare = "previous"    #"previous"=better than the previous batch, "best"=better than the best batch so far

    project_dir = Path(__file__).resolve().parent
    run_dir = (project_dir / "exports_train" / training_run)
    checkpoints = get_checkpoints(run_dir, training_run, wandb_run_id)

    run_name, uuid_code, paths = cbt.create_run_dirs(
        root=project_dir / "exports_test",
        label=label,
        uuid_code=training_run.split("_")[-1],
        thresholds=thresholds,
    )
    json_dir = paths["metadata"]
    logs_dir = paths["logs"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("using", device)
    torch.manual_seed(0)

    state_dict, train_config, _ = load_checkpoint(checkpoints["best-avg"])
    del state_dict
    ds_percent = int(train_config.get("ds_percent", 80))
    split_seed = int(train_config.get("split_seed", 42))

    batch_size = 35

    dataset_dir = project_dir / "genres_original"
    sr_expected = 22050  # sample rate of GTZAN files
    sample_rate = cbt.get_sr(dataset_dir, sr_expected)
    test_files_json = run_dir / "metadata" / "test_files.json"

    dataset = AudioDataset(
        directory=dataset_dir,
        sr=sample_rate,
        filter_unsaturated=False,
        train=False,
        ds_percent=ds_percent,
        seed=split_seed,
        files_json=test_files_json,
    )
    if len(dataset) == 0:
        raise RuntimeError("Testing dataset contains no segments.")
    dataset.print_params()

    # segment table aligned with dataset indices; 'full' = segment without the zero-padded file tail
    seg_df = dataset.df.copy()
    frames = {name: sf.info(str(dataset_dir / name)).frames for name in seg_df["file_name"].unique()}
    seg_df["full"] = (seg_df["startframe"] + dataset.seg_len) <= seg_df["file_name"].map(frames)
    seg_df["stem"] = seg_df["file_name"].map(lambda name: Path(name).stem)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = DeclippingUNet().to(device)

    run = cbt.wb_run_test(run_name, batch_size, thresholds, dataset, logs_dir)
    cbt.save_json(json_dir / "eval_files.json", dataset.files)

    recorder = cbt.EvalRecorder(json_dir / "results.csv")
    per_file_results = []  # per-file metrics for every checkpoint and threshold
    # no suffix = masked output, _rec = raw network output, _clipped_input = clipped input (baseline)
    metric_cols = ["sdr_db", "lsd", "mr_lsd",
                   "sdr_db_rec", "lsd_rec", "mr_lsd_rec",
                   "sdr_db_clipped_input", "lsd_clipped_input", "mr_lsd_clipped_input"]

    for checkpoint_name, checkpoint_path in checkpoints.items():
        print(f"\nTesting checkpoint: {checkpoint_name}")
        print(f"Model file: {checkpoint_path}")

        state_dict, checkpoint_config, checkpoint_epoch = (load_checkpoint(checkpoint_path))
        model.load_state_dict(state_dict, strict=True)
        del state_dict
        model.eval()

        for threshold in thresholds:
            torch.manual_seed(0)
            print(f"\nClipping threshold: {threshold}")

            threshold_paths = (paths["checkpoints"][checkpoint_name][threshold])
            audio_paths = {
                audio_type: threshold_paths[audio_type]
                for audio_type in ("original", "clipped", "reconstructed", "masked")
            }
            result_dir = threshold_paths["metadata"]

            export = export_checkpoints is None or checkpoint_name in export_checkpoints
            offset = 0
            segment_rows = []        # metrics of every segment
            export_rows = []         # log of exported segments
            prev_score = None        # mean SDR of the previous valid batch (reset for every checkpoint and threshold)
            best_score = None        # best mean SDR so far (reset for every checkpoint and threshold)

            with torch.inference_mode():
                for batch_idx, x in enumerate(dataloader):
                    bs = x.size(0)
                    x = x.to(device, non_blocking=True)
                    x = prepare_unet_input(x)
                    y = torch.clamp(x, -threshold, threshold)
                    x_hat = model(y)

                    # crop everything to the output length of the U-Net, shape [B, T]
                    # position of the U-Net output inside the original segment
                    crop_start = (dataset.seg_len - x_hat.size(-1)) // 2
                    assert 2 * crop_start + x_hat.size(-1) == dataset.seg_len   # assumes symmetric center crop
                    x_c = center_crop_1d(x, x_hat.size(-1)).reshape(bs, -1)
                    y_c = center_crop_1d(y, x_hat.size(-1)).reshape(bs, -1)
                    x_hat = x_hat.reshape(bs, -1)
                    x_hat_masked = apply_mask(x_hat=x_hat, y=y_c, threshold=threshold, blending=False)

                    # metrics per segment: masked output, raw network output (rec) and clipped input (baseline)
                    clipped = (y_c.abs() >= threshold - 1e-4).any(dim=-1)   # same criterion as apply_mask
                    lsd_m, mr_lsd_m = lsd_and_mrlsd(x_hat_masked, x_c, reduction="none")
                    lsd_r, mr_lsd_r = lsd_and_mrlsd(x_hat, x_c, reduction="none")
                    lsd_c, mr_lsd_c = lsd_and_mrlsd(y_c, x_c, reduction="none")

                    meta = seg_df.iloc[offset:offset + bs][["file_name", "stem", "full"]].reset_index(drop=True)
                    metrics = pd.DataFrame({
                        "clipped": clipped.cpu().numpy(),
                        "sdr_db": signal_noise_ratio(preds=x_hat_masked, target=x_c).cpu().numpy(),
                        "sdr_db_rec": signal_noise_ratio(preds=x_hat, target=x_c).cpu().numpy(),
                        "sdr_db_clipped_input": signal_noise_ratio(preds=y_c, target=x_c).cpu().numpy(),
                        "lsd": lsd_m.cpu().numpy(),
                        "lsd_rec": lsd_r.cpu().numpy(),
                        "lsd_clipped_input": lsd_c.cpu().numpy(),
                        "mr_lsd": mr_lsd_m.cpu().numpy(),
                        "mr_lsd_rec": mr_lsd_r.cpu().numpy(),
                        "mr_lsd_clipped_input": mr_lsd_c.cpu().numpy(),
                    })
                    segment_rows.append(pd.concat([meta, metrics], axis=1))

                    # export the best segment of the batch when the batch mean SDR improves
                    if export:
                        valid = (meta["full"] & metrics["clipped"]).to_numpy()
                        batch_score = float(metrics.loc[valid, score_col].mean()) if valid.any() else float("nan")
                        if np.isfinite(batch_score):
                            reference = prev_score if export_compare == "previous" else best_score
                            if reference is None or batch_score > reference:
                                idx = int(metrics.loc[valid, score_col].idxmax())   # position inside the batch
                                tensors = {"original": x_c, "clipped": y_c,
                                           "reconstructed": x_hat, "masked": x_hat_masked}
                                for audio_type in export_types:
                                    audio = tensors[audio_type][idx].cpu().reshape(-1, 1).numpy()
                                    if not np.isfinite(audio).all():
                                        raise ValueError(f"Non-finite samples in batch {batch_idx} ({audio_type})")
                                    out_name = f"{uuid_code}_{label}_{cbt.thr_tag(threshold)}_{audio_type}_b{batch_idx:05d}.wav"
                                    with open(audio_paths[audio_type] / out_name, "xb") as stream:
                                        sf.write(stream, audio, sample_rate, format="WAV", subtype="FLOAT")
                                seg = seg_df.iloc[offset + idx]
                                export_rows.append({
                                    "batch_idx": batch_idx,
                                    "file_name": seg["file_name"],
                                    "startframe": int(seg["startframe"]),
                                    "crop_start": crop_start,
                                    "out_len": x_hat.size(-1),
                                    "batch_score": batch_score,
                                    "segment_score": float(metrics.loc[idx, score_col]),
                                    "score_col": score_col,
                                })
                            prev_score = batch_score
                            best_score = batch_score if best_score is None else max(best_score, batch_score)

                    offset += bs

            if offset != len(seg_df):
                raise RuntimeError(f"Processed {offset} segments, expected {len(seg_df)}.")

            if export:
                pd.DataFrame(export_rows).to_csv(result_dir / "exported_segments.csv", index=False)
                print(f"Audio exported: {len(export_rows)} segments x {len(export_types)} types")

            # average over full segments with clipping inside each file, then over files
            seg_metrics = pd.concat(segment_rows, ignore_index=True)
            full_segments = seg_metrics[seg_metrics["full"]]
            files = full_segments[full_segments["clipped"]].groupby("file_name")[metric_cols].mean()
            if files.empty:
                print("No clipped segments at this threshold, skipping.")
                continue
            files["sdr_gain_db"] = files["sdr_db"] - files["sdr_db_clipped_input"]
            files["sdr_gain_db_rec"] = files["sdr_db_rec"] - files["sdr_db_clipped_input"]
            files["lsd_gain"] = files["lsd_clipped_input"] - files["lsd"]
            files["lsd_gain_rec"] = files["lsd_clipped_input"] - files["lsd_rec"]
            files["mr_lsd_gain"] = files["mr_lsd_clipped_input"] - files["mr_lsd"]
            files["mr_lsd_gain_rec"] = files["mr_lsd_clipped_input"] - files["mr_lsd_rec"]
            files["clipped_fraction"] = full_segments.groupby("file_name")["clipped"].mean()

            files.to_csv(result_dir / "file_metrics.csv")
            per_file_results.append(files.reset_index().assign(checkpoint=checkpoint_name, threshold=threshold))

            batch_metrics = {col: files[col].tolist() for col in files.columns}  # one value per file
            recorder.add(
                checkpoint_name, checkpoint_epoch, threshold, batch_metrics,
                extra={"num_files_evaluated": len(files), "num_files_total": len(dataset.files)},
            )
            print(f"files: {len(files)}  "
                  f"SDR masked {files['sdr_db'].mean():.2f} dB / rec {files['sdr_db_rec'].mean():.2f} dB "
                  f"/ input {files['sdr_db_clipped_input'].mean():.2f} dB  "
                  f"LSD masked {files['lsd'].mean():.4f} / rec {files['lsd_rec'].mean():.4f}  "
                  f"MR-LSD masked {files['mr_lsd'].mean():.4f} / rec {files['mr_lsd_rec'].mean():.4f}")

        pd.concat(per_file_results, ignore_index=True).to_csv(json_dir / "per_file_metrics.csv", index=False)

    cbt.save_json(json_dir / "all_results.json", recorder.rows)
    recorder.log_to_wandb(run)
    run.finish()


if __name__ == "__main__":
    main()