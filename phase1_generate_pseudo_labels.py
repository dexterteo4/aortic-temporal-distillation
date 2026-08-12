"""Phase I: Generate teacher pseudo-labels over the unannotated pool.

Reference implementation for the paper "Spatiotemporal Distillation via
Recurrent Bottlenecks for Aortic Tracking".

Runs each fully-supervised 2D teacher fold checkpoint independently over every
frame in the unannotated distillation pool (D_D), binarizing predictions at
tau_bin = 0.50. Produces, per fold:

  labels_frames_ML_high_capacity (Custom)/fold_<n>/
    <patient_id>/<series>/label_frame_##.nii.gz
    pseudo_label_confidence.csv
    hard_cases_anomalies.csv
    low_conf_only_anomalies.csv

The `pseudo_label_confidence.csv` output is consumed by
`phase1_correct_pseudo_labels.py`.

Usage:
    python phase1_generate_pseudo_labels.py [--frames-root DIR] \
        [--model-dir DIR] [--pseudo-root DIR] [--threshold 0.5]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import SimpleITK as sitk
from scipy.ndimage import zoom
from skimage.measure import label
from tqdm import tqdm

ROOT = Path.cwd()


def parse_args():
    parser = argparse.ArgumentParser(description="Generate teacher pseudo-labels (per fold).")
    parser.add_argument("--frames-root", type=str, default="2D_nifti_frames_from_dicom",
                        help="Folder containing per-patient/per-series frame_*.nii.gz files.")
    parser.add_argument("--model-dir", type=str, default="a-unet_teacher_high_capacity (Custom)",
                        help="Folder containing the teacher fold_*.pt checkpoints.")
    parser.add_argument("--pseudo-root", type=str, default="labels_frames_ML_high_capacity (Custom)",
                        help="Base output folder for per-fold pseudo-labels.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold (tau_bin).")
    parser.add_argument("--low-conf-threshold", type=float, default=0.85,
                        help="Composite confidence cutoff for low-confidence flagging (S_conf).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing pseudo-labels.")
    return parser.parse_args()


def load_fold_models(model_dir: Path, device: torch.device):
    fold_paths = sorted(model_dir.glob("fold_*.pt"))
    if not fold_paths:
        raise FileNotFoundError(f"No fold_*.pt models found in {model_dir}")
    models = []
    for fp in fold_paths:
        m = torch.load(str(fp), map_location=device, weights_only=False)
        if not isinstance(m, torch.nn.Module):
            raise TypeError(f"Expected a torch.nn.Module in {fp}")
        m = m.to(device)
        m.eval()
        models.append(m)
        print(f"  ✅ Loaded {fp.name}")
    return models


def main():
    args = parse_args()

    FRAMES_ROOT = ROOT / args.frames_root
    PSEUDO_ROOT = ROOT / args.pseudo_root
    MODEL_FOLDS_DIR = ROOT / args.model_dir

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    INPUT_SIZE = (320, 320)
    THRESHOLD = args.threshold
    LOW_CONF_THRESHOLD = args.low_conf_threshold
    OVERWRITE_EXISTING = args.overwrite

    print(f"Inference device: {DEVICE}")
    print(f"Pseudo-label base folder: {PSEUDO_ROOT}")

    print("\n" + "=" * 70)
    print("Loading teacher fold models...")
    print("=" * 70)
    models = load_fold_models(MODEL_FOLDS_DIR, DEVICE)
    print(f"\nLoaded {len(models)} fold models for independent pseudo-label generation")

    frame_paths = sorted(FRAMES_ROOT.glob("*/*/frame_*.nii.gz"))
    if not frame_paths:
        raise RuntimeError(f"No frame files found in {FRAMES_ROOT}")
    print(f"Found {len(frame_paths)} frames for pseudo-label inference")

    fieldnames = ["patient_id", "series", "frame", "confidence", "foreground_conf",
                  "certainty", "num_aortas", "anomaly_reason", "output_path"]

    summary_rows = []

    for fold_idx, model in enumerate(models, 1):
        print("\n" + "=" * 70)
        print(f"Generating pseudo-labels — Fold {fold_idx}")
        print("=" * 70)

        fold_out_root = PSEUDO_ROOT / f"fold_{fold_idx}"
        confidence_rows = []
        hard_case_rows = []
        low_conf_only_rows = []

        with torch.no_grad():
            pbar = tqdm(frame_paths, desc=f"Fold {fold_idx} inference")
            for frame_path in pbar:
                patient_id = frame_path.parent.parent.name
                series_name = frame_path.parent.name
                frame_num = int(frame_path.name.replace("frame_", "").replace(".nii.gz", ""))

                out_dir = fold_out_root / patient_id / series_name
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"label_frame_{frame_num:02d}.nii.gz"

                if out_path.exists() and not OVERWRITE_EXISTING:
                    continue

                frame_img = sitk.ReadImage(str(frame_path))
                frame_arr = sitk.GetArrayFromImage(frame_img).squeeze().astype(np.float32)
                original_shape = frame_arr.shape

                # Robust per-frame intensity normalisation.
                p99 = np.percentile(frame_arr, 99)
                p01 = np.percentile(frame_arr, 1)
                frame_arr = np.clip(frame_arr, p01, p99)
                frame_arr = (frame_arr - p01) / (p99 - p01) if p99 > p01 else np.zeros_like(frame_arr)

                zf = (INPUT_SIZE[0] / frame_arr.shape[0], INPUT_SIZE[1] / frame_arr.shape[1])
                frame_resized = zoom(frame_arr, zf, order=1)

                x = torch.from_numpy(np.ascontiguousarray(frame_resized)).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
                logits = model(x)
                prob = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
                pred = (prob > THRESHOLD).astype(np.uint8)

                labeled_pred = label(pred, connectivity=2)
                num_aortas = int(labeled_pred.max())

                # Composite confidence: S_conf = 0.7 * c_fg + 0.3 * c_certainty.
                fg_conf = float(prob[pred == 1].mean()) if pred.any() else 0.0
                certainty = float(np.abs(prob - 0.5).mean() * 2.0)
                confidence = 0.7 * fg_conf + 0.3 * certainty

                back_zoom = (original_shape[0] / pred.shape[0], original_shape[1] / pred.shape[1])
                pred_native = zoom(pred, back_zoom, order=0).astype(np.uint8)

                pred_sitk = sitk.GetImageFromArray(pred_native)
                if frame_img.GetDimension() == 3 and frame_img.GetSize()[2] == 1:
                    pred_sitk = sitk.JoinSeries(pred_sitk)
                pred_sitk.CopyInformation(frame_img)
                sitk.WriteImage(pred_sitk, str(out_path))

                is_low_conf = confidence < LOW_CONF_THRESHOLD
                is_wrong_aortas = num_aortas != 2

                if is_low_conf and is_wrong_aortas:
                    anomaly_reason = "low_conf+wrong_aortas"
                elif is_low_conf:
                    anomaly_reason = "low_conf_only"
                elif is_wrong_aortas:
                    anomaly_reason = "wrong_aortas_only"
                else:
                    anomaly_reason = ""

                row = {
                    "patient_id": patient_id,
                    "series": series_name,
                    "frame": frame_num,
                    "confidence": round(confidence, 6),
                    "foreground_conf": round(fg_conf, 6),
                    "certainty": round(certainty, 6),
                    "num_aortas": num_aortas,
                    "anomaly_reason": anomaly_reason,
                    "output_path": str(out_path),
                }
                confidence_rows.append(row)

                if is_low_conf or is_wrong_aortas:
                    hard_case_rows.append(row)
                if is_low_conf and not is_wrong_aortas:
                    low_conf_only_rows.append(row)

        for csv_name, rows in [
            ("pseudo_label_confidence.csv", confidence_rows),
            ("hard_cases_anomalies.csv", hard_case_rows),
            ("low_conf_only_anomalies.csv", low_conf_only_rows),
        ]:
            csv_path = fold_out_root / csv_name
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

        n_anomalies = len(hard_case_rows)
        n_low_conf = len(low_conf_only_rows)
        summary_rows.append({
            "fold": fold_idx,
            "pseudo_labels": len(confidence_rows),
            "anomalies": n_anomalies,
            "low_conf_only": n_low_conf,
        })

        print(f"\n  Fold {fold_idx}:")
        print(f"    Total pseudo-labels:  {len(confidence_rows)}")
        print(f"    Anomalies flagged:    {n_anomalies}")
        print(f"    Low-conf only (safe): {n_low_conf}")
        print(f"    CSVs saved to:        {fold_out_root}/")

    print("\n" + "=" * 70)
    print("Cross-fold comparison summary")
    print("=" * 70)
    print(f"  {'Fold':>6} | {'Labels':>8} | {'Anomalies':>10} | {'LowConf':>8}")
    print(f"  {'-'*6}-+-{'-'*8}-+-{'-'*10}-+-{'-'*8}")
    for s in summary_rows:
        print(f"  {s['fold']:>6} | {s['pseudo_labels']:>8} | {s['anomalies']:>10} | {s['low_conf_only']:>8}")

    print(f"\n  ✅ All fold pseudo-labels saved under: {PSEUDO_ROOT}/fold_<N>/")


if __name__ == "__main__":
    main()
