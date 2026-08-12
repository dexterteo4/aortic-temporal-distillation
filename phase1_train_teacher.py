"""Phase I: Fully-supervised 2D spatial teacher training (5-fold CV).

Reference implementation for the paper "Spatiotemporal Distillation via
Recurrent Bottlenecks for Aortic Tracking".

Trains a high-capacity Attention U-Net on the small end-diastolic labeled
dataset (D_L). Checkpoint selection uses a lexicographical gatekeeper that
first enforces a Dice floor (DSC >= tau_dice), then maximises the anatomical
feasibility rate (fraction of predictions with exactly 2 connected components),
using DSC only as a tiebreaker.

Prerequisites (produced by the data-preparation step):
- 2D_nifti_frames_from_dicom/<patient>/<series>/frame_##.nii.gz   (cine frames)
- 2D_segs/<patient>/<series>.nii.gz                                (aligned expert masks)
- annotations.json                                                 (annotation map)
- 2D_nifti_frames_from_dicom/test_dataset_25.csv                   (held-out split)

The annotation map (annotations.json) replaces the hard-coded ANNOTATIONS dict
from the notebook so that no patient identifiers are committed to the repo.
It maps patient_id -> {"skip": bool, "frame": int|null, "series": ...}.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import SimpleITK as sitk
from tqdm import tqdm
from scipy.ndimage import zoom, gaussian_filter, rotate as nd_rotate
from scipy.spatial import cKDTree
from skimage.measure import label as sklabel

from monai.networks.nets import AttentionUnet
from monai.losses import DiceFocalLoss
from monai.utils import set_determinism

# ============================================================================
# CONFIG
# ============================================================================
ROOT = Path.cwd()
FRAMES_ROOT = ROOT / "2D_nifti_frames_from_dicom"
AO_SEGS_ROOT = ROOT / "2D_segs"
MODEL_FOLDS_DIR = ROOT / "a-unet_teacher_high_capacity (Custom)"
MODEL_FOLDS_DIR.mkdir(parents=True, exist_ok=True)

ANNOTATIONS_PATH = ROOT / "annotations.json"

BATCH_SIZE = 11
LEARNING_RATE = 1e-4
NUM_EPOCHS = 200
INPUT_SIZE = (320, 320)

# Augmentation knobs (tuned for the lexicographical gatekeeper — frac_2cc first).
AUG_FADE_PROB      = 0.20
AUG_FADE_MIN       = 0.60
AUG_GAMMA_PROB     = 0.35
AUG_CONTRAST_PROB  = 0.25
AUG_NOISE_PROB     = 0.15
AUG_BLUR_PROB      = 0.15
AUG_ROTATE_PROB    = 0.35
AUG_ROTATE_MAX_DEG = 15.0
AUG_SCALE_PROB     = 0.25
AUG_SCALE_RANGE    = (0.88, 1.12)

WEIGHT_DECAY = 1e-5
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE = 30

# Dice floor for the lexicographical gatekeeper (tau_dice in the paper).
DICE_GATE_THRESHOLD = 0.50

# DiceFocalLoss component weights (lambda_dice / lambda_focal in the paper).
LAMBDA_DICE = 1.0
LAMBDA_FOCAL = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# LOAD ANNOTATIONS (redacted — kept out of source control)
# ============================================================================
if not ANNOTATIONS_PATH.exists():
    raise FileNotFoundError(
        f"Missing {ANNOTATIONS_PATH}. Provide a redacted annotation map "
        f'mapping patient_id -> {{"skip": bool, "frame": int|null, "series": ...}}.'
    )
with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
    ANNOTATIONS = json.load(f)

set_determinism(seed=42)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

print(f"Training on device: {DEVICE}")
print(f"Batch size: {BATCH_SIZE} | Epochs: {NUM_EPOCHS} | LR: {LEARNING_RATE}")
print("Early stopping: Lexicographical Gatekeeper — (frac_2_components, Dice)")


# ============================================================================
# PATH HELPERS
# ============================================================================
def get_frame_path(series_dir: Path, frame_idx: int):
    p_gz = series_dir / f"frame_{frame_idx:02d}.nii.gz"
    if p_gz.exists():
        return p_gz
    p_nii = series_dir / f"frame_{frame_idx:02d}.nii"
    if p_nii.exists():
        return p_nii
    return None


def get_series_label_path(patient_id: str, series_name: str):
    p_gz = AO_SEGS_ROOT / patient_id / f"{series_name}.nii.gz"
    if p_gz.exists():
        return p_gz
    p_nii = AO_SEGS_ROOT / patient_id / f"{series_name}.nii"
    if p_nii.exists():
        return p_nii
    return None


def parse_series_num(series_name: str):
    try:
        return int(series_name.split("_")[0])
    except Exception:
        return None


# ============================================================================
# DATASET
# ============================================================================
class MonaiAortaDataset(Dataset):
    """Load reference frames and labels with robustness augmentations."""

    def __init__(self, patient_frame_pairs, augment=True):
        self.pairs = patient_frame_pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        patient_id, series_name, frame_num = self.pairs[idx]

        frame_path = get_frame_path(FRAMES_ROOT / patient_id / series_name, frame_num)
        frame_img = sitk.ReadImage(str(frame_path))
        frame_arr = sitk.GetArrayFromImage(frame_img).squeeze().astype(np.float32)

        label_path = get_series_label_path(patient_id, series_name)
        if label_path is None:
            label_arr = np.zeros_like(frame_arr, dtype=np.float32)
        else:
            label_img = sitk.ReadImage(str(label_path))
            label_arr = sitk.GetArrayFromImage(label_img).astype(np.float32)
            label_arr = np.squeeze(label_arr)
            if label_arr.ndim == 3:
                label_arr = label_arr[label_arr.shape[0] // 2]
            if label_arr.ndim != 2:
                label_arr = np.zeros_like(frame_arr, dtype=np.float32)

        # Robust per-frame intensity normalisation.
        p99 = np.percentile(frame_arr, 99)
        p01 = np.percentile(frame_arr, 1)
        frame_arr = np.clip(frame_arr, p01, p99)
        frame_arr = (frame_arr - p01) / (p99 - p01) if p99 > p01 else np.zeros_like(frame_arr)
        label_arr = (label_arr > 0.5).astype(np.float32)

        frame_zoom = (INPUT_SIZE[0] / frame_arr.shape[0], INPUT_SIZE[1] / frame_arr.shape[1])
        label_zoom = (INPUT_SIZE[0] / label_arr.shape[0], INPUT_SIZE[1] / label_arr.shape[1])
        frame_arr = zoom(frame_arr, frame_zoom, order=1)
        label_arr = zoom(label_arr, label_zoom, order=0)

        if self.augment:
            # Fading simulation (preferentially where vessel exists).
            if random.random() < AUG_FADE_PROB:
                fade_factor = random.uniform(AUG_FADE_MIN, 0.90)
                if label_arr.any():
                    soft_roi = gaussian_filter(label_arr, sigma=3.0)
                    max_soft = float(soft_roi.max())
                    if max_soft > 0:
                        soft_roi = soft_roi / max_soft
                    frame_arr = frame_arr * (1.0 - (1.0 - fade_factor) * (0.25 + 0.75 * soft_roi))
                else:
                    frame_arr = frame_arr * fade_factor

            if random.random() < AUG_GAMMA_PROB:
                gamma = random.uniform(0.7, 1.6)
                frame_arr = np.clip(frame_arr ** gamma, 0, 1)

            if random.random() < AUG_CONTRAST_PROB:
                mean_val = frame_arr.mean()
                contrast = random.uniform(0.75, 1.25)
                frame_arr = np.clip((frame_arr - mean_val) * contrast + mean_val, 0, 1)

            if random.random() < AUG_BLUR_PROB:
                sigma = random.uniform(0.3, 1.0)
                frame_arr = gaussian_filter(frame_arr, sigma=sigma)
                frame_arr = np.clip(frame_arr, 0, 1)

            if random.random() < AUG_NOISE_PROB:
                noise = np.random.normal(0, 0.04, frame_arr.shape)
                frame_arr = np.clip(frame_arr + noise, 0, 1)

            if random.random() < AUG_ROTATE_PROB:
                angle = random.uniform(-AUG_ROTATE_MAX_DEG, AUG_ROTATE_MAX_DEG)
                frame_arr = nd_rotate(frame_arr, angle, reshape=False, order=1, mode="nearest")
                label_arr = nd_rotate(label_arr, angle, reshape=False, order=0, mode="nearest")
                frame_arr = np.clip(frame_arr, 0, 1)
                label_arr = (label_arr > 0.5).astype(np.float32)

            if random.random() < AUG_SCALE_PROB:
                scale = random.uniform(*AUG_SCALE_RANGE)
                h, w = frame_arr.shape
                frame_scaled = zoom(frame_arr, (scale, scale), order=1)
                label_scaled = zoom(label_arr, (scale, scale), order=0)

                def fit_to_size(arr, th, tw):
                    ah, aw = arr.shape
                    out = np.zeros((th, tw), dtype=arr.dtype)
                    sh = min(ah, th)
                    sw = min(aw, tw)
                    y0 = (ah - sh) // 2
                    x0 = (aw - sw) // 2
                    oy = (th - sh) // 2
                    ox = (tw - sw) // 2
                    out[oy:oy + sh, ox:ox + sw] = arr[y0:y0 + sh, x0:x0 + sw]
                    return out

                frame_arr = fit_to_size(frame_scaled, h, w)
                label_arr = (fit_to_size(label_scaled, h, w) > 0.5).astype(np.float32)

            if random.random() < 0.5:
                frame_arr = np.fliplr(frame_arr).copy()
                label_arr = np.fliplr(label_arr).copy()
            if random.random() < 0.5:
                frame_arr = np.flipud(frame_arr).copy()
                label_arr = np.flipud(label_arr).copy()

        frame_arr = np.ascontiguousarray(frame_arr)
        label_arr = np.ascontiguousarray(label_arr)

        frame_tensor = torch.from_numpy(frame_arr).unsqueeze(0).float()
        label_tensor = torch.from_numpy(label_arr).unsqueeze(0).float()
        return frame_tensor, label_tensor


# ============================================================================
# COLLECT TRAINING DATA
# ============================================================================
def collect_pairs():
    patient_frame_pairs = []
    for patient_dir in sorted(FRAMES_ROOT.iterdir()):
        if not patient_dir.is_dir():
            continue
        patient_id = patient_dir.name
        if patient_id not in ANNOTATIONS:
            continue
        annotation = ANNOTATIONS[patient_id]
        if not isinstance(annotation, dict) or annotation.get("skip", False):
            continue

        ref_frame_raw = annotation.get("frame", 0)
        try:
            ref_frame = int(ref_frame_raw) if ref_frame_raw is not None else 0
        except (TypeError, ValueError):
            ref_frame = 0

        target_series = annotation.get("series", None)
        series_dirs = sorted([d for d in patient_dir.iterdir() if d.is_dir()])

        if isinstance(target_series, dict):
            for series_num, series_frame in target_series.items():
                try:
                    wanted_num = int(series_num)
                    wanted_frame = int(series_frame)
                except (TypeError, ValueError):
                    continue
                for series_dir in series_dirs:
                    if parse_series_num(series_dir.name) != wanted_num:
                        continue
                    if get_frame_path(series_dir, wanted_frame) is None:
                        continue
                    if get_series_label_path(patient_id, series_dir.name) is None:
                        continue
                    patient_frame_pairs.append((patient_id, series_dir.name, wanted_frame))

        elif isinstance(target_series, list):
            wanted = set()
            for x in target_series:
                try:
                    wanted.add(int(x))
                except (TypeError, ValueError):
                    continue
            for series_dir in series_dirs:
                if parse_series_num(series_dir.name) not in wanted:
                    continue
                if get_frame_path(series_dir, ref_frame) is None:
                    continue
                if get_series_label_path(patient_id, series_dir.name) is None:
                    continue
                patient_frame_pairs.append((patient_id, series_dir.name, ref_frame))

        else:
            for series_dir in series_dirs:
                if get_frame_path(series_dir, ref_frame) is None:
                    continue
                if get_series_label_path(patient_id, series_dir.name) is None:
                    continue
                patient_frame_pairs.append((patient_id, series_dir.name, ref_frame))
    return patient_frame_pairs


# ============================================================================
# METRICS
# ============================================================================
def count_components_np(mask):
    return int(sklabel((mask > 0).astype(np.uint8), connectivity=2).max())


def dice_score_np(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    return 1.0 if denom == 0 else 2.0 * inter / denom


def hd95_np(pred, gt):
    pts_pred = np.column_stack(np.nonzero(pred))
    pts_gt = np.column_stack(np.nonzero(gt))
    if pts_pred.size == 0 and pts_gt.size == 0:
        return 0.0
    if pts_pred.size == 0 or pts_gt.size == 0:
        return np.nan
    tree_pred = cKDTree(pts_pred)
    tree_gt = cKDTree(pts_gt)
    d1, _ = tree_pred.query(pts_gt)
    d2, _ = tree_gt.query(pts_pred)
    return float(np.percentile(np.concatenate([d1, d2]), 95))


# ============================================================================
# 5-FOLD CROSS-VALIDATION
# ============================================================================
def main():
    from sklearn.model_selection import KFold

    patient_frame_pairs = collect_pairs()

    # Exclude the held-out test set (patient-level).
    test_csv = FRAMES_ROOT / "test_dataset_25.csv"
    if test_csv.exists():
        test_df = pd.read_csv(test_csv, dtype={"patient_id": str})
        test_ids = set(test_df["patient_id"].astype(str))
        patient_frame_pairs = [p for p in patient_frame_pairs if p[0] not in test_ids]
        print(f"Excluded {len(test_ids)} held-out test patients from training.")

    print(f"Found {len(patient_frame_pairs)} training samples.")
    if not patient_frame_pairs:
        raise RuntimeError("No training data found — check annotations.json and paths.")

    patient_to_pairs = {}
    for pid, sname, fnum in patient_frame_pairs:
        patient_to_pairs.setdefault(pid, []).append((pid, sname, fnum))
    unique_patients = list(patient_to_pairs.keys())
    print(f"Training patients: {len(unique_patients)}")

    K_FOLDS = 5
    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)

    all_fold_val_dices = []
    all_fold_hd95s = []
    saved_fold_paths = []

    fold_idx = 0
    for train_idx, val_idx in kf.split(unique_patients):
        fold_idx += 1
        train_patients = {unique_patients[i] for i in train_idx}
        val_patients = {unique_patients[i] for i in val_idx}

        train_pairs = [p for p in patient_frame_pairs if p[0] in train_patients]
        val_pairs = [p for p in patient_frame_pairs if p[0] in val_patients]
        random.shuffle(train_pairs)
        random.shuffle(val_pairs)

        print(f"\n=== Fold {fold_idx}/{K_FOLDS}: "
              f"train_patients={len(train_patients)}, val_patients={len(val_patients)} ===")

        train_dataset = MonaiAortaDataset(train_pairs, augment=True)
        val_dataset = MonaiAortaDataset(val_pairs, augment=False)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)

        model = AttentionUnet(
            spatial_dims=2,
            in_channels=1,
            out_channels=1,
            channels=(32, 64, 128, 256, 512, 512, 512),
            strides=(2, 2, 2, 2, 2, 2),
            dropout=0.1,
        ).to(DEVICE)
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

        loss_function = DiceFocalLoss(
            sigmoid=True,
            squared_pred=True,
            reduction="mean",
            batch=True,
            lambda_dice=LAMBDA_DICE,
            lambda_focal=LAMBDA_FOCAL,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

        best_frac2cc = -1.0
        best_dice = -1.0
        best_hd95 = np.nan
        patience_counter = 0
        best_epoch_dices = []
        best_epoch_hd95s = []
        fold_model_path = None

        for epoch in range(NUM_EPOCHS):
            model.train()
            train_loss = 0.0
            for batch_data in tqdm(train_loader, desc=f"Fold {fold_idx} Epoch {epoch+1}/{NUM_EPOCHS} [Train]"):
                inputs, labels = batch_data[0].to(DEVICE), batch_data[1].to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(inputs)
                loss = loss_function(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
                optimizer.step()
                train_loss += loss.item()
            train_loss /= max(1, len(train_loader))

            model.eval()
            val_loss = 0.0
            per_sample_dices = []
            per_sample_hd95 = []
            per_sample_n2cc = []
            with torch.no_grad():
                for batch_data in tqdm(val_loader, desc=f"Fold {fold_idx} Epoch {epoch+1}/{NUM_EPOCHS} [Val]"):
                    inputs, labels = batch_data[0].to(DEVICE), batch_data[1].to(DEVICE)
                    outputs = model(inputs)
                    loss = loss_function(outputs, labels)
                    val_loss += loss.item()

                    probs = torch.sigmoid(outputs).cpu().numpy()
                    preds = (probs > 0.5).astype(np.uint8)
                    labs = labels.cpu().numpy().astype(np.uint8)
                    for i in range(preds.shape[0]):
                        p = np.squeeze(preds[i])
                        g = np.squeeze(labs[i])
                        per_sample_dices.append(dice_score_np(p, g))
                        per_sample_hd95.append(hd95_np(p, g))
                        per_sample_n2cc.append(1 if count_components_np(p) == 2 else 0)

            val_loss /= max(1, len(val_loader))
            mean_dice = float(np.nanmean(per_sample_dices)) if per_sample_dices else float("nan")
            mean_hd95 = float(np.nanmean([x for x in per_sample_hd95 if not np.isnan(x)])) if per_sample_hd95 else float("nan")
            frac_2cc = float(np.mean(per_sample_n2cc)) if per_sample_n2cc else 0.0

            print(f"Fold {fold_idx} Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, "
                  f"Val Dice={mean_dice:.4f}, Val HD95={mean_hd95:.2f}, frac_2cc={frac_2cc:.3f}")
            scheduler.step()

            has_decent_dice = mean_dice >= DICE_GATE_THRESHOLD
            best_has_decent_dice = best_dice >= DICE_GATE_THRESHOLD
            if not best_has_decent_dice:
                is_better = has_decent_dice and mean_dice > best_dice
            elif not has_decent_dice:
                is_better = False
            else:
                is_better = (frac_2cc > best_frac2cc) or (frac_2cc == best_frac2cc and mean_dice > best_dice)

            if is_better:
                best_frac2cc = frac_2cc
                best_dice = mean_dice
                best_hd95 = mean_hd95
                patience_counter = 0
                best_epoch_dices = list(per_sample_dices)
                best_epoch_hd95s = list(per_sample_hd95)
                fold_model_path = MODEL_FOLDS_DIR / f"fold_{fold_idx}.pt"
                torch.save(model, str(fold_model_path))
                if fold_model_path not in saved_fold_paths:
                    saved_fold_paths.append(fold_model_path)
                print(f"  ✅ Fold {fold_idx} saved best model to {fold_model_path.name} "
                      f"(frac_2cc={frac_2cc:.3f}, Dice={mean_dice:.4f})")
            else:
                patience_counter += 1

            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n⏹️ Fold {fold_idx} early stopping at epoch {epoch+1}")
                break

        fold_dices = best_epoch_dices if best_epoch_dices else [np.nan]
        fold_hd95s = best_epoch_hd95s if best_epoch_hd95s else [np.nan]
        all_fold_val_dices.append(fold_dices)
        all_fold_hd95s.append(fold_hd95s)

        # Per-sample metrics CSV.
        rows = []
        for i, item in enumerate(val_pairs):
            pid, sname, fnum = item
            d = float(fold_dices[i]) if i < len(fold_dices) else np.nan
            h = float(fold_hd95s[i]) if i < len(fold_hd95s) and not np.isnan(fold_hd95s[i]) else np.nan
            rows.append({"patient_id": pid, "series": sname, "frame": int(fnum), "dice": d, "hd95": h})
        pd.DataFrame(rows).to_csv(MODEL_FOLDS_DIR / f"fold_{fold_idx}_metrics.csv", index=False)

        summary = {
            "fold": int(fold_idx),
            "dice_mean": float(np.nanmean(fold_dices)) if len(fold_dices) else np.nan,
            "dice_std": float(np.nanstd(fold_dices)) if len(fold_dices) else np.nan,
            "hd95_mean": float(np.nanmean([x for x in fold_hd95s if not np.isnan(x)])) if len(fold_hd95s) else np.nan,
            "hd95_std": float(np.nanstd([x for x in fold_hd95s if not np.isnan(x)])) if len(fold_hd95s) else np.nan,
            "best_frac2cc": float(best_frac2cc),
            "best_dice": float(best_dice),
            "best_hd95": float(best_hd95) if not np.isnan(best_hd95) else np.nan,
        }
        summary_df = pd.DataFrame([summary])
        summary_csv = MODEL_FOLDS_DIR / "fold_summaries.csv"
        if summary_csv.exists():
            summary_df.to_csv(summary_csv, mode="a", header=False, index=False)
        else:
            summary_df.to_csv(summary_csv, index=False)

        print(f"Fold {fold_idx} finished: Best (frac_2cc={best_frac2cc:.3f}, "
              f"Dice={best_dice:.4f}, HD95={best_hd95:.2f})")

    flat_dices = np.concatenate([np.array(fd) for fd in all_fold_val_dices if len(fd)]) if any(len(fd) for fd in all_fold_val_dices) else np.array([])
    flat_hd95 = np.concatenate([np.array(hd) for hd in all_fold_hd95s if len(hd)]) if any(len(hd) for hd in all_fold_hd95s) else np.array([])

    print("\n" + "=" * 70)
    print("Cross-validation results (5 folds)")
    if flat_dices.size:
        print(f"  Dice mean: {float(np.nanmean(flat_dices)):.4f}")
        print(f"  Dice std:  {float(np.nanstd(flat_dices)):.4f}")
    if flat_hd95.size:
        print(f"  HD95 mean: {float(np.nanmean(flat_hd95)):.2f} pixels")
        print(f"  HD95 std:  {float(np.nanstd(flat_hd95)):.2f} pixels")

    overall = {
        "fold": "overall",
        "dice_mean": float(np.nanmean(flat_dices)) if flat_dices.size else np.nan,
        "dice_std": float(np.nanstd(flat_dices)) if flat_dices.size else np.nan,
        "hd95_mean": float(np.nanmean(flat_hd95)) if flat_hd95.size else np.nan,
        "hd95_std": float(np.nanstd(flat_hd95)) if flat_hd95.size else np.nan,
        "best_frac2cc": float("nan"),
        "best_dice": float("nan"),
        "best_hd95": float("nan"),
    }
    summary_csv = MODEL_FOLDS_DIR / "fold_summaries.csv"
    pd.DataFrame([overall]).to_csv(summary_csv, mode="a", header=False, index=False)

    print(f"\n💾 Teacher fold models saved to: {MODEL_FOLDS_DIR}/")
    for p in saved_fold_paths:
        print(f"   - {p.name}")


if __name__ == "__main__":
    main()
