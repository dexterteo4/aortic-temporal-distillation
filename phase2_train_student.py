"""Phase II: Spatiotemporal student distillation via recurrent bottleneck.

Reference implementation for the paper "Spatiotemporal Distillation via
Recurrent Bottlenecks for Aortic Tracking".

Implements the spatiotemporal student:
- Batch-Folding: collapses Batch and Time so a clip passes through a single U-Net.
- Dynamic Bottleneck Injection: a PyTorch forward hook intercepts the 512-channel
  bottleneck, runs a bidirectional ConvLSTM in a compact latent space, and injects a
  standardized residual correction back into the decoder.
- A zero-initialized temporal branch, a second-order temporal smoothness loss, and
  center-weighted Dice + BCE frame losses.

Warm-starts the spatial backbone from the Phase I teacher and distills the
sanitized pseudo-labels produced by `phase1_correct_pseudo_labels.py`.
"""

import csv
import multiprocessing as mp
import os
import random
import re
import traceback
from collections import defaultdict
from pathlib import Path

# Set before importing NumPy/torch so forked fold workers do not oversubscribe CPUs.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import SimpleITK as sitk
from scipy.ndimage import zoom
from scipy.spatial import cKDTree
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import KFold

from monai.networks.nets.attentionunet import AttentionUnet
from skimage.measure import label as sklabel

# -------------------- CONFIG --------------------
ROOT = Path.cwd()
FRAMES_ROOT = ROOT / "2D_nifti_frames_from_dicom"
CORRECTED_LABELS_ROOT = ROOT / "labels_frames_ML_corrected_high_capacity (Custom)"
CLEAN_CSV = CORRECTED_LABELS_ROOT / "clean_sequences.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE = (320, 320)

CLIP_LEN = 11
CLIP_STRIDE = 1
CLIP_TAG = f"{CLIP_LEN}x{CLIP_STRIDE}_Bottleneck_high_capacity_0.10"
OUTPUT_DIR = ROOT / CLIP_TAG
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = OUTPUT_DIR / f"monai_convlstm_{CLIP_TAG}.pt"
MODEL_FOLDS_DIR = ROOT / "a-unet_teacher_high_capacity (Custom)"
INIT_ENCODER_FROM_TEACHER = True

# Select the teacher fold that produced the fewest pseudo-label anomalies
print("\n" + "=" * 70)
print("🔍 Selecting best fold for temporal teacher model (fewest anomalies)...")
print("=" * 70)

PSEUDO_LABELS_ROOT = ROOT / "labels_frames_ML_high_capacity (Custom)"
anomaly_counts = {}
for fold_n in range(1, 6):
    anomaly_csv = PSEUDO_LABELS_ROOT / f"fold_{fold_n}" / "hard_cases_anomalies.csv"
    if anomaly_csv.exists():
        df_a = pd.read_csv(anomaly_csv)
        anomaly_counts[fold_n] = len(df_a)
        print(f"  Fold {fold_n}: {len(df_a)} anomalies")

if anomaly_counts:
    best_fold_idx = min(anomaly_counts, key=anomaly_counts.get)
    best_n_anomalies = anomaly_counts[best_fold_idx]
    TEACHER_MODEL_PATH = MODEL_FOLDS_DIR / f"fold_{best_fold_idx}.pt"
    print(f"\n✅ Selected Fold {best_fold_idx} as teacher (fewest anomalies: {best_n_anomalies})")
else:
    print("⚠️ No anomaly CSVs found. Check paths.")
    TEACHER_MODEL_PATH = MODEL_FOLDS_DIR / "fold_1.pt"

# Memory-safe training.
# FOLD_PARALLELISM: number of folds to run concurrently (one process per fold,
# each pinned to a GPU via cuda:{fold_num % device_count}). Lower this if a
# fold does not fit in GPU memory.
BATCH_SIZE = 1
NUM_WORKERS = 0
FOLD_PARALLELISM = 5
MP_START_METHOD = "spawn"

# Model/optimization toggles
TEMPORAL_BOTTLENECK_CHANNELS = 128
FINE_TUNE_UNET_BACKBONE = True

# Optimization
NUM_EPOCHS = 70
ENCODER_LR = 1e-5 if FINE_TUNE_UNET_BACKBONE else 0.0
CONVLSTM_LR = 1e-4 if TEMPORAL_BOTTLENECK_CHANNELS <= 128 else 5e-5
WEIGHT_DECAY = 1e-5
EARLY_STOP_PATIENCE = 14
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

# Loss weights
LAMBDA_DICE_CE = 1.0
LAMBDA_TEMPORAL = 0.10
CENTER_FRAME_WEIGHT = 5.0
N_FOLDS = 5
FREEZE_BATCHNORM_DURING_TRAINING = True

# Robustness augmentations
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

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.use_deterministic_algorithms(False)

# -------------------- MODEL --------------------
class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size // 2
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, kernel_size=kernel_size, padding=padding)

    def forward(self, x, hidden_state):
        h_cur, c_cur = hidden_state 
        gates = self.conv(torch.cat([x, h_cur], dim=1))
        i, f, g, o = torch.split(gates, self.hidden_dim, dim=1)

        c_next = torch.sigmoid(f) * c_cur + torch.sigmoid(i) * torch.tanh(g)
        h_next = torch.sigmoid(o) * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size, spatial_size, device):
        h, w = spatial_size
        return (torch.zeros(batch_size, self.hidden_dim, h, w, device=device),
                torch.zeros(batch_size, self.hidden_dim, h, w, device=device))


class BottleneckTemporalUNet(nn.Module):
    """A single static U-Net that injects a lightweight bidirectional ConvLSTM at the 512-channel bottleneck."""
    def __init__(self, input_channels=1, temporal_channels=128, num_classes=1, teacher_model_path=None):
        super().__init__()

        # 1. The Single Static Backbone
        self.unet = AttentionUnet(
            spatial_dims=2,
            in_channels=input_channels,
            out_channels=num_classes,
            channels=(32, 64, 128, 256, 512, 512, 512),
            strides=(2, 2, 2, 2, 2, 2),
            dropout=0.1,
        )

        if teacher_model_path and Path(teacher_model_path).exists():
            teacher_obj = torch.load(str(teacher_model_path), map_location="cpu", weights_only=False)
            state = teacher_obj.state_dict() if isinstance(teacher_obj, nn.Module) else (teacher_obj.get("state_dict") or teacher_obj)
            self.unet.load_state_dict(state, strict=True)
            print("✅ Teacher weights loaded perfectly into the high-capacity static U-Net backbone.")

        # 2. The Temporal Bottleneck Modules.
        # Project the 512-channel U-Net bottleneck down to a compact temporal latent space.
        self.bottleneck_to_temporal = nn.Conv2d(512, temporal_channels, kernel_size=1)
        self.temporal_to_bottleneck = nn.Conv2d(temporal_channels, 512, kernel_size=1)
        self.lstm_forward = ConvLSTMCell(temporal_channels, temporal_channels, kernel_size=3)
        self.lstm_backward = ConvLSTMCell(temporal_channels, temporal_channels, kernel_size=3)
        
        self.combine_conv = nn.Conv2d(temporal_channels * 2, temporal_channels, kernel_size=1)
        nn.init.zeros_(self.combine_conv.weight)
        nn.init.zeros_(self.combine_conv.bias)
        nn.init.zeros_(self.temporal_to_bottleneck.weight)
        nn.init.zeros_(self.temporal_to_bottleneck.bias)

        # Fixed, small gain for the standardized temporal correction.
        # The temporal branch is still zero at epoch 1 because temporal_to_bottleneck is zero-initialized.
        self.residual_scale = 0.10

        # 3. Dynamic Interception 
        self._current_B = None
        self._current_T = None
        self._find_and_hook_bottleneck()

    def _find_and_hook_bottleneck(self):
        """Dynamically locates the innermost 512-channel block of the U-Net and registers an interception hook."""
        candidate_modules = []
        def probe_hook(module, input, output):
            if isinstance(output, torch.Tensor) and output.ndim == 4:
                # Target the exact spatial resolution and channel depth of the bottleneck
                if output.shape[1] == 512 and output.shape[2] == 5 and output.shape[3] == 5:
                    candidate_modules.append(module)

        hooks = [mod.register_forward_hook(probe_hook) for mod in self.unet.modules()]
        
        # Run dummy pass to trigger hooks
        dummy = torch.zeros(1, 1, 320, 320)
        with torch.no_grad():
            self.unet(dummy)
            
        for h in hooks: h.remove()
            
        if not candidate_modules:
            raise RuntimeError("Failed to locate the 512-channel bottleneck in AttentionUnet.")
            
        # The last module triggered is the highest-level fully assembled bottleneck block
        self.bottleneck_module = candidate_modules[-1]
        self.bottleneck_module.register_forward_hook(self._temporal_hook)
        print(f"✅ Dynamic Temporal Hook attached to: {self.bottleneck_module.__class__.__name__} (512 channels, 5x5)")

    def _temporal_hook(self, module, input, output):
        """Intercepts the 512-channel bottleneck, applies a standardized temporal residual, and returns it.

        The U-Net decoder expects the bottleneck stream to remain on the teacher-like feature scale.
        Directly adding raw projected LSTM features can break that scale, so this hook:
        1. projects 512 -> 128 for compact temporal modeling,
        2. runs bidirectional ConvLSTM,
        3. projects back to 512,
        4. standardizes the correction,
        5. adds it to the original bottleneck with a small fixed gain.
        """
        if self._current_B is None or self._current_T is None:
            return output

        BT, C, H_b, W_b = output.shape
        seq_original = output.view(self._current_B, self._current_T, C, H_b, W_b)
        seq = self.bottleneck_to_temporal(seq_original.reshape(BT, C, H_b, W_b)).view(self._current_B, self._current_T, -1, H_b, W_b)

        hidden_f = self.lstm_forward.init_hidden(self._current_B, (H_b, W_b), output.device)
        forward_states = []
        for t in range(self._current_T):
            h, c = self.lstm_forward(seq[:, t], hidden_f)
            hidden_f = (h, c)
            forward_states.append(h)

        hidden_b = self.lstm_backward.init_hidden(self._current_B, (H_b, W_b), output.device)
        backward_states = [None] * self._current_T
        for t in range(self._current_T - 1, -1, -1):
            h, c = self.lstm_backward(seq[:, t], hidden_b)
            hidden_b = (h, c)
            backward_states[t] = h

        temporal_out = []
        for t in range(self._current_T):
            combined = torch.cat([forward_states[t], backward_states[t]], dim=1)
            combined = self.combine_conv(combined)
            temporal_correction = self.temporal_to_bottleneck(combined)

            # Standardize the correction so its channel scale resembles the teacher bottleneck features.
            # This prevents raw projected LSTM features from shifting the decoder away from its expected distribution.
            temporal_correction = temporal_correction - temporal_correction.mean(dim=1, keepdim=True)
            temporal_std = temporal_correction.std(dim=1, keepdim=True) + 1e-5
            temporal_correction = temporal_correction / temporal_std

            # Bounded signed activation keeps the correction distribution stable and decoder-friendly.
            temporal_correction = torch.tanh(temporal_correction)

            temporal_out.append(seq_original[:, t] + self.residual_scale * temporal_correction)

        temporal_seq = torch.stack(temporal_out, dim=1)
        return temporal_seq.reshape(BT, C, H_b, W_b)

    def forward(self, x):
        B, T, C, H, W = x.shape
        self._current_B = B
        self._current_T = T
        
        # Batch-Folding: Pass all CLIP_LEN frames into the U-Net as a single flattened batch
        x_flat = x.view(B * T, C, H, W)
        out_flat = self.unet(x_flat)
        
        # Clear states to prevent memory leaks
        self._current_B = None
        self._current_T = None
        
        return out_flat.view(B, T, 1, H, W)


def temporal_smoothness_loss(pred_seq):
    """Second-order temporal regularizer that discourages flicker but permits cardiac acceleration."""
    if pred_seq.shape[1] < 3:
        return torch.tensor(0.0, device=pred_seq.device)
    pred_accel = pred_seq[:, 2:] - 2.0 * pred_seq[:, 1:-1] + pred_seq[:, :-2]
    return pred_accel.abs().mean()


# -------------------- TEMPORAL DATASET --------------------
class TemporalClipDataset(Dataset):
    def __init__(self, series_list, input_size, clip_len=11, clip_stride=1, augment=False):
        self.input_size = input_size
        self.clip_len = clip_len
        self.clip_stride = clip_stride
        self.augment = augment
        self.samples = []
        
        for s in series_list:
            patient_id = s["patient_id"]
            series_name = s["series"]
            labels_dir = Path(s["labels_dir"])
            frames_dir = FRAMES_ROOT / patient_id / series_name
            frame_files = sorted(frames_dir.glob("frame_*.nii.gz"), key=lambda p: int(re.search(r"frame_(\d+)", p.name).group(1)))
            n = len(frame_files)
            if n == 0: continue

            starts = list(range(0, n, clip_stride))
            for st in starts:
                self.samples.append({
                    "patient_id": patient_id, "series": series_name,
                    "frame_files": frame_files, "start": st, "labels_dir": labels_dir,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from scipy.ndimage import gaussian_filter, rotate as nd_rotate
        sample = self.samples[idx]
        frame_files = sample["frame_files"]
        labels_dir = sample["labels_dir"]
        n = len(frame_files)
        start = sample["start"]

        # Circular wrap for cardiac continuity
        idxs = [(start + k) % n for k in range(self.clip_len)]

        frames, labels = [], []
        for frame_idx in idxs:
            frame_path = frame_files[frame_idx]
            img = sitk.ReadImage(str(frame_path))
            arr = sitk.GetArrayFromImage(img).squeeze().astype(np.float32)
            p99, p01 = np.percentile(arr, [99, 1])
            arr = np.clip(arr, p01, p99)
            arr = (arr - p01) / (p99 - p01) if p99 > p01 else np.zeros_like(arr)
            zf = (self.input_size[0] / arr.shape[0], self.input_size[1] / arr.shape[1])
            arr_resized = zoom(arr, zf, order=1)
            if arr_resized.shape[0] == 0 or arr_resized.shape[1] == 0:
                raise RuntimeError(f"Image resize produced empty array for {frame_path}: {arr.shape} -> {arr_resized.shape}")
            frames.append(arr_resized)

            frame_num = int(re.search(r"frame_(\d+)", frame_path.name).group(1))
            label_path = labels_dir / f"label_frame_{frame_num:02d}.nii.gz"
            if label_path.exists():
                lbl = sitk.GetArrayFromImage(sitk.ReadImage(str(label_path))).squeeze().astype(np.float32)
                lbl = (lbl > 0).astype(np.float32)
                lbl = zoom(lbl, zf, order=0)
                if lbl.shape[0] == 0 or lbl.shape[1] == 0:
                    raise RuntimeError(f"Label resize produced empty array for {label_path}: {lbl.shape}")
            else:
                lbl = np.zeros(self.input_size, dtype=np.float32)
            labels.append(lbl)

        frames = np.stack(frames, axis=0)
        labels = np.stack(labels, axis=0)

        if self.augment:
            do_fade = random.random() < AUG_FADE_PROB
            fade_factor = random.uniform(AUG_FADE_MIN, 0.90)
            do_gamma = random.random() < AUG_GAMMA_PROB
            gamma = random.uniform(0.7, 1.6)
            do_contrast = random.random() < AUG_CONTRAST_PROB
            contrast = random.uniform(0.75, 1.25)
            do_blur = random.random() < AUG_BLUR_PROB
            blur_sigma = random.uniform(0.3, 1.0)
            do_rotate = random.random() < AUG_ROTATE_PROB
            angle = random.uniform(-AUG_ROTATE_MAX_DEG, AUG_ROTATE_MAX_DEG)
            do_scale = random.random() < AUG_SCALE_PROB
            scale = random.uniform(*AUG_SCALE_RANGE)

            def fit_3d_to_size(arr, target_shape):
                arr = np.asarray(arr)
                if arr.ndim != 3:
                    raise ValueError(f"Expected 3D array after zoom, got shape {arr.shape}")

                # scipy.ndimage.zoom can occasionally produce zero-length axes.
                # Clamp every dimension to at least 1 before crop/pad.
                safe_shape = tuple(max(1, int(dim)) for dim in arr.shape)
                if safe_shape != arr.shape:
                    arr = arr.reshape(safe_shape)

                out = np.zeros(target_shape, dtype=arr.dtype)
                st = min(arr.shape[0], target_shape[0])
                sh = min(arr.shape[1], target_shape[1])
                sw = min(arr.shape[2], target_shape[2])
                yt0 = (arr.shape[0] - st) // 2
                xt0 = (arr.shape[1] - sh) // 2
                xt1 = (arr.shape[2] - sw) // 2
                oy0 = (target_shape[0] - st) // 2
                oy1 = (target_shape[1] - sh) // 2
                ox0 = (target_shape[2] - sw) // 2
                out[oy0:oy0 + st, oy1:oy1 + sh, ox0:ox0 + sw] = arr[yt0:yt0 + st, xt0:xt0 + sh, xt1:xt1 + sw]
                return out

            if do_fade:
                frames *= fade_factor
            if do_gamma:
                frames = np.clip(frames ** gamma, 0, 1)
            if do_contrast:
                mean_val = frames.mean(axis=(1, 2), keepdims=True)
                frames = np.clip((frames - mean_val) * contrast + mean_val, 0, 1)
            if do_blur:
                frames = gaussian_filter(frames, sigma=(0, blur_sigma, blur_sigma))
                frames = np.clip(frames, 0, 1)
            if random.random() < AUG_NOISE_PROB:
                frames = np.clip(frames + np.random.normal(0, 0.04, frames.shape), 0, 1)
            if do_rotate:
                frames = nd_rotate(frames, angle, axes=(1, 2), reshape=False, order=1, mode='nearest')
                labels = nd_rotate(labels, angle, axes=(1, 2), reshape=False, order=0, mode='nearest')
                labels = (labels > 0.5).astype(np.float32)
            if do_scale:
                frames_scaled = zoom(frames, (1, scale, scale), order=1)
                labels_scaled = zoom(labels, (1, scale, scale), order=0)

                frames = fit_3d_to_size(frames_scaled, frames.shape)
                labels = (fit_3d_to_size(labels_scaled, labels.shape) > 0.5).astype(np.float32)
            if random.random() < 0.5:
                frames = np.flip(frames, axis=2).copy()
                labels = np.flip(labels, axis=2).copy()
            if random.random() < 0.5:
                frames = np.flip(frames, axis=1).copy()
                labels = np.flip(labels, axis=1).copy()

        return torch.from_numpy(np.ascontiguousarray(frames)).unsqueeze(1).float(), torch.from_numpy(np.ascontiguousarray(labels)).unsqueeze(1).float()


# -------------------- UTILS & METRICS --------------------
def freeze_batchnorm_for_training(model):
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()
            module.weight.requires_grad_(False)
            module.bias.requires_grad_(False)
            module.running_mean.requires_grad_(False)
            module.running_var.requires_grad_(False)
            if hasattr(module, "num_batches_tracked"):
                module.num_batches_tracked.requires_grad_(False)

def center_weighted_dice_ce_loss(logits, labels, dice_weight=1.0, ce_weight=0.5, center_weight=5.0):
    eps = 1e-5
    probs = torch.sigmoid(logits)

    # Dice per frame
    intersection = (probs * labels).sum(dim=(2, 3, 4))
    union = probs.sum(dim=(2, 3, 4)) + labels.sum(dim=(2, 3, 4))
    dice = 1.0 - ((2.0 * intersection + eps) / (union + eps))
    
    # CE per frame
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none").mean(dim=(2, 3, 4))

    # Center weighting
    center_idx = logits.shape[1] // 2
    weights = torch.ones_like(dice)
    weights[:, center_idx] = center_weight
    
    loss_dice = (dice * weights).sum(dim=1) / weights.sum(dim=1)
    loss_ce = (bce * weights).sum(dim=1) / weights.sum(dim=1)

    return dice_weight * loss_dice.mean() + ce_weight * loss_ce.mean()

def count_components_np(mask):
    if mask.size == 0:
        return 0
    labeled = sklabel((mask > 0).astype(np.uint8), connectivity=2)
    return int(labeled.max()) if labeled.size else 0

def hd95_np(pred, gt):
    pts_pred = np.column_stack(np.nonzero(pred))
    pts_gt = np.column_stack(np.nonzero(gt))
    if pts_pred.size == 0 and pts_gt.size == 0: return 0.0
    if pts_pred.size == 0 or pts_gt.size == 0: return np.nan
    all_d = np.concatenate([cKDTree(pts_pred).query(pts_gt)[0], cKDTree(pts_gt).query(pts_pred)[0]])
    return float(np.percentile(all_d, 95))


# -------------------- LOAD DATA --------------------
if not CLEAN_CSV.exists(): raise FileNotFoundError("Clean CSV missing.")
with open(CLEAN_CSV, "r", encoding="utf-8") as f: all_series = list(csv.DictReader(f))

_test_csv = Path.cwd() / "2D_nifti_frames_from_dicom" / "test_dataset_25.csv"
TEST_PATIENT_IDS = set()
if _test_csv.exists():
    TEST_PATIENT_IDS = set(pd.read_csv(_test_csv, dtype=str)['patient_id'].astype(str))

if TEST_PATIENT_IDS:
    all_series = [r for r in all_series if r.get('patient_id','') not in TEST_PATIENT_IDS]

patient_to_rows = defaultdict(list)
for row in all_series: patient_to_rows[row['patient_id']].append(row)

unique_patients = sorted(list(patient_to_rows.keys()))
n_splits = min(N_FOLDS, len(unique_patients))
kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

def train_single_fold_from_indices(args):
    fold_num, n_splits, unique_patients, patient_to_rows, train_indices, val_indices = args
    fold_device = torch.device(f"cuda:{fold_num % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu")

    random.seed(RANDOM_SEED + fold_num)
    np.random.seed(RANDOM_SEED + fold_num)
    torch.manual_seed(RANDOM_SEED + fold_num)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED + fold_num)

    train_pids_fold = [unique_patients[i] for i in train_indices]
    val_pids_fold = [unique_patients[i] for i in val_indices]
    train_fold_series = [s for pid in train_pids_fold for s in patient_to_rows[pid]]
    val_fold_series = [s for pid in val_pids_fold for s in patient_to_rows[pid]]

    train_dataset = TemporalClipDataset(train_fold_series, INPUT_SIZE, CLIP_LEN, CLIP_STRIDE, augment=True)
    val_dataset = TemporalClipDataset(val_fold_series, INPUT_SIZE, CLIP_LEN, CLIP_STRIDE, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

    teacher_init_path = TEACHER_MODEL_PATH if INIT_ENCODER_FROM_TEACHER else None
    model = BottleneckTemporalUNet(teacher_model_path=teacher_init_path, temporal_channels=TEMPORAL_BOTTLENECK_CHANNELS).to(fold_device)
    freeze_batchnorm_for_training(model)

    # If corrected pseudo-labels are only okayish, keep the U-Net trainable so it can adapt spatial features.
    # If you want a cleaner temporal-only ablation, set FINE_TUNE_UNET_BACKBONE=False.
    unet_params = [p for p in model.unet.parameters() if p.requires_grad]
    temporal_params = [p for p in model.lstm_forward.parameters()] + \
                      [p for p in model.lstm_backward.parameters()] + \
                      [p for p in model.combine_conv.parameters()] + \
                      [p for p in model.bottleneck_to_temporal.parameters()] + \
                      [p for p in model.temporal_to_bottleneck.parameters()]

    optimizer = torch.optim.AdamW([
        {"params": unet_params, "lr": ENCODER_LR},
        {"params": temporal_params, "lr": CONVLSTM_LR},
    ], weight_decay=WEIGHT_DECAY)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    best_frac2cc, best_dice, best_hd95 = -1.0, -1.0, np.nan
    patience_counter = 0
    run_model_path = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_fold{fold_num}{MODEL_PATH.suffix}")
    DICE_GATE_THRESHOLD = 0.50
    center_idx = CLIP_LEN // 2

    for epoch in range(NUM_EPOCHS):
        print(f"\nFold {fold_num}/{n_splits} | Epoch {epoch + 1:03d}/{NUM_EPOCHS}")
        model.train()
        if FREEZE_BATCHNORM_DURING_TRAINING: freeze_batchnorm_for_training(model)
        train_losses, train_dice_ce_losses, train_temporal_losses = [], [], []

        train_bar = tqdm(
            train_loader,
            desc=f"F{fold_num}/{n_splits} E{epoch + 1:03d} train",
            position=1,
            leave=False,
            dynamic_ncols=True,
        )
        for frames, labels in train_bar:
            frames, labels = frames.to(fold_device, non_blocking=True), labels.to(fold_device, non_blocking=True)

            logits = model(frames)
            loss_dice_ce = center_weighted_dice_ce_loss(logits, labels, center_weight=CENTER_FRAME_WEIGHT)
            loss_temporal = temporal_smoothness_loss(torch.sigmoid(logits))
            loss_total = LAMBDA_DICE_CE * loss_dice_ce + LAMBDA_TEMPORAL * loss_temporal

            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            train_losses.append(float(loss_total.item()))
            train_dice_ce_losses.append(float(loss_dice_ce.item()))
            train_temporal_losses.append(float(loss_temporal.item()))
            train_bar.set_postfix(loss=f"{loss_total.item():.4f}")

        model.eval()
        val_losses, val_dice_ce_losses, val_temporal_losses = [], [], []
        val_dices, val_hd95s, val_n2cc = [], [], []
        val_bar = tqdm(
            val_loader,
            desc=f"F{fold_num}/{n_splits} E{epoch + 1:03d} val",
            position=2,
            leave=False,
            dynamic_ncols=True,
        )
        with torch.no_grad():
            for frames, labels in val_bar:
                frames, labels = frames.to(fold_device, non_blocking=True), labels.to(fold_device, non_blocking=True)
                logits = model(frames)
                
                loss_dice_ce = center_weighted_dice_ce_loss(logits, labels, center_weight=CENTER_FRAME_WEIGHT)
                loss_temporal = temporal_smoothness_loss(torch.sigmoid(logits))
                loss_total = LAMBDA_DICE_CE * loss_dice_ce + LAMBDA_TEMPORAL * loss_temporal

                probs = torch.sigmoid(logits)
                center_probs = probs[:, center_idx:center_idx+1]      # (B, 1, 1, H, W)
                center_preds = (center_probs > 0.5).float()
                center_labs = labels[:, center_idx:center_idx+1]      # (B, 1, 1, H, W)
                center_np = center_preds.cpu().numpy()                # (B, 1, 1, H, W)
                center_labs_np = center_labs.cpu().numpy()

                intersection = (center_preds * center_labs).sum(dim=(2, 3, 4))
                union = center_preds.sum(dim=(2, 3, 4)) + center_labs.sum(dim=(2, 3, 4))
                dice = ((2.0 * intersection + 1e-5) / (union + 1e-5)).mean()

                val_losses.append(float(loss_total.item()))
                val_dice_ce_losses.append(float(loss_dice_ce.item()))
                val_temporal_losses.append(float(loss_temporal.item()))
                val_dices.append(float(dice.item()))
                val_bar.set_postfix(loss=f"{loss_total.item():.4f}", dice=f"{dice.item():.4f}")

                # Per-sample HD95 and n2cc (safe regardless of BATCH_SIZE)
                for b in range(center_np.shape[0] if center_np.ndim > 2 else 1):
                    p_single = np.squeeze(center_np[b]) if center_np.ndim > 2 else center_np
                    l_single = np.squeeze(center_labs_np[b]) if center_labs_np.ndim > 2 else center_labs_np
                    val_hd95s.append(hd95_np(p_single, l_single))
                    val_n2cc.append(1 if count_components_np(p_single) == 2 else 0)

        train_loss, val_loss = np.mean(train_losses), np.mean(val_losses)
        train_dice_ce_loss, val_dice_ce_loss = np.mean(train_dice_ce_losses), np.mean(val_dice_ce_losses)
        train_temporal_loss, val_temporal_loss = np.mean(train_temporal_losses), np.mean(val_temporal_losses)
        val_dice = np.mean(val_dices) if val_dices else np.nan
        val_hd95 = np.nanmean(val_hd95s) if val_hd95s else np.nan
        frac_2cc = np.mean(val_n2cc) if val_n2cc else np.nan
        scheduler.step()

        has_decent_dice = val_dice >= DICE_GATE_THRESHOLD
        best_has_decent_dice = best_dice >= DICE_GATE_THRESHOLD

        if not best_has_decent_dice: is_better = has_decent_dice and val_dice > best_dice
        elif not has_decent_dice: is_better = False
        else: is_better = (frac_2cc > best_frac2cc) or (frac_2cc == best_frac2cc and val_dice > best_dice)

        print(
            f"Fold {fold_num}/{n_splits} | Epoch {epoch + 1:03d}/{NUM_EPOCHS} | "
            f"Train Loss={train_loss:.4f} (DiceCE={train_dice_ce_loss:.4f}, Temp={train_temporal_loss:.4f}) | "
            f"Val Loss={val_loss:.4f} (DiceCE={val_dice_ce_loss:.4f}, Temp={val_temporal_loss:.4f}) | "
            f"Dice={val_dice:.4f} | HD95={val_hd95:.2f} | frac_2cc={frac_2cc:.3f}"
        )

        if is_better:
            best_frac2cc, best_dice, best_hd95 = frac_2cc, val_dice, val_hd95
            patience_counter = 0
            torch.save(model, run_model_path)
            print(f"  ✅ Saved best model for fold {fold_num}: {run_model_path}")
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOP_PATIENCE: break

    del model, optimizer, scheduler
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return {"fold": fold_num, "best_dice": best_dice, "best_hd95": best_hd95, "best_frac2cc": best_frac2cc}

def train_fold_worker(args):
    try:
        return train_single_fold_from_indices(args)
    except Exception as exc:
        print(f"\n❌ Fold {args[0]} failed: {exc}")
        traceback.print_exc()
        return {
            "fold": args[0],
            "best_dice": np.nan,
            "best_hd95": np.nan,
            "best_frac2cc": np.nan,
            "error": str(exc),
        }

def main():
    print(f"\nStarting CV (Parallelism: {FOLD_PARALLELISM})")
    fold_jobs = [(i, n_splits, unique_patients, patient_to_rows, list(t), list(v)) for i, (t, v) in enumerate(kf.split(unique_patients), 1)]

    if FOLD_PARALLELISM <= 1:
        run_summaries = []
        for job in tqdm(fold_jobs, desc="Folds", position=0):
            run_summaries.append(train_fold_worker(job))
    else:
        ctx = mp.get_context(MP_START_METHOD)
        print(f"Using multiprocessing start method: {MP_START_METHOD}")
        with ctx.Pool(processes=FOLD_PARALLELISM) as pool:
            run_summaries = list(tqdm(
                pool.imap_unordered(train_fold_worker, fold_jobs),
                total=len(fold_jobs),
                desc="Folds",
                position=0,
            ))

    run_summaries.sort(key=lambda s: s["fold"])
    print("\n" + "=" * 70)
    print("Cross-validation summary")
    print("=" * 70)
    print(f"  {'Fold':>5} | {'frac_2cc':>10} | {'Dice':>10} | {'HD95':>10}")
    print(f"  {'-'*5}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}")
    for s in run_summaries:
        print(
            f"  {s['fold']:>5} | "
            f"{s['best_frac2cc']:>10.3f} | "
            f"{s['best_dice']:>10.4f} | "
            f"{s.get('best_hd95', np.nan):>10.2f}"
        )
    print("=" * 70)

if __name__ == "__main__":
    main()