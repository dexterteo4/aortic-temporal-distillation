# Spatiotemporal Distillation via Recurrent Bottlenecks for Aortic Tracking

Reference implementation for the paper **"Spatiotemporal Distillation via Recurrent Bottlenecks for Aortic Tracking"** (D. Teo, N. Shehata, H. Lombaert).

We introduce a semi-supervised **2D → 2D+t** knowledge-distillation framework for tracking the ascending and descending aorta across the cardiac cycle. A fully-supervised 2D spatial teacher generates pseudo-labels that are passed through a deterministic topological correction operator (enforcing exactly two connected components), which are then distilled into a spatiotemporal student. The student injects a bidirectional ConvLSTM at the U-Net bottleneck via dynamic forward hooks and is regularized by a second-order temporal smoothness loss.

---

## Overview

The pipeline is **two-phase**:

| Phase | Step | Description | Code |
|-------|------|-------------|------|
| I | 1. Teacher training | Fully-supervised 2D Attention U-Net, 5-fold CV with a lexicographical (Dice-floor + `Frac₂CC`) checkpoint gatekeeper | `phase1_train_teacher.py` |
| I | 2. Pseudo-label generation | Run teacher fold checkpoints over the unannotated pool, threshold at 0.50 | `phase1_generate_pseudo_labels.py` |
| I | 3. Topological correction | Offline 3-pass correction (verify → prune → circular stitch) | `phase1_correct_pseudo_labels.py` |
| II | 4. Student distillation | Batch-folded U-Net + bidirectional ConvLSTM bottleneck + temporal smoothness loss | `phase2_train_student.py` |

The final spatiotemporal student receives **no post-processing or topological filtering at test time** — the `N = 2` invariant is learned through the temporal bottleneck and the smoothness objective.

---

## Repository structure

```
phase1_train_teacher.py                     # Phase I — 2D teacher training (5-fold CV)
phase1_generate_pseudo_labels.py            # Phase I — teacher pseudo-label inference
phase1_correct_pseudo_labels.py             # Phase I — 3-pass topological correction
phase2_train_student.py                     # Phase II — spatiotemporal student training
README.md
requirements.txt
LICENSE
.gitignore
.gitattributes
```

The original Jupyter notebooks (data preparation, DICOM→frame extraction, teacher inference, held-out evaluation, and the β sensitivity sweep) are available in the project workspace but are **not** part of this public release, both because they are exploratory and because they contain patient identifiers.

---

## Requirements

Install with:

```bash
pip install -r requirements.txt
```

Core dependencies: `torch`, `monai`, `SimpleITK`, `numpy`, `scipy`, `scikit-image`, `scikit-learn`, `opencv-python`, `pandas`, `tqdm`.

---

## Data layout

The code expects the following layout under the working directory:

```
2D_nifti_frames_from_dicom/
  <patient_id>/<series>/frame_##.nii.gz        # cine frames (2D or 3D single-slice)
  test_dataset_25.csv                          # held-out 25-patient split
2D_segs/
  <patient_id>/<series>.nii.gz                 # aligned expert masks (end-diastole)
annotations.json                               # redacted annotation map (see below)
```

### `annotations.json`

Phase I teacher training requires an annotation map that links each labeled patient to its reference frame. It replaces the hard-coded `ANNOTATIONS` dict from the notebook so that **no patient identifiers are committed to the repository**. Use synthetic/redacted IDs, e.g.:

```json
{
  "P001": {"skip": false, "frame": 21, "series": null},
  "P002": {"skip": false, "frame": null, "series": {"10": 23, "17": 22}},
  "P003": {"skip": true,  "frame": 0,  "series": null}
}
```

- `frame`: reference (end-diastolic) frame index, or `null` when `series` is used.
- `series`: optional per-series override `{series_number: frame_index}`; `null` means "all series".
- `skip`: exclude this patient from training.

---

## Usage

### Phase I — train the teacher

```bash
python phase1_train_teacher.py
```

Trains 5 fold models with the lexicographical gatekeeper (Dice floor `DSC ≥ 0.50`, then maximize `Frac₂CC`). Outputs `a-unet_teacher_high_capacity (Custom)/fold_<n>.pt` plus per-fold metrics.

### Phase I — generate pseudo-labels

```bash
python phase1_generate_pseudo_labels.py
```

Runs the teacher fold checkpoints over the unannotated pool and binarizes at `τ_bin = 0.50`, writing per-fold `pseudo_label_confidence.csv` and `hard_cases_anomalies.csv` under `labels_frames_ML_high_capacity (Custom)/fold_<n>/`. This output is consumed by the correction script below.

### Phase I — correct pseudo-labels

```bash
python phase1_correct_pseudo_labels.py --source-fold 3
```

Applies the 3-pass correction and writes corrected masks plus `clean_sequences.csv`, which Phase II reads.

### Phase II — train the spatiotemporal student

```bash
python phase2_train_student.py
```

Loads the teacher fold with the fewest anomalies as the warm-start, then trains the `BottleneckTemporalUNet` (batch-folded Attention U-Net with a bidirectional ConvLSTM injected at the 512-channel 5×5 bottleneck) using the sanitized pseudo-labels.

---

## Key hyperparameters

These match Table 1 of the paper. The symbols are the paper's notation; the right column is the corresponding variable in the code.

| Parameter | Symbol | Value | Code variable |
|-----------|--------|-------|---------------|
| Teacher validation floor | `τ_dice` | 0.50 | `DICE_GATE_THRESHOLD` |
| Pseudo-label binarization | `τ_bin` | 0.50 | `THRESHOLD` (inference) |
| Teacher focal loss weight | `λ_focal` | 0.50 | `LAMBDA_FOCAL` |
| Temporal residual scale | `α` | 0.10 | `self.residual_scale` |
| Compressed bottleneck width | `C_temp` | 128 | `TEMPORAL_BOTTLENECK_CHANNELS` |
| Temporal smoothness weight | `β` | 0.10 | `LAMBDA_TEMPORAL` |
| Sequence length | `T` | 11 | `CLIP_LEN` |
| Center anchor frame weight | `w_center` | 5.0 | `CENTER_FRAME_WEIGHT` |
| Low-confidence cutoff | `S_conf` | 0.85 | `--low-conf-threshold` |

Differential learning rates: `η_enc = 1e-5` (spatial backbone), `η_temp = 1e-4` (temporal bottleneck), AdamW with `1e-5` weight decay and cosine annealing to `1e-6`.

---

## Notes

- **Hardware**: `phase2_train_student.py` assumes a multi-GPU machine (`FOLD_PARALLELISM = 5`, `cuda:{fold_num % device_count}`). Set `FOLD_PARALLELISM = 1` and adjust `CUDA_VISIBLE_DEVICES` for a single GPU.
- **Teacher dependency**: Phase II warm-starts from `a-unet_teacher_high_capacity (Custom)/fold_*.pt` and corrected labels in `labels_frames_ML_corrected_high_capacity (Custom)/clean_sequences.csv`. Run Phase I first (or provide your own checkpoints/labels).
- **No test-time post-processing**: the student is evaluated directly; the topological `N = 2` constraint is learned, not applied post hoc.

---

## Citation

If you use this code, please cite the accompanying paper:

```bibtex
@misc{teo2026spatiotemporal,
  author        = {Teo, Dexter Wen Jie and Shehata, Nairouz and Lombaert, Herve},
  title         = {Spatiotemporal Distillation via Recurrent Bottlenecks for Aortic Tracking},
  year          = {2026},
  eprint        = {XXXX.XXXXX},           % TODO: your arXiv number, e.g. 2608.12345
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  note          = {Code available at https://github.com/dexterteo4/aortic-temporal-distillation}
}
```

Once the proceedings are published, replace this with a `@inproceedings` entry carrying the workshop/conference name and DOI.

