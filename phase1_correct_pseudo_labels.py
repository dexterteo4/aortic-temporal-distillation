"""Phase I: Deterministic topological correction of teacher pseudo-labels.

Reference implementation for the paper "Spatiotemporal Distillation via
Recurrent Bottlenecks for Aortic Tracking".

Applies the offline three-pass correction strategy described in the paper:

  Pass 1 — Verify frames with exactly N=2 connected components (8-connectivity).
  Pass 2 — Prune frames with N>2 down to the two largest components.
  Pass 3 — Bidirectional circular stitching: repair frames with N<2 by copying
           the missing component (or the whole mask) from the nearest stable
           reference frame in the anchor pool.

Outputs the corrected masks plus the `clean_sequences.csv` consumed by
`phase2_train_student.py`.

Usage:
    python phase1_correct_pseudo_labels.py --source-fold 3
"""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path.cwd()
FRAMES_ROOT = ROOT / "2D_nifti_frames_from_dicom"
DEFAULT_LOW_CONF_THRESHOLD = 0.85


def parse_args():
    parser = argparse.ArgumentParser(description="Correct teacher pseudo-labels (3-pass).")
    parser.add_argument(
        "--source-root",
        type=str,
        default="labels_frames_ML_high_capacity (Custom)",
        help="Base folder containing per-fold raw pseudo-labels.",
    )
    parser.add_argument(
        "--source-fold",
        type=int,
        default=3,
        help="Fold number whose raw pseudo-labels will be corrected.",
    )
    parser.add_argument(
        "--corrected-root",
        type=str,
        default="labels_frames_ML_corrected_high_capacity (Custom)",
        help="Output folder for corrected pseudo-labels.",
    )
    parser.add_argument(
        "--low-conf-threshold",
        type=float,
        default=DEFAULT_LOW_CONF_THRESHOLD,
        help="Composite confidence cutoff for low-confidence flagging "
             "(must match Phase I inference).",
    )
    return parser.parse_args()


def get_frame_path(patient_id: str, series_name: str, frame_num: int):
    series_dir = FRAMES_ROOT / patient_id / series_name
    p_gz = series_dir / f"frame_{frame_num:02d}.nii.gz"
    if p_gz.exists():
        return p_gz
    p_nii = series_dir / f"frame_{frame_num:02d}.nii"
    if p_nii.exists():
        return p_nii
    return None


def count_components(mask: np.ndarray):
    mask_uint8 = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
    return int(num_labels - 1), labels, stats, centroids


def enforce_two_circles(mask: np.ndarray):
    """Keep only the two largest connected components."""
    component_count, labels, stats, _ = count_components(mask)
    if component_count <= 2:
        return (mask > 0).astype(np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_labels = np.argsort(areas)[-2:] + 1
    return np.isin(labels, keep_labels).astype(np.uint8)


def repair_from_reference(broken_mask: np.ndarray, ref_mask: np.ndarray):
    """Repair a 1-component mask by copying the missing circle from a reference."""
    broken_mask = (broken_mask > 0).astype(np.uint8)
    ref_mask = (ref_mask > 0).astype(np.uint8)

    num_labels_broken, labels_broken, _, centroids_broken = cv2.connectedComponentsWithStats(
        broken_mask, connectivity=8
    )
    num_labels_ref, labels_ref, _, centroids_ref = cv2.connectedComponentsWithStats(
        ref_mask, connectivity=8
    )

    if num_labels_broken != 2 or num_labels_ref != 3:
        return broken_mask

    surviving_centroid = centroids_broken[1]
    ref_centroid_a = centroids_ref[1]
    ref_centroid_b = centroids_ref[2]
    dist_a = math.dist(surviving_centroid, ref_centroid_a)
    dist_b = math.dist(surviving_centroid, ref_centroid_b)

    missing_label_index = 2 if dist_a < dist_b else 1
    missing_blob = (labels_ref == missing_label_index).astype(np.uint8)
    return np.logical_or(broken_mask, missing_blob).astype(np.uint8)


def nearest_good_idx(target_idx, good_indices, n_total):
    """Nearest stable reference frame using circular (cyclic) distance."""
    if not good_indices:
        return None, None
    best_idx = None
    best_dist = n_total
    for g in good_indices:
        fwd = (g - target_idx) % n_total
        bwd = (target_idx - g) % n_total
        dist = min(fwd, bwd)
        if dist < best_dist:
            best_dist = dist
            best_idx = g
    return best_idx, best_dist


def main():
    args = parse_args()
    LABELS_ROOT = ROOT / args.source_root / f"fold_{args.source_fold}"
    corrected_root = ROOT / args.corrected_root
    corrected_root.mkdir(parents=True, exist_ok=True)

    CONFIDENCE_CSV = LABELS_ROOT / "pseudo_label_confidence.csv"
    CLEAN_CSV = corrected_root / "clean_sequences.csv"
    CORRECTION_LOG_CSV = corrected_root / "correction_log.csv"
    SERIES_SUMMARY_CSV = corrected_root / "series_correction_summary.csv"

    if not CONFIDENCE_CSV.exists():
        raise FileNotFoundError(f"Run pseudo-label generation first to create {CONFIDENCE_CSV}")

    # Exclude the held-out test patients from the clean sequence pool.
    TEST_PATIENT_IDS = set()
    _test_csv = FRAMES_ROOT / "test_dataset_25.csv"
    if _test_csv.exists():
        TEST_PATIENT_IDS = set(pd.read_csv(_test_csv, dtype=str)["patient_id"].astype(str))
        print(f"Loaded {len(TEST_PATIENT_IDS)} test patients for exclusion")
    else:
        print(f"Warning: {_test_csv} not found; no exclusion applied.")

    confidence_df = pd.read_csv(CONFIDENCE_CSV)
    if confidence_df.empty:
        raise RuntimeError(f"No rows found in {CONFIDENCE_CSV}")

    required = {"patient_id", "series", "frame", "confidence", "num_aortas", "output_path"}
    missing = required.difference(confidence_df.columns)
    if missing:
        raise KeyError(f"Missing columns in {CONFIDENCE_CSV}: {sorted(missing)}")

    series_groups = defaultdict(list)
    for row in confidence_df.to_dict(orient="records"):
        series_groups[(str(row["patient_id"]), str(row["series"]))].append(row)

    correction_rows = []
    series_summary_rows = []
    clean_series_rows = []

    print("\n" + "=" * 70)
    print("Correcting pseudo-labels and rebuilding clean sequences (3-pass strategy)")
    print("=" * 70)

    for (patient_id, series_name), rows in sorted(series_groups.items()):
        rows = sorted(rows, key=lambda r: int(r["frame"]))
        raw_series_dir = LABELS_ROOT / patient_id / series_name
        corrected_series_dir = corrected_root / patient_id / series_name
        corrected_series_dir.mkdir(parents=True, exist_ok=True)

        frame_records = []
        for row in rows:
            frame_num = int(row["frame"])
            confidence = float(row["confidence"])
            is_low_conf = confidence < args.low_conf_threshold

            raw_path = Path(row["output_path"])
            if not raw_path.exists():
                raw_path = raw_series_dir / f"label_frame_{frame_num:02d}.nii.gz"
            if not raw_path.exists():
                raw_path = raw_series_dir / f"label_frame_{frame_num:02d}.nii"
            if not raw_path.exists():
                raise FileNotFoundError(f"Missing raw pseudo-label for {patient_id}/{series_name}/frame_{frame_num:02d}")

            frame_path = get_frame_path(patient_id, series_name, frame_num)
            if frame_path is None:
                raise FileNotFoundError(f"Missing source frame for {patient_id}/{series_name}/frame_{frame_num:02d}")

            frame_img = sitk.ReadImage(str(frame_path))
            raw_mask = sitk.GetArrayFromImage(sitk.ReadImage(str(raw_path))).squeeze().astype(np.uint8)
            raw_mask = (raw_mask > 0).astype(np.uint8)
            raw_components, _, _, _ = count_components(raw_mask)

            frame_records.append({
                "idx": len(frame_records),
                "row": row,
                "frame_img": frame_img,
                "raw_mask": raw_mask,
                "raw_components": raw_components,
                "is_low_conf": is_low_conf,
            })

        if not frame_records:
            continue

        n = len(frame_records)

        # Pass 1 & 2: verify N=2, prune N>2 down to two largest components.
        corrected_masks = [None] * n
        correction_reasons = [""] * n
        good_indices = []

        for idx, rec in enumerate(frame_records):
            raw_mask = rec["raw_mask"]
            raw_comp = rec["raw_components"]
            if raw_comp == 2:
                corrected_masks[idx] = raw_mask.copy()
                correction_reasons[idx] = "none"
                good_indices.append(idx)
            elif raw_comp > 2:
                trimmed = enforce_two_circles(raw_mask)
                trimmed_comp, _, _, _ = count_components(trimmed)
                corrected_masks[idx] = trimmed
                correction_reasons[idx] = "trim_to_two_largest"
                if trimmed_comp == 2:
                    good_indices.append(idx)
            else:
                corrected_masks[idx] = raw_mask.copy()
                correction_reasons[idx] = "pending_repair"

        # Pass 3: bidirectional circular stitching for N<2 frames.
        for idx, rec in enumerate(frame_records):
            if correction_reasons[idx] != "pending_repair":
                continue

            raw_mask = rec["raw_mask"]
            raw_comp = rec["raw_components"]
            repaired = False

            nearest_idx, nearest_dist = nearest_good_idx(idx, good_indices, n)
            if nearest_idx is not None:
                ref_mask = corrected_masks[nearest_idx]
                if raw_comp == 1:
                    result = repair_from_reference(raw_mask, ref_mask)
                    result_comp, _, _, _ = count_components(result)
                    if result_comp == 2:
                        corrected_masks[idx] = result
                        correction_reasons[idx] = f"temporal_stitch_from_frame_{frame_records[nearest_idx]['row']['frame']}"
                        repaired = True
                    else:
                        other = [g for g in good_indices if g != nearest_idx]
                        if other:
                            second_idx, _ = nearest_good_idx(idx, other, n)
                            if second_idx is not None:
                                result = repair_from_reference(raw_mask, corrected_masks[second_idx])
                                result_comp, _, _, _ = count_components(result)
                                if result_comp == 2:
                                    corrected_masks[idx] = result
                                    correction_reasons[idx] = f"temporal_stitch_from_frame_{frame_records[second_idx]['row']['frame']}"
                                    repaired = True
                                else:
                                    correction_reasons[idx] = "stitch_failed"
                            else:
                                correction_reasons[idx] = "stitch_failed"
                        else:
                            correction_reasons[idx] = "stitch_failed"
                elif raw_comp == 0:
                    corrected_masks[idx] = ref_mask.copy()
                    correction_reasons[idx] = f"copied_from_frame_{frame_records[nearest_idx]['row']['frame']}"
                    repaired = True
            else:
                correction_reasons[idx] = "no_good_frames_for_stitch" if raw_comp == 1 else "empty_no_good_frames"

            if repaired:
                good_indices.append(idx)

        # Write corrected masks and accumulate summaries.
        raw_anomaly_frames = 0
        unresolved_frames = 0
        corrected_good_frames = 0
        had_any_correction = False
        series_is_clean = True

        for idx, rec in enumerate(frame_records):
            row = rec["row"]
            frame_img = rec["frame_img"]
            frame_num = int(row["frame"])
            is_low_conf = rec["is_low_conf"]

            if is_low_conf or rec["raw_components"] != 2:
                raw_anomaly_frames += 1

            corrected_mask = corrected_masks[idx]
            reason = correction_reasons[idx]
            if reason != "none":
                had_any_correction = True

            corrected_components, _, _, _ = count_components(corrected_mask)
            if corrected_components == 2:
                corrected_good_frames += 1
            else:
                series_is_clean = False
                unresolved_frames += 1

            final_reason = "unresolved" if reason == "pending_repair" else reason

            corrected_img = sitk.GetImageFromArray(corrected_mask.astype(np.uint8))
            if frame_img.GetDimension() == 3 and frame_img.GetSize()[2] == 1:
                corrected_img = sitk.JoinSeries(corrected_img)
            corrected_img.CopyInformation(frame_img)
            corrected_path = corrected_series_dir / f"label_frame_{frame_num:02d}.nii.gz"
            sitk.WriteImage(corrected_img, str(corrected_path))

            correction_rows.append({
                "patient_id": patient_id,
                "series": series_name,
                "frame": frame_num,
                "confidence": round(float(row["confidence"]), 6),
                "low_confidence": is_low_conf,
                "raw_num_aortas": int(rec["raw_components"]),
                "corrected_num_aortas": int(corrected_components),
                "correction_reason": final_reason,
                "output_path": str(corrected_path),
            })

        series_summary_rows.append({
            "patient_id": patient_id,
            "series": series_name,
            "num_frames": n,
            "raw_anomaly_frames": raw_anomaly_frames,
            "corrected_good_frames": corrected_good_frames,
            "unresolved_frames": unresolved_frames,
            "had_any_correction": had_any_correction,
            "is_clean": series_is_clean,
            "labels_dir": str(corrected_series_dir),
        })

        if series_is_clean and patient_id not in TEST_PATIENT_IDS:
            clean_series_rows.append({
                "patient_id": patient_id,
                "series": series_name,
                "num_frames": n,
                "labels_dir": str(corrected_series_dir),
            })

    correction_log_df = pd.DataFrame(correction_rows)
    correction_log_df.to_csv(CORRECTION_LOG_CSV, index=False)
    series_summary_df = pd.DataFrame(series_summary_rows)
    series_summary_df.to_csv(SERIES_SUMMARY_CSV, index=False)
    clean_df = pd.DataFrame(clean_series_rows)
    clean_df.to_csv(CLEAN_CSV, index=False)

    print("\n" + "=" * 70)
    print("Pseudo-label correction complete (3-pass strategy)")
    print("=" * 70)
    print(f"Raw pseudo-label CSV:        {CONFIDENCE_CSV}")
    print(f"Corrected label root:        {corrected_root}")
    print(f"Correction log:              {CORRECTION_LOG_CSV}")
    print(f"Series summary:              {SERIES_SUMMARY_CSV}")
    print(f"Clean sequences CSV:         {CLEAN_CSV}")
    print(f"Total frames corrected:      {int((correction_log_df['correction_reason'] != 'none').sum())}")
    print(f"Series kept as clean:        {len(clean_series_rows)}")
    print(f"Series with unresolved hits: {int((series_summary_df['is_clean'] == False).sum())}")


if __name__ == "__main__":
    main()
