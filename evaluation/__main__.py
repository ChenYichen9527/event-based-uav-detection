"""CLI: python -m evaluation {predictions,matched-cache} --help."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .standard_detection import Evaluator, PROTOCOL, evaluate_scores, save_report


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_inventory(result, args):
    summary = result["summary"]
    for field, expected in (("frames", args.expect_frames), ("gt", args.expect_gt)):
        if expected is not None and summary[field] != expected:
            raise ValueError(f"inventory mismatch: {field}={summary[field]}, expected {expected}")


def from_predictions(args):
    evaluator = Evaluator(threshold=args.threshold)
    count = 0
    image_sizes = set()
    with Path(args.input).open(encoding="utf-8-sig") as stream:
        for line_num, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                size = item["image_size"]
                if (not isinstance(size, list) or len(size) != 2 or
                        any(type(n) is not int or n <= 0 for n in size)):
                    raise ValueError("image_size must be positive integer [height,width] in native pixels")
                image_sizes.add(tuple(size))
                if item["evaluated"]:
                    if item["post_nms"] is not True:
                        raise ValueError("predictions must already be post-NMS")
                    if item["gt_centers"] is None:
                        raise ValueError("missing annotations are not empty negative frames")
                if not isinstance(item.get("scopes", []), list):
                    raise ValueError("scopes must be a JSON list")
                evaluator.add_frame(item["sequence"], item["frame_id"],
                                    item.get("boxes", []), item.get("scores", []),
                                    item.get("gt_centers", []), evaluated=item["evaluated"],
                                    scopes=item.get("scopes", []))
                count += 1
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{args.input}, line {line_num}: {exc}") from exc
    result = evaluator.finish()
    check_inventory(result["all"], args)
    metadata = {"mode": "predictions", "matching_verified_by_standard_module": True,
                "input_file": str(Path(args.input).resolve()), "input_sha256": sha256(args.input),
                "input_records": count, "skipped_unlabeled": evaluator.skipped_unlabeled,
                "native_image_sizes_hw": [list(size) for size in sorted(image_sizes)],
                "upstream_score_floor_declared": args.score_floor,
                "candidate_note": "AUC is over retained post-NMS predictions; omitted predictions cannot be reconstructed"}
    return {args.method: result}, metadata


def from_cache(args):
    """Explicit adapter for centernet_strict_fa_20261017 all_box_score_cache.

    This does NOT reconstruct matching from boxes: provenance is recorded.
    It checks all-box counts, per-frame cap and fixed-.5 records when present.
    """
    results = {}
    reference = json.loads(Path(args.reference_results).read_text(encoding="utf-8")) if args.reference_results else None
    with np.load(args.input, allow_pickle=False) as z:
        frames = len(z["frame_meta"])
        frame_meta, gt_meta = z["frame_meta"], z["gt_meta"]
        ids = frame_meta[:, 0].astype(np.int64)
        if len(np.unique(ids)) != frames or not np.isin(gt_meta[:, 0], ids).all():
            raise ValueError("invalid frame/GT inventory in matched cache")
        gt_frames = gt_meta[:, 0].astype(np.int64)
        positions = {int(fid): i for i, fid in enumerate(ids)}
        gt_positions = np.asarray([positions[int(fid)] for fid in gt_frames], dtype=np.int64)
        for name in z["variants"].tolist():
            g, f, fc = (z[name + suffix] for suffix in ("_gt_scores", "_fp_scores", "_fp_counts"))
            if (len(g) != len(gt_meta) or len(fc) != frames or fc.ndim != 1 or
                    not np.issubdtype(fc.dtype, np.integer) or (fc < 0).any() or int(fc.sum()) != len(f)):
                raise ValueError(f"{name}: FP array must contain ALL false boxes, with valid per-frame counts")
            hit_count = np.bincount(gt_positions[g >= 0], minlength=frames)
            if (hit_count + fc > PROTOCOL["max_detections_per_frame"]).any():
                raise ValueError(f"{name}: cache exceeds common post-NMS per-frame cap")
            r = evaluate_scores(g, f, frames, threshold=args.threshold)
            check_inventory(r, args)
            if name + "_fixed05_frames" in z:
                fixed = z[name + "_fixed05_frames"]
                actual = evaluate_scores(g, f, frames, threshold=0.5)["summary"]
                if fixed.shape != (frames, 2) or not np.array_equal(
                        fixed.sum(axis=0), [actual["tp"], actual["fp"]]):
                    raise ValueError(f"{name}: saved fixed-.5 counts disagree")
            if reference is not None:
                old = reference["groups"][name]["all"]
                old_auc = next(v["raw_partial_area"] for v in old["partial_areas"]
                               if v["max_fp_per_frame"] == 1.0)
                if (old["frames"] != frames or old["gt"] != len(g) or
                        abs(old_auc - r["summary"]["auc"]) > 1e-12):
                    raise ValueError(f"{name}: archived AUC/counts disagree")
            results[name] = {"all": r}
    metadata = {"mode": "trusted_matched_score_cache", "matching_verified_by_standard_module": False,
                "matching_note": "legacy assignments trusted; this adapter recomputes metrics, not spatial matching",
                "input_file": str(Path(args.input).resolve()), "input_sha256": sha256(args.input),
                "archived_metric_crosscheck": reference is not None,
                "reference_results_sha256": sha256(args.reference_results) if args.reference_results else None,
                "upstream_score_floor_declared": None}
    return results, metadata


def main():
    parser = argparse.ArgumentParser(description="Standard Pd, all-box Fa (FP/frame), AUC[0,1], ROC/FROC")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("predictions", "matched-cache"):
        sub = commands.add_parser(command)
        sub.add_argument("--input", required=True)
        sub.add_argument("--output", required=True, help="NEW output directory; never overwrites")
        sub.add_argument("--threshold", type=float, default=0.5, help="fixed working point; does not change ROC/AUC")
        sub.add_argument("--expect-frames", type=int)
        sub.add_argument("--expect-gt", type=int)
        sub.add_argument("--no-plot", action="store_true", help="still exports exact ROC CSV/NPZ")
        if command == "predictions":
            sub.add_argument("--method", required=True)
            sub.add_argument("--score-floor", type=float, required=True,
                             help="declare upstream candidate saving cutoff; use identical cutoff for comparisons")
        else:
            sub.add_argument("--reference-results", help="optional archived object-Fa results.json to cross-check")
    args = parser.parse_args()
    if args.command == "predictions" and (not np.isfinite(args.score_floor) or not 0 <= args.score_floor <= 1):
        parser.error("--score-floor must be in [0,1]")
    results, metadata = from_predictions(args) if args.command == "predictions" else from_cache(args)
    report = save_report(results, args.output, metadata=metadata, plot=not args.no_plot)
    print(json.dumps({name: scopes["all"] for name, scopes in report["methods"].items()},
                     ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
