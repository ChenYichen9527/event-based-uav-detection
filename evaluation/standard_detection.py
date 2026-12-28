"""ER-UAV standard: Pd, all-box Fa, AUC[0,1], exact score-sweep ROC/FROC.

NumPy only. Receive final post-NMS predictions, not heatmaps or logits.
Matching is threshold-prefix consistent, so one assignment per frame suffices.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
PROTOCOL_SHA256 = hashlib.sha256(
    json.dumps(PROTOCOL, sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()


def _matrix(value, width: int, name: str) -> np.ndarray:
    x = np.asarray(value, dtype=np.float64)
    if x.size == 0 and x.shape in ((0,), (0, width)):
        return x.reshape(0, width)
    if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite [N,{width}]")
    return x


def _probabilities(value, name: str) -> np.ndarray:
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
        raise ValueError(f"{name} must be a finite 1D probability array in [0,1]")
    return x


def match_centers(boxes, scores, gt_centers) -> tuple[np.ndarray, np.ndarray]:
    """Return retained input indices and assigned GT indices (-1 means FP).

    All coordinates must already be in original image pixels. Stable top-100
    is applied here identically to every model. A duplicate detection is FP.
    Ground-truth IDs/classes are NOT part of gt_centers; pass only x,y.
    """
    boxes = _matrix(boxes, 4, "boxes")
    gt = _matrix(gt_centers, 2, "gt_centers")
    scores = _probabilities(scores, "scores")
    if len(boxes) != len(scores) or (boxes[:, 2:] < boxes[:, :2]).any():
        raise ValueError("boxes/scores lengths differ or xyxy corners are reversed")
    order = np.argsort(-scores, kind="stable")[:PROTOCOL["max_detections_per_frame"]]
    centers = (boxes[order, :2] + boxes[order, 2:]) * 0.5
    assigned = np.full(len(order), -1, dtype=np.int64)
    available = np.ones(len(gt), dtype=bool)
    if len(gt):
        for i, center in enumerate(centers):
            delta = gt - center
            dist2 = np.sum(delta * delta, axis=1)
            dist2[~available] = np.inf
            j = int(np.argmin(dist2))
            if dist2[j] <= PROTOCOL["matching_radius_px"] ** 2:
                assigned[i] = j
                available[j] = False
    return order, assigned


def _clip_curve(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Keep vertical segments; interpolate only the segment crossing x=1."""
    end = int(np.flatnonzero(x <= 1.0)[-1])
    xx, yy = x[:end + 1].copy(), y[:end + 1].copy()
    extended = bool(x[-1] < 1.0)
    if xx[-1] < 1.0:
        if end + 1 < len(x):
            fraction = (1.0 - x[end]) / (x[end + 1] - x[end])
            at_one = y[end] + fraction * (y[end + 1] - y[end])
        else:
            at_one = y[end]
        xx = np.r_[xx, 1.0]
        yy = np.r_[yy, at_one]
    return xx, yy, extended


def evaluate_scores(gt_scores, fp_scores, frames: int, *, threshold: float = 0.5) -> dict:
    """Evaluate already-matched scores. One entry for EVERY GT; -1=missed.

    fp_scores contains EVERY unmatched prediction, not the frame maximum.
    This low-level API trusts the caller's matching and frame inventory.
    Use Evaluator.add_frame for validated matching from raw predictions.
    """
    if isinstance(frames, (bool, np.bool_)) or not isinstance(frames, (int, np.integer)) or frames <= 0:
        raise ValueError("frames must be a positive integer")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    g = np.asarray(gt_scores, dtype=np.float64)
    f = _probabilities(fp_scores, "fp_scores")
    if g.ndim != 1 or not np.isfinite(g).all() or (((g < 0) & (g != -1)) | (g > 1)).any():
        raise ValueError("gt_scores must contain probabilities or the exact missed sentinel -1")
    if len(g) == 0:
        raise ValueError("Pd/AUC undefined for a scope with no GT; do not silently return zero")
    sg, sf = np.sort(g[g >= 0]), np.sort(f)
    thresholds = np.r_[np.inf, np.unique(np.r_[sg, sf])[::-1]]
    tp = len(sg) - np.searchsorted(sg, thresholds, side="left")
    fp = len(sf) - np.searchsorted(sf, thresholds, side="left")
    fa, pd = fp / int(frames), tp / len(g)
    ax, ay, extended = _clip_curve(fa, pd)
    auc = float(np.sum(np.diff(ax) * (ay[:-1] + ay[1:]) * 0.5))
    # Float64 comparisons preserve nextafter/float32 threshold boundaries.
    fixed_tp = int(len(sg) - np.searchsorted(sg, threshold, side="left"))
    fixed_fp = int(len(sf) - np.searchsorted(sf, threshold, side="left"))
    summary = {
        "protocol_id": PROTOCOL["id"], "protocol_sha256": PROTOCOL_SHA256,
        "frames": int(frames), "gt": int(len(g)),
        "pd": fixed_tp / len(g), "fa": fixed_fp / int(frames),
        "tp": fixed_tp, "fp": fixed_fp, "fn": len(g) - fixed_tp,
        "score_threshold": float(threshold), "fa_unit": "FP/frame",
        "auc": auc, "auc_interval": [0.0, 1.0],
        "curve_type": "object FROC (Pd versus FP/frame)",
        "curve_points": int(len(thresholds)),
        "retained_predictions": int(len(sg) + len(sf)),
        "max_retained_fa": float(fa[-1]), "max_retained_pd": float(pd[-1]),
        "horizontal_tail_to_one": extended,
        "auc_endpoint_is_working_point": bool(np.any(fa == 1.0)),
    }
    return {"summary": summary, "thresholds": thresholds, "tp": tp, "fp": fp,
            "pd": pd, "fa": fa, "auc_fa": ax, "auc_pd": ay}


class Evaluator:
    """Streaming matching with pooled counts and optional overlapping scopes."""
    def __init__(self, *, threshold: float = 0.5):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        self.threshold = float(threshold)
        self._seen: set[tuple[str, str]] = set()
        self._groups: dict[str, dict] = {}
        self.skipped_unlabeled = 0

    def add_frame(self, sequence: str, frame_id: str | int, boxes, scores, gt_centers,
                  *, evaluated: bool = True, scopes: Iterable[str] = ()) -> None:
        if not isinstance(sequence, str) or not sequence:
            raise ValueError("sequence must be a nonempty string")
        if isinstance(frame_id, bool) or not isinstance(frame_id, (str, int)):
            raise ValueError("frame_id must be a string or integer")
        if not isinstance(evaluated, bool):
            raise ValueError("evaluated must be explicitly true or false")
        key = (sequence, str(frame_id))
        if key in self._seen:
            raise ValueError(f"duplicate frame: {key}")
        if isinstance(scopes, (str, bytes)):
            raise ValueError("scopes must be an iterable of names, not a single string")
        names = list(scopes)
        if any(not isinstance(s, str) or not s for s in names):
            raise ValueError("scope names must be nonempty strings")
        # Unlabeled is different from a labeled frame with zero targets.
        if not evaluated:
            self._seen.add(key)
            self.skipped_unlabeled += 1
            return
        gt = _matrix(gt_centers, 2, "gt_centers")
        probabilities = _probabilities(scores, "scores")
        order, assigned = match_centers(boxes, probabilities, gt)
        hits = assigned >= 0
        gs = np.full(len(gt), -1.0)
        gs[assigned[hits]] = probabilities[order[hits]]
        fs = probabilities[order[~hits]]
        self._seen.add(key)
        for name in dict.fromkeys(["all", *names]):
            group = self._groups.setdefault(name, {"frames": 0, "gt_scores": [], "fp_scores": []})
            group["frames"] += 1
            group["gt_scores"].append(gs)
            group["fp_scores"].append(fs)

    def finish(self) -> dict[str, dict]:
        if not self._groups:
            raise ValueError("no evaluated frames")
        return {name: evaluate_scores(np.concatenate(t["gt_scores"]),
                                     np.concatenate(t["fp_scores"]), t["frames"],
                                     threshold=self.threshold)
                for name, t in self._groups.items()}


def save_report(results: dict[str, dict[str, dict]], output, *, metadata: dict,
                plot: bool = True) -> dict:
    """Save method -> scope -> result, exact ROC CSVs/NPZ, protocol and figures."""
    if not results or any(not scopes for scopes in results.values()):
        raise ValueError("report must contain at least one method and scope")
    for scopes in results.values():
        for result in scopes.values():
            if result["summary"]["protocol_sha256"] != PROTOCOL_SHA256:
                raise ValueError("result belongs to another protocol version")
    output = Path(output)
    # Do not overwrite an experiment or an earlier standard evaluation.
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(
        json.dumps(PROTOCOL, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    archive = {}
    summaries = {}
    for mi, (method, scopes) in enumerate(results.items()):
        summaries[method] = {}
        for si, (scope, result) in enumerate(scopes.items()):
            tag = f"method{mi:02d}_scope{si:02d}"
            summaries[method][scope] = {**result["summary"], "roc_csv": tag + "_roc.csv",
                                        "curve_array_prefix": tag}
            with (output / (tag + "_roc.csv")).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["threshold", "tp", "fp", "pd", "fa_fp_per_frame"])
                writer.writerows(zip(["above_all_scores", *result["thresholds"][1:]],
                                     result["tp"], result["fp"], result["pd"], result["fa"]))
            for field in ("thresholds", "tp", "fp", "pd", "fa", "auc_fa", "auc_pd"):
                archive[tag + "_" + field] = result[field]
    np.savez_compressed(output / "curves.npz", **archive)
    report = {"protocol": PROTOCOL, "protocol_sha256": PROTOCOL_SHA256,
              "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "numpy_version": np.__version__, "metadata": metadata, "methods": summaries}
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["method", "scope", "frames", "gt", "score_threshold", "tp", "fp", "fn", "pd", "fa", "auc"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method, scopes in summaries.items():
            for scope, summary in scopes.items():
                writer.writerow({"method": method, "scope": scope,
                                 **{k: summary[k] for k in fields[2:]}})
    if plot:
        # Optional dependency: metric computation itself never imports matplotlib.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for si, scope in enumerate(dict.fromkeys(s for scopes in results.values() for s in scopes)):
            fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
            for method, scopes in results.items():
                if scope in scopes:
                    r = scopes[scope]
                    ax.plot(r["auc_fa"], r["auc_pd"], label=f"{method} (AUC={r['summary']['auc']:.4f})")
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Fa (false positive boxes/frame)",
                   ylabel="Pd (TP / all GT)", title=f"Pd-Fa ROC (object FROC) | {scope}")
            ax.grid(alpha=0.25)
            ax.legend(loc="lower right")
            fig.savefig(output / f"scope{si:02d}_roc.png", dpi=180)
            fig.savefig(output / f"scope{si:02d}_roc.svg")
            plt.close(fig)
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                  allow_nan=False) + "\n", encoding="utf-8")
    return report
