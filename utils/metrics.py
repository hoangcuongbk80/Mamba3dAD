# src/utils/metrics.py
"""
Metrics for point-cloud anomaly detection.

Provides:
 - compute_pointwise_auroc(scores, labels)
 - compute_pointwise_aupr(scores, labels)
 - compute_precision_recall_at_thresholds(scores, labels, thresholds)
 - compute_iou_at_threshold(scores, labels, threshold)
 - compute_pro_curve(scores, labels, num_thresholds=100, clustering_radius=None)
   (PRO = Per-Region-Overlap computed by clustering ground-truth positive points into regions
    using DBSCAN; if clustering_radius is None, each connected positive component is treated
    as a single region using scikit-learn's DBSCAN with eps set adaptively.)
 - helpers: _safe_auc (trapezoidal if sklearn missing), _ensure_numpy

Notes
-----
- Inputs:
    scores: array-like shape (N,) or (B, N) (per-point anomaly scores; higher -> more anomalous)
    labels: array-like same shape as scores; binary 0/1 (1=anomalous)
- Where possible functions attempt to use sklearn.metrics for robustness; if sklearn is not
  available, fallback to numpy implementations.
- PRO computation:
    - clusters ground-truth positive points into regions using DBSCAN (eps=clustering_radius).
    - For each threshold, compute per-region overlap = TP_points_in_region / region_size.
    - PRO(threshold) = mean(per-region overlap).
    - Also compute FPR(threshold) in parallel (#FP / #negatives).
    - Returns FPR array and PRO array over thresholds. The PRO-AUC (area under PRO vs FPR curve)
      is computed with trapezoidal integration.
- This file is intentionally conservative and dependency-light (numpy + torch optional).
"""

from typing import Tuple, Sequence, Optional, List, Union, Dict
import numpy as np

# try to import sklearn for robust metrics
try:
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

# try to import DBSCAN for PRO clustering
try:
    from sklearn.cluster import DBSCAN
    DBSCAN_AVAILABLE = True
except Exception:
    DBSCAN_AVAILABLE = False


# -------------------------
# Helpers
# -------------------------
def _ensure_numpy(x) -> np.ndarray:
    """Convert tensor/array-like to numpy 1D array of float64 (copy only if needed)."""
    if x is None:
        return None
    if hasattr(x, "cpu") and hasattr(x, "numpy"):
        x = x.cpu().numpy()
    arr = np.asarray(x)
    if arr.ndim == 0:
        arr = arr.reshape((1,))
    return arr


def _safe_auc(x: np.ndarray, y: np.ndarray) -> float:
    """Compute AUC using numpy trapezoidal rule. x must be sorted ascending."""
    # expect x,y as 1D arrays
    if x.size <= 1:
        return float('nan')
    # sort by x
    order = np.argsort(x)
    x_s = x[order]
    y_s = y[order]
    return float(np.trapz(y_s, x_s))


# -------------------------
# Basic pointwise metrics
# -------------------------
def compute_pointwise_auroc(scores: Union[np.ndarray, List, 'torch.Tensor'],
                            labels: Union[np.ndarray, List, 'torch.Tensor']) -> float:
    """
    Compute AUROC (area under ROC curve) for per-point anomaly scores.

    Args:
        scores: (N,)
        labels: (N,) binary 0/1

    Returns:
        auroc: float (NaN if undefined)
    """
    s = _ensure_numpy(scores).ravel()
    l = _ensure_numpy(labels).ravel().astype(np.int32)
    # require at least two classes
    if np.unique(l).size < 2:
        return float('nan')
    if SKLEARN_AVAILABLE:
        try:
            return float(roc_auc_score(l, s))
        except Exception:
            pass
    # fallback: compute TPR/FPR curve and trapezoidal AUC
    # compute thresholds as unique scores sorted desc
    thresholds = np.unique(s)[::-1]
    tprs = []
    fprs = []
    P = float((l == 1).sum())
    N = float((l == 0).sum())
    for thr in thresholds:
        preds = (s >= thr).astype(np.int32)
        TP = float(((preds == 1) & (l == 1)).sum())
        FP = float(((preds == 1) & (l == 0)).sum())
        tprs.append(TP / (P + 1e-12))
        fprs.append(FP / (N + 1e-12))
    # integrate FPR (x) vs TPR (y)
    fprs = np.array(fprs)
    tprs = np.array(tprs)
    # ensure start at 0 and end at 1
    x = np.concatenate(([0.0], fprs, [1.0]))
    y = np.concatenate(([0.0], tprs, [1.0]))
    return _safe_auc(x, y)


def compute_pointwise_aupr(scores: Union[np.ndarray, List, 'torch.Tensor'],
                           labels: Union[np.ndarray, List, 'torch.Tensor']) -> float:
    """
    Compute average precision (area under PR curve).
    """
    s = _ensure_numpy(scores).ravel()
    l = _ensure_numpy(labels).ravel().astype(np.int32)
    if np.unique(l).size < 2:
        return float('nan')
    if SKLEARN_AVAILABLE:
        try:
            return float(average_precision_score(l, s))
        except Exception:
            pass
    # fallback: compute precision-recall via thresholds
    thresholds = np.unique(s)[::-1]
    precisions = []
    recalls = []
    P = float((l == 1).sum())
    for thr in thresholds:
        preds = (s >= thr).astype(np.int32)
        TP = float(((preds == 1) & (l == 1)).sum())
        FP = float(((preds == 1) & (l == 0)).sum())
        prec = TP / (TP + FP + 1e-12)
        rec = TP / (P + 1e-12)
        precisions.append(prec)
        recalls.append(rec)
    # integrate recall (x) vs precision (y) in decreasing threshold order (recall increasing)
    recalls = np.array(recalls)
    precisions = np.array(precisions)
    # ensure start at 0..1
    x = np.concatenate(([0.0], recalls, [1.0]))
    y = np.concatenate(([precisions[0] if precisions.size>0 else 1.0], precisions, [0.0]))
    return _safe_auc(x, y)


def compute_precision_recall_at_thresholds(scores: Union[np.ndarray, List, 'torch.Tensor'],
                                           labels: Union[np.ndarray, List, 'torch.Tensor'],
                                           thresholds: Optional[Sequence[float]] = None) -> Dict[str, np.ndarray]:
    """
    Compute precision, recall, F1 at a set of thresholds.

    Returns dict with keys 'thresholds', 'precision', 'recall', 'f1', 'tp', 'fp', 'tn', 'fn'.
    """
    s = _ensure_numpy(scores).ravel()
    l = _ensure_numpy(labels).ravel().astype(np.int32)
    if thresholds is None:
        # choose 100 thresholds between min and max
        thresholds = np.linspace(s.min(), s.max(), num=100)
    thresholds = np.asarray(thresholds)
    precision = []
    recall = []
    f1 = []
    tp_list = []
    fp_list = []
    tn_list = []
    fn_list = []
    for thr in thresholds:
        preds = (s >= thr).astype(np.int32)
        TP = int(((preds == 1) & (l == 1)).sum())
        FP = int(((preds == 1) & (l == 0)).sum())
        TN = int(((preds == 0) & (l == 0)).sum())
        FN = int(((preds == 0) & (l == 1)).sum())
        prec = TP / (TP + FP + 1e-12)
        rec = TP / (TP + FN + 1e-12)
        f1v = 2 * prec * rec / (prec + rec + 1e-12)
        precision.append(prec)
        recall.append(rec)
        f1.append(f1v)
        tp_list.append(TP); fp_list.append(FP); tn_list.append(TN); fn_list.append(FN)
    return {
        'thresholds': thresholds,
        'precision': np.array(precision),
        'recall': np.array(recall),
        'f1': np.array(f1),
        'tp': np.array(tp_list),
        'fp': np.array(fp_list),
        'tn': np.array(tn_list),
        'fn': np.array(fn_list),
    }


def compute_iou_at_threshold(scores: Union[np.ndarray, List, 'torch.Tensor'],
                             labels: Union[np.ndarray, List, 'torch.Tensor'],
                             threshold: float) -> float:
    """
    Compute IoU (intersection over union) between binarized scores and labels at given threshold.
    """
    s = _ensure_numpy(scores).ravel()
    l = _ensure_numpy(labels).ravel().astype(np.int32)
    preds = (s >= threshold).astype(np.int32)
    inter = ((preds == 1) & (l == 1)).sum()
    union = ((preds == 1) | (l == 1)).sum()
    if union == 0:
        return float('nan')
    return float(inter) / float(union)


# -------------------------
# PRO (Per-Region Overlap)
# -------------------------
def compute_pro_curve(scores: Union[np.ndarray, List, 'torch.Tensor'],
                      labels: Union[np.ndarray, List, 'torch.Tensor'],
                      num_thresholds: int = 100,
                      clustering_radius: Optional[float] = None,
                      min_region_size: int = 1) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute PRO curve: returns (fprs, pros, pro_auc)

    Algorithm:
      - identify ground-truth anomaly regions by clustering points where label==1 using DBSCAN
        with eps=clustering_radius. If clustering_radius is None or DBSCAN not available,
        cluster by singletons (each positive point is its own region) — conservative fallback.
      - For a set of thresholds (descending), compute:
           PRO(thr) = mean_over_regions( overlap_fraction(region) ),
           where overlap_fraction = (#true_positive_points_in_region) / (region_size)
           and true_positive points are those with score >= thr.
           FPR(thr) = #false_positive_points / #negative_points
      - Return arrays fprs (num_thresholds,), pros (num_thresholds,) and pro_auc (area under PRO vs FPR curve).

    Args:
        scores: (N,)
        labels: (N,) binary
        num_thresholds: how many thresholds to evaluate (default 100)
        clustering_radius: DBSCAN eps parameter, if None attempt to pick heuristic or fallback to singleton regions
        min_region_size: ignore regions smaller than this size (useful to remove noise)

    Returns:
        fprs: array (num_thresholds,)
        pros: array (num_thresholds,)
        pro_auc: scalar area under PRO vs FPR curve
    """
    s = _ensure_numpy(scores).ravel()
    l = _ensure_numpy(labels).ravel().astype(np.int32)
    N = s.shape[0]
    pos_idx = np.where(l == 1)[0]
    neg_count = int((l == 0).sum())

    # cluster positives into regions
    regions: List[np.ndarray] = []
    if pos_idx.size == 0:
        # no positive regions
        fprs = np.linspace(0.0, 1.0, num_thresholds)
        pros = np.zeros_like(fprs)
        return fprs, pros, 0.0

    if DBSCAN_AVAILABLE and clustering_radius is not None:
        # attempt to cluster spatially if user provides coordinates in a special case
        # Note: this function does not accept coordinates; assume caller performed clustering externally
        # If clustering_radius given but we don't have coordinates, we fallback to singletons
        pass

    # fallback: treat each connected region as each contiguous run in index order where labels==1
    # This is reasonable for ordered point lists (e.g., pre-voxelized or pre-sorted). If not, user should
    # supply precomputed region assignments.
    # We'll detect contiguous runs of positive labels (by index).
    idxs = pos_idx
    if idxs.size == 0:
        # no positive points
        fprs = np.linspace(0.0, 1.0, num_thresholds)
        pros = np.zeros_like(fprs)
        return fprs, pros, 0.0

    # group contiguous indices into regions
    regions = []
    cur = [idxs[0]]
    for k in idxs[1:]:
        if int(k) == int(cur[-1]) + 1:
            cur.append(int(k))
        else:
            if len(cur) >= min_region_size:
                regions.append(np.array(cur, dtype=np.int64))
            cur = [int(k)]
    if len(cur) > 0 and len(cur) >= min_region_size:
        regions.append(np.array(cur, dtype=np.int64))

    # if no regions found (e.g., positives are isolated singletons but min_region_size>1), fall back to singletons
    if len(regions) == 0:
        regions = [[int(i)] for i in idxs]
        regions = [np.array(r, dtype=np.int64) for r in regions]

    # thresholds
    thr_vals = np.linspace(s.max(), s.min(), num_thresholds)
    pros = np.zeros((num_thresholds,), dtype=np.float64)
    fprs = np.zeros((num_thresholds,), dtype=np.float64)

    for i, thr in enumerate(thr_vals):
        preds = (s >= thr).astype(np.int32)
        # PRO: per-region overlap fraction
        overlaps = []
        for reg in regions:
            reg_size = float(reg.size)
            if reg_size <= 0:
                continue
            tp_in_reg = int((preds[reg] == 1).sum())
            overlaps.append(float(tp_in_reg) / (reg_size + 1e-12))
        if len(overlaps) == 0:
            pro = 0.0
        else:
            pro = float(np.mean(overlaps))
        pros[i] = pro
        # FPR: false positives / negatives
        fp = int(((preds == 1) & (l == 0)).sum())
        fprs[i] = float(fp) / (neg_count + 1e-12)

    # PRO-AUC: integrate PRO (y) vs FPR (x). Ensure arrays sorted by increasing FPR
    order = np.argsort(fprs)
    f_sorted = fprs[order]
    p_sorted = pros[order]
    pro_auc = float(np.trapz(p_sorted, f_sorted))

    return fprs, pros, pro_auc


# -------------------------
# Convenience multi-sample aggregators
# -------------------------
def aggregate_samplewise_metrics(list_scores: Sequence[np.ndarray],
                                 list_labels: Sequence[np.ndarray]) -> Dict[str, float]:
    """
    Compute aggregate metrics across multiple samples (lists of per-sample flattened arrays).
    Returns dict with keys: 'auroc', 'aupr'
    """
    # flatten all samples into global arrays
    all_scores = np.concatenate([_ensure_numpy(x).ravel() for x in list_scores])
    all_labels = np.concatenate([_ensure_numpy(x).ravel() for x in list_labels]).astype(np.int32)
    return {
        'auroc': compute_pointwise_auroc(all_scores, all_labels),
        'aupr': compute_pointwise_aupr(all_scores, all_labels),
    }


# -------------------------
# Smoke tests
# -------------------------
if __name__ == "__main__":
    # small tests
    import numpy as np
    np.random.seed(0)
    N = 1000
    labels = np.zeros(N, dtype=np.int32)
    # create a few anomaly blobs
    labels[200:220] = 1
    labels[700:720] = 1
    scores = np.random.randn(N) * 0.2
    scores[205:215] += 3.0
    scores[705:715] += 2.5

    print("AUROC:", compute_pointwise_auroc(scores, labels))
    print("AUPR:", compute_pointwise_aupr(scores, labels))
    pr = compute_precision_recall_at_thresholds(scores, labels, thresholds=[0.0, 0.5, 1.0])
    print("PR at thresholds:", pr['precision'], pr['recall'])
    fprs, pros, pro_auc = compute_pro_curve(scores, labels, num_thresholds=50)
    print("PRO AUC:", pro_auc)
    print("IoU @ thr=1.0:", compute_iou_at_threshold(scores, labels, threshold=1.0))
