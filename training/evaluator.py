# src/training/evaluator.py
"""
Evaluator for the 3D anomaly detection pipeline.

Implements an Evaluator class that runs a model pipeline on a DataLoader (validation / test)
and computes per-point and per-cloud metrics (AUROC, AUPR, PRO-AUC, IoU at threshold, etc).

Expectations:
 - components dict must contain the same modules used by Trainer:
     - 'patch_extractor' (PatchExtractor)
     - 'pointnet' (PointNetEncoder)
     - optionally 'backbone' (PointMAEWrapper)
     - 'gsas' (GSAS)
     - 'adapter' (MambaAdapter)
     - 'discriminator' (AttentionDiscriminator)
 - dataloader yields batches from data.dataset.CollateFn producing:
     'points' (P,3), 'labels' (P,), 'batch_idx' (P,), 'offsets' (B+1,), 'metas' (optional)
 - This evaluator produces:
     - aggregated metrics dictionary
     - optional per-sample results (scores, labels) if requested
"""

from typing import Dict, Any, Optional, List, Tuple
import time
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models.reprojector import slots_to_patch_logits, patch_logits_to_point_logits, point_logits_to_cloud_score
from ..utils import metrics as metrics_lib

# simple progress bar
try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **k: x


class Evaluator:
    def __init__(
        self,
        components: Dict[str, nn.Module],
        device: Optional[torch.device] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            components: dict with required modules (patch_extractor, pointnet, gsas, adapter, discriminator, optional backbone)
            device: torch.device to run evaluation on
            cfg: optional config dict with options:
                - 'use_amp' (bool)
                - 'smoothing' : {'median': window, 'voxel': voxel_size} or None
                - 'save_predictions': bool
                - 'save_dir': path
        """
        self.components = components
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg = cfg or {}
        # move modules to device
        for k, m in self.components.items():
            if isinstance(m, nn.Module):
                m.to(self.device)
                m.eval()

        self.use_amp = bool(self.cfg.get('use_amp', True))
        self.save_predictions = bool(self.cfg.get('save_predictions', False))
        self.save_dir = self.cfg.get('save_dir', './predictions')
        if self.save_predictions:
            os.makedirs(self.save_dir, exist_ok=True)

    def evaluate(self, dataloader: DataLoader, return_details: bool = False) -> Dict[str, Any]:
        """
        Run evaluation over dataloader and compute metrics.

        Args:
            dataloader: DataLoader yielding batches as described above
            return_details: if True, return per-sample (scores, labels) in the returned dict

        Returns:
            result: dict with keys:
                - 'auroc', 'aupr', 'pro_auc' (if PRO computed), 'num_points', 'num_clouds', ...
                - if return_details: 'per_sample' -> list of dicts with 'scores' (N,), 'labels' (N,), 'cloud_score'
        """
        # required components
        patch_extractor = self.components.get('patch_extractor')
        pointnet = self.components.get('pointnet')
        gsas = self.components.get('gsas')
        adapter = self.components.get('adapter')
        disc = self.components.get('discriminator')
        backbone = self.components.get('backbone', None)

        assert patch_extractor and pointnet and gsas and adapter and disc, "Evaluator requires patch_extractor, pointnet, gsas, adapter and discriminator in components."

        all_point_scores = []
        all_point_labels = []
        per_sample_results = []

        start_time = time.time()
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating", disable=not self.cfg.get('verbose', True)):
                points = batch['points'].to(self.device)       # (P, 3)
                labels = batch['labels'].to(self.device)       # (P,)
                batch_idx = batch['batch_idx'].to(self.device) # (P,)
                offsets = batch['offsets'].to(self.device)     # (B+1,)
                metas = batch.get('metas', None)
                B = int(offsets.shape[0] - 1)

                # 1) extract patches
                patch_out = patch_extractor(points, batch_idx=batch_idx, offsets=offsets, return_patch_points=True)
                patch_points = patch_out['patch_points']    # (B, M, K, C)
                patch_centers = patch_out['centers']        # (B, M, 3)
                patch_indices = patch_out['indices']        # (B, M, K) global indices into concatenated points

                # 2) encode patches
                tokens = pointnet(patch_points)  # (B, M, D)
                if backbone is not None:
                    tokens_list = backbone(tokens)
                    tokens_for_gsas = tokens_list[-1] if isinstance(tokens_list, (list, tuple)) else tokens_list
                else:
                    tokens_for_gsas = tokens
                tokens_for_gsas = tokens_for_gsas.to(self.device)

                # 3) GSAS -> ordered slots
                T_ord, P, slot_coords, _ = gsas(tokens_for_gsas, patch_centers, compute_regularizers=False)

                # 4) Adapter
                adapted = adapter(T_ord)

                # 5) Discriminator -> slot logits (no corruption during evaluation)
                slot_logits = disc(adapted, slot_coords=slot_coords)  # (B, S)

                # 6) Map slot logits -> patch logits -> per-point logits per sample
                patch_logits = slots_to_patch_logits(P, slot_logits)  # (B, M)

                # For each sample in batch convert patch indices to per-sample local indices and scatter to points
                for b in range(B):
                    s = int(offsets[b].item())
                    e = int(offsets[b + 1].item())
                    n_points = e - s
                    # obtain per-sample labels
                    lbls = labels[s:e].detach().cpu().numpy().astype(np.int32)

                    # patch logits for this sample
                    patch_logits_b = patch_logits[b].detach().cpu()  # (M,)

                    # patch_indices[b] are global indices (into concatenated points). Convert to local by subtracting s.
                    patch_idxs_global = patch_indices[b].detach().cpu()  # (M, K)
                    patch_idxs_local = patch_idxs_global - s
                    # sanitize indices (clamp)
                    patch_idxs_local = patch_idxs_local.clamp(min=0, max=max(0, n_points - 1))

                    # compute per-point logits using reprojector helper for this single sample
                    # patch_logits_to_point_logits accepts (T,) or (1,T) with patch_indices (T,K)
                    point_logits_b = patch_logits_to_point_logits(patch_logits_b, patch_idxs_local, num_points=n_points, reduction='max')
                    # result shape (1, n_points) or (n_points,) depending on implementation; ensure 1D array
                    if isinstance(point_logits_b, torch.Tensor):
                        if point_logits_b.ndim == 2 and point_logits_b.shape[0] == 1:
                            point_logits_b = point_logits_b.squeeze(0)
                        point_scores = point_logits_b.detach().cpu().numpy().ravel()
                    else:
                        # safety: convert to numpy
                        point_scores = np.asarray(point_logits_b).ravel()

                    # fallback when a sample has zero points
                    if point_scores.size == 0:
                        continue

                    all_point_scores.append(point_scores)
                    all_point_labels.append(lbls)

                    cloud_score = float(point_scores.max())
                    per_sample_results.append({
                        'scores': point_scores,
                        'labels': lbls,
                        'cloud_score': cloud_score,
                        'meta': metas[b] if metas is not None and len(metas) > b else None
                    })

                    # optional: save per-sample predictions to disk
                    if self.save_predictions:
                        sample_id = per_sample_results[-1]['meta'] if per_sample_results[-1]['meta'] is not None else f"batch_{b}"
                        fname = os.path.join(self.save_dir, f"{sample_id}_pred.npz")
                        np.savez_compressed(fname, scores=point_scores, labels=lbls)

        # flatten arrays for metrics
        if len(all_point_scores) == 0:
            return {}

        flat_scores = np.concatenate([np.asarray(x).ravel() for x in all_point_scores])
        flat_labels = np.concatenate([np.asarray(x).ravel() for x in all_point_labels]).astype(np.int32)

        # compute metrics
        auroc = metrics_lib.compute_pointwise_auroc(flat_scores, flat_labels)
        aupr = metrics_lib.compute_pointwise_aupr(flat_scores, flat_labels)
        # PRO curve and AUC (uses defaults; note PRO here uses contiguous-index grouping fallback)
        fprs, pros, pro_auc = metrics_lib.compute_pro_curve(flat_scores, flat_labels, num_thresholds=100)

        # IoU at threshold chosen as 95th percentile of scores (example)
        thr = float(np.percentile(flat_scores, 95.0))
        iou95 = metrics_lib.compute_iou_at_threshold(flat_scores, flat_labels, threshold=thr)

        elapsed = time.time() - start_time
        results = {
            'num_clouds': len(per_sample_results),
            'num_points': int(flat_labels.size),
            'auroc': auroc,
            'aupr': aupr,
            'pro_auc': pro_auc,
            'iou95': iou95,
            'eval_time_s': elapsed,
        }

        if return_details:
            results['per_sample'] = per_sample_results
            results['fprs'] = fprs
            results['pros'] = pros
            results['threshold95'] = thr

        return results


# -------------------------
# Minimal smoke test
# -------------------------
if __name__ == "__main__":
    # Create fake components that mimic the expected API for a quick sanity check.
    class DummyPatchExtractor:
        def __call__(self, points, batch_idx=None, offsets=None, return_patch_points=True):
            # assume B=1, produce 8 patches of 16 points each
            device = points.device
            B = 1
            M = 8
            K = 16
            C = 3
            pts = torch.randn(B, M, K, C, device=device)
            centers = pts[..., :3].mean(dim=2)
            # synthetic global indices: 0..N-1
            indices = torch.arange(M*K, device=device).view(1, M, K)
            return {'patch_points': pts, 'centers': centers, 'indices': indices}

    class DummyPointNet(nn.Module):
        def forward(self, x):
            B, M, K, C = x.shape
            return torch.randn(B, M, 64, device=x.device)

    class DummyGSAS(nn.Module):
        def __call__(self, tokens, centers, compute_regularizers=False):
            B, M, D = tokens.shape
            S = 16
            T_ord = torch.randn(B, S, D, device=tokens.device)
            P = torch.rand(B, M, S, device=tokens.device)
            P = P / (P.sum(dim=2, keepdim=True) + 1e-12)
            slot_coords = torch.randn(B, S, 3, device=tokens.device)
            return T_ord, P, slot_coords, None

    class DummyAdapter(nn.Module):
        def forward(self, x):
            return x  # identity

    class DummyDisc(nn.Module):
        def forward(self, slots, slot_coords=None):
            B, S, D = slots.shape
            return torch.randn(B, S, device=slots.device)

    # create components
    components = {
        'patch_extractor': DummyPatchExtractor(),
        'pointnet': DummyPointNet(),
        'backbone': None,
        'gsas': DummyGSAS(),
        'adapter': DummyAdapter(),
        'discriminator': DummyDisc(),
    }

    # fake dataset / dataloader
    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self): return 2
        def __getitem__(self, idx):
            # return concatenated-sample style; here each sample has 128 points
            N = 128
            pts = torch.randn(N, 3)
            labels = torch.zeros(N, dtype=torch.long)
            # for idx==1 create anomaly labels
            if idx == 1:
                labels[10:20] = 1
            batch_idx = torch.zeros(N, dtype=torch.long)
            offsets = torch.tensor([0, N], dtype=torch.long)
            return {'points': pts, 'labels': labels, 'batch_idx': batch_idx, 'offsets': offsets, 'metas': f"sample_{idx}"}

    # create dataloader that yields batches formatted like our pipeline (concatenate samples)
    def collate_fn(samples):
        # samples is list of dicts for each sample (here we only test single-sample batches)
        pts = []
        lbl = []
        batch_idx = []
        offsets = [0]
        for i, s in enumerate(samples):
            n = s['points'].shape[0]
            pts.append(s['points'])
            lbl.append(s['labels'])
            batch_idx.append(torch.full((n,), i, dtype=torch.long))
            offsets.append(offsets[-1] + n)
        return {
            'points': torch.cat(pts, dim=0),
            'labels': torch.cat(lbl, dim=0),
            'batch_idx': torch.cat(batch_idx, dim=0),
            'offsets': torch.tensor(offsets, dtype=torch.long),
            'metas': [s.get('metas', None) for s in samples]
        }

    ds = DummyDataset()
    dl = DataLoader(ds, batch_size=1, collate_fn=collate_fn)

    evalr = Evaluator(components, device=torch.device("cpu"), cfg={'verbose': True})
    res = evalr.evaluate(dl, return_details=True)
    print("Evaluator smoke test results:", res)
