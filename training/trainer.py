# src/training/trainer.py
"""
Training utilities for the 3D anomaly detection pipeline.

Provides:
 - Trainer: orchestrates training/validation loops, loss composition, optimizer steps,
            mixed-precision, checkpointing hooks, and basic logging.

Expectations:
 - The user will pass a dict `components` containing instantiated modules required by the pipeline.
   Minimal expected keys (examples):
     {
       "backbone": PointMAEWrapper or similar (optional if you feed precomputed tokens),
       "patch_extractor": PatchExtractor,
       "pointnet": PointNetEncoder,
       "gsas": GSAS,
       "adapter": MambaAdapter,
       "anomaly_generator": AnomalyGenerator,
       "discriminator": AttentionDiscriminator,
       "reprojector": functions from reprojector module (optional),
     }
 - `dataloader` yields the output of CollateFn from data.dataset: dict with keys
     'points' (Tensor[P,3]), 'labels' (Tensor[P]), 'batch_idx' (Tensor[P]), 'offsets' (Tensor[B+1]), 'metas'
 - Trainer handles converting concatenated points to per-sample patches via PatchExtractor.

Notes:
 - Trainer tries to be robust and readable rather than ultra-optimized.
 - It uses AMP (torch.cuda.amp) if enabled via config.
"""

from typing import Dict, Any, Optional, Tuple
import time
import os
import math

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# local reprojector utils
from ..models.reprojector import slots_to_patch_logits, patch_logits_to_point_logits, point_logits_to_cloud_score, softP_to_hard_assignment

# simple progress bar
try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **k: x


class Trainer:
    def __init__(
        self,
        components: Dict[str, nn.Module],
        optimizer: torch.optim.Optimizer,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        cfg: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            components: dict of model components (see module docstring). Keys used below:
                - 'pointnet' (PointNetEncoder) : patch encoder
                - 'backbone' (PointMAEWrapper) : optional pretrained backbone (can be frozen)
                - 'patch_extractor' (PatchExtractor)
                - 'gsas' (GSAS)
                - 'adapter' (MambaAdapter)
                - 'anomaly_generator' (AnomalyGenerator)
                - 'discriminator' (AttentionDiscriminator)
                - optionally other helper functions/modules
            optimizer: torch optimizer controlling trainable params across components
            device: compute device
            cfg: config dict overrides; expected keys documented below (defaults provided)
        """
        self.components = components
        self.optimizer = optimizer
        self.device = device

        # defaults
        default_cfg = {
            'num_points_per_patch': None,   # not used directly here
            'p_corrupt': 0.05,
            'bce_pos_weight': None,         # if None use generator.positive_class_weight()
            'lr_scheduler': None,
            'clip_grad': 1.0,
            'epochs': 100,
            'log_interval': 50,
            'use_amp': True,
            'sinkhorn_reg_weight': 1.0,
            'entropy_reg_weight': getattr(components.get('gsas'), 'entropy_reg_weight', 1e-2),
            'locality_reg_weight': getattr(components.get('gsas'), 'locality_reg_weight', 1e-1),
            'save_dir': './checkpoints',
            'save_every': 1,
            'verbose': True,
            'batches_accum': 1,  # gradient accumulation steps
        }
        self.cfg = default_cfg if cfg is None else {**default_cfg, **cfg}

        # move modules to device; keep track of train/eval status
        for name, m in self.components.items():
            if isinstance(m, nn.Module):
                m.to(self.device)

        # AMP scaler
        self.use_amp = bool(self.cfg.get('use_amp', True))
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        # loss functions
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')  # we'll weight per-sample
        # if positive weight is provided in cfg, use it for BCE pos weight heuristic
        if self.cfg.get('bce_pos_weight') is not None:
            pw = float(self.cfg['bce_pos_weight'])
            self.bce_loss_pos = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=self.device))
        else:
            self.bce_loss_pos = None

        # prepare save dir
        os.makedirs(self.cfg['save_dir'], exist_ok=True)

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns dict of aggregated metrics.
        """
        start_time = time.time()
        # set modules to train mode
        for name, m in self.components.items():
            if isinstance(m, nn.Module):
                m.train()

        # convenience locals
        patch_extractor: nn.Module = self.components.get('patch_extractor')
        pointnet: nn.Module = self.components.get('pointnet')
        backbone: Optional[nn.Module] = self.components.get('backbone')
        gsas: nn.Module = self.components['gsas']
        adapter: nn.Module = self.components['adapter']
        gen: nn.Module = self.components['anomaly_generator']
        disc: nn.Module = self.components['discriminator']

        assert patch_extractor is not None and pointnet is not None and gsas is not None and adapter is not None and gen is not None and disc is not None, \
            "Trainer requires patch_extractor, pointnet, gsas, adapter, anomaly_generator and discriminator in components."

        device = self.device
        total_loss = 0.0
        total_bce = 0.0
        total_entropy = 0.0
        total_locality = 0.0
        total_samples = 0

        self.optimizer.zero_grad()
        accum = self.cfg.get('batches_accum', 1)
        step = 0

        for batch_i, batch in enumerate(tqdm(dataloader, desc=f"Train epoch {epoch}", disable=not self.cfg['verbose'])):
            # batch contains concatenated points: 'points' (P,3), 'batch_idx' (P,), 'offsets' (B+1,), 'labels' (P,)
            points = batch['points'].to(device)          # (P, 3)
            labels = batch['labels'].to(device)          # (P,)
            batch_idx = batch['batch_idx'].to(device)
            offsets = batch['offsets'].to(device)
            metas = batch.get('metas', None)
            B = offsets.shape[0] - 1

            with torch.cuda.amp.autocast(enabled=self.use_amp):
                # 1) extract patches per sample -> patch_points (B, M, K, C), centers (B, M, 3), indices (B, M, K_global)
                patch_out = patch_extractor(points, batch_idx=batch_idx, offsets=offsets, return_patch_points=True)
                patch_points = patch_out['patch_points']    # (B, M, K, C)
                patch_centers = patch_out['centers']        # (B, M, 3)
                patch_indices = patch_out['indices']        # (B, M, K) global indices into concatenated points

                Bp, M, K, C = patch_points.shape

                # 2) encode each patch via PointNet -> patch tokens (B, M, D)
                tokens = pointnet(patch_points)  # may return (B,M,D)
                # ensure tokens shape
                if tokens.ndim == 2:
                    tokens = tokens.unsqueeze(0)
                # optional backbone: some pipelines feed tokens into pretrained transformer to get richer tokens
                if backbone is not None:
                    # backbone expects (B, M, D_in)
                    tokens_list = backbone(tokens)  # list of layer outputs or single tensor
                    # choose last output as tokens for GSAS; if list pick last
                    if isinstance(tokens_list, (list, tuple)):
                        tokens_for_gsas = tokens_list[-1]
                    else:
                        tokens_for_gsas = tokens_list
                else:
                    tokens_for_gsas = tokens  # (B, M, D)

                # ensure tokens_for_gsas dtype & device
                tokens_for_gsas = tokens_for_gsas.to(device)

                # 3) GSAS: compute ordered slots T_ord (B, S, D), soft assignment P (B, M, S), slot_coords (B, S, 3)
                T_ord, P, slot_coords, regs = gsas(tokens_for_gsas, patch_centers, compute_regularizers=True)

                # 4) Adapter: produce adapted slots (B, S, D)
                adapted = adapter(T_ord)

                # 5) Anomaly generator (training only): corrupt a sparse subset of slots -> corrupted_slots, mask
                corrupted_slots, mask_slots, noise = gen(adapted, slot_coords=slot_coords, training=True)

                # 6) Discriminator: compute per-slot logits on corrupted slots
                slot_logits = disc(corrupted_slots, slot_coords=slot_coords)  # (B, S)

                # 7) Map slot logits -> patch logits -> point logits
                patch_logits = slots_to_patch_logits(P, slot_logits)  # (B, M)
                # Map per-patch logits to per-point logits (we need num points per sample)
                # patch_indices are global indices into concatenated points; we need per-sample local indexing.
                # We'll build per-sample point counts and convert indices to local if necessary.
                # Simpler: we compute per-sample point_logits by handling per-sample patch_indices slices.
                point_logits_list = []
                cloud_scores_list = []
                b_losses = []

                # compute BCE target per-slot (mask_slots)
                # mask_slots: BoolTensor (B, S) indicating which slots were corrupted
                mask_slots_float = mask_slots.to(dtype=torch.float32)

                # Slot-level BCE loss: discriminator produces slot_logits; we compute BCE against mask_slots
                bce_per_slot = self.bce_loss(slot_logits, mask_slots_float)
                # bce_per_slot shape (B, S). Weight positive class if provided by generator
                if self.bce_loss_pos is None:
                    pos_weight = gen.positive_class_weight()
                    # manual weighting: multiply loss for positive examples by pos_weight
                    weights = torch.ones_like(bce_per_slot)
                    weights = weights + (pos_weight - 1.0) * mask_slots_float
                    bce_weighted = (bce_per_slot * weights).mean()
                else:
                    bce_weighted = self.bce_loss_pos(slot_logits, mask_slots_float)

                # Regularizers from GSAS
                entropy_reg = regs['entropy'].mean() if regs is not None and 'entropy' in regs else torch.tensor(0.0, device=device)
                locality_reg = regs['locality'].mean() if regs is not None and 'locality' in regs else torch.tensor(0.0, device=device)

                # Total loss
                loss = bce_weighted + entropy_reg + locality_reg

            # backward & optimizer step (with accumulation)
            self.scaler.scale(loss / accum).backward()

            if ((batch_i + 1) % accum) == 0:
                # gradient clipping
                if self.cfg.get('clip_grad', 0.0) > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self._trainable_parameters(), max_norm=self.cfg['clip_grad'])
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                step += 1

            # accumulate metrics
            batch_size = B
            total_loss += float(loss.detach().cpu().item()) * batch_size
            total_bce += float(bce_weighted.detach().cpu().item()) * batch_size
            total_entropy += float(entropy_reg.detach().cpu().item()) * batch_size
            total_locality += float(locality_reg.detach().cpu().item()) * batch_size
            total_samples += batch_size

            if self.cfg['verbose'] and ((batch_i + 1) % self.cfg['log_interval'] == 0):
                avg_loss = total_loss / max(1, total_samples)
                print(f"[Epoch {epoch}] Batch {batch_i+1}/{len(dataloader)} AvgLoss={avg_loss:.4f}")

        # end epoch
        elapsed = time.time() - start_time
        metrics = {
            'epoch': epoch,
            'loss': total_loss / max(1, total_samples),
            'bce': total_bce / max(1, total_samples),
            'entropy_reg': total_entropy / max(1, total_samples),
            'locality_reg': total_locality / max(1, total_samples),
            'time': elapsed,
            'steps': step,
        }
        return metrics

    def validate(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Validation loop: no anomaly generator corruption (inference behavior), compute cloud-level scores and simple AUROC if labels provided.

        Returns dict of aggregated metrics (average loss, AUROC if computable, time).
        """
        # set modules to eval
        for name, m in self.components.items():
            if isinstance(m, nn.Module):
                m.eval()

        patch_extractor: nn.Module = self.components['patch_extractor']
        pointnet: nn.Module = self.components['pointnet']
        backbone: Optional[nn.Module] = self.components.get('backbone')
        gsas: nn.Module = self.components['gsas']
        adapter: nn.Module = self.components['adapter']
        gen: nn.Module = self.components['anomaly_generator']  # used to get pos weight only
        disc: nn.Module = self.components['discriminator']

        device = self.device
        all_cloud_scores = []
        all_cloud_labels = []

        start_time = time.time()

        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Validate epoch {epoch}", disable=not self.cfg['verbose']):
                points = batch['points'].to(device)
                labels = batch['labels'].to(device)
                batch_idx = batch['batch_idx'].to(device)
                offsets = batch['offsets'].to(device)
                metas = batch.get('metas', None)
                B = offsets.shape[0] - 1

                # patches
                patch_out = patch_extractor(points, batch_idx=batch_idx, offsets=offsets, return_patch_points=True)
                patch_points = patch_out['patch_points']    # (B, M, K, C)
                patch_centers = patch_out['centers']        # (B, M, 3)
                patch_indices = patch_out['indices']        # (B, M, K)

                # encode
                tokens = pointnet(patch_points)
                if backbone is not None:
                    tokens_list = backbone(tokens)
                    tokens_for_gsas = tokens_list[-1] if isinstance(tokens_list, (list, tuple)) else tokens_list
                else:
                    tokens_for_gsas = tokens

                # GSAS -> ordered slots
                T_ord, P, slot_coords, regs = gsas(tokens_for_gsas, patch_centers, compute_regularizers=False)

                # Adapter
                adapted = adapter(T_ord)

                # Inference: do not corrupt; pass adapted slots directly to discriminator
                slot_logits = disc(adapted, slot_coords=slot_coords)  # (B, S)

                # Map to patch -> point
                patch_logits = slots_to_patch_logits(P, slot_logits)  # (B, M)
                # Map patch_logits to per-point logits (we will compute per-sample)
                # For cloud score, simplest: cloud_score = max over slots (or points)
                cloud_scores = slot_logits.max(dim=1).values  # (B,) choose max slot score as cloud-level score
                all_cloud_scores.append(cloud_scores.detach().cpu())
                # heuristically, if dataset labels indicate any anomaly per point, compute cloud label as any(label>0) per-sample
                # labels: concatenated per-point; offsets provide per-sample slices
                cloud_labels = []
                for b in range(B):
                    s = offsets[b].item()
                    e = offsets[b + 1].item()
                    lbls = labels[s:e]
                    cloud_label = (lbls > 0).any().item()
                    cloud_labels.append(int(cloud_label))
                all_cloud_labels.append(torch.tensor(cloud_labels, dtype=torch.int32))

        # aggregate
        if len(all_cloud_scores) == 0:
            return {}
        scores = torch.cat(all_cloud_scores, dim=0).numpy()
        labs = torch.cat(all_cloud_labels, dim=0).numpy()

        # compute simple AUROC using sklearn if available; else return basic stats
        try:
            from sklearn.metrics import roc_auc_score
            if len(np.unique(labs)) > 1:
                auc = float(roc_auc_score(labs, scores))
            else:
                auc = float('nan')
        except Exception:
            auc = float('nan')

        elapsed = time.time() - start_time
        metrics = {
            'epoch': epoch,
            'val_clouds': len(scores),
            'auc': auc,
            'time': elapsed,
        }
        return metrics

    def save_checkpoint(self, path: Optional[str] = None, epoch: Optional[int] = None, extra: Optional[Dict[str, Any]] = None):
        """
        Save checkpoint containing model weights, optimizer state, amp scaler, and optionally config.
        """
        if path is None:
            if epoch is None:
                fname = f"checkpoint_latest.pt"
            else:
                fname = f"checkpoint_epoch_{epoch}.pt"
            path = os.path.join(self.cfg['save_dir'], fname)

        payload = {
            'optimizer': self.optimizer.state_dict(),
            'scaler': self.scaler.state_dict() if self.scaler is not None else None,
            'cfg': self.cfg,
            'epoch': epoch,
        }
        # add models
        for name, m in self.components.items():
            if isinstance(m, nn.Module):
                payload[f'model_{name}'] = m.state_dict()

        if extra is not None:
            payload['extra'] = extra

        torch.save(payload, path)
        if self.cfg['verbose']:
            print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str, map_location: Optional[str] = None):
        """
        Load a previously-saved checkpoint. Loads model weights into each component if keys present,
        restores optimizer & scaler if available, and returns checkpoint dict.
        """
        ckpt = torch.load(path, map_location=map_location or self.device)
        for name, m in self.components.items():
            key = f'model_{name}'
            if isinstance(m, nn.Module) and key in ckpt:
                try:
                    m.load_state_dict(ckpt[key], strict=False)
                    if self.cfg['verbose']:
                        print(f"Loaded weights for component: {name}")
                except Exception as e:
                    print(f"Warning: could not fully load {name}: {e}")

        if 'optimizer' in ckpt and self.optimizer is not None:
            try:
                self.optimizer.load_state_dict(ckpt['optimizer'])
                if self.cfg['verbose']:
                    print("Optimizer state loaded.")
            except Exception as e:
                print("Warning: could not load optimizer state:", e)

        if 'scaler' in ckpt and self.scaler is not None and ckpt['scaler'] is not None:
            try:
                self.scaler.load_state_dict(ckpt['scaler'])
            except Exception:
                pass

        return ckpt

    def _trainable_parameters(self):
        """
        Helper that returns all parameters in components that require gradients.
        """
        params = []
        for m in self.components.values():
            if isinstance(m, nn.Module):
                for p in m.parameters():
                    if p.requires_grad:
                        params.append(p)
        return params


# -------------------------
# Minimal example usage
# -------------------------
if __name__ == "__main__":
    # This minimal example demonstrates how to instantiate the Trainer with dummy components.
    import torch
    from torch.utils.data import DataLoader

    # dummy modules to satisfy interface (very small)
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, *args, **kwargs):
            return args[0]

    # Build a fake components dict with the expected keys (these dummy modules won't do real work)
    components = {
        'patch_extractor': Dummy(),    # must implement call signature used above in real code
        'pointnet': Dummy(),
        'backbone': None,
        'gsas': Dummy(),
        'adapter': Dummy(),
        'anomaly_generator': Dummy(),
        'discriminator': Dummy(),
    }

    # Create a no-op optimizer (for shape checking)
    model_params = []  # empty -> but optimizer requires params; create a small parameter
    tiny_param = nn.Parameter(torch.zeros(1))
    model_params.append(tiny_param)
    optimizer = optim.AdamW(model_params, lr=1e-4)

    # instantiate trainer
    trainer = Trainer(components, optimizer, device=torch.device("cpu"))
    print("Trainer constructed (dummy). Replace components with real modules before training.")
