# train.py
"""
Top-level training script for the 3D anomaly detection repository.

This script:
 - loads configuration (YAML/JSON) or uses default config
 - constructs dataset + dataloader
 - builds model components (patch extractor, pointnet, gsas, adapter, generator, discriminator)
 - builds optimizer and Trainer object
 - runs training loop with periodic validation + checkpointing

Usage:
    python train.py --config configs/exp.yaml
    python train.py --epochs 100 --batch-size 8

Notes:
 - This script tries to import modules using both package-style and direct relative imports
   so it should work when run from repository root or from the `src/` folder.
 - Many classes are configurable; we use sensible defaults and allow overrides from config.
"""

import os
import argparse
import time
from typing import Optional, Dict, Any

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# flexible imports (works when running from repo root or src/)
try:
    from src.utils.config import Config, set_random_seed
    from src.data.dataset import PointCloudDataset, CollateFn
    from src.models.patch import PatchExtractor
    from src.models.backbone import PointNetEncoder, PointMAEWrapper
    from src.models.gsas.gsas import GSAS
    from src.adapter.mamba_adapter import MambaAdapter
    from src.anomaly.generator import AnomalyGenerator
    from src.disc.discriminator import AttentionDiscriminator
    from src.training.trainer import Trainer
    from src.training.checkpoint import CheckpointManager
except Exception:
    # fallback to module paths when running from inside src/
    from utils.config import Config, set_random_seed  # type: ignore
    from data.dataset import PointCloudDataset, CollateFn  # type: ignore
    from models.patch import PatchExtractor  # type: ignore
    from models.backbone import PointNetEncoder, PointMAEWrapper  # type: ignore
    from models.gsas.gsas import GSAS  # type: ignore
    from adapter.mamba_adapter import MambaAdapter  # type: ignore
    from anomaly.generator import AnomalyGenerator  # type: ignore
    from disc.discriminator import AttentionDiscriminator  # type: ignore
    from training.trainer import Trainer  # type: ignore
    from training.checkpoint import CheckpointManager  # type: ignore


def build_components(cfg: Config, device: torch.device) -> Dict[str, torch.nn.Module]:
    """
    Construct model components from configuration.

    Returns dict expected by Trainer/Evaluator:
      patch_extractor, pointnet, backbone (optional), gsas, adapter, anomaly_generator, discriminator
    """
    model_cfg = cfg.get_by_key("model", {})
    # PatchExtractor
    pe_cfg = cfg.get_by_key("data.patch_extractor", default={})
    # fallback values
    num_patches = int(cfg.get_by_key("data.num_patches", 512))
    patch_size = int(cfg.get_by_key("data.patch_size", 256))
    patch_extractor = PatchExtractor(M=num_patches, K=patch_size, method=pe_cfg.get("method", "fps"),
                                     deterministic=pe_cfg.get("deterministic", False))

    # PointNet encoder (patch -> token)
    pn_cfg = cfg.get_by_key("model.pointnet", {})
    pn_in_ch = pn_cfg.get("in_ch", 3)
    pn_out_dim = pn_cfg.get("out_dim", 256)
    try:
        pointnet = PointNetEncoder(in_channels=pn_in_ch, out_dim=pn_out_dim)
    except TypeError:
        # fallback for alternate signature
        pointnet = PointNetEncoder(out_dim=pn_out_dim)

    # optional backbone (PointMAE or transformer wrapper) - may be None
    backbone_cfg = cfg.get_by_key("model.backbone", {})
    backbone = None
    if backbone_cfg and backbone_cfg.get("type", "").lower() in ("point_mae", "mae", "pointmae"):
        # instantiate wrapper if available
        try:
            backbone = PointMAEWrapper(embed_dim=backbone_cfg.get("embed_dim", 768))
        except Exception:
            backbone = None

    # GSAS
    gsas_cfg = cfg.get_by_key("model.gsas", {})
    gsas = GSAS(
        token_dim=gsas_cfg.get("token_dim", pn_out_dim),
        d_a=gsas_cfg.get("d_a", 128),
        num_slots=gsas_cfg.get("num_slots", 1024),
        k_local=gsas_cfg.get("k_local", 16),
        sinkhorn_iters=gsas_cfg.get("sinkhorn_iters", 8),
        tau=gsas_cfg.get("tau", 0.2),
        entropy_reg_weight=gsas_cfg.get("entropy_reg_weight", 1e-2),
        locality_reg_weight=gsas_cfg.get("locality_reg_weight", 1e-1),
    )

    # Adapter
    adapter_cfg = cfg.get_by_key("model.adapter", {})
    adapter = MambaAdapter(
        input_dim=gsas_cfg.get("token_dim", pn_out_dim),
        state_dim=adapter_cfg.get("state_dim", 256),
        gated=adapter_cfg.get("gated", True),
        use_layernorm=adapter_cfg.get("use_layernorm", True),
        max_spectral=adapter_cfg.get("max_spectral", 0.95),
    )

    # Anomaly generator
    gen_cfg = cfg.get_by_key("model.anomaly_generator", {})
    anomaly_generator = AnomalyGenerator(
        p_corrupt=gen_cfg.get("p_corrupt", 0.05),
        sigma_noise=gen_cfg.get("sigma_noise", 0.05),
        rho_init=gen_cfg.get("rho_init", 0.05),
        mode=gen_cfg.get("mode", "sparse_gaussian"),
        structured_prob=gen_cfg.get("structured_prob", 0.0),
        max_sphere_radius=gen_cfg.get("max_sphere_radius", 0.2),
        mix_ratio=gen_cfg.get("mix_ratio", 0.5),
    )

    # Discriminator
    disc_cfg = cfg.get_by_key("model.discriminator", {})
    disc = AttentionDiscriminator(
        dim=disc_cfg.get("dim", gsas_cfg.get("token_dim", pn_out_dim)),
        heads=disc_cfg.get("heads", 8),
        depth=disc_cfg.get("depth", 2),
        mlp_hidden=disc_cfg.get("mlp_hidden", None),
        dropout=disc_cfg.get("dropout", 0.1),
        use_pos=disc_cfg.get("use_pos", True),
        coord_dim=disc_cfg.get("coord_dim", 3),
    )

    # Move modules to device and return
    components = {
        "patch_extractor": patch_extractor,
        "pointnet": pointnet,
        "backbone": backbone,
        "gsas": gsas,
        "adapter": adapter,
        "anomaly_generator": anomaly_generator,
        "discriminator": disc,
    }
    for k, m in components.items():
        if isinstance(m, torch.nn.Module):
            m.to(device)
    return components


def build_dataloader(cfg: Config, split: str = "train") -> DataLoader:
    """
    Construct dataset and dataloader. Expects PointCloudDataset and CollateFn to be implemented
    in data.dataset. See config keys under 'data' for dataset parameters.
    """
    data_cfg = cfg.get_by_key("data", {})
    dataset_name = data_cfg.get("dataset", None)
    root = data_cfg.get("root", "./data")
    num_points = int(data_cfg.get("num_points", 30000))
    batch_size = int(cfg.get_by_key("training.batch_size", 8))
    num_workers = int(cfg.get_by_key("training.num_workers", 4))

    # instantiate dataset
    try:
        ds = PointCloudDataset(root=root, split=split, dataset_name=dataset_name, num_points=num_points, cfg=data_cfg)
    except TypeError:
        # fallback for different constructor signatures
        ds = PointCloudDataset(root=root, split=split, num_points=num_points)

    # collate function - try to import CollateFn or fallback to dataset.collate
    try:
        collate_fn = CollateFn()  # class-based
    except Exception:
        # try attribute on dataset
        collate_fn = getattr(ds, "collate_fn", None)
        if collate_fn is None:
            # last resort: simple concatenation collate that returns single-sample dicts wrapped as batch
            def collate_fn(samples):
                # assume each sample is dict-like with keys points, labels
                pts = []
                lbls = []
                batch_idx = []
                offsets = [0]
                metas = []
                for i, s in enumerate(samples):
                    n = s["points"].shape[0]
                    pts.append(s["points"])
                    lbls.append(s["labels"])
                    batch_idx.append(torch.full((n,), i, dtype=torch.long))
                    offsets.append(offsets[-1] + n)
                    metas.append(s.get("meta", None))
                return {
                    "points": torch.cat(pts, dim=0),
                    "labels": torch.cat(lbls, dim=0),
                    "batch_idx": torch.cat(batch_idx, dim=0),
                    "offsets": torch.tensor(offsets, dtype=torch.long),
                    "metas": metas,
                }

    loader = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=num_workers,
                        collate_fn=collate_fn, drop_last=False, pin_memory=True)
    return loader


def main(argv: Optional[list] = None):
    parser = argparse.ArgumentParser(description="Train 3D anomaly detection pipeline")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML/JSON")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save checkpoints/logs")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda:0, etc.)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (overrides config)")
    parser.add_argument("--num-workers", type=int, default=None, help="Override dataloader num_workers")
    args = parser.parse_args(argv)

    # load config
    if args.config:
        cfg = Config.load_any(args.config)
    else:
        cfg = Config.default()

    # apply CLI overrides
    if args.epochs is not None:
        cfg.set_by_key("training.epochs", int(args.epochs))
    if args.batch_size is not None:
        cfg.set_by_key("training.batch_size", int(args.batch_size))
    if args.save_dir is not None:
        cfg.set_by_key("logging.save_dir", args.save_dir)
        cfg.set_by_key("training.save_dir", args.save_dir)
    if args.num_workers is not None:
        cfg.set_by_key("training.num_workers", int(args.num_workers))
    if args.seed is not None:
        cfg.set_by_key("seed", int(args.seed))

    # device
    device = torch.device(args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    # set seeds
    seed = int(cfg.get_by_key("seed", 0))
    set_random_seed(seed)

    # build dataloaders
    train_loader = build_dataloader(cfg, split="train")
    val_loader = build_dataloader(cfg, split="val")

    # build components
    components = build_components(cfg, device)

    # build optimizer over all trainable params
    trainable_params = []
    for m in components.values():
        if isinstance(m, torch.nn.Module):
            trainable_params += [p for p in m.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        # if nothing trainable, create a tiny dummy param to satisfy optimizer interface
        print("Warning: no trainable parameters found in components. Creating dummy parameter for optimizer.")
        dummy = torch.nn.Parameter(torch.zeros(1, device=device))
        trainable_params = [dummy]

    optim_cfg = cfg.get_by_key("training.optimizer", {})
    opt_type = optim_cfg.get("type", "AdamW").lower()
    lr = float(optim_cfg.get("lr", 1e-4))
    weight_decay = float(optim_cfg.get("weight_decay", 1e-2))
    if opt_type in ("adam", "adamw"):
        optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.SGD(trainable_params, lr=lr, momentum=float(optim_cfg.get("momentum", 0.9)),
                              weight_decay=weight_decay)

    # Trainer
    trainer_cfg = {
        "use_amp": bool(cfg.get_by_key("training.use_amp", True)),
        "save_dir": cfg.get_by_key("logging.save_dir", "./checkpoints"),
        "log_interval": int(cfg.get_by_key("logging.log_interval", 50)),
        "batches_accum": int(cfg.get_by_key("training.batches_accum", 1)),
        "clip_grad": float(cfg.get_by_key("training.clip_grad", 1.0)),
        "verbose": True,
    }
    trainer = Trainer(components=components, optimizer=optimizer, device=device, cfg=trainer_cfg)

    # checkpoint manager
    save_dir = trainer_cfg["save_dir"]
    ckpt_mgr = CheckpointManager(save_dir, keep_last_k=cfg.get_by_key("training.keep_last_k", 5), verbose=True)

    # optionally resume
    start_epoch = 1
    if args.resume:
        ckpt = trainer.load_checkpoint(args.resume, map_location=device)
        # try restore checkpoint into components
        try:
            for name, comp in components.items():
                key = f"model_{name}"
                if key in ckpt and isinstance(comp, torch.nn.Module):
                    comp.load_state_dict(ckpt[key], strict=False)
            if "optimizer" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer"])
                except Exception:
                    print("Could not fully restore optimizer state (mismatched keys).")
            if "epoch" in ckpt:
                start_epoch = int(ckpt["epoch"]) + 1
        except Exception as e:
            print("Warning: error while loading checkpoint:", e)

    # main training loop
    max_epochs = int(cfg.get_by_key("training.epochs", 100))
    val_every = int(cfg.get_by_key("training.val_every", 1))
    save_every = int(cfg.get_by_key("training.save_every", 1))

    print("Starting training:")
    for epoch in range(start_epoch, max_epochs + 1):
        t0 = time.time()
        train_metrics = trainer.train_epoch(train_loader, epoch)
        t1 = time.time()
        print(f"Epoch {epoch} train metrics: {train_metrics} (took {t1 - t0:.1f}s)")

        # validation
        if (epoch % val_every) == 0:
            try:
                from src.training.evaluator import Evaluator
            except Exception:
                from training.evaluator import Evaluator  # type: ignore
            evaluator = Evaluator(components, device=device, cfg={'use_amp': True, 'verbose': True})
            val_metrics = evaluator.evaluate(val_loader, return_details=False)
            print(f"Epoch {epoch} val metrics: {val_metrics}")
        else:
            val_metrics = None

        # save checkpoint
        if (epoch % save_every) == 0:
            state = {
                'epoch': epoch,
                'cfg': cfg.to_dict(),
                'optimizer': optimizer.state_dict(),
            }
            # save each component's state dict
            for name, comp in components.items():
                if isinstance(comp, torch.nn.Module):
                    state[f"model_{name}"] = comp.state_dict()
            ckpt_path = ckpt_mgr.save(state, epoch=epoch)
            print(f"Saved checkpoint to {ckpt_path}")

    print("Training finished.")


if __name__ == "__main__":
    main()
