# eval.py
"""
Evaluation script for the 3D anomaly detection repository.

Usage:
    python eval.py --config configs/exp.yaml --checkpoint ./checkpoints/checkpoint_epoch_10.pt --split test

This script:
 - loads configuration (YAML/JSON) or uses default config
 - builds model components (same as train.py)
 - loads model weights from checkpoint (automatically loads keys named model_<component>)
 - constructs dataloader for requested split
 - runs Evaluator to compute metrics and (optionally) save per-sample predictions

Outputs:
 - prints aggregated metrics (AUROC, AUPR, PRO-AUC, IoU@95)
 - optionally writes results to JSON (via --out)
"""

import os
import argparse
import json
from typing import Optional, Dict, Any

import torch
from torch.utils.data import DataLoader

# attempt flexible imports (work when run from repository root or from src/)
try:
    from src.utils.config import Config, set_random_seed
    from src.train import build_components, build_dataloader  # reuse train helpers
    from src.training.checkpoint import CheckpointManager, load_checkpoint
    from src.training.evaluator import Evaluator
except Exception:
    # fallback to local imports when running from inside src/
    from utils.config import Config, set_random_seed  # type: ignore
    # replicate simple builders if train.py not importable
    try:
        from train import build_components, build_dataloader  # type: ignore
    except Exception:
        # Minimal local implementations of builders (mirrors train.py defaults)
        from train import build_components, build_dataloader  # best-effort; may raise if unavailable
    from training.checkpoint import CheckpointManager, load_checkpoint  # type: ignore
    from training.evaluator import Evaluator  # type: ignore


def load_checkpoint_into_components(ckpt_path: str, components: Dict[str, torch.nn.Module], map_location: Optional[str] = None, verbose: bool = True):
    """
    Load checkpoint dict and restore component state dicts matching keys `model_<name>`.
    Returns the loaded checkpoint dict.
    """
    ckpt = load_checkpoint(ckpt_path, map_location=map_location)
    for name, comp in components.items():
        if not isinstance(comp, torch.nn.Module):
            continue
        key = f"model_{name}"
        if key in ckpt:
            try:
                comp.load_state_dict(ckpt[key], strict=False)
                if verbose:
                    print(f"[ckpt] Loaded '{key}' into component '{name}'")
            except Exception as e:
                print(f"[ckpt] Warning: failed to fully load '{key}' into '{name}': {e}")
        else:
            if verbose:
                print(f"[ckpt] No key '{key}' in checkpoint for component '{name}'")
    return ckpt


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate 3D anomaly detection model")
    p.add_argument("--config", type=str, default=None, help="Path to config YAML/JSON (optional)")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pt file")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="Dataset split to evaluate")
    p.add_argument("--device", type=str, default=None, help="Device (e.g. cuda:0 or cpu)")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size from config")
    p.add_argument("--num-workers", type=int, default=None, help="Override dataloader num_workers")
    p.add_argument("--seed", type=int, default=None, help="Random seed override")
    p.add_argument("--out", type=str, default=None, help="Optional JSON path to save aggregated metrics and per-sample details")
    p.add_argument("--save-predictions", action="store_true", help="Save per-sample predictions (.npz) to save_dir")
    p.add_argument("--save-dir", type=str, default=None, help="Directory to save predictions if --save-predictions enabled")
    return p.parse_args()


def main():
    args = parse_args()

    # load config or defaults
    if args.config:
        cfg = Config.load_any(args.config)
    else:
        cfg = Config.default()

    # overrides
    if args.batch_size is not None:
        cfg.set_by_key("training.batch_size", int(args.batch_size))
    if args.num_workers is not None:
        cfg.set_by_key("training.num_workers", int(args.num_workers))
    if args.save_dir is not None:
        cfg.set_by_key("logging.save_dir", args.save_dir)
        cfg.set_by_key("training.save_dir", args.save_dir)
    if args.seed is not None:
        cfg.set_by_key("seed", int(args.seed))

    # device
    device = torch.device(args.device) if args.device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    print(f"[eval] Using device: {device}")

    # set random seed
    seed = int(cfg.get_by_key("seed", 0))
    set_random_seed(seed)

    # build components and dataloader
    print("[eval] Building model components...")
    components = build_components(cfg, device)
    print("[eval] Building dataloader...")
    dataloader = build_dataloader(cfg, split=args.split)

    # load checkpoint
    print(f"[eval] Loading checkpoint from: {args.checkpoint}")
    ckpt = load_checkpoint_into_components(args.checkpoint, components, map_location=str(device), verbose=True)

    # prepare evaluator
    eval_cfg = {
        'use_amp': cfg.get_by_key("training.use_amp", True),
        'save_predictions': bool(args.save_predictions),
        'save_dir': args.save_dir or cfg.get_by_key("logging.save_dir", "./predictions"),
        'verbose': True,
    }
    evaluator = Evaluator(components, device=device, cfg=eval_cfg)

    # run evaluation
    print("[eval] Running evaluation...")
    results = evaluator.evaluate(dataloader, return_details=True)

    # report
    print("[eval] Results:")
    for k, v in results.items():
        # avoid printing very large arrays
        if k in ('per_sample', 'fprs', 'pros'):
            print(f"  {k}: (omitted from print, available in saved output)")
            continue
        print(f"  {k}: {v}")

    # optionally save results to JSON (careful with non-serializable items)
    if args.out:
        out_path = args.out
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        # convert results to json-serializable
        serial = {}
        for k, v in results.items():
            if k == 'per_sample':
                # simplify per-sample: only include cloud_score and meta and lengths
                serial['per_sample_summary'] = [
                    {'cloud_score': float(x['cloud_score']), 'n_points': int(x['labels'].shape[0]), 'meta': x.get('meta', None)}
                    for x in v
                ]
            elif isinstance(v, (float, int, str)) or v is None:
                serial[k] = v
            else:
                try:
                    # try numpy conversion
                    import numpy as _np
                    serial[k] = _np.asarray(v).tolist()
                except Exception:
                    serial[k] = str(type(v))
        with open(out_path, "w") as f:
            json.dump(serial, f, indent=2)
        print(f"[eval] Saved summary to {out_path}")

    print("[eval] Finished.")


if __name__ == "__main__":
    main()
