"""
Checkpoint utilities for saving and loading model/optimizer/scaler state.

Provides:
 - atomic_save(obj, path): write to a temporary file and atomically rename to path
 - save_checkpoint(path, state, keep_last_k=5): save checkpoint dict and optionally rotate old ones
 - load_checkpoint(path, map_location=None): robust loader for torch checkpoints
 - CheckpointManager: convenience class that manages periodic saving, keep-last-k, and
   building checkpoint filenames (e.g. checkpoint_epoch_{epoch}.pt)

Design goals:
 - Use atomic replace (write to tmp file then os.replace) to avoid partial files.
 - Allow saving arbitrary dicts (models, optimizer, scaler, cfg, epoch, extra).
 - Provide rotation to keep disk usage bounded.
 - Provide helpful warnings when loading mismatched keys.
"""

from typing import Optional, Dict, Any, List, Iterable, Tuple
import os
import shutil
import tempfile
import glob
import time

import torch


def atomic_save(obj: Any, path: str) -> None:
    """
    Save object using torch.save to a temporary file then atomically rename to `path`.
    This reduces risk of corrupted checkpoints during interruption.
    """
    dirpath = os.path.dirname(path) or "."
    os.makedirs(dirpath, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="tmp_ckpt_", dir=dirpath, text=False)
    os.close(fd)
    try:
        torch.save(obj, tmp_path)
        # atomic replace
        os.replace(tmp_path, path)
    except Exception:
        # cleanup on failure
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        raise


def load_checkpoint(path: str, map_location: Optional[str] = None) -> Dict[str, Any]:
    """
    Load a torch checkpoint. Raises FileNotFoundError if path missing.
    Returns the loaded dict.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=map_location)
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Checkpoint file {path} did not contain a dict (found {type(ckpt)})")
    return ckpt


def _glob_checkpoints(directory: str, pattern: str = "checkpoint_*.pt") -> List[str]:
    """
    List checkpoint files sorted by modification time (oldest first).
    """
    search = os.path.join(directory, pattern)
    files = glob.glob(search)
    files_sorted = sorted(files, key=lambda p: os.path.getmtime(p))
    return files_sorted


def rotate_checkpoints(directory: str, keep_last_k: int = 5, pattern: str = "checkpoint_*.pt") -> List[str]:
    """
    Remove older checkpoints in `directory` matching pattern, keeping only the newest `keep_last_k`.
    Returns list of removed file paths.
    """
    if keep_last_k is None or keep_last_k <= 0:
        return []
    files = _glob_checkpoints(directory, pattern=pattern)
    removed = []
    # keep newest keep_last_k files
    if len(files) <= keep_last_k:
        return removed
    to_remove = files[: len(files) - keep_last_k]
    for p in to_remove:
        try:
            os.remove(p)
            removed.append(p)
        except Exception:
            # try to move to trash folder as fallback
            try:
                trash_dir = os.path.join(directory, ".trash_ckpts")
                os.makedirs(trash_dir, exist_ok=True)
                shutil.move(p, trash_dir)
                removed.append(p)
            except Exception:
                # give up
                pass
    return removed


def save_checkpoint(
    directory: str,
    state: Dict[str, Any],
    filename: Optional[str] = None,
    keep_last_k: Optional[int] = 5,
    verbose: bool = True,
) -> str:
    """
    Save `state` dict to `directory` using atomic save. Optionally rotate old checkpoints.

    Args:
        directory: target directory
        state: dict to save (typically contains model_*, optimizer, scaler, epoch, cfg, ...)
        filename: optional file name (if None uses timestamped checkpoint_epoch_{epoch}.pt if epoch in state)
        keep_last_k: how many latest checkpoints to keep (older ones removed). If None or <=0, keep all.
        verbose: print save message

    Returns:
        path to saved checkpoint
    """
    os.makedirs(directory, exist_ok=True)
    if filename is None:
        epoch = state.get("epoch", None)
        ts = int(time.time())
        if epoch is not None:
            filename = f"checkpoint_epoch_{epoch}.pt"
        else:
            filename = f"checkpoint_{ts}.pt"
    path = os.path.join(directory, filename)
    atomic_save(state, path)
    if verbose:
        print(f"Saved checkpoint: {path}")
    # rotate
    if keep_last_k is not None and keep_last_k > 0:
        removed = rotate_checkpoints(directory, keep_last_k=keep_last_k, pattern="checkpoint_*.pt")
        if verbose and removed:
            print(f"Rotated {len(removed)} old checkpoints.")
    return path


class CheckpointManager:
    """
    Manage checkpoint saving/loading for experiments.

    Example:
        mgr = CheckpointManager(save_dir="./ckpts", keep_last_k=5)
        mgr.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch})
        ckpt = mgr.load_latest()
    """

    def __init__(self, save_dir: str = "./checkpoints", keep_last_k: int = 5, verbose: bool = True):
        self.save_dir = save_dir
        self.keep_last_k = keep_last_k
        self.verbose = verbose
        os.makedirs(self.save_dir, exist_ok=True)

    def _build_filename(self, epoch: Optional[int] = None, tag: Optional[str] = None) -> str:
        if epoch is None:
            ts = int(time.time())
            name = f"checkpoint_{ts}.pt"
        else:
            if tag:
                name = f"checkpoint_epoch_{epoch}_{tag}.pt"
            else:
                name = f"checkpoint_epoch_{epoch}.pt"
        return name

    def save(self, state: Dict[str, Any], epoch: Optional[int] = None, tag: Optional[str] = None) -> str:
        fname = self._build_filename(epoch=epoch, tag=tag)
        path = save_checkpoint(self.save_dir, state, filename=fname, keep_last_k=self.keep_last_k, verbose=self.verbose)
        return path

    def list_checkpoints(self) -> List[str]:
        return _glob_checkpoints(self.save_dir, pattern="checkpoint_*.pt")

    def latest_checkpoint(self) -> Optional[str]:
        files = self.list_checkpoints()
        if not files:
            return None
        return files[-1]

    def load(self, path: Optional[str] = None, map_location: Optional[str] = None) -> Dict[str, Any]:
        """
        Load checkpoint by path or load latest if path is None.
        Returns the checkpoint dict.
        """
        if path is None:
            path = self.latest_checkpoint()
            if path is None:
                raise FileNotFoundError("No checkpoints found to load.")
        ckpt = load_checkpoint(path, map_location=map_location)
        if self.verbose:
            print(f"Loaded checkpoint: {path}")
        return ckpt

    def restore_model_components(self, ckpt: Dict[str, Any], components: Dict[str, torch.nn.Module], strict: bool = False) -> List[Tuple[str, bool]]:
        """
        Restore state_dicts for modules in `components` from checkpoint dict.
        For each component named `name` the function looks for key `model_{name}` in ckpt and attempts
        to load it. Returns list of tuples (name, success_flag).
        """
        results = []
        for name, module in components.items():
            if not isinstance(module, torch.nn.Module):
                results.append((name, False))
                continue
            key = f"model_{name}"
            if key in ckpt:
                try:
                    module.load_state_dict(ckpt[key], strict=strict)
                    results.append((name, True))
                    if self.verbose:
                        print(f"Loaded weights into component '{name}'")
                except Exception as e:
                    results.append((name, False))
                    print(f"Warning: Could not load weights for '{name}': {e}")
            else:
                results.append((name, False))
                if self.verbose:
                    print(f"No key '{key}' found in checkpoint for component '{name}'")
        return results


# -------------------------
# Minimal smoke test
# -------------------------
if __name__ == "__main__":
    import torch
    import torch.nn as nn

    mgr = CheckpointManager(save_dir="./tmp_ckpts", keep_last_k=3, verbose=True)

    # create a tiny state and save multiple times
    for e in range(1, 6):
        state = {
            'epoch': e,
            'model_backbone': {'w': torch.randn(3, 3)},
            'optimizer': {'state': {}},
        }
        p = mgr.save(state, epoch=e)
        print("Saved to", p)

    print("Existing ckpts:", mgr.list_checkpoints())
    latest = mgr.latest_checkpoint()
    print("Latest:", latest)
    ck = mgr.load(latest)
    print("Loaded ck keys:", list(ck.keys()))
    # cleanup test dir
    # shutil.rmtree("./tmp_ckpts", ignore_errors=True)
