"""
Configuration utilities.

Provides a lightweight Config class for loading, merging, validating and saving experiment
configurations. Supports YAML and JSON files, dicts, and simple command-line overrides.

Features:
 - load from YAML/JSON file
 - save to YAML/JSON file
 - merge (recursive) updates from dicts
 - freeze/unfreeze (prevent accidental modification)
 - dot-access and dict-like access
 - simple validation helpers
 - CLI override parsing helper (expects "key=value" pairs for nested keys e.g. "training.lr=1e-4")

Usage:
    cfg = Config.load_yaml("configs/experiment.yaml")
    cfg.merge_dict({"training": {"lr": 1e-4}})
    cfg.freeze()
    print(cfg.training.lr)
    cfg.save_yaml("out/config_saved.yaml")
"""

from __future__ import annotations
import os
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional, Iterable, Tuple, List, Union
import copy

# Prefer YAML when available for nicer config files
try:
    import yaml  # PyYAML
    _HAS_YAML = True
except Exception:
    _HAS_YAML = False


def _recursive_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively update `base` dict with `overrides` and return the result (in-place on base).
    Lists are replaced, not merged.
    """
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _recursive_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _set_by_dotted_key(d: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """
    Set a nested dict value using dotted notation, creating intermediate dicts as needed.
    Example: _set_by_dotted_key(cfg, "training.lr", 1e-4)
    """
    keys = dotted_key.split('.')
    cur = d
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def _get_by_dotted_key(d: Dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    keys = dotted_key.split('.')
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


@dataclass
class Config:
    """
    Simple configuration container.

    Stores configuration in an internal dict and provides convenient methods to load/save/merge.
    """
    _cfg: Dict[str, Any] = field(default_factory=dict)
    _frozen: bool = field(default=False, init=False)

    # -----------------
    # Construction
    # -----------------
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        return cls(copy.deepcopy(d))

    @classmethod
    def load_yaml(cls, path: str) -> "Config":
        if not _HAS_YAML:
            raise RuntimeError("PyYAML is required to load YAML configs. Install with `pip install pyyaml`.")
        with open(path, 'r') as f:
            obj = yaml.safe_load(f)
        if obj is None:
            obj = {}
        if not isinstance(obj, dict):
            raise ValueError("YAML root must be a mapping/dict.")
        return cls.from_dict(obj)

    @classmethod
    def load_json(cls, path: str) -> "Config":
        with open(path, 'r') as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            raise ValueError("JSON root must be a mapping/dict.")
        return cls.from_dict(obj)

    @classmethod
    def load_any(cls, path: str) -> "Config":
        path = os.path.expanduser(path)
        if path.endswith(('.yml', '.yaml')):
            return cls.load_yaml(path)
        elif path.endswith('.json'):
            return cls.load_json(path)
        else:
            # try YAML then JSON
            if _HAS_YAML:
                try:
                    return cls.load_yaml(path)
                except Exception:
                    pass
            return cls.load_json(path)

    # -----------------
    # Access helpers
    # -----------------
    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._cfg)

    def __getitem__(self, key: str) -> Any:
        return self._cfg[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._ensure_mutable()
        self._cfg[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._cfg.get(key, default)

    def has(self, key: str) -> bool:
        return key in self._cfg

    def keys(self):
        return self._cfg.keys()

    def items(self):
        return self._cfg.items()

    # dotted access
    def set_by_key(self, dotted_key: str, value: Any) -> None:
        self._ensure_mutable()
        _set_by_dotted_key(self._cfg, dotted_key, value)

    def get_by_key(self, dotted_key: str, default: Any = None) -> Any:
        return _get_by_dotted_key(self._cfg, dotted_key, default)

    # -----------------
    # Merge / update / overrides
    # -----------------
    def merge_dict(self, overrides: Dict[str, Any]) -> None:
        """Recursively merge a dict into this config (in-place)."""
        self._ensure_mutable()
        _recursive_update(self._cfg, overrides)

    def merge_config(self, other: "Config") -> None:
        self.merge_dict(other.to_dict())

    def override_from_list(self, kvs: Iterable[str]) -> None:
        """
        Expect iterable of "key=value" strings where key can be dotted path.
        Converts JSON-like values when possible (numbers, booleans, null, lists, dicts).
        """
        self._ensure_mutable()
        for item in kvs:
            if not isinstance(item, str) or '=' not in item:
                raise ValueError(f"Invalid override item: {item}. Expected 'key=value' string.")
            key, raw_val = item.split('=', 1)
            val = self._parse_value(raw_val)
            _set_by_dotted_key(self._cfg, key, val)

    @staticmethod
    def _parse_value(raw: str) -> Any:
        # Try to interpret as JSON value first (allows lists/dicts/booleans/null/numbers)
        raw = raw.strip()
        # common unquoted booleans/numbers
        if raw.lower() in ('true', 'false', 'null'):
            if raw.lower() == 'true':
                return True
            if raw.lower() == 'false':
                return False
            return None
        # try numeric
        try:
            if '.' in raw or 'e' in raw.lower():
                return float(raw)
            else:
                return int(raw)
        except Exception:
            pass
        # try JSON parse
        try:
            parsed = json.loads(raw)
            return parsed
        except Exception:
            # fallback to string (strip surrounding quotes if present)
            if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
                return raw[1:-1]
            return raw

    # -----------------
    # Saving
    # -----------------
    def save_yaml(self, path: str) -> None:
        if not _HAS_YAML:
            raise RuntimeError("PyYAML is required to save YAML configs. Install with `pip install pyyaml`.")
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as f:
            yaml.safe_dump(self._cfg, f, default_flow_style=False, sort_keys=False)

    def save_json(self, path: str) -> None:
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self._cfg, f, indent=2, sort_keys=False)

    # -----------------
    # Utility
    # -----------------
    def pretty_print(self, indent: int = 2) -> None:
        print(json.dumps(self._cfg, indent=indent, sort_keys=False))

    def freeze(self) -> None:
        """Prevent further modifications to the config (attempts to modify will raise)."""
        self._frozen = True

    def unfreeze(self) -> None:
        self._frozen = False

    def is_frozen(self) -> bool:
        return bool(self._frozen)

    def _ensure_mutable(self) -> None:
        if self._frozen:
            raise RuntimeError("Config is frozen; unfreeze() before modifying.")

    # -----------------
    # Convenience constructors
    # -----------------
    @classmethod
    def default(cls) -> "Config":
        """
        Return a sensible default config template for the project.
        Users should call .merge_dict(...) or load a file to customize.
        """
        default_cfg = {
            "data": {
                "root": "./data",
                "dataset": "Anomaly-ShapeNet",
                "num_points": 30000,
                "num_patches": 512,
                "patch_size": 256,
            },
            "model": {
                "backbone": {
                    "type": "point_mae",
                    "embed_dim": 768,
                },
                "pointnet": {
                    "in_ch": 3,
                    "out_dim": 256,
                },
                "gsas": {
                    "token_dim": 256,
                    "d_a": 128,
                    "num_slots": 1024,
                    "k_local": 16,
                },
                "adapter": {
                    "state_dim": 256,
                },
                "discriminator": {
                    "dim": 256,
                    "heads": 8,
                    "depth": 2,
                }
            },
            "training": {
                "batch_size": 8,
                "epochs": 100,
                "optimizer": {
                    "type": "AdamW",
                    "lr": 1e-4,
                    "weight_decay": 1e-2,
                },
                "scheduler": None,
                "use_amp": True,
                "resume_from": None,
            },
            "logging": {
                "save_dir": "./checkpoints",
                "log_interval": 50,
            },
            "seed": 0,
        }
        return cls.from_dict(default_cfg)

    # -----------------
    # Validation helpers
    # -----------------
    def assert_has(self, dotted_key: str) -> None:
        val = self.get_by_key(dotted_key, default=None)
        if val is None:
            raise KeyError(f"Required config key '{dotted_key}' not found.")

    def validate(self, required_keys: Optional[List[str]] = None) -> bool:
        """
        Basic validation: ensure required_keys (list of dotted keys) are present.
        Returns True if valid, raises KeyError otherwise.
        """
        if required_keys:
            for k in required_keys:
                self.assert_has(k)
        return True


# -----------------
# Small helpers
# -----------------
def set_random_seed(seed: int) -> None:
    """Utility to set seeds for reproducibility (Python, NumPy, PyTorch)."""
    try:
        import random as _random
        _random.seed(int(seed))
    except Exception:
        pass
    try:
        import numpy as _np
        _np.random.seed(int(seed))
    except Exception:
        pass
    try:
        import torch as _torch
        _torch.manual_seed(int(seed))
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass


# -----------------
# CLI parsing helper
# -----------------
def parse_overrides_from_argv(argv: Optional[Iterable[str]] = None) -> List[str]:
    """
    Simple helper to parse command-line style overrides from argv list.
    Expects items in the form key=value. Returns list of such strings.
    Example usage:
        overrides = parse_overrides_from_argv(sys.argv[1:])
        cfg.override_from_list(overrides)
    This function preserves items that look like key=value and ignores others.
    """
    if argv is None:
        import sys
        argv = sys.argv[1:]
    overrides = []
    for item in argv:
        if '=' in item and not item.startswith('-'):
            overrides.append(item)
    return overrides


# -----------------
# Minimal smoke test
# -----------------
if __name__ == "__main__":
    # Quick demo
    cfg = Config.default()
    print("Default config:")
    cfg.pretty_print()
    cfg.set_by_key("training.lr", 5e-4)
    cfg.override_from_list(["model.gsas.num_slots=512", "training.batch_size=16", "extra.note='demo'"])
    print("\nUpdated config:")
    cfg.pretty_print()
    cfg.freeze()
    try:
        cfg.set_by_key("training.epochs", 200)
    except RuntimeError as e:
        print("Expected error on frozen config:", e)
    cfg.unfreeze()
    cfg.set_by_key("training.epochs", 200)
    print("\nFinal config (after changes):")
    cfg.pretty_print()
