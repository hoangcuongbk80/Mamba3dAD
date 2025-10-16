"""
Dataset and collate utilities for point-cloud anomaly detection.

Designed to be flexible for:
 - Anomaly-ShapeNet (https://github.com/Chopper-233/Anomaly-ShapeNet)
 - Real3D-AD (https://github.com/M-3LAB/Real3D-AD)

Key classes:
 - PointCloudDataset(torch.utils.data.Dataset)
 - CollateFn: collate that concatenates points and returns batch indices/offsets
 - PointCloudAugmentor: simple point-cloud augmentations (train-time)

Notes:
 - This loader tries to be tolerant of different file formats: .npy/.npz/.ply/.txt.
 - Mask files are searched automatically using common names (mask.npy, label.npy, labels.npy, *_mask.*, etc.)
 - Downsampling to `num_points` is done uniformly when a cloud has > num_points.
 - Normalization: center (mean) and scale to unit sphere radius unless disabled.
"""

from typing import List, Dict, Optional, Tuple, Any
import os
import glob
import random
import warnings

import numpy as np
import torch
from torch.utils.data import Dataset

# Optional dependency for PLY reading. If not available, loader will fall back to simple text loaders.
try:
    from plyfile import PlyData
    _HAS_PLYFILE = True
except Exception:
    _HAS_PLYFILE = False


# ---------------------------
# Helpers: file reading utils
# ---------------------------
def read_npy(path: str) -> np.ndarray:
    data = np.load(path, allow_pickle=True)
    # .npz may return dict-like; try to extract common keys
    if isinstance(data, np.ndarray):
        return data.astype(np.float32)
    if hasattr(data, 'files'):
        # .npz
        for key in ('arr_0', 'points', 'xyz', 'pc'):
            if key in data.files:
                return data[key].astype(np.float32)
        # fallback: take first file
        return data[data.files[0]].astype(np.float32)
    # other - convert directly
    return np.array(data, dtype=np.float32)


def read_txt_xyz(path: str) -> np.ndarray:
    # Support whitespace-separated columns: x y z [r g b] ...
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    return arr[:, :3].astype(np.float32)


def read_ply(path: str) -> np.ndarray:
    if _HAS_PLYFILE:
        ply = PlyData.read(path)
        # common property names
        vertex = ply['vertex'].data
        # Try to extract x,y,z
        x = np.asarray(vertex['x'], dtype=np.float32)
        y = np.asarray(vertex['y'], dtype=np.float32)
        z = np.asarray(vertex['z'], dtype=np.float32)
        pts = np.stack([x, y, z], axis=1)
        return pts
    else:
        # fallback: try to parse as text
        warnings.warn("plyfile not installed; trying simple text loader for .ply (may fail). Install 'plyfile' for robust .ply handling.")
        return read_txt_xyz(path)


def read_pointcloud_file(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.npy',):
        return read_npy(path)
    if ext in ('.npz',):
        return read_npy(path)
    if ext in ('.txt', '.xyz', '.xyzn', '.pts'):
        return read_txt_xyz(path)
    if ext in ('.ply',):
        return read_ply(path)
    # unknown format - try numpy load then text
    try:
        return read_npy(path)
    except Exception:
        try:
            return read_txt_xyz(path)
        except Exception as e:
            raise RuntimeError(f"Could not read point cloud file: {path}. Exception: {e}")


def read_mask_file(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.npy',):
        return np.load(path, allow_pickle=False)
    if ext in ('.npz',):
        npz = np.load(path, allow_pickle=False)
        # try common names
        for name in ('mask', 'masks', 'label', 'labels', 'arr_0'):
            if name in npz.files:
                return npz[name]
        return npz[npz.files[0]]
    if ext in ('.txt', '.labels', '.labels.txt'):
        return np.loadtxt(path, dtype=np.int64)
    # else try single-column whitespace text
    return np.loadtxt(path, dtype=np.int64)


def find_point_and_mask_files(sample_dir: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Try to find a point cloud file and a mask file inside the given sample folder.
    Returns (point_path or None, mask_path or None).
    """
    # common point cloud patterns
    patterns = ['*.npy', '*.npz', '*.ply', '*.txt', '*.xyz', '*.pts']
    for pat in patterns:
        files = glob.glob(os.path.join(sample_dir, pat))
        if files:
            # choose largest file (heuristic: point clouds are larger)
            files_sorted = sorted(files, key=lambda p: os.path.getsize(p), reverse=True)
            point_file = files_sorted[0]
            break
    else:
        point_file = None

    # common mask filenames
    mask_candidates = []
    for pat in ('*mask*.npy', '*mask*.npz', '*mask*.txt', '*label*.npy', '*label*.npz', '*label*.txt'):
        mask_candidates.extend(glob.glob(os.path.join(sample_dir, pat)))

    # also allow 'masks' folder (some datasets store masks separately)
    if not mask_candidates:
        for sub in ('masks', 'labels'):
            subdir = os.path.join(sample_dir, sub)
            if os.path.isdir(subdir):
                mask_candidates.extend(glob.glob(os.path.join(subdir, '*')))

    mask_file = mask_candidates[0] if mask_candidates else None
    return point_file, mask_file


# ---------------------------
# Augmentations
# ---------------------------
class PointCloudAugmentor:
    """
    Simple point-cloud augmentor used during training.

    Parameters
    ----------
    rot_z: bool
        Whether to apply random rotation around Z axis (yaw).
    yaw_range: float
        Max yaw rotation in radians (applied uniform in [-yaw_range, yaw_range]).
    jitter_sigma: float
        Standard deviation for per-point gaussian jitter.
    jitter_clip: float
        Clip jitter to this many stds.
    scale_range: Tuple[float, float]
        Multiplicative scale range (min, max).
    dropout_ratio: float
        Randomly drop up to this ratio of points.
    translate_std: float
        Small translation (isotropic gaussian) applied to whole cloud.
    """
    def __init__(
        self,
        rot_z: bool = True,
        yaw_range: float = 2 * np.pi,
        jitter_sigma: float = 0.005,
        jitter_clip: float = 0.02,
        scale_range: Tuple[float, float] = (0.95, 1.05),
        dropout_ratio: float = 0.05,
        translate_std: float = 0.005,
    ):
        self.rot_z = rot_z
        self.yaw_range = yaw_range
        self.jitter_sigma = jitter_sigma
        self.jitter_clip = jitter_clip
        self.scale_range = scale_range
        self.dropout_ratio = dropout_ratio
        self.translate_std = translate_std

    def __call__(self, points: np.ndarray) -> np.ndarray:
        pts = points.copy()
        # rotation around Z (yaw)
        if self.rot_z:
            angle = random.uniform(-self.yaw_range, self.yaw_range)
            ca = np.cos(angle)
            sa = np.sin(angle)
            R = np.array([[ca, -sa, 0.0],
                          [sa,  ca, 0.0],
                          [0.0, 0.0, 1.0]], dtype=np.float32)
            pts = pts @ R.T

        # scaling
        s = random.uniform(self.scale_range[0], self.scale_range[1])
        pts = pts * s

        # translation
        t = np.random.normal(scale=self.translate_std, size=(1, 3)).astype(np.float32)
        pts = pts + t

        # jitter
        if self.jitter_sigma > 0:
            jitter = np.clip(np.random.normal(scale=self.jitter_sigma, size=pts.shape), -self.jitter_clip, self.jitter_clip).astype(np.float32)
            pts = pts + jitter

        # dropout (randomly drop some points)
        if self.dropout_ratio > 0:
            if random.random() < 0.5:  # apply dropout with probability 0.5 to add more variability
                n = pts.shape[0]
                keep_n = int(np.ceil(n * (1.0 - random.uniform(0.0, self.dropout_ratio))))
                if keep_n < n:
                    idx = np.random.choice(n, keep_n, replace=False)
                    pts = pts[idx, :]

        return pts


# ---------------------------
# Dataset
# ---------------------------
class PointCloudDataset(Dataset):
    """
    Generic PointCloud dataset loader.

    Expects a `root_dir` that contains one sub-folder per sample (or direct point files).
    For each sample folder we attempt to locate a point cloud file and an optional mask file.

    Parameters
    ----------
    root_dir: str
        Path to the dataset root. The loader will scan immediate children as samples.
    split: str
        Optional split name (used only for metadata).
    num_points: int
        Number of points returned per sample. If cloud has > num_points, points are uniformly downsampled.
        If cloud has < num_points, the cloud is upsampled by random sampling with replacement.
    normalize: bool
        If True: center to mean and scale to unit sphere radius.
    augmentor: Optional[PointCloudAugmentor]
        Augmentor applied if `training=True` in __getitem__.
    recursive: bool
        If True, scan sub-folders recursively for sample folders.
    file_list: Optional[List[str]]
        If provided, treat each entry as a path to either a point file or a sample folder (useful when dataset provides explicit lists).
    """
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        num_points: int = 30000,
        normalize: bool = True,
        augmentor: Optional[PointCloudAugmentor] = None,
        recursive: bool = False,
        file_list: Optional[List[str]] = None,
    ):
        self.root_dir = root_dir
        self.split = split
        self.num_points = int(num_points)
        self.normalize = normalize
        self.augmentor = augmentor
        self.recursive = recursive

        # Build sample list
        if file_list is not None:
            self.samples = list(file_list)
        else:
            self.samples = self._discover_samples(root_dir, recursive)

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in {root_dir}")

    def _discover_samples(self, root_dir: str, recursive: bool) -> List[str]:
        """
        Discover sample directories or point-files inside root_dir.
        Heuristic:
         - if a child is a directory and contains point-file -> treat as sample
         - else if there are point files directly under root_dir treat each file as sample
        """
        samples = []
        # check immediate children directories
        for entry in sorted(os.listdir(root_dir)):
            full = os.path.join(root_dir, entry)
            if os.path.isdir(full):
                # try to find point file in that dir
                p, m = find_point_and_mask_files(full)
                if p is not None:
                    samples.append(full)
            else:
                # if a file exists directly
                ext = os.path.splitext(full)[1].lower()
                if ext in ('.ply', '.npy', '.npz', '.txt', '.xyz', '.pts'):
                    samples.append(full)

        # fallback: find files using glob if nothing found
        if not samples:
            patterns = ['**/*.ply', '**/*.npy', '**/*.npz', '**/*.txt', '**/*.xyz', '**/*.pts'] if recursive else ['*.ply', '*.npy', '*.npz', '*.txt', '*.xyz', '*.pts']
            globbed = []
            for pat in patterns:
                globbed.extend(sorted(glob.glob(os.path.join(root_dir, pat), recursive=recursive)))
            samples = globbed

        return samples

    def __len__(self):
        return len(self.samples)

    def _load_sample(self, sample_path: str) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        """
        Load point cloud and optional mask from a sample path which can be:
         - a directory containing files
         - a direct point file

        Returns:
         points: (N,3) float32
         mask: (N,) int or bool or None
         meta: dict with keys 'sample_path', 'point_path', 'mask_path' (if found)
        """
        meta = {'sample_path': sample_path}
        if os.path.isdir(sample_path):
            pfile, mfile = find_point_and_mask_files(sample_path)
        else:
            # sample_path is a file
            pfile = sample_path
            # try to locate mask next to it
            base, _ = os.path.splitext(sample_path)
            candidates = [base + '_mask.npy', base + '_mask.npz', base + '_mask.txt', base + '_label.npy', base + '_label.npz']
            mfile = None
            for c in candidates:
                if os.path.exists(c):
                    mfile = c
                    break

        if pfile is None:
            raise RuntimeError(f"Could not find pointcloud for sample: {sample_path}")

        pts = read_pointcloud_file(pfile)  # (N,>=3)
        if pts.shape[1] < 3:
            raise RuntimeError(f"Point file {pfile} has less than 3 columns.")
        pts = pts[:, :3].astype(np.float32)

        mask = None
        if mfile is not None:
            try:
                mask_arr = read_mask_file(mfile)
                # if mask length equals points length -> good
                if mask_arr.shape[0] == pts.shape[0]:
                    mask = mask_arr.astype(np.int64)
                else:
                    # if mask corresponds to bounding or voxel grid, ignore; warn
                    warnings.warn(f"Mask {mfile} length {mask_arr.shape[0]} != points {pts.shape[0]}. Ignoring mask.")
                    mask = None
            except Exception as e:
                warnings.warn(f"Could not read mask {mfile}: {e}. Ignoring mask.")
                mask = None

        meta['point_path'] = pfile
        meta['mask_path'] = mfile
        return pts, mask, meta

    def _normalize(self, pts: np.ndarray) -> np.ndarray:
        # center on mean and scale to unit sphere radius
        centroid = pts.mean(axis=0, keepdims=True)
        pts_centered = pts - centroid
        furthest = np.sqrt(np.max(np.sum(pts_centered ** 2, axis=1)))
        if furthest > 0:
            pts_centered = pts_centered / (furthest + 1e-8)
        return pts_centered

    def _sample_points(self, pts: np.ndarray, mask: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        n = pts.shape[0]
        m = self.num_points
        if n == m:
            return pts, mask
        if n > m:
            # uniform random downsample without replacement
            idx = np.random.choice(n, m, replace=False)
            idx.sort()
            pts = pts[idx]
            if mask is not None:
                mask = mask[idx]
            return pts, mask
        else:
            # upsample with replacement
            idx = np.random.choice(n, m - n, replace=True)
            pts_extra = pts[idx]
            pts = np.concatenate([pts, pts_extra], axis=0)
            if mask is not None:
                mask_extra = mask[idx]
                mask = np.concatenate([mask, mask_extra], axis=0)
            return pts, mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample_path = self.samples[idx]
        pts, mask, meta = self._load_sample(sample_path)

        # normalization
        if self.normalize:
            pts = self._normalize(pts)

        # augmentation only during training split (conservative default)
        if self.split.lower() in ('train', 'training') and self.augmentor is not None:
            pts = self.augmentor(pts)
            # if mask exists, ensure mask length still matches; if points were dropped, we may have mismatch -> resample afterwards

        # sample to fixed num_points
        pts, mask = self._sample_points(pts, mask)

        # final safety checks
        if np.any(np.isnan(pts)):
            raise RuntimeError(f"NaNs found in point cloud {meta.get('point_path')}")

        sample = {
            'points': pts.astype(np.float32),          # (num_points, 3)
            'labels': (mask.astype(np.int64) if mask is not None else np.zeros((pts.shape[0],), dtype=np.int64)),
            'meta': meta,
        }
        return sample


# ---------------------------
# Collate function
# ---------------------------
class CollateFn:
    """
    Collate function for DataLoader.

    It concatenates point clouds into a big tensor and returns:
     - points: FloatTensor [P,3] (all points in batch concatenated)
     - labels: LongTensor [P] (per-point labels)
     - batch_indices: LongTensor [P] (which sample each point belongs to)
     - offsets: LongTensor [B+1] (prefix-sum offsets; offsets[i]: start index of sample i, offsets[-1] = total points)
     - metas: list of meta dicts for each sample

    Rationale: many downstream modules (FPS, patch extractor) expect a single point tensor or per-sample tensors; having indices + offsets is flexible.
    """
    def __init__(self, to_device: Optional[torch.device] = None):
        self.to_device = to_device

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        batch: list of sample dicts from PointCloudDataset
        """
        batch_points = []
        batch_labels = []
        batch_indices = []
        metas = []
        offset = 0
        offsets = [0]
        for b_i, s in enumerate(batch):
            pts = s['points']
            lbl = s['labels']
            n = pts.shape[0]
            batch_points.append(torch.from_numpy(pts).float())
            batch_labels.append(torch.from_numpy(lbl).long())
            batch_indices.append(torch.full((n,), b_i, dtype=torch.long))
            metas.append(s['meta'])
            offset += n
            offsets.append(offset)

        points = torch.cat(batch_points, dim=0)  # (P,3)
        labels = torch.cat(batch_labels, dim=0)  # (P,)
        batch_idx = torch.cat(batch_indices, dim=0)  # (P,)
        offsets = torch.tensor(offsets, dtype=torch.long)  # (B+1,)

        out = {
            'points': points if self.to_device is None else points.to(self.to_device),
            'labels': labels if self.to_device is None else labels.to(self.to_device),
            'batch_idx': batch_idx if self.to_device is None else batch_idx.to(self.to_device),
            'offsets': offsets if self.to_device is None else offsets.to(self.to_device),
            'metas': metas,
        }
        return out


# ---------------------------
# Factory helpers (dataset for known repos)
# ---------------------------
def make_anomaly_shapenet_dataset(root_dir: str, split: str = 'train', **kwargs) -> PointCloudDataset:
    """
    Factory for Anomaly-ShapeNet layout.

    In that repository, dataset is usually organized like:
    root_dir/
      <class_name>/
        train/
          <sample folders or files>
        test/
          <sample folders or files>

    This function will try to find class subfolders and assemble dataset.
    If you want a specific object class, pass root_dir directly pointing to that class folder.
    """
    # If root_dir contains subfolders per class, flatten them for the requested split
    samples = []
    # If user passed root_dir pointing to a class split directory already, use it directly
    split_dir = os.path.join(root_dir, split)
    if os.path.isdir(split_dir):
        # gather all children in split_dir
        for entry in sorted(os.listdir(split_dir)):
            full = os.path.join(split_dir, entry)
            samples.append(full)
        file_list = samples
    else:
        # fallback: treat root_dir as sample containing point files
        file_list = None

    return PointCloudDataset(root_dir=root_dir, split=split, file_list=file_list, **kwargs)


def make_real3d_ad_dataset(root_dir: str, split: str = 'train', **kwargs) -> PointCloudDataset:
    """
    Factory for Real3D-AD. That repo often has per-object folders with train/test inside.
    We attempt to locate <root_dir>/<category>/<split> if exists; otherwise fallback to root_dir.
    """
    candidates = []
    for cat in sorted(os.listdir(root_dir)):
        path = os.path.join(root_dir, cat, split)
        if os.path.isdir(path):
            candidates.append(path)

    if candidates:
        # flatten all candidate splits into file_list
        file_list = []
        for c in candidates:
            # list children
            for entry in sorted(os.listdir(c)):
                file_list.append(os.path.join(c, entry))
        return PointCloudDataset(root_dir=root_dir, split=split, file_list=file_list, **kwargs)
    else:
        return PointCloudDataset(root_dir=root_dir, split=split, **kwargs)


# ---------------------------
# Minimal smoke test
# ---------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True, help='Path to dataset root (for smoke test)')
    parser.add_argument('--num_points', type=int, default=2048)
    args = parser.parse_args()

    ds = PointCloudDataset(args.root, split='train', num_points=args.num_points, augmentor=PointCloudAugmentor())
    print(f"Found {len(ds)} samples. Loading first sample...")
    s = ds[0]
    print("points shape:", s['points'].shape, "labels shape:", s['labels'].shape)
    coll = CollateFn()
    batch = coll([s, s])
    print("Batch points:", batch['points'].shape, "offsets:", batch['offsets'])
