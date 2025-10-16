"""
Point-cloud augmentations for training/validation.

Provides a set of modular, composable augmentations implemented in NumPy.
Each transform accepts a point array `points` with shape (N, >=3) and an
optional `labels` array (N,) and returns (points_out, labels_out).
If labels is None the returned labels_out will be None.

Design goals:
 - Deterministic behavior when `seed` is provided (useful for reproducible runs).
 - Lightweight, dependency-free (only numpy + python stdlib).
 - Composeable pipeline (Compose, RandomApply, RandomChoice, etc).
 - Useful primitives: rotation (Z or full SO(3)), scale, jitter, translation,
   dropout, random flip, cutout (random spherical hole), elastic distortion,
   and color jitter (if RGB channels present).
"""

from typing import Optional, Tuple, Sequence, Callable, List, Union
import numpy as np
import random
import math


Array = np.ndarray


# -------------------------
# Utilities
# -------------------------
def _rng_from_seed(seed: Optional[int]):
    """Return a tuple (py_random, np_random) seeded deterministically if seed given."""
    if seed is None:
        return random, np.random
    pr = random.Random(seed)
    # create a numpy RandomState seeded from python random to avoid correlated sequences
    np_seed = pr.randint(0, 2**31 - 1)
    return pr, np.random.RandomState(np_seed)


def _ensure_float32(points: Array) -> Array:
    return points.astype(np.float32, copy=False)


def _split_points_labels(points: Array, labels: Optional[Array]) -> Tuple[Array, Optional[Array]]:
    if labels is None:
        return points, None
    labels = np.asarray(labels)
    if labels.shape[0] != points.shape[0]:
        raise ValueError("labels must have same first-dimension as points")
    return points, labels


# -------------------------
# Basic transforms (classes)
# -------------------------
class Compose:
    """Compose transforms sequentially.
    Each transform must be callable(points, labels=None, seed=None) -> (points, labels).
    """
    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        for i, t in enumerate(self.transforms):
            s = None if seed is None else (seed + i)  # vary per-transform for determinism
            points, labels = t(points, labels, seed=s)
        return points, labels


class RandomApply:
    """Apply a transform with probability p."""
    def __init__(self, transform: Callable, p: float = 0.5):
        assert 0.0 <= p <= 1.0
        self.transform = transform
        self.p = p

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        pr, np_rs = _rng_from_seed(seed)
        if pr.random() < self.p:
            s = pr.randint(0, 2**31 - 1)
            return self.transform(points, labels, seed=s)
        return points, labels


class RandomChoice:
    """Choose one transform from a list with equal probability."""
    def __init__(self, transforms: Sequence[Callable]):
        assert len(transforms) > 0
        self.transforms = list(transforms)

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        pr, _ = _rng_from_seed(seed)
        idx = pr.randrange(len(self.transforms))
        s = None if seed is None else (seed + idx)
        return self.transforms[idx](points, labels, seed=s)


# -------------------------
# Concrete augmentation primitives
# -------------------------
class RotateZ:
    """Rotate point cloud around Z axis by a random angle in [-max_angle, max_angle]."""
    def __init__(self, max_angle: float = math.pi, deterministic: bool = False):
        self.max_angle = float(max_angle)
        self.deterministic = deterministic

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        pr, _ = _rng_from_seed(seed)
        angle = pr.uniform(-self.max_angle, self.max_angle) if not self.deterministic else self.max_angle
        ca = math.cos(angle)
        sa = math.sin(angle)
        R = np.array([[ca, -sa, 0.0],
                      [sa,  ca, 0.0],
                      [0.0, 0.0, 1.0]], dtype=np.float32)
        pts = _ensure_float32(points)
        pts[:, :3] = pts[:, :3] @ R.T
        return pts, labels


class RandomRotation:
    """Apply a random SO(3) rotation (uniformly sampled)."""
    def __init__(self):
        pass

    @staticmethod
    def _random_rotation_matrix(prng: random.Random):
        # Using method from "Uniform Random Rotations", Shoemake (quaternion sampling)
        u1 = prng.random()
        u2 = prng.random()
        u3 = prng.random()
        q1 = math.sqrt(1 - u1) * math.sin(2 * math.pi * u2)
        q2 = math.sqrt(1 - u1) * math.cos(2 * math.pi * u2)
        q3 = math.sqrt(u1) * math.sin(2 * math.pi * u3)
        q4 = math.sqrt(u1) * math.cos(2 * math.pi * u3)
        # quaternion to matrix
        q = np.array([q1, q2, q3, q4], dtype=np.float32)
        x, y, z, w = q
        R = np.array([
            [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
            [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
            [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)]
        ], dtype=np.float32)
        return R

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        pr, _ = _rng_from_seed(seed)
        R = self._random_rotation_matrix(pr)
        pts = _ensure_float32(points)
        pts[:, :3] = pts[:, :3] @ R.T
        return pts, labels


class Scale:
    """Uniform scaling by a random factor in [min_scale, max_scale]."""
    def __init__(self, min_scale: float = 0.95, max_scale: float = 1.05):
        assert min_scale > 0 and max_scale > 0 and max_scale >= min_scale
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        pr, _ = _rng_from_seed(seed)
        s = pr.uniform(self.min_scale, self.max_scale)
        pts = _ensure_float32(points)
        pts[:, :3] = pts[:, :3] * s
        return pts, labels


class Translate:
    """Add small isotropic translation ~ N(0, translate_std^2)."""
    def __init__(self, translate_std: float = 0.005):
        self.translate_std = float(translate_std)

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        _, npr = _rng_from_seed(seed)
        t = npr.normal(loc=0.0, scale=self.translate_std, size=(1, 3)).astype(np.float32)
        pts = _ensure_float32(points)
        pts[:, :3] = pts[:, :3] + t
        return pts, labels


class Jitter:
    """Per-point Gaussian jitter clipped to +/- clip."""
    def __init__(self, sigma: float = 0.005, clip: float = 0.02):
        self.sigma = float(sigma)
        self.clip = float(clip)

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        _, npr = _rng_from_seed(seed)
        jitter = npr.normal(0.0, self.sigma, size=points[:, :3].shape).astype(np.float32)
        jitter = np.clip(jitter, -self.clip, self.clip)
        pts = _ensure_float32(points)
        pts[:, :3] = pts[:, :3] + jitter
        return pts, labels


class RandomPointDropout:
    """Randomly drop up to dropout_ratio fraction of points (by sampling)."""
    def __init__(self, max_dropout_ratio: float = 0.05):
        assert 0.0 <= max_dropout_ratio < 1.0
        self.max_dropout_ratio = float(max_dropout_ratio)

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        pr, npr = _rng_from_seed(seed)
        ratio = pr.uniform(0.0, self.max_dropout_ratio)
        n = points.shape[0]
        keep_n = int(math.ceil(n * (1.0 - ratio)))
        if keep_n == n:
            return points, labels
        idx = npr.choice(n, keep_n, replace=False)
        idx.sort()
        pts = points[idx, :].astype(np.float32)
        lbl = labels[idx] if labels is not None else None
        return pts, lbl


class RandomFlip:
    """Random flip along x and/or y axes with independent probabilities."""
    def __init__(self, prob_x: float = 0.0, prob_y: float = 0.0):
        self.prob_x = prob_x
        self.prob_y = prob_y

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        pr, _ = _rng_from_seed(seed)
        pts = _ensure_float32(points)
        if pr.random() < self.prob_x:
            pts[:, 0] = -pts[:, 0]
        if pr.random() < self.prob_y:
            pts[:, 1] = -pts[:, 1]
        return pts, labels


class RandomCutoutSphere:
    """Remove points inside a random sphere (cutout) — useful to simulate missing regions."""
    def __init__(self, max_radius: float = 0.2, p: float = 0.5):
        self.max_radius = float(max_radius)
        self.p = float(p)

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        pr, npr = _rng_from_seed(seed)
        if pr.random() > self.p:
            return points, labels
        pts = _ensure_float32(points)
        # pick random center inside the bounding box
        mins = pts[:, :3].min(axis=0)
        maxs = pts[:, :3].max(axis=0)
        center = npr.uniform(low=mins, high=maxs).astype(np.float32)
        r = pr.uniform(0.0, self.max_radius)
        dist = np.linalg.norm(pts[:, :3] - center[None, :], axis=1)
        mask_keep = dist > r
        if mask_keep.sum() == 0:
            # avoid empty pointcloud: keep at least one
            mask_keep[0] = True
        pts2 = pts[mask_keep]
        lbl2 = labels[mask_keep] if labels is not None else None
        return pts2, lbl2


class ElasticDistortion:
    """
    Elastic distortion (introduced for point clouds in various works).

    Practical implementation:
     - generate a coarse noise grid and convolve with gaussian kernel (approx)
     - interpolate displacements to point coordinates using trilinear weights

    Note: For performance this implementation uses a simple coarse grid + trilinear interpolation.
    """
    def __init__(self, granularity: float = 0.2, magnitude: float = 0.4):
        self.granularity = float(granularity)
        self.magnitude = float(magnitude)

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        _, npr = _rng_from_seed(seed)
        pts = _ensure_float32(points)
        coords = pts[:, :3]
        # compute bounding box
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        # grid sizes
        dx = self.granularity
        if dx <= 0:
            return pts, labels
        gx = int(np.ceil((maxs[0] - mins[0]) / dx)) + 3
        gy = int(np.ceil((maxs[1] - mins[1]) / dx)) + 3
        gz = int(np.ceil((maxs[2] - mins[2]) / dx)) + 3
        # random noise grid
        noise = npr.normal(size=(gx, gy, gz, 3)).astype(np.float32)
        # smooth noise by simple local averaging (3x3x3)
        kernel = np.ones((3, 3, 3, 1), dtype=np.float32) / 27.0
        # pad noise for convolution via numpy (slow but ok for moderate sizes)
        # replicate padding
        pad = 1
        padded = np.pad(noise, ((pad, pad), (pad, pad), (pad, pad), (0, 0)), mode='wrap')
        smoothed = np.empty_like(noise)
        for i in range(gx):
            for j in range(gy):
                for k in range(gz):
                    smoothed[i, j, k] = padded[i:i+3, j:j+3, k:k+3].mean(axis=(0, 1, 2))
        # map points to grid coordinates
        grid_coords = (coords - mins) / dx  # (N,3)
        # trilinear interpolation of displacements
        def trilinear_interp(grid, pts_gc):
            N = pts_gc.shape[0]
            out = np.zeros((N, 3), dtype=np.float32)
            gx_, gy_, gz_, _ = grid.shape
            for idx in range(N):
                x, y, z = pts_gc[idx]
                # floor
                i0 = int(np.floor(x))
                j0 = int(np.floor(y))
                k0 = int(np.floor(z))
                fx = x - i0
                fy = y - j0
                fz = z - k0
                # clamp indices
                i0 = np.clip(i0, 0, gx_ - 2)
                j0 = np.clip(j0, 0, gy_ - 2)
                k0 = np.clip(k0, 0, gz_ - 2)
                # gather 8 corners
                c000 = grid[i0  , j0  , k0  ]
                c100 = grid[i0+1, j0  , k0  ]
                c010 = grid[i0  , j0+1, k0  ]
                c001 = grid[i0  , j0  , k0+1]
                c101 = grid[i0+1, j0  , k0+1]
                c011 = grid[i0  , j0+1, k0+1]
                c110 = grid[i0+1, j0+1, k0  ]
                c111 = grid[i0+1, j0+1, k0+1]
                c00 = c000 * (1-fx) + c100 * fx
                c01 = c001 * (1-fx) + c101 * fx
                c10 = c010 * (1-fx) + c110 * fx
                c11 = c011 * (1-fx) + c111 * fx
                c0 = c00 * (1-fy) + c10 * fy
                c1 = c01 * (1-fy) + c11 * fy
                c = c0 * (1-fz) + c1 * fz
                out[idx] = c
            return out

        displacements = trilinear_interp(smoothed, grid_coords) * self.magnitude
        pts[:, :3] = pts[:, :3] + displacements
        return pts, labels


class ColorJitter:
    """Simple color jitter for point clouds with color channels in columns 3.."""
    def __init__(self, brightness: float = 0.1, contrast: float = 0.1, saturation: float = 0.1):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, points: Array, labels: Optional[Array] = None, seed: Optional[int] = None):
        # Expect points shape (N, >=6) where cols 3..5 = RGB in [0,1] or [0,255]
        if points.shape[1] < 6:
            return points, labels
        pr, npr = _rng_from_seed(seed)
        pts = _ensure_float32(points)
        rgb = pts[:, 3:6].astype(np.float32)
        # brightness
        if self.brightness > 0:
            b = pr.uniform(-self.brightness, self.brightness)
            rgb = rgb + b
        # contrast
        if self.contrast > 0:
            c = pr.uniform(1.0 - self.contrast, 1.0 + self.contrast)
            mean = rgb.mean(axis=0, keepdims=True)
            rgb = (rgb - mean) * c + mean
        # saturation: convert to gray, interpolate
        if self.saturation > 0:
            s = pr.uniform(1.0 - self.saturation, 1.0 + self.saturation)
            gray = (rgb * np.array([0.2989, 0.5870, 0.1140], dtype=np.float32)).sum(axis=1, keepdims=True)
            rgb = rgb * s + gray * (1 - s)
        pts[:, 3:6] = rgb
        return pts, labels


# -------------------------
# Common pipelines / helpers
# -------------------------
def default_train_augmentor() -> Compose:
    """
    Typical training augmentation pipeline used in the implementation roadmap:
      - random rotation around Z
      - uniform scaling
      - small translation
      - per-point jitter
      - random dropout (small)
      - random spherical cutout sometimes
    """
    return Compose([
        RandomApply(RotateZ(max_angle=math.pi), p=1.0),
        RandomApply(Scale(0.95, 1.05), p=1.0),
        RandomApply(Translate(translate_std=0.005), p=0.8),
        RandomApply(Jitter(sigma=0.005, clip=0.02), p=1.0),
        RandomApply(RandomPointDropout(max_dropout_ratio=0.05), p=0.5),
        RandomApply(RandomCutoutSphere(max_radius=0.15, p=0.5), p=0.5),
    ])


def default_val_augmentor() -> Compose:
    """Validation: minimal augmentation (none) but kept for API compatibility."""
    return Compose([])


# -------------------------
# Example / Smoke test
# -------------------------
if __name__ == "__main__":
    # small smoke test
    N = 1024
    pts = np.random.rand(N, 3).astype(np.float32)
    labels = np.zeros((N,), dtype=np.int64)

    aug = default_train_augmentor()
    pts_aug, lbl_aug = aug(pts, labels, seed=42)
    print("Original points:", pts.shape, "Augmented points:", pts_aug.shape)
    # test elastic distortion
    el = ElasticDistortion(granularity=0.2, magnitude=0.05)
    pts_el, _ = el(pts, labels, seed=123)
    print("Elastic-distorted points:", pts_el.shape)
