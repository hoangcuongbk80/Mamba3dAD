# src/utils/viz.py
"""
Visualization utilities for point-cloud anomaly detection.

Provides lightweight functions to:
 - save point clouds to simple ASCII PLY
 - plot 3D scatter (matplotlib) colored by scores or labels
 - visualize patch -> point overlays (coloring points by patch score)
 - visualize slot centers and slot scores overlaid on points
 - optional Open3D viewer if open3d is installed (used when available)

Notes
-----
- This module uses only numpy + matplotlib by default to avoid heavy dependencies.
- If open3d is available it will be used for nicer interactive visualization.
- Functions are synchronous and save files to disk or display inline (matplotlib).
"""

from typing import Optional, Tuple, Sequence, Iterable, Any
import os

import numpy as np

# matplotlib for plotting
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3d projection

# optional Open3D for interactive viewing & nicer PLY writing
try:
    import open3d as o3d  # type: ignore
    _HAS_OPEN3D = True
except Exception:
    _HAS_OPEN3D = False


def _ensure_numpy(x):
    """Convert torch tensor or numpy-like to numpy float32 array."""
    if x is None:
        return None
    try:
        # torch tensor
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    arr = np.asarray(x)
    return arr


def save_point_cloud_ply(
    path: str,
    points: Sequence[float],
    colors: Optional[Sequence[float]] = None,
    normals: Optional[Sequence[float]] = None,
    ascii: bool = True,
) -> None:
    """
    Save a point cloud to a minimal PLY file ( ASCII or binary not implemented here for simplicity).

    Args:
        path: output filename (recommended .ply)
        points: (N,3) array-like
        colors: optional (N,3) array-like with values in [0,1] or [0,255]
        normals: optional (N,3) normals
        ascii: whether to write ASCII PLY (True). Binary not implemented.
    """
    pts = _ensure_numpy(points).astype(np.float32)
    assert pts.ndim == 2 and pts.shape[1] >= 3, "points must be (N,3)"
    N = pts.shape[0]
    cols = None
    if colors is not None:
        cols = _ensure_numpy(colors).astype(np.float32)
        if cols.ndim == 1:
            cols = np.tile(cols.reshape(1, -1), (N, 1))
        assert cols.shape[0] == N and cols.shape[1] >= 3, "colors must be (N,3)"
        # normalize to 0..255 ints
        if cols.max() <= 1.0:
            cols = (cols * 255.0).astype(np.int32)
        else:
            cols = cols.astype(np.int32)
        cols = np.clip(cols[:, :3], 0, 255)
    norms = None
    if normals is not None:
        norms = _ensure_numpy(normals).astype(np.float32)
        assert norms.shape[0] == N and norms.shape[1] >= 3

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        # header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if norms is not None:
            f.write("property float nx\nproperty float ny\nproperty float nz\n")
        if cols is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        # body
        for i in range(N):
            line = f"{pts[i,0]:.6f} {pts[i,1]:.6f} {pts[i,2]:.6f}"
            if norms is not None:
                line += f" {norms[i,0]:.6f} {norms[i,1]:.6f} {norms[i,2]:.6f}"
            if cols is not None:
                r, g, b = int(cols[i,0]), int(cols[i,1]), int(cols[i,2])
                line += f" {r} {g} {b}"
            f.write(line + "\n")


def plot_point_cloud(
    points: Sequence[float],
    colors: Optional[Sequence[float]] = None,
    cmap: str = "viridis",
    s: int = 3,
    title: Optional[str] = None,
    show: bool = True,
    save_path: Optional[str] = None,
    elev: float = 20,
    azim: float = -60,
    figsize: Tuple[int, int] = (8, 6),
    alpha: float = 1.0,
) -> plt.Figure:
    """
    Plot a 3D scatter of points colored by `colors` using matplotlib's mplot3d.

    Args:
        points: (N,3)
        colors: (N,) scalar scores or (N,3) RGB colors in [0,1] or [0,255]
        cmap: colormap name used when colors is 1D
        s: marker size
        title: optional title
        show: whether to call plt.show()
        save_path: if provided save the figure to this path
        elev, azim: camera elevation and azimuth
        figsize: figure size in inches
        alpha: marker alpha

    Returns:
        matplotlib Figure
    """
    pts = _ensure_numpy(points)
    assert pts.ndim == 2 and pts.shape[1] >= 3, "points must be (N,3)"
    N = pts.shape[0]

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    if colors is None:
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=s, alpha=alpha)
    else:
        cols = _ensure_numpy(colors)
        if cols.ndim == 1 or cols.shape[1] == 1:
            # scalar colors -> use colormap
            sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=cols.ravel(), cmap=cmap, s=s, alpha=alpha)
            fig.colorbar(sc, ax=ax, shrink=0.6)
        else:
            # RGB colors
            rgb = cols[:, :3]
            if rgb.max() > 1.0:
                rgb = np.clip(rgb / 255.0, 0.0, 1.0)
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=rgb, s=s, alpha=alpha)

    ax.view_init(elev=elev, azim=azim)
    if title:
        ax.set_title(title)
    ax.set_axis_off()
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=200)
    if show:
        plt.show()
    return fig


def visualize_patch_overlay(
    points: Sequence[float],
    patch_indices: Sequence[Iterable[int]],
    patch_scores: Sequence[float],
    normalize: bool = True,
    cmap: str = "viridis",
    point_size: int = 3,
    title: Optional[str] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Visualize point cloud where each point receives the max score across patches covering it.

    Args:
        points: (N,3)
        patch_indices: sequence (T,) where each element is iterable of point indices for patch t.
                       Or a (T,K) array-like.
        patch_scores: (T,) scalar score per patch
    """
    pts = _ensure_numpy(points)
    N = pts.shape[0]
    # normalize patch_scores
    scores = np.asarray(patch_scores).ravel()
    T = scores.shape[0]

    # build per-point score as max over covering patches
    point_score = np.zeros((N,), dtype=np.float32) - 1e9  # initialize low so max works
    # support patch_indices as array (T,K) or list of iterables
    if isinstance(patch_indices, np.ndarray) and patch_indices.ndim == 2:
        for t in range(patch_indices.shape[0]):
            idxs = patch_indices[t]
            valid = (idxs >= 0)
            if np.any(valid):
                point_score[idxs[valid]] = np.maximum(point_score[idxs[valid]], float(scores[t]))
    else:
        for t, idxs in enumerate(patch_indices):
            idxs_arr = np.asarray(list(idxs), dtype=np.int64)
            if idxs_arr.size == 0:
                continue
            point_score[idxs_arr] = np.maximum(point_score[idxs_arr], float(scores[t]))

    # replace untouched points (still -1e9) with min score
    if np.any(point_score < -1e8):
        min_s = np.nanmin(scores) if scores.size > 0 else 0.0
        point_score[point_score < -1e8] = min_s

    if normalize:
        # map to 0..1 for visualization
        mn, mx = np.nanmin(point_score), np.nanmax(point_score)
        if mx - mn > 1e-6:
            point_score_vis = (point_score - mn) / (mx - mn)
        else:
            point_score_vis = np.zeros_like(point_score)
    else:
        point_score_vis = point_score

    return plot_point_cloud(
        pts,
        colors=point_score_vis,
        cmap=cmap,
        s=point_size,
        title=title or "Patch overlay",
        show=show,
        save_path=save_path,
    )


def visualize_slots(
    points: Sequence[float],
    slot_centers: Sequence[float],
    slot_scores: Optional[Sequence[float]] = None,
    slot_colors: Optional[Sequence[float]] = None,
    point_size: int = 2,
    slot_marker_size: int = 30,
    cmap: str = "viridis",
    show: bool = True,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Visualize slots (centers) overlaid on the point cloud. Slot markers are larger and optionally colored by score.

    Args:
        points: (N,3)
        slot_centers: (S,3)
        slot_scores: (S,) scalar per-slot score (used to color)
        slot_colors: (S,3) explicit RGB values
    """
    pts = _ensure_numpy(points)
    centers = _ensure_numpy(slot_centers)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    # points
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=point_size, c='lightgray', alpha=0.6)
    # slots
    if slot_colors is not None:
        rgb = _ensure_numpy(slot_colors)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], s=slot_marker_size, c=rgb, depthshade=True)
    elif slot_scores is not None:
        sc = _ensure_numpy(slot_scores).ravel()
        pcm = ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], s=slot_marker_size, c=sc, cmap=cmap)
        fig.colorbar(pcm, ax=ax, shrink=0.6)
    else:
        ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], s=slot_marker_size, c='red')

    ax.set_axis_off()
    if title:
        ax.set_title(title)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=200)
    if show:
        plt.show()
    return fig


def try_open3d_view(points: Sequence[float], colors: Optional[Sequence[float]] = None, window_name: str = "pc"):
    """
    If open3d is available, open an interactive visualizer showing the point cloud.
    """
    if not _HAS_OPEN3D:
        raise RuntimeError("open3d is not installed")
    pts = _ensure_numpy(points).astype(np.float32)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts[:, :3])
    if colors is not None:
        cols = _ensure_numpy(colors)
        if cols.ndim == 1 or cols.shape[1] == 1:
            # map scalar to colormap
            import matplotlib.cm as cm
            norm = (cols - cols.min()) / (cols.max() - cols.min() + 1e-12)
            cmap = cm.get_cmap("viridis")
            rgb = cmap(norm)[:, :3]
            pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float32))
        else:
            rgb = cols[:, :3]
            if rgb.max() > 1.0:
                rgb = (rgb / 255.0).astype(np.float32)
            pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float32))
    o3d.visualization.draw([pc], window_name=window_name)


# -------------------------
# Small smoke test
# -------------------------
if __name__ == "__main__":
    # create toy sphere
    import numpy as np
    np.random.seed(0)
    N = 2000
    pts = np.random.randn(N, 3).astype(np.float32)
    scores = np.linalg.norm(pts, axis=1)
    fig = plot_point_cloud(pts, colors=scores, show=False, save_path=None, title="Toy sphere")
    print("Plotted toy point cloud.")
    # save ply
    save_point_cloud_ply("test_pc.ply", pts, colors=np.stack([scores, scores, scores], axis=1))
    print("Saved test_pc.ply")
