"""
Temporal ground-height mapping + map-based obstacle labelling (pose-assisted).

==============================================================================
ARCHITECTURE BOUNDARY
==============================================================================
This module sits *outside* the one-shot TRAVEL pipeline (`pipeline.run_fast`):
it never changes how a single frame is segmented.  It consumes, per frame,

  * the raw points in the sensor/base frame,
  * the frame's pose ``T_world_base`` (4x4, from localization or odometry), and
  * (optionally) the one-shot TRAVEL labels of that frame,

and maintains a world-fixed 2.5D ground-height map.  Points are then labelled by
their height above the *prior* map (built from earlier frames), which is

  * more sensitive: the map ground is not lifted by the obstacle being judged,
    so low obstacles (lying mannequin, debris ~0.2-0.4 m) are separated with a
    0.1 m threshold, and
  * cheaper: a map lookup is O(N) vectorized, so the one-shot TRAVEL run can be
    throttled (``oneshot_interval``) and only needed to grow the map.

Where the map has no estimate yet, the one-shot TRAVEL label is used unchanged.

Map representation
------------------
A rolling (toroidal) dense grid of ``N x N`` cells at ``resolution`` metres:
global cell (gx, gy) lives in slot (gx mod N, gy mod N) and the slot remembers
which global cell it holds (``key``), so moving the ego needs no copying and
memory is constant.  Each cell stores a ground height ``h`` and a confidence
weight ``w`` (decayed sum of frame observations, capped at ``max_weight``).

Map update (anti-pollution)
---------------------------
Per frame, ground-labelled points are averaged per cell into one observation.
An observation is fused only if

  1. it agrees with a robust local plane fitted to the *neighbouring* cells of
     the same frame (``neighbor_gate``).  A low obstacle that one-shot TRAVEL
     absorbed into ground sticks out of the surrounding road and is rejected;
  2. it agrees with the existing map within ``map_gate`` (symmetric).

Weights decay every frame (``decay``): the map is a short memory of the last
few frames.  Pose inconsistency between frames therefore cannot accumulate,
and a wrong cell (e.g. an object that moved) fades out and is re-initialised.

Registration
------------
Localization z / pitch / roll errors (and body pitch while braking) tilt a
whole frame against the map (0.1 deg of pitch = 10 cm at 60 m).  Each frame
fits ``hag = c0 + c1*x + c2*y`` on trusted ground points within
``reg_max_range`` and removes it for labelling.  The map integrates the pose
as given, so the correction never feeds back into the map datum (integrating
corrected frames, or any asymmetric update rule, made the datum drift).
==============================================================================
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import correlate1d

from .config import GlobalConfig, TemporalMapConfig
from .fast import LABEL_GROUND, LABEL_NON_GROUND, LABEL_UNKNOWN

_EMPTY_KEY = np.iinfo(np.int64).min
_KEY_STRIDE = np.int64(1 << 32)


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to (N, >=3) points; returns float64 (N, 3)."""
    p = np.asarray(points[:, :3], dtype=np.float64)
    return p @ T[:3, :3].T + T[:3, 3]


class GroundHeightMap:
    """Rolling 2.5D ground-height grid in a world-fixed frame."""

    def __init__(self, cfg: TemporalMapConfig):
        self.cfg = cfg
        self.res = float(cfg.resolution)
        self.N = int(np.ceil(cfg.size_m / self.res))
        self.h = np.zeros((self.N, self.N), dtype=np.float64)
        self.w = np.zeros((self.N, self.N), dtype=np.float64)
        self.key = np.full((self.N, self.N), _EMPTY_KEY, dtype=np.int64)
        r = int(cfg.neighbor_radius)
        # 1-D taps of the separable neighbourhood kernels (offsets -r..r).
        off = np.arange(-r, r + 1, dtype=np.float64)
        self._taps = {"1": np.ones_like(off), "d": off, "dd": off * off}

    # ------------------------------------------------------------------ cells
    def _cells(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = np.floor(xy / self.res).astype(np.int64)
        return g[:, 0], g[:, 1], g[:, 0] * _KEY_STRIDE + g[:, 1]

    def recenter(self, ego_xy: np.ndarray) -> None:
        """Clear slots holding cells outside the window centred on the ego.

        Afterwards every valid slot holds the unique global cell of the window that
        maps to it, so queries within ``size_m / 2`` of the ego need no key check.
        """
        occupied = self.key != _EMPTY_KEY
        if not occupied.any():
            return
        k = self.key[occupied]
        gx = np.floor_divide(k + (_KEY_STRIDE >> 1), _KEY_STRIDE)
        gy = k - gx * _KEY_STRIDE
        e = np.floor(np.asarray(ego_xy[:2]) / self.res).astype(np.int64)
        half = self.N // 2
        out = (np.abs(gx - e[0]) >= half) | (np.abs(gy - e[1]) >= half)
        if out.any():
            idx = np.flatnonzero(occupied)[out]
            self.key.ravel()[idx] = _EMPTY_KEY
            self.w.ravel()[idx] = 0.0

    @property
    def num_valid_cells(self) -> int:
        return int(((self.key != _EMPTY_KEY) & (self.w >= self.cfg.min_weight)).sum())

    # ------------------------------------------------------------------ query
    def query(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Bilinear ground height at world xy; invalid corners are dropped and re-normalised.

        Requires ``recenter`` to have been called for an ego within ``size_m / 2 - 1 cell``
        of every queried point.  Returns (z, valid) with z = nan where no corner is valid.
        """
        u = xy / self.res - 0.5                      # cell centres sit at (g + 0.5) * res
        g0 = np.floor(u).astype(np.int64)
        f = u - g0
        N = self.N
        bx = g0[:, 0] % N
        by = g0[:, 1] % N
        bx1 = np.where(bx == N - 1, 0, bx + 1)
        by1 = np.where(by == N - 1, 0, by + 1)
        ok = (self.w >= self.cfg.min_weight).ravel()
        h = self.h.ravel()
        fx, fy = f[:, 0], f[:, 1]
        num = np.zeros(len(xy))
        den = np.zeros(len(xy))
        for sx, wx in ((bx, 1.0 - fx), (bx1, fx)):
            row = sx * N
            for sy, wy in ((by, 1.0 - fy), (by1, fy)):
                flat = row + sy
                wgt = wx * wy * ok[flat]
                num += wgt * h[flat]
                den += wgt
        valid = den > 1e-6
        z = np.full(len(xy), np.nan)
        z[valid] = num[valid] / den[valid]
        return z, valid

    def query_coarse(self, xy: np.ndarray, radius: int) -> Tuple[np.ndarray, np.ndarray]:
        """Neighbourhood-mean ground height ((2r+1)^2 cells) at world xy, for points the
        bilinear query cannot serve (e.g. walls standing on unmapped cells)."""
        ok = (self.w >= self.cfg.min_weight).astype(np.float64)
        taps = np.ones(2 * radius + 1)
        def box(a):
            return correlate1d(correlate1d(a, taps, axis=0, mode="wrap"), taps, axis=1, mode="wrap")
        cnt = box(ok)
        hs = box(ok * self.h)
        g = np.floor(xy / self.res).astype(np.int64)
        flat = (g[:, 0] % self.N) * self.N + (g[:, 1] % self.N)
        c = cnt.ravel()[flat]
        valid = c > 0
        z = np.full(len(xy), np.nan)
        z[valid] = hs.ravel()[flat][valid] / c[valid]
        return z, valid

    # -------------------------------------------------------------- integrate
    def integrate(self, ground_world: np.ndarray, ranges: Optional[np.ndarray] = None) -> Dict[str, int]:
        """Fuse one frame's ground points (world frame, (M, 3)) into the map.

        ``ranges`` (M,) is each point's distance from the sensor; near views get more weight.
        """
        cfg = self.cfg
        stats = {"obs_cells": 0, "rejected_neighbor": 0, "rejected_map": 0, "fused": 0, "reset": 0}
        if len(ground_world) == 0:
            return stats
        gx, gy, key = self._cells(ground_world[:, :2])
        ix, iy = gx % self.N, gy % self.N
        flat = ix * self.N + iy
        n = self.N * self.N
        cnt = np.bincount(flat, minlength=n).reshape(self.N, self.N).astype(np.float64)
        zsum = np.bincount(flat, ground_world[:, 2], minlength=n).reshape(self.N, self.N)
        if ranges is not None:
            rsum = np.bincount(flat, ranges, minlength=n).reshape(self.N, self.N)
        # Global cell held by each observed slot (a frame spans < size_m, so no aliasing).
        okey = np.full(n, _EMPTY_KEY, dtype=np.int64)
        okey[flat] = key
        okey = okey.reshape(self.N, self.N)

        # Upper-trimmed cell mean: drop points more than `trim_above` over the plain
        # mean, so a cell partly covering a low obstacle is not lifted.
        if cfg.trim_above > 0:
            zm = (zsum / np.maximum(cnt, 1.0)).ravel()
            low = ground_world[:, 2] <= zm[flat] + cfg.trim_above
            cnt = np.bincount(flat[low], minlength=n).reshape(self.N, self.N).astype(np.float64)
            zsum = np.bincount(flat[low], ground_world[low, 2], minlength=n).reshape(self.N, self.N)
            if ranges is not None:
                rsum = np.bincount(flat[low], ranges[low], minlength=n).reshape(self.N, self.N)
        obs = cnt >= cfg.min_points_cell
        stats["obs_cells"] = int(obs.sum())
        zo = np.where(obs, zsum / np.maximum(cnt, 1.0), 0.0)

        # 1) Neighbourhood consistency: robust local plane from the same frame's
        #    neighbouring observations (2 passes; 2nd pass drops outlier neighbours).
        inlier = obs.copy()
        pred = None
        nb = None
        for _ in range(2):
            pred, nb = self._neighbor_plane(zo, inlier, obs)
            judged = obs & (nb >= cfg.min_neighbors)
            inlier = obs & ~(judged & (np.abs(zo - pred) > cfg.neighbor_gate))
        bad_nb = judged & (np.abs(zo - pred) > cfg.neighbor_gate)
        stats["rejected_neighbor"] = int(bad_nb.sum())
        accept = obs & ~bad_nb

        # 2) Agreement with the existing map (symmetric gate).  Wrong cells are not
        #    overwritten here; they lose weight through `decay` and are then reset.
        same = self.key == okey
        known = same & (self.w >= cfg.min_weight)
        bad_map = accept & known & (np.abs(zo - self.h) > cfg.map_gate)
        stats["rejected_map"] = int(bad_map.sum())
        accept &= ~bad_map

        # 3) Fuse (weighted running mean, capped weight => slow forgetting).
        w_obs = np.minimum(1.0, cnt / float(cfg.n_ref_points))
        if ranges is not None:
            rc = rsum / np.maximum(cnt, 1.0)
            w_obs = w_obs / (1.0 + (rc / cfg.obs_range_ref) ** 2)
        self.w *= cfg.decay
        reset = accept & (~same | (self.w < cfg.min_weight))
        upd = accept & ~reset
        self.h[reset] = zo[reset]
        self.w[reset] = w_obs[reset]
        self.key[reset] = okey[reset]
        wn = self.w[upd] + w_obs[upd]
        self.h[upd] += w_obs[upd] * (zo[upd] - self.h[upd]) / wn
        self.w[upd] = np.minimum(wn, cfg.max_weight)
        stats["fused"] = int(accept.sum())
        stats["reset"] = int(reset.sum())
        return stats

    def _sep(self, a: np.ndarray, tx: str, ty: str) -> np.ndarray:
        """Separable correlation with taps tx (axis 0) and ty (axis 1); toroidal grid => wrap."""
        b = correlate1d(a, self._taps[tx], axis=0, mode="wrap")
        return correlate1d(b, self._taps[ty], axis=1, mode="wrap")

    def _neighbor_plane(self, z: np.ndarray, m: np.ndarray, at: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Least-squares plane z = a + b*dx + c*dy over neighbour cells (centre excluded),
        evaluated at the centre, for the cells in mask ``at``.  Returns (pred, n_neighbours)
        as full grids (pred is 0 outside ``at``)."""
        mf = m.astype(np.float64)
        mz = mf * z
        # Only the "1" kernel has a non-zero centre tap: subtract the cell itself.
        S1 = self._sep(mf, "1", "1") - mf
        Sz = self._sep(mz, "1", "1") - mz
        pred = np.zeros_like(z)
        if not at.any():
            return pred, S1
        sel = lambda a: a[at]  # noqa: E731
        Sx, Sy = sel(self._sep(mf, "d", "1")), sel(self._sep(mf, "1", "d"))
        Sxx, Syy = sel(self._sep(mf, "dd", "1")), sel(self._sep(mf, "1", "dd"))
        Sxy = sel(self._sep(mf, "d", "d"))
        Sxz, Syz = sel(self._sep(mz, "d", "1")), sel(self._sep(mz, "1", "d"))
        s1, sz = S1[at], Sz[at]
        # Cramer's rule for a in [[s1,Sx,Sy],[Sx,Sxx,Sxy],[Sy,Sxy,Syy]] @ [a,b,c] = [sz,Sxz,Syz]
        det = (s1 * (Sxx * Syy - Sxy * Sxy) - Sx * (Sx * Syy - Sxy * Sy) + Sy * (Sx * Sxy - Sxx * Sy))
        det_a = (sz * (Sxx * Syy - Sxy * Sxy) - Sx * (Sxz * Syy - Sxy * Syz) + Sy * (Sxz * Sxy - Sxx * Syz))
        mean = sz / np.maximum(s1, 1e-9)
        # Fall back to the neighbour mean when the system is ill-conditioned (collinear / few).
        good = (s1 >= 3) & (np.abs(det) > 1e-6)
        pred[at] = np.where(good, det_a / np.where(good, det, 1.0), mean)
        return pred, S1


@dataclass
class TemporalResult:
    labels: np.ndarray                      # (N,) int8: -1 UNKNOWN, 0 NON_GROUND, 1 GROUND
    height_above_ground: np.ndarray         # (N,) float, nan where the map has no estimate
    map_valid: np.ndarray                   # (N,) bool: labelled from the prior map
    oneshot_labels: Optional[np.ndarray]    # (N,) int8 one-shot TRAVEL labels, None if not run this frame
    ran_oneshot: bool
    timings: Dict[str, float] = field(default_factory=dict)
    map_stats: Dict[str, int] = field(default_factory=dict)


class TemporalGroundSegmenter:
    """Pose-assisted temporal ground mapping around one-shot TRAVEL.

    Usage::

        seg = TemporalGroundSegmenter(global_cfg)      # global_cfg.temporal holds map params
        for points, T_world_base in stream:
            res = seg.process(points, T_world_base)
            res.labels           # map-based where known, one-shot TRAVEL elsewhere
            res.oneshot_labels   # unchanged one-shot output (when it ran)
    """

    def __init__(self, global_cfg: GlobalConfig, oneshot=None):
        self.global_cfg = global_cfg
        self.cfg: TemporalMapConfig = global_cfg.temporal
        self.map = GroundHeightMap(self.cfg)
        self.frame_idx = 0
        if oneshot is None:
            from .pipeline import run_fast

            def oneshot(points, cfg):
                return run_fast(points, cfg, keep_grid=False).labels
        self._oneshot = oneshot

    def process(self, points: np.ndarray, T_world_base: np.ndarray,
                run_oneshot: Optional[bool] = None) -> TemporalResult:
        cfg = self.cfg
        t = {}
        t0 = time.perf_counter()
        if run_oneshot is None:
            run_oneshot = (self.frame_idx % max(int(cfg.oneshot_interval), 1) == 0) or self.map.num_valid_cells == 0
        self.frame_idx += 1

        pw = transform_points(points, T_world_base)
        self.map.recenter(T_world_base[:2, 3])
        t["transform"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        one = self._oneshot(points, self.global_cfg) if run_oneshot else None
        t["oneshot"] = time.perf_counter() - t0

        # Label against the PRIOR map (before this frame is fused).
        t0 = time.perf_counter()
        rng = np.hypot(points[:, 0], points[:, 1])
        inq = rng <= cfg.max_label_range
        zmap = np.full(len(pw), np.nan)
        valid = np.zeros(len(pw), dtype=bool)
        zmap[inq], valid[inq] = self.map.query(pw[inq, :2])
        hag = pw[:, 2] - zmap
        t["map_query"] = time.perf_counter() - t0

        # Per-frame registration: localization z / pitch / roll errors tilt the whole
        # frame against the map (0.1 deg pitch = 10 cm at 60 m).  Fit
        # hag = c0 + c1*x + c2*y on trusted ground points and remove it.
        t0 = time.perf_counter()
        corr = np.zeros(3)
        if cfg.register and valid.any():
            ref = valid & (np.abs(hag) < cfg.reg_gate) & (rng < cfg.reg_max_range)
            if one is not None:
                ref &= one == LABEL_GROUND
            corr = self._register(points, hag, ref)
            if corr.any():
                # Labelling only: the map integrates the pose as given (no feedback loop).
                hag = hag - (corr[0] + corr[1] * points[:, 0] + corr[2] * points[:, 1])
        t["register"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        labels = np.full(len(pw), LABEL_UNKNOWN, dtype=np.int8)
        if one is not None:
            labels[:] = one
        use_map = valid
        th_up = cfg.th_obstacle + cfg.th_obstacle_per_m * rng
        obstacle = use_map & ((hag > th_up) | (hag < -cfg.th_negative))
        labels[use_map] = LABEL_GROUND
        labels[obstacle] = LABEL_NON_GROUND
        # Coarse fallback: points still UNKNOWN (no one-shot this frame, or one-shot
        # UNKNOWN) but clearly above the nearby map ground are NON_GROUND (walls, poles).
        if cfg.fallback_radius > 0:
            fb = (labels == LABEL_UNKNOWN) & inq & ~valid
            if fb.any():
                zc, vc = self.map.query_coarse(pw[fb, :2], cfg.fallback_radius)
                high = vc & (pw[fb, 2] - zc > cfg.fallback_th)
                idx = np.flatnonzero(fb)[high]
                labels[idx] = LABEL_NON_GROUND
        t["map_label"] = time.perf_counter() - t0

        # Grow / refine the map.
        t0 = time.perf_counter()
        near_map = valid & (np.abs(hag) <= cfg.th_obstacle)   # registered residual
        if one is not None:
            # One-shot ground grows the map; where the map exists it must also agree with it.
            src = (one == LABEL_GROUND) & (~valid | near_map)
        else:
            src = near_map
        stats = self.map.integrate(pw[src], rng[src])
        stats["reg_dz_mm"] = int(round(corr[0] * 1000))
        t["map_update"] = time.perf_counter() - t0

        return TemporalResult(labels=labels, height_above_ground=hag, map_valid=use_map,
                              oneshot_labels=one, ran_oneshot=bool(run_oneshot),
                              timings=t, map_stats=stats)

    def _register(self, points: np.ndarray, hag: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Robust LS fit of hag = c0 + c1*x + c2*y over ``ref`` points (2 trimmed passes)."""
        cfg = self.cfg
        idx = np.flatnonzero(ref)
        if idx.size < cfg.reg_min_points:
            return np.zeros(3)
        if idx.size > 20000:
            idx = idx[:: idx.size // 20000 + 1]
        A = np.column_stack([np.ones(idx.size), points[idx, 0], points[idx, 1]])
        y = hag[idx]
        keep = np.ones(idx.size, bool)
        c = np.zeros(3)
        for gate in (None, 0.05):
            if gate is not None:
                keep = np.abs(y - A @ c) < gate
                if keep.sum() < cfg.reg_min_points:
                    break
            c = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
        # Plausibility clamp: a few cm and a fraction of a degree.
        if abs(c[0]) > 0.3 or abs(c[1]) > 0.02 or abs(c[2]) > 0.02:
            return np.zeros(3)
        return c
