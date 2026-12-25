"""
Tests for the low-obstacle options:
  - AcceptConfig.th_dist_from_plane (point-to-plane GROUND threshold, now configurable)
  - AcceptConfig.line_eig_ratio (collinear-seed normal recovery)
  - configs/low_obstacle.yaml preset
"""
from pathlib import Path

import numpy as np
import pytest

from travel_py.config import AcceptConfig, GlobalConfig, GridConfig, SeedConfig, load_config
from travel_py.fast import LABEL_GROUND, LABEL_NON_GROUND
from travel_py.pipeline import run_fast, run_reference
from travel_py.plane import LocalPlaneEstimator
from travel_py.types import CellState

PRESET = Path(__file__).resolve().parents[1] / "configs" / "low_obstacle.yaml"


def _ring_scan(h0: float = 2.0, max_range: float = 80.0, seed: int = 0, box=None) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast a 64-beam spinning LiDAR onto flat ground (z = -h0), optionally with one box."""
    rng = np.random.default_rng(seed)
    el = np.deg2rad(np.linspace(-22.0, -0.5, 64))
    az = np.deg2rad(np.arange(0.0, 360.0, 1.0))
    E, A = np.meshgrid(el, az)
    D = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    t = h0 / -D[:, 2]
    is_obj = np.zeros(len(D), dtype=bool)
    if box is not None:
        lo, hi = np.array(box[0]), np.array(box[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            ta, tb = lo / D, hi / D
        tmin = np.nanmax(np.minimum(ta, tb), 1)
        tmax = np.nanmin(np.maximum(ta, tb), 1)
        hit = (tmax >= tmin) & (tmin > 0) & (tmin < t)
        t = np.where(hit, tmin, t)
        is_obj = hit
    P = D * t[:, None]
    keep = np.hypot(P[:, 0], P[:, 1]) < max_range
    P = P[keep] + rng.normal(0.0, 0.02, (keep.sum(), 3))
    return P, is_obj[keep]


def _cfg(**accept) -> GlobalConfig:
    return GlobalConfig(
        grid=GridConfig(resolution=5.0, origin_xy=(-85.0, -85.0), size_xy=(34, 34)),
        seed=SeedConfig(top_k=5),
        accept=AcceptConfig(max_height_diff=0.5, th_normal=0.9, **accept),
    )


class TestDefaultsUnchanged:
    def test_new_options_default_to_previous_behaviour(self):
        acc = AcceptConfig()
        assert acc.th_dist_from_plane == pytest.approx(0.2)
        assert acc.line_eig_ratio == 0.0

    def test_explicit_defaults_match_implicit(self):
        P, _ = _ring_scan()
        a = run_fast(P, _cfg(), keep_grid=False).labels
        b = run_fast(P, _cfg(th_dist_from_plane=0.2, line_eig_ratio=0.0), keep_grid=False).labels
        assert np.array_equal(a, b)


class TestThDistFromPlane:
    def test_tighter_threshold_marks_more_points_non_ground(self):
        P, _ = _ring_scan(box=((12.0, -1.0, -2.0), (13.0, 1.0, -1.7)))
        loose = run_fast(P, _cfg(th_dist_from_plane=0.2), keep_grid=False).labels
        tight = run_fast(P, _cfg(th_dist_from_plane=0.05), keep_grid=False).labels
        assert (tight == LABEL_NON_GROUND).sum() >= (loose == LABEL_NON_GROUND).sum()

    @pytest.mark.parametrize("th", [0.1, 0.3])
    def test_reference_and_fast_agree(self, th: float):
        P, _ = _ring_scan(max_range=40.0)
        P = P[::3]
        cfg = _cfg(th_dist_from_plane=th)
        assert np.array_equal(run_reference(P, cfg).labels, run_fast(P, cfg, keep_grid=False).labels)


class TestLineEigRatio:
    def test_collinear_seeds_get_vertical_normal(self):
        # One scan-ring segment on flat ground: collinear, so PCA alone leaves the
        # normal undetermined around the line axis.
        x = np.linspace(30.0, 32.0, 40)
        pts = np.column_stack([x, 0.3 * x, np.full_like(x, -2.0)])
        pts += np.random.default_rng(1).normal(0.0, 1e-4, pts.shape)
        est = LocalPlaneEstimator(min_points=3, th_weight=0.0, line_eig_ratio=0.01)
        model = est.estimate(pts)
        assert abs(model.normal[2]) > 0.99
        assert model.label == CellState.GROUND

    def test_sloped_line_keeps_its_slope(self):
        # A line rising along x: the recovered normal must stay orthogonal to it.
        x = np.linspace(0.0, 2.0, 40)
        pts = np.column_stack([x, np.zeros_like(x), 0.1 * x])
        est = LocalPlaneEstimator(min_points=3, th_weight=0.0, line_eig_ratio=0.01)
        n = est.estimate(pts).normal
        assert abs(np.dot(n, np.array([1.0, 0.0, 0.1]) / np.hypot(1.0, 0.1))) < 1e-3

    def test_far_flat_ground_false_obstacles_reduced(self):
        P, _ = _ring_scan()
        r = np.hypot(P[:, 0], P[:, 1])
        far = (r > 30.0) & (r < 60.0)
        off = run_fast(P, _cfg(), keep_grid=False).labels
        on = run_fast(P, _cfg(line_eig_ratio=0.01), keep_grid=False).labels
        ng_off = (off[far] == LABEL_NON_GROUND).mean()
        ng_on = (on[far] == LABEL_NON_GROUND).mean()
        assert ng_off > 0.2          # the failure mode exists without the option
        assert ng_on < 0.05          # and is mostly removed with it
        assert (on[far] == LABEL_GROUND).mean() > (off[far] == LABEL_GROUND).mean()

    @pytest.mark.parametrize("ratio", [0.01, 0.05])
    def test_reference_and_fast_agree(self, ratio: float):
        P, _ = _ring_scan()
        P = P[::4]
        cfg = _cfg(line_eig_ratio=ratio)
        assert np.array_equal(run_reference(P, cfg).labels, run_fast(P, cfg, keep_grid=False).labels)


class TestLowObstaclePreset:
    def test_preset_loads(self):
        cfg = load_config(PRESET)
        assert cfg.accept.th_seeds == pytest.approx(0.15)
        assert cfg.accept.th_dist_from_plane == pytest.approx(0.1)
        assert cfg.accept.line_eig_ratio == pytest.approx(0.01)

    def test_preset_detects_low_box_that_default_misses(self):
        # 0.3 m tall, 1 m deep, 2 m wide box 12 m ahead (similar to a lying mannequin).
        P, is_obj = _ring_scan(box=((12.0, -1.0, -2.0), (13.0, 1.0, -1.7)))
        assert is_obj.sum() > 50
        default = run_fast(P, _cfg(), keep_grid=False).labels
        preset = run_fast(P, load_config(PRESET), keep_grid=False).labels
        rate_default = (default[is_obj] == LABEL_NON_GROUND).mean()
        rate_preset = (preset[is_obj] == LABEL_NON_GROUND).mean()
        assert rate_default < 0.2
        assert rate_preset > 0.5
