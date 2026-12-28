"""Tests for the pose-assisted temporal ground map (travel_py.temporal)."""

import numpy as np

from travel_py.config import GlobalConfig, GridConfig, SeedConfig, AcceptConfig, TemporalMapConfig, load_config
from travel_py.fast import LABEL_GROUND, LABEL_NON_GROUND, LABEL_UNKNOWN
from travel_py.pipeline import run_fast
from travel_py.temporal import GroundHeightMap, TemporalGroundSegmenter, transform_points


def _pose(x=0.0, y=0.0, z=0.0, yaw=0.0, pitch=0.0):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry
    T[:3, 3] = [x, y, z]
    return T


def _ground_grid(extent=30.0, step=0.25, z=0.0, rng=None):
    g = np.arange(-extent, extent, step) + step / 2   # symmetric within 0.5 m cells
    X, Y = np.meshgrid(g, g)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
    if rng is not None:
        pts[:, 2] += rng.normal(0, 0.01, len(pts))
    return pts


def _cfg(**tm):
    return GlobalConfig(
        grid=GridConfig(resolution=5.0, origin_xy=(-85.0, -85.0), size_xy=(34, 34)),
        seed=SeedConfig(top_k=5),
        accept=AcceptConfig(max_height_diff=0.5, th_normal=0.9),
        temporal=TemporalMapConfig(**tm),
    )


def _all_ground(points, cfg):
    return np.full(len(points), LABEL_GROUND, dtype=np.int8)


class TestGroundHeightMap:
    def test_integrate_then_query_flat(self):
        m = GroundHeightMap(TemporalMapConfig())
        m.integrate(_ground_grid(z=1.5))
        z, valid = m.query(np.array([[0.1, 0.2], [10.3, -7.7]]))
        assert valid.all()
        np.testing.assert_allclose(z, 1.5, atol=1e-6)

    def test_bilinear_on_slope(self):
        pts = _ground_grid()
        pts[:, 2] = 0.1 * pts[:, 0]
        q = np.array([[3.3, 1.0], [-12.6, 4.4]])
        m = GroundHeightMap(TemporalMapConfig(trim_above=0.0))
        m.integrate(pts)
        z, valid = m.query(q)
        assert valid.all()
        np.testing.assert_allclose(z, 0.1 * q[:, 0], atol=1e-6)
        # Default upper trimming biases a sloped cell slightly downhill (bounded).
        m2 = GroundHeightMap(TemporalMapConfig())
        m2.integrate(pts)
        z2, _ = m2.query(q)
        assert np.all(np.abs(z2 - 0.1 * q[:, 0]) < 0.02)

    def test_unobserved_is_invalid(self):
        m = GroundHeightMap(TemporalMapConfig())
        m.integrate(_ground_grid(extent=5.0))
        _, valid = m.query(np.array([[50.0, 50.0]]))
        assert not valid.any()

    def test_neighbor_check_rejects_low_obstacle(self):
        # Road at z=0 with a 0.3 m tall, 1 x 2 m box whose top was labelled "ground".
        pts = _ground_grid()
        box = (pts[:, 0] >= 10) & (pts[:, 0] < 11) & (np.abs(pts[:, 1]) < 1)
        pts[box, 2] = 0.3
        m = GroundHeightMap(TemporalMapConfig())
        stats = m.integrate(pts)
        assert stats["rejected_neighbor"] > 0
        z, valid = m.query(np.array([[10.5, 0.0]]))
        # The box cells are not fused: either no estimate, or the road height from neighbours.
        assert (not valid[0]) or abs(z[0]) < 0.05

    def test_deviating_observation_rejected_then_wrong_cell_fades(self):
        m = GroundHeightMap(TemporalMapConfig(decay=0.5, min_weight=0.15))
        for _ in range(5):
            m.integrate(_ground_grid(z=0.0))
        m.integrate(_ground_grid(z=0.5))            # 0.5 m off: rejected by the map gate
        z, _ = m.query(np.array([[0.0, 0.0]]))
        assert abs(z[0]) < 1e-6
        for _ in range(6):                          # keeps disagreeing: old cell decays, then resets
            m.integrate(_ground_grid(z=0.5))
        z, valid = m.query(np.array([[0.0, 0.0]]))
        assert valid[0] and abs(z[0] - 0.5) < 1e-6

    def test_rolling_window_recenter_clears_stale_cells(self):
        cfg = TemporalMapConfig(size_m=40.0)
        m = GroundHeightMap(cfg)
        m.recenter(np.array([0.0, 0.0]))
        m.integrate(_ground_grid(extent=5.0, z=0.0))
        assert m.num_valid_cells > 0
        m.recenter(np.array([40.0, 0.0]))            # ego moved a full window: old cells are cleared
        assert m.num_valid_cells == 0
        far = _ground_grid(extent=5.0, z=2.0)
        far[:, 0] += 40.0                             # same slots, new global cells
        m.integrate(far)
        z, valid = m.query(np.array([[40.0, 0.0]]))
        assert valid[0] and abs(z[0] - 2.0) < 1e-6

    def test_recenter_keeps_cells_inside_window(self):
        m = GroundHeightMap(TemporalMapConfig(size_m=40.0))
        m.integrate(_ground_grid(extent=5.0, z=0.0))
        n = m.num_valid_cells
        m.recenter(np.array([3.0, -2.0]))
        assert m.num_valid_cells == n


class TestTemporalSegmenter:
    def test_first_frame_equals_oneshot(self):
        rng = np.random.default_rng(0)
        pts = _ground_grid(rng=rng)
        pts[:200, 2] += 1.0
        cfg = _cfg()
        res = TemporalGroundSegmenter(cfg).process(pts, np.eye(4))
        assert res.ran_oneshot
        np.testing.assert_array_equal(res.labels, run_fast(pts, cfg, keep_grid=False).labels)
        assert not res.map_valid.any()

    def test_oneshot_untouched_by_temporal_config(self):
        rng = np.random.default_rng(1)
        pts = _ground_grid(rng=rng)
        a = run_fast(pts, _cfg(), keep_grid=False).labels
        b = run_fast(pts, _cfg(oneshot_interval=7, th_obstacle=0.02), keep_grid=False).labels
        np.testing.assert_array_equal(a, b)

    def test_low_obstacle_detected_from_prior_map(self):
        # Frames 1-3 see empty road; frame 4 contains a 0.2 m box the one-shot calls ground.
        seg = TemporalGroundSegmenter(_cfg(register=False), oneshot=_all_ground)
        road = _ground_grid()
        for k in range(3):
            seg.process(road, _pose(x=0.5 * k))
        frame = road.copy()
        box = (frame[:, 0] >= 8) & (frame[:, 0] < 9) & (np.abs(frame[:, 1]) < 1)
        frame[box, 2] = 0.2
        res = seg.process(frame, _pose(x=1.5))
        assert (res.labels[box] == LABEL_NON_GROUND).mean() > 0.9
        assert (res.labels[~box & (np.hypot(frame[:, 0], frame[:, 1]) < 25)] == LABEL_GROUND).mean() > 0.99

    def test_pose_is_used(self):
        # The same world ground seen from a moved + rotated vehicle stays ground.
        seg = TemporalGroundSegmenter(_cfg(register=False), oneshot=_all_ground)
        world = _ground_grid(extent=40.0)
        seg.process(world, np.eye(4))
        T = _pose(x=5.0, y=-3.0, yaw=0.7)
        local = transform_points(world, np.linalg.inv(T))
        local = local[np.hypot(local[:, 0], local[:, 1]) < 25]
        res = seg.process(local, T, run_oneshot=False)
        assert res.map_valid.mean() > 0.95
        assert (res.labels[res.map_valid] == LABEL_GROUND).all()

    def test_registration_removes_pitch_error(self):
        # Pose pitch error of 0.2 deg (> 0.1 m beyond ~29 m): without registration far ground looks like obstacle.
        world = _ground_grid(extent=60.0, step=0.4)
        local_far = world[np.hypot(world[:, 0], world[:, 1]) < 58]
        err = _pose(pitch=np.deg2rad(0.2))
        out = {}
        for reg in (False, True):
            seg = TemporalGroundSegmenter(_cfg(register=reg, th_obstacle_per_m=0.0, max_label_range=60.0),
                                          oneshot=_all_ground)
            seg.process(world, np.eye(4))
            res = seg.process(local_far, err, run_oneshot=True)   # true pose = I, reported = err
            out[reg] = (res.labels[res.map_valid] == LABEL_NON_GROUND).mean()
        assert out[False] > 0.05
        assert out[True] < 0.01

    def test_map_only_frames_skip_oneshot(self):
        calls = []

        def counting(points, cfg):
            calls.append(1)
            return _all_ground(points, cfg)

        seg = TemporalGroundSegmenter(_cfg(oneshot_interval=3), oneshot=counting)
        road = _ground_grid()
        results = [seg.process(road, _pose(x=0.2 * k)) for k in range(6)]
        assert len(calls) == 2
        assert [r.ran_oneshot for r in results] == [True, False, False, True, False, False]
        # Map-only frames label known ground, and leave unknown area UNKNOWN.
        assert (results[1].labels[results[1].map_valid] == LABEL_GROUND).all()
        assert set(np.unique(results[1].labels[~results[1].map_valid])) <= {LABEL_UNKNOWN}

    def test_coarse_fallback_labels_walls_on_unmapped_cells(self):
        seg = TemporalGroundSegmenter(_cfg(register=False, oneshot_interval=2), oneshot=_all_ground)
        road = _ground_grid(extent=20.0)
        seg.process(road, np.eye(4))
        # A wall at x in [21, 22] (no ground ever mapped under it), 0.6-2 m high.
        zz, yy = np.meshgrid(np.arange(0.6, 2.0, 0.1), np.arange(-3, 3, 0.2))
        wall = np.column_stack([np.full(zz.size, 21.5), yy.ravel(), zz.ravel()])
        res = seg.process(np.vstack([road, wall]), np.eye(4))      # map-only frame
        assert not res.ran_oneshot
        assert (res.labels[len(road):] == LABEL_NON_GROUND).mean() > 0.95

    def test_config_section_loads(self, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("temporal:\n  resolution: 1.0\n  oneshot_interval: 4\n")
        cfg = load_config(p)
        assert cfg.temporal.resolution == 1.0 and cfg.temporal.oneshot_interval == 4
