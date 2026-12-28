from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Tuple, Optional, Any
from pathlib import Path

try:
    import yaml
    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False

# =========================
# Grid configuration
# =========================

@dataclass
class GridConfig:
    """
    Grid definition parameters.
    """
    resolution: float = 5
    origin_xy: Tuple[float, float] = (-50.0, -50.0)
    size_xy: Tuple[int, int] = (200, 200)


# =========================
# Seed selection
# =========================

@dataclass
class SeedConfig:
    """
    Seed selection parameters.
    """
    min_points: int = 1
    use_height_range: bool = False
    use_mean_height: bool = True
    top_k: int = 5
    prefer_center: bool = False  # score by weight / (1 + dist_to_origin) to favour near-sensor seeds
    re_explore: bool = False     # re-explore unvisited GROUND candidate subcells when queue is empty (official TRAVEL)
    max_components: int = 100    # maximum ground components to explore when re_explore=True


# =========================
# Traversal / accept
# =========================

@dataclass
class AcceptConfig:
    """
    Traversal acceptance parameters.
    """
    max_height_diff: float = 0.5       # th_dist for is_traversable_lcc
    th_normal: float = 0.9             # minimum normal[2] for both planes and LCC similarity
    max_slope: Optional[float] = None  # reserved; currently unused
    th_seeds: float = 0.5              # height band above LPR for ground candidate selection
    use_adaptive_lcc: bool = False     # Use TRAVEL official adaptive LCC thresholds based on inter-mean distance
    th_lcc_normal_similarity: float = 0.03  # angular coefficient for normal similarity: 1 - sin(d * theta)
    th_lcc_planar_dist: float = 0.2         # angular coefficient for plane distance: d * sin(theta)
    use_14_neighbors: bool = False          # Use TRAVEL official 14-neighbor connectivity instead of strict 4-neighbors
    th_dist_from_plane: float = 0.2         # point-to-plane distance (m) below which a point in a GROUND subcell is GROUND
    line_eig_ratio: float = 0.0             # if eig_mid < ratio * eig_max (collinear seeds), use the most vertical normal orthogonal to the line; 0 = off


# =========================
# Reachability / Traversability Verification (Extension beyond official TRAVEL)
# =========================

@dataclass
class ReachabilityConfig:
    """
    Layer 2 extension: Reachability-aware multi-level ground verification (B+D+E).

    NOTE — Deviation from official TRAVEL (darrenjkt/TRAVEL):
      Pure TRAVEL (Layer 1) performs flat ground detection + unconstrained re-exploration.
      When enabled, this Layer 2 post-filter separates disconnected flat components into:
        - PRIMARY_GROUND (reachable directly from ego top_k seeds)
        - BRIDGED_GROUND (disconnected flat components verified as coplanar extensions)
        - OTHER_LEVEL_GROUND (elevated/unreachable flat surfaces such as building terraces,
          car roofs, or overpasses — excluded from final traversable ground).
      Default is enabled=False to preserve 100% compatibility with official TRAVEL.
    """
    enabled: bool = False
    bridge_max_dist: float = 15.0        # Max 2D horizontal distance (m) to bridge across gaps
    bridge_max_plane_dist: float = 0.45  # Max bidirectional plane extrapolation offset (m)
    bridge_min_normal_sim: float = 0.90  # Min cosine similarity between bridged planes
    z_stack_margin: float = 0.30         # Reject components sitting > margin (m) above confirmed ground


# =========================
# Drivability / Curb Step Verification (Layer 3 Post-Processor)
# =========================

@dataclass
class DrivabilityConfig:
    """
    Layer 3 optional post-processor: Polar Ray-Marching Curb & Drivability Verification.

    Operates AFTER Layer 1 (TRAVEL) and Layer 2 (Reachability) without modifying
    their ground segmentation. Separates confirmed ground into:
      - DRIVABLE_ROAD (1): reachable from ego without crossing a step/curb
      - DRIVABLE_ELEVATED (2): confirmed ground behind a step/curb (e.g. sidewalk)
      - DRIVABLE_CURB (3): detected curb transition band

    Default is enabled=False to preserve 100% compatibility with official TRAVEL.
    """
    enabled: bool = False
    max_range: float = 32.0             # Max polar sweep radius (m)
    min_range: float = 1.5              # Min radius to ignore ego vehicle body (m)
    n_sectors: int = 180                # Number of azimuth sectors (2 deg each)
    radial_bin_size: float = 0.40       # Radial bin width (m)
    step_height_thresh: float = 0.055   # 1-bin step height trigger (m)
    step_slope_thresh: float = 0.055    # 1-bin excess slope trigger (dz/dr)
    window_height_thresh: float = 0.065 # 2-3 bin window step height trigger (m)
    window_slope_thresh: float = 0.040  # 2-3 bin window excess slope trigger
    slope_adapt_alpha: float = 0.12     # Gentle radial slope EMA on smooth road
    median_window: int = 3              # Circular median filter window across sectors
    curb_band_half_width: float = 0.30  # Half-width (m) for DRIVABLE_CURB tag


# =========================
# Temporal ground map (pose-assisted, outside the one-shot pipeline)
# =========================

@dataclass
class TemporalMapConfig:
    """
    Parameters of `temporal.TemporalGroundSegmenter` (world-fixed ground-height map).
    Not used by `run_fast` / `run_reference`: one-shot behaviour is unchanged.
    """
    resolution: float = 1.0          # map cell size (m); 1.0 matched 0.5 in accuracy at ~2/3 the cost
    size_m: float = 200.0            # rolling window side (m); must exceed the frame's diameter
    oneshot_interval: int = 1        # run one-shot TRAVEL every k-th frame (map-only labelling in between)
    min_points_cell: int = 2         # ground points needed in a cell to form an observation
    trim_above: float = 0.03         # cell observation = mean of points <= plain mean + trim_above (0 = plain mean)
    n_ref_points: int = 5            # observation weight = min(1, count / n_ref_points)
    max_weight: float = 5.0          # cap on fused weight
    min_weight: float = 0.15         # cell weight needed for the cell to be queried (one dense view at ~65 m)
    th_obstacle: float = 0.1         # height above map ground (m) => NON_GROUND
    th_negative: float = 0.3         # depth below map ground (m) => NON_GROUND (negative obstacle)
    map_gate: float = 0.1            # observations deviating from the map by more than this are not fused (m)
    decay: float = 0.85              # per-frame weight decay (short memory: pose inconsistency cannot accumulate)
    neighbor_radius: int = 2         # neighbourhood (cells) of the robust local plane check
    neighbor_gate: float = 0.08      # reject observations deviating from the neighbour plane by more (m)
    min_neighbors: int = 4           # neighbour observations needed to apply the plane check
    obs_range_ref: float = 30.0      # observation weight *= 1 / (1 + (range / obs_range_ref)^2): near views dominate
    register: bool = True            # per-frame z / pitch / roll correction of the pose against the map
    reg_max_range: float = 40.0      # points used for registration (m)
    reg_gate: float = 0.3            # |height above map| of points used for registration (m)
    reg_min_points: int = 500
    max_label_range: float = 60.0    # beyond this range (m) the one-shot label is used
    th_obstacle_per_m: float = 0.001 # obstacle threshold grows by this much per metre of range
    fallback_radius: int = 4         # cells: coarse map (neighbourhood mean) for points with no bilinear estimate
    fallback_th: float = 0.5         # points this high above the coarse map are NON_GROUND (else left as is)


# =========================
# Debug / visualization
# =========================

@dataclass
class DebugConfig:
    """
    Debug / visualization flags.
    """
    enable_viz: bool = False

# =========================
# Global configuration
# =========================
@dataclass
class GlobalConfig:
    grid: GridConfig = field(default_factory=GridConfig)
    seed: SeedConfig = field(default_factory=SeedConfig)
    accept: AcceptConfig = field(default_factory=AcceptConfig)
    reachability: ReachabilityConfig = field(default_factory=ReachabilityConfig)
    drivability: DrivabilityConfig = field(default_factory=DrivabilityConfig)
    temporal: TemporalMapConfig = field(default_factory=TemporalMapConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)


# =========================
# Loader 
# =========================

def load_config(path: Path | None = None) -> GlobalConfig:
    cfg = GlobalConfig()

    if path is None:
        return cfg

    if not _YAML_AVAILABLE:
        raise ImportError(
            "PyYAML is required for load_config(). Install with: pip install pyyaml"
        )

    with open(path, "r") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}

    if "grid" in data:
        cfg.grid = replace(cfg.grid, **data["grid"])

    if "seed" in data:
        cfg.seed = replace(cfg.seed, **data["seed"])

    if "accept" in data:
        cfg.accept = replace(cfg.accept, **data["accept"])

    if "reachability" in data:
        cfg.reachability = replace(cfg.reachability, **data["reachability"])

    if "drivability" in data:
        cfg.drivability = replace(cfg.drivability, **data["drivability"])

    if "temporal" in data:
        cfg.temporal = replace(cfg.temporal, **data["temporal"])

    if "debug" in data:
        cfg.debug = replace(cfg.debug, **data["debug"])

    return cfg

