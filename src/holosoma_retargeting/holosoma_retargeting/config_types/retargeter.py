"""Configuration types for retargeter settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class FootLockConfig:
    """Configuration for explicit frame-range based foot locking constraints."""

    enable: bool = False
    """Whether to enforce explicit frame-range based foot locking constraints."""

    windows: dict[str, list[tuple[int, int] | tuple[int, int, float]]] | None = None
    """Per-foot inclusive frame windows for locking.
    Each window is (start, end) or (start, end, z_floor).
    If z_floor is given per-window, it overrides the global z_floor for that window.
    Example: {"L_Toe": [(30, 60, 0.15)], "R_Toe": [(10, 20), (80, 95, 0.30)]}"""

    z_floor: float = 0.0
    """Default floor height used by Z pinning constraints (overridden by per-window z)."""

    tolerance: float = 5e-3
    """Tolerance for Z floor pinning constraints."""

    auto_from_stance: bool = False
    """Auto-populate the lock windows from the detected human stance sequence.

    Equivalent to calling ``retargeter.auto_foot_lock_from_stance`` with the
    ``foot_sticking_sequences`` computed for the motion: every stance interval
    becomes a Z-pinning window for that side's sole/toe links. This keeps the
    foot sole on the ground when the leg chain cannot lower the ankle landmark
    to its target (robots whose limb proportions exceed the uniformly scaled
    human's), which otherwise manifests as standing on tiptoe with the heel
    unobserved by the objective.
    """

    auto_min_frames: int = 3
    """Minimum stance-interval length (frames) for an auto foot-lock window."""

    soft: bool = False
    """Apply the Z pin as a strong residual instead of a hard constraint.

    A hard one-step pin conflicts with the trust region when the foot is
    currently far above the anchor and makes the QP infeasible; the soft
    anchor pulls the foot down over successive SQP iterations (this is how
    TERRA's calcaneus anchor residual works). auto_from_stance enables this.
    """

    soft_weight: float = 1000.0
    """Weight of each soft foot-lock anchor residual.

    1000 fully plants flat-ground stance (anchors reachable); on terrain where
    an anchor exceeds the robot's reach the residual persists, so lower it if
    it visibly distorts the pose (TERRA's own anchor weight is 100).
    """


@dataclass(frozen=True)
class SelfCollisionConfig:
    """Configuration for self-collision avoidance constraints."""

    enable: bool = False
    """Whether to enforce self-collision constraints."""

    pairs: list[tuple[str, str]] = field(default_factory=list)
    """Body name pairs to check for self-collision.
    Example: [("left_elbow_link", "left_knee_link"), ("left_wrist_yaw_link", "left_knee_link")]"""

    windows: list[tuple[int, int]] | None = None
    """Inclusive frame windows during which self-collision is enforced.
    If None, enforced on all frames.
    Example: [(50, 120)] means only enforce on frames 50..120."""

    tolerance: float = 0.02
    """Minimum distance (meters) to maintain between body pairs."""


@dataclass(frozen=True)
class BodyAnchorConfig:
    """Direct placement anchors (Spine1 + toes) for climbing-with-terrain tasks.

    Soft full-xyz position residuals on selected links. The interaction mesh
    keeps the robot-scale SHAPE; these anchors place it in the world on the
    real-scale terrain (root-relative retargeting). Set ``enable=False`` to
    drop all global trajectory constraints (mesh-only placement variant).
    """

    enable: bool = True
    """HEAD baseline: anchors on (only applied when a terrain walkable exists)."""

    weight: float = 100.0
    """Soft residual weight per anchored link (GMR precedent: pelvis position
    weight ~100 vs rotation ~10)."""

    links: tuple[str, ...] | None = None
    """Demo joint names to anchor. None -> default set (Spine1 + both toes)."""

    xy_only: bool = False
    """Anchor residual in the ground plane only (drop the z row). Lets the
    mesh + foot lock own the height while the anchor pins trunk x/y."""


@dataclass(frozen=True)
class TrunkOrientConfig:
    """Soft trunk-direction residual: R_base(q) @ e_const ~= d_h.

    Designed for rigid-trunk robots (N2 has no waist): the robot trunk
    direction is the base quaternion applied to a constant local axis, so the
    residual Jacobian has only quaternion columns and tracks 2 DOF
    (pitch+roll); the dominant z-term of a near-vertical target leaves yaw
    almost free (no global heading constraint is introduced).

    ``d_h`` is computed per frame from the demo joints as
    normalize(to_joint - from_joint), which is invariant to the smpl_scale
    preprocessing (uniform scale + z-shift).
    """

    enable: bool = False
    """HEAD baseline: off."""

    weight: float = 100.0
    """Soft residual weight (dimensionless, unit-vector targets)."""

    from_joint: str = "Hips"
    """Demo joint at the pelvis end of the trunk vector (lafan: Hips idx 0)."""

    to_joint: str = "Spine1"
    """Demo joint at the lumbar end of the trunk vector (lafan: Spine1 idx 10)."""

    e_const: tuple[float, float, float] | None = None
    """Override robot trunk direction in the BASE frame (normalized at init).

    None -> FK-computed pelvis-to-spine at identity:
    normalize(xpos[Spine1] - 0.5*(xpos[L_hip_yaw] + xpos[R_hip_yaw])).
    N2 yields ~(0.208, 0, 0.978) (12-degree neutral lumbar lean). Use (0,0,1)
    to track the torso z-axis and remove the neutral-lean bias.
    """

    pelvis_links: tuple[str, str] | None = None
    """Pelvis hinge bodies for the FK e_const. None -> robot constants
    TRUNK_PELVIS_LINKS (n2: the two hip yaw links)."""


@dataclass(frozen=True)
class MeshTerrainConfig:
    """Restore terrain surface points into the interaction mesh (OmniRetarget
    recipe): source mesh = [s*H; T], target mesh = [R; T], with the SAME
    terrain points in both meshes.

    With T at real scale (scene_scale=1.0) the source mesh is geometrically
    inconsistent by (1-s)*h in z (the s-scaled human foot sits below the
    full-scale terrain top); the Laplacian then drives the target foot below
    the surface and the hard non-penetration constraint pushes it back up, so
    feet ride the terrain surface. Expected behavior, do not counter-tune.
    """

    enable: bool = False
    """HEAD baseline: terrain excluded from the mesh (placement via anchors)."""

    spacing: float = 0.20
    """surface_points sampling spacing (af8fdd2 recipe value)."""

    source_scale: Literal["world", "human"] = "world"
    """Scale of terrain pts in the SOURCE mesh. "world" = scene_scale (real
    scale; SAME points in both meshes, the new variant); "human" = smpl_scale
    (77ffd2b two-scale mesh, for A/B). The TARGET mesh always uses
    scene_scale."""


@dataclass(frozen=True)
class RetargeterConfig:
    """Configuration for retargeter parameters.

    These parameters control the retargeting optimization process.
    """

    q_a_init_idx: int = -7
    """Index in robot's configuration where optimization variables start.
    -7: starts from floating base, -3: starts from translation of floating base,
    0: starts from actuated DOF, 12: starts from waist, 15: starts from left shoulder"""

    activate_joint_limits: bool = True
    """Whether to enforce joint limits during retargeting."""

    activate_obj_non_penetration: bool = True
    """Whether to enforce object non-penetration constraints."""

    activate_foot_sticking: bool = True
    """Whether to enforce foot sticking constraints."""

    penetration_tolerance: float = 0.001
    """Tolerance for penetration when enforcing non-penetration constraints."""
    penetration_recovery_cap: float = 0.01
    """Maximum per-iteration exit demand of the non-penetration constraint.

    A deeply penetrating configuration must exit gradually over successive
    SQP iterations (TERRA's rho recovery cap); demanding the full exit in one
    QP step conflicts with the trust region and turns the problem infeasible.
    """
    """Tolerance for penetration when enforcing non-penetration constraints."""

    foot_sticking_tolerance: float = 1e-3
    """Tolerance for foot sticking constraints in x, y."""

    foot_lock: FootLockConfig = field(default_factory=FootLockConfig)
    """Configuration for explicit frame-range based foot locking."""

    step_size: float = 0.2
    """Trust region for each SQP iteration."""

    lap_weight_scheme: Literal["uniform", "inverse_distance"] = "uniform"
    """Laplacian weight scheme (Ho et al. 2010 uses inverse-distance weights;
    the pipeline default is uniform). Inverse-distance down-weights distant
    neighbors (e.g. terrain points far behind/below the torso), which reduces
    the backward bias on the trunk rows at its source instead of fighting it
    with anchors. Rows are normalized in both schemes."""

    visualize: bool = False
    """Whether to visualize the retargeting process."""

    debug: bool = False
    """Whether to enable debug mode."""

    self_collision: SelfCollisionConfig = field(default_factory=SelfCollisionConfig)
    """Configuration for self-collision avoidance."""

    body_anchor: BodyAnchorConfig = field(default_factory=BodyAnchorConfig)
    """Configuration for direct placement anchors (Spine1 + toes)."""

    trunk_orient: TrunkOrientConfig = field(default_factory=TrunkOrientConfig)
    """Configuration for the soft trunk-direction residual."""

    mesh_terrain: MeshTerrainConfig = field(default_factory=MeshTerrainConfig)
    """Configuration for terrain surface points in the interaction mesh."""

    variant: Literal["baseline", "mesh_only", "mesh_lock", "mesh_lock_spine"] = "baseline"
    """Named preset applied at CLI load time (robot_retarget.main()):
    "baseline" keeps every default. "mesh_only" = mesh_terrain.enable=True,
    body_anchor off, trunk_orient on, foot sticking off. "mesh_lock" =
    mesh_only + foot_lock.auto_from_stance. "mesh_lock_spine" = mesh_lock +
    a soft spine-only xy anchor (body_anchor links=("Spine1",), xy_only,
    weight 100 - the literature-standard root fix for trunk position lag,
    GMR pelvis-position precedent). A single string flag also sidesteps
    tyro not accepting value-form booleans on older versions."""

    w_nominal_tracking_init: float = 5.0
    """Initial weight for nominal tracking cost."""

    nominal_tracking_tau: float = 1e6
    """Time constant for the nominal tracking cost."""
