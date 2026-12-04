# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Holosoma is a humanoid robotics framework: RL policy training (locomotion + whole-body tracking),
sim-to-real inference, and human→robot motion retargeting. Three Python 3.10+ subprojects, each a
**separate installable distribution** with its own `pyproject.toml` and conda env — there is no
top-level package.

Read the package READMEs before working in one; they hold the user-facing commands this file omits:
`src/holosoma/README.md` (training), `src/holosoma_inference/README.md` (deployment),
`src/holosoma_retargeting/README.md` (retargeting), and `docs/writing-extensions.md` (the config
registry contract).

## Environment setup

Dependencies do not install from the repo root. Each path has its own setup script, which creates a
**self-contained miniconda at `~/.holosoma_deps/miniconda3`** (not your system conda) and installs the
subproject editable into it:

```bash
bash scripts/setup_isaacsim.sh          # env: hssim      (Isaac Sim 5.1 + IsaacLab 2.3.2, needs Ubuntu 22.04+)
bash scripts/setup_mujoco.sh            # env: hsmujoco   (MuJoCo + MJWarp; also setup_mujoco_via_uv.sh, setup_mujoco_py312.sh)
bash scripts/setup_inference.sh         # env: hsinference
bash scripts/setup_retargeting.sh       # env: hsretargeting
bash scripts/setup_all.sh               # all four (build host, --skip-driver-check on mujoco)

source scripts/source_isaacsim_setup.sh   # activate + set OMNI_KIT_ACCEPT_EULA=1
source scripts/source_mujoco_setup.sh     # activate + extend LD_LIBRARY_PATH
source scripts/source_inference_setup.sh
source scripts/source_retargeting_setup.sh
```

`source_common.sh` honors `HOLOSOMA_DEPS_DIR` (default `$HOME/.holosoma_deps`, `/root/.holosoma_deps`
in images), so `CONDA_ROOT` follows that override — set it if your install lives elsewhere. CI and
Docker run everything from `/workspace/holosoma`; commands below are relative to the repo root.

## Commands

```bash
# Tests: CI selects POSITIVELY by run-target marker. Run from the repo root — marker
# registration and auto-marking live in the root conftest.py, not in a [tool.pytest] section.
bash tests/ci/no_sim_ci_tests.sh          # CPU-only  (-m no_sim)
bash tests/ci/mujoco_ci_tests.sh          # GPU image, both MuJoCo backends (-m mujoco)
bash tests/ci/isaacsim_ci_tests.sh        # (-m isaacsim, matrixed on multi_gpu)
bash tests/ci/e2e_ci_tests.sh             # combined image (-m requires_inference)

# Equivalent manual invocations (source the right setup first, export MUJOCO_GL=egl for mujoco):
pytest -s --strict-markers --ignore=src/holosoma_inference -m mujoco
pytest -s --strict-markers src/holosoma/tests/path/to/test_file.py::test_name   # single test
pytest -s --strict-markers -m no_sim -k "camera and not obs"

# Inference package has NO run-target markers and is --ignore'd by all four jobs above:
pytest -s --import-mode=importlib src/holosoma_inference/

# Lint / types (mirrors .pre-commit-config.yaml; run `pre-commit install` once):
pre-commit run --all-files        # ruff --fix + ruff-format + mypy + clang-format
mypy .                            # authoritative gate, run in the deps-complete env
```

Ruff runs with `select = ["ALL"]` (~50 targeted ignores, line-length 120) — expect it to be picky.
`src/holosoma/holosoma/simulator/isaacsim/**` is `ALL`-excluded until "Jenkins has access to IsaacLab"
(the only Jenkins reference in the repo; actual CI is GitHub Actions on AWS CodeBuild runners).

### Test layout — placement decides which CI job runs your test

Two test homes in the core package: `src/holosoma/tests/` (`simulators/`, `utils/`) and 24 in-package
`holosoma/**/tests/` dirs. `conftest.py::pytest_collection_modifyitems` auto-applies a run-target
marker by directory — anything under `*/tests/simulators/{isaacsim,mujoco}/` gets that umbrella,
everything else falls back to `no_sim`. So:

- A simulator test placed **outside** those dirs silently runs in the CPU `no_sim` job unless it sets
  its own marker. A pure test placed **inside** must opt out with `pytest.mark.no_sim`.
- `mujoco_classic` / `mujoco_warp` imply the `mujoco` umbrella; `multi_gpu` is orthogonal (only the
  isaacsim job matrixes it).
- Retargeting has no tests at all, and the `no_sim` container does not install `holosoma_retargeting`.

`src/holosoma/tests/simulators/*_assert.py` are the cross-backend parity harnesses: standalone CLI
programs (`--simulator {mujoco,mjwarp,isaacsim}`, exit `0` PASS / `1` FAIL / `77` SKIP), invisible to
pytest because of the name. Wrappers in `simulators/{isaacsim,mujoco}/` run the *same* assert module per
backend. Two Isaac Sim quirks baked into `_sim_harness.py`: always exit via `run_and_hard_exit()`
(Kit's atexit teardown deadlocks, and `sys.exit(1)` after SimApp loads leaves status `0`), and trust the
`--result-file` `OK` sentinel over exit codes. Each harness pops `sys.path[0]` when it ends in
`simulators` so `tests/simulators/isaacsim/` can't shadow the real `isaacsim` package — this needs the
editable install plus a repo-root cwd to work.

## Architecture: the config registry system

This is the spine of both `holosoma` and `holosoma_inference`, and the thing that takes longest to
grok from reading code alone. CLI presets (`exp:g1-29dof`, `simulator:mjwarp`, `inference:g1-29dof-wbt`)
are **not** hardcoded enums — `tyro.cli` is called on the plain config dataclass (`config_registry.py:263`);
instead each config family is a `ConfigRegistry` (a `dict` subclass) in
`src/holosoma/holosoma/utils/config_registry.py`, populated by `load_plugins()` from three sources:
built-in instances in `config_values/<family>.py`, installed **entry points** (this is how extensions
and the retargeting/inference presets appear), and ad-hoc `--import-file` scripts. A `<field>.<key>:<variant>`
token is consumed and turned into that field's default *before* tyro runs — see `pop_dynamic_dict_args()`.

Consequences worth knowing:

- **`config_types/` = frozen dataclass schemas. `config_values/` = preset instances.** Add a preset by
  calling `FAMILY_REGISTRY.add("name", TheConfig(...))` — never by mutating a `DEFAULTS` dict (that
  pattern is deprecated and warns). Presets are type-checked on `.add()`; wrong types are skipped.
- `utils/config_registry.py` and `utils/tyro_utils.py` are **intentionally mirrored** in
  `holosoma_inference.utils.config_registry` / `holosoma_inference.config.tyro_utils` — keep behavior in
  sync unless the difference is package-specific (note the header comments at `config_registry.py:3-5` and
  `tyro_utils.py:3-4` name *different* target modules; both copies exist).
- `.add(name, value)` type-checks and raises on mismatch (use it for built-ins; it returns the value, so
  `x = REGISTRY.add(...)` keeps a normal module attribute). `.ingest()` is for external/entry-point presets:
  it *logs and skips* a type mismatch instead of raising, and warns when overriding an existing name — so a
  broken extension preset disappears quietly rather than crashing the CLI.
- **Hyphens and underscores are interchangeable in flags** — for field names *and* for dict keys. Verified
  against tyro 1.0.17 with this repo's exact conf tuples: `--observation.history-length-dict.actor_obs=4` and
  `--observation.history_length_dict.actor_obs=4` both parse, as do all four hyphen/underscore mixes of
  `--observation.groups.actor_obs.history-length`. So the mixed usage in the READMEs is not a bug — don't
  "fix" it, and don't assume a flag is wrong because of its separators.
- **Boolean flags DO differ between the two packages**, and that is a real trap. Training sets
  `tyro.conf.FlagConversionOff`, so it wants `--debug=True` / `--training.headless=False` and *rejects*
  `--debug` / `--no-debug`. Inference omits that conf, so it wants `--task.use-joystick` / `--no-flag`
  negation and *rejects* `--debug=True`. The header comment at
  `holosoma_inference/config/tyro_utils.py:3-8` documents this deliberate exception (the old inference marker
  was nested one tuple too deep and silently ignored). Retargeting calls bare `tyro.cli(...)` with no conf,
  so it behaves like inference.
- **You can override an existing dict entry from the CLI but cannot add a new key.** With a plain dict field,
  `--terms.existing.weight=2.5` works while `--terms.brand_new.weight=2.5` exits 2 — so a reward/observation
  term override only applies to keys the selected preset already defines (`RewardManagerCfg.terms` is a plain
  `dict[str, RewardTermCfg]`, `config_types/reward.py:32`; real keys are underscore-case, e.g.
  `"tracking_lin_vel"` in `config_values/loco/g1/reward.py:8`, and the README's
  `--reward.terms.tracking-lin-vel.weight=2.5` resolves onto it via the separator normalization above).
  Fields opted into the dynamic-dict mechanism (`find_dynamic_dict_fields` / `pop_dynamic_dict_args` in
  `utils/tyro_utils.py`) are the exception and do declare new keys, via `<field>.<key>:<variant>` tokens —
  e.g. `plugin.<key>:<preset>`, with per-key leaf overrides `--plugin.<key>.<field>=…`.
- `TYRO_CONIFG` is misspelled in the source (it is the real identifier, not an alias) — leave it. It carries
  three tyro confs: `CascadeSubcommandArgs`, `FlagConversionOff`, `UsePythonSyntaxForLiteralCollections`.
  The last is why range flags take a Python literal as one token
  (`--randomization...sliding-friction "[0.3, 0.9]"`, or a dict for distribution-valued fields).
- Families (each its own `holosoma.config.<family>` entry-point group and `<FAMILY>_REGISTRY` var in
  `config_values/<family>.py`): `experiment` (top-level `exp:`), `robot`, `simulator`, `run_sim`, `terrain`,
  `scene`, `sensor`, `light`, `algo`, `observation`, `action`, `reward`, `termination`, `randomization`,
  `curriculum`, `command`, `logger`, `plugin`. Non-config groups: `holosoma.bridge`, `holosoma.path_loader`,
  `holosoma.paths_loader`. Names register hyphen-case; the CLI token accepts hyphen or underscore.
  Some registries take a *tuple* of accepted types (`algo` = PPO/FastSAC, `logger` = disabled/wandb,
  `sensor` = camera/lidar).
- Adding a robot = adding a `RobotConfig` preset. Joint/body identity is **by name**, resolved against
  `dof_names` (canonical joint order) and `body_names` (canonical body-observation order), never by index.
  Tags (`joint_tags={"#waist": {...}}`) let one preset serve sibling morphologies; `#all` is reserved and
  must not be declared. Physical-property maps (`dof_pos_limits`, `dof_vel_limits`, `dof_effort_limits`,
  `dof_armature`, `dof_joint_friction` — `config_types/robot.py:166-177`) all default to `None` and
  **unspecified joints keep the asset's authored values**; set a key to override it, omit it to preserve.
  Note the MuJoCo subtleties documented on those fields: velocity limits are reported but *not enforced*,
  and joint friction means friction loss in MuJoCo but a dimensionless coefficient in PhysX.
  `docs/robotconfig-migration.md` covers migrating presets from the pre-#236 schema; **that PR changed the
  whole schema and no compat shims exist**, so old flags, saved JSON/YAML, and old checkpoints need the
  documented renames. Pre-#236 MuJoCo silently *retained* authored MJCF friction/armature despite preset
  overrides, so the same MJCF can now move differently.

## Architecture: training pipeline

`train_agent.py:138` → `with tyro_config.create_task() as env`, where
`ExperimentConfig.create_task()` (`config_types/experiment.py:277`) returns
`task_session(get_tyro_env_config(self), PolicyTask)` from `simulator/session.py:71`. That context manager
owns signal handling, provider launch, construction and teardown for the whole run.

Which env class runs is a **dotted string on the config**, not an if/else:
`ExperimentConfig.env_class` defaults to `"holosoma.envs.policy_task.PolicyTask"` (`experiment.py:130`) and
is carried into the flattened `EnvConfig` (`config_types/env.py:28`), which `task_session` resolves. The
`required_class` argument is the guard: the named class must be or subclass `PolicyTask`.

```
BaseTask (envs/base_task/base_task.py:30, 464 lines)
  ├─ PolicyTask   (envs/policy_task.py:21)    ← locomotion + whole-body tracking
  └─ SimulationTask (envs/simulation_task.py:50)  ← run_sim.py, no RL stack
```

`BaseTask.__init__` → `_initialize_base_task(tyro_config)` (`base_task.py:75`) is the wiring order to know
when debugging setup failures: seeding → experiment dir → `SimulatorClass = get_class(simulator_config._target_)`
→ `TerrainManager` → simulator constructed → `simulator.setup()` → `setup_terrain()` → `_load_assets()` →
`_create_envs()` → `prepare_sim()` → viewer → `install_plugins()` → `_initialize_task_managers()` →
`_init_buffers()` → `_prepare_manager_fields()` → `_setup_task_managers()` → `ResetEventManager` →
`_add_pacing_hooks()`. Plugins install *after* the backend is ready, so their `CLOSE` hooks register last and
therefore run **first** in reverse-order teardown.

Managers (`managers/{reward,observation,action,termination,randomization,curriculum,command,terrain}/`)
are **config-driven composition, not subclasses**. Each manager holds a dict of terms; a term is a function
or class referenced by dotted string path, with params carried separately in
`RewardTermCfg`/`ObservationTermCfg`/`TerminationTermCfg`:

```python
"term_name": RewardTermCfg(func="holosoma.managers.reward.terms:func", params={...}, weight=1.0)
```

`RewardTermCfg.func` is typed `str` (`config_types/reward.py:15`) — a dotted import path like
`holosoma.managers.reward.terms.locomotion:tracking_lin_vel` — and `RewardManager._resolve_function()`
(`managers/reward/manager.py:82`) imports it at setup. Terms may be **stateless functions or stateful
classes**: if the resolved object subclasses `RewardTermBase` the manager instantiates it per term
(`manager.py:71-74`), otherwise it stores the function. String references (not decorators) keep configs
plain dataclasses that serialize to JSON/YAML and round-trip into checkpoints. To add a term: write the
function or class in `managers/<family>/terms/`, then reference it from a preset in `config_values/`.

Simulators are selected the same way: `SimulatorConfig` (`config_types/simulator.py:361`, frozen) carries a
`_target_: str` dotted path set by each preset in `config_values/simulator.py` — `isaacsim` →
`holosoma.simulator.isaacsim.isaacsim.IsaacSim`, both `mujoco` and `mjwarp` →
`holosoma.simulator.mujoco.mujoco.MuJoCo`, discriminated at runtime by `config.name` plus
`config.mujoco_backend` (`MujocoBackend.CLASSIC`/`WARP`). `BaseTask` instantiates via
`get_class(simulator_config._target_)` (`base_task.py:105`). `BaseSimulator`
(`simulator/base_simulator/base_simulator.py`, 1531 lines) is the cross-backend contract — **read it before
assuming a simulator attribute exists**, and note `prepare_manager_fields(**managers)` (`:310`) is where
managers request per-env randomization fields.

`run_sim.py` (101 lines, `RunSimConfig` in `config_types/run_sim.py`) is the go-to debug entry point: no RL
stack, just scene + assets + plugins. Its defaults differ from training usefully —
`TrainingConfig(num_envs=1, headless=False)` (`run_sim.py:47`), so a window opens, and `time_scale` defaults
to `1.0` (`run_sim.py:125`, where training's `EnvConfig.time_scale` defaults to `0.0` = unpaced).
`--viewer-dt` is deprecated in favour of `--viewer-update-decimation`, which also takes frequency strings
(`"<60Hz"`). It serializes Torch's CPU thread pool only for classic MuJoCo on CPU (`limit_cpu_math_threads`).

## Architecture: inference

`run_policy.py` + `config/config_types/inference.py` (`inference:g1-29dof-loco`, `-wbt`, etc.) mirror the
training config system but with **zero dependency on the `holosoma` training package** — no shared code
across distribution boundaries; each keeps its own `pycompat.py` and its own `ConfigRegistry` copy.

- **The C++ engine owns policy execution** (model run, observation history, action scaling, policy state);
  `policies/base.py` is now a one-line alias of `native_runner.NativeRunnerPolicy`. All three policy classes
  (`locomotion`/`wbt`/`dual_mode`) are native. Build needs CMake + a C++17 compiler:
  `uv pip install ./src/holosoma_inference` (`scikit-build-core`, `cmake.source-dir = holosoma_cpp`).
- Python reaches the engine only through `RunnerTransport`; the `holosoma.sdk` entry-point group
  (`unitree`, `unitree_mp`, `booster`) resolves the hardware binding.
- `policies/dual_mode.py::_select_policy_class` picks the policy class by **three-tier string lookup, all
  against entry-point groups** (so core never imports an extension's class): 0. a `config.contextual`
  section → `NativeContextualRunner`; 1. `config.task.policy_type` against `holosoma.policies.by_type`
  (an unregistered type falls *through* rather than failing); 2. `config.robot.robot_type` against
  `holosoma.policies.wbt` / `holosoma.policies.locomotion`, gated by whether `"motion_command"` appears in
  `observation.obs_dict["actor_obs"]` — else the `NativeWbtRunner`/`NativeLocomotionRunner` built-ins.
  `DualModePolicy` wraps two instances (possibly different classes) with X-button switching; the primary owns
  the hardware and the secondary reuses it via the `_shared_hardware_source` guard.
- Control gains (kp/kd) come from ONNX model metadata by default; overriding them via `--robot.motor-kp`
  risks a train/deploy mismatch. Observation history must match training exactly
  (`--observation.history-length-dict.actor_obs=4`).
- Keyboard input uses `sshkeyboard`, which puts the terminal in raw mode; `utils/misc.py::restore_terminal_settings`
  runs `stty sane` on exit to undo it — keep that in any new shutdown path.
- Inference ships known-good ONNX models in-package (`models/loco/`, `models/wbt/`) so sim2sim works without training.

## Architecture: retargeting

`src/holosoma_retargeting/` is a standalone distribution with **zero runtime imports from the other two
packages** — coupled to the rest of the monorepo only through the shared motion `.npz` format. Its README
assumes CWD is the *inner* `src/holosoma_retargeting/holosoma_retargeting/` (one level below
`pyproject.toml`); paths like `demo_data/height_dict.pkl` (opened as a literal string in
`src/utils.py::calculate_scale_factor`, `:40`) and `models/g1/...` are relative, so path bugs only
reproduce from there.

- **One solver**: `src/interaction_mesh_retargeter.py` (`InteractionMeshRetargeter`,
  `retarget_motion` → `iterate` → `solve_single_iteration`). Per frame it builds a Delaunay interaction
  mesh over human joints + object points, then runs SQP (cvxpy, `cp.CLARABEL` hardcoded) to match
  **Laplacian coordinates** — so the objective is relative geometry, not absolute positions. Decision
  variables are joint deltas `dqa` only (`q_a_indices`, offset by 7 for the floating base); object pose is
  locked into `q_locked`. Mesh topology is recomputed every frame, so adjacency can flip between frames.
- `examples/robot_retarget.py` **is** the task layer, not just a CLI. `--task-type`
  (`robot_only`/`object_interaction`/`climbing`) is an if/elif chain across five functions in that file
  (data format default, validation, task constants, motion loading, object setup) and is *not* passed to
  the solver — mode survives as `object_name` (`"ground"`/`"largebox"`/`"multi_boxes"`), which the solver
  uses as its de-facto switch. For `"ground"` the mesh uses world-frame joints; otherwise joints are
  transformed into the object frame. `examples/parallel_robot_retarget.py` imports those same functions
  and reimplements `main()` per file, so pipeline changes must be mirrored in both call sites.
- **Two independent scales**, conflating them is the recurring source of bugs (see commits `af8fdd2`,
  `b61a785`, `77ffd2b`): `smpl_scale = ROBOT_HEIGHT / human_height` shapes the *reference*, while
  `scene_scale` places the *terrain* at real dimensions. `scene_scale` is read from the climbing task's
  `terrain.json` and **falls back to `smpl_scale` when the key is absent** (`robot_retarget.py:294`); the
  asset builder `examples/build_climbing_assets.py` documents its own default as 1.0 (`:20`). Only climbing
  tasks with a `terrain.json` take the new path — tasks without one (all `demo_data/climb/mocap_climb_seq_*`)
  still use the old robot-shrunk path, so **both branches are live and changes must handle each**. With
  root-relative retargeting, terrain points are removed from the interaction mesh entirely —
  **mesh = shape, explicit soft anchors = placement** (`compute_body_anchor_targets`, `robot_retarget.py:461`).
- `robot_height` is consumed purely as a scale factor, not a physical dimension.
- Adding a data format is a **registry edit, not a `Literal` edit**: `DataFormat = str` with runtime
  `_validate_data_format`; add to `DEMO_JOINTS_REGISTRY` (the J-axis schema — `demo_joints[k]` must name the
  joint at `joints[:, k, :]`) and `JOINTS_MAPPINGS[(format, robot)]`, plus `TOE_NAMES_BY_FORMAT`.
- Adding a robot needs **both** `models/<type>/<name>.urdf` (viser display) and `<name>.xml` (the solver
  model — `robot_xml_path` is derived by string substitution from the URDF path, never read from the URDF),
  an entry in `_ROBOT_DEFAULTS` (`config_types/robot.py:19`), a `RobotConfig._foot_sticking_links` branch
  (raises for unlisted types), and `JOINTS_MAPPINGS`. **URDF and XML must declare joints in the same order**
  (`990db94`: mismatch scrambled the visualization while the solve stayed correct, which is how it went
  unnoticed). `MANUAL_LB`/`MANUAL_COST` keys are integer qpos indices as strings — off-by-one there
  silently clamps the wrong joint.
- qpos/quat layout is MuJoCo order throughout: `[pos(3), quat_wxyz(4), joints, obj_pos(3), obj_quat_wxyz(4)]`.
  The one xyzw touchpoint is `scipy.Rotation.from_quat`. Source object poses arrive quat-*first* and are
  permuted to pos-first by `examples/robot_retarget.py::convert_object_poses_to_mujoco_order` (`:573`,
  `[:, [4,5,6,0,1,2,3]]`) — call it at **every** entry point (it is applied at `:662`, `:676`, `:677`, `:689`,
  for plain and `object_poses_augmented` separately), so a new loading branch needs it too.
- When comparing MuJoCo model-array values (`jnt_type`, `geom_type`) against `mujoco.mjt*` enums, prefer
  `int()` on both sides: MuJoCo 3.12's pybind11 3.1 makes enum-vs-numpy equality asymmetric
  (`np.int32 == enum` True, `enum == np.int32` False, and `x in (enum,)` False — element side), which zeroed
  every articulated Jacobian column once (`9fd5af8`, fixed at `interaction_mesh_retargeter.py:1379-1383`).
  `pyproject.toml` pins bare `"mujoco"` and `numpy==2.3.5` (2.4 breaks yourdfpy float conversion).
- Infeasible QPs do **not** crash: it drops the trust-region SOC and retries, then holds the previous frame
  and returns `cost = inf`, incrementing `self.infeasible_holds`. A run with nonzero `infeasible_holds` is
  silently degraded — grep the log. The saved `cost` is the last frame's value, not a sequence mean.
- The retargeter **regenerates collision geometry next to the task** as `*_scaled_<sx>_<sy>_<sz>.urdf|xml`.
  Some writers return early if the output exists (stale-artifact bug, fixed by `3a9bc56`'s `--overwrite`
  glob-clear); `.gitignore` ignores `*scaled*.urdf|*.xml` because they are derived — never commit them.
  That `.gitignore` (in `holosoma_retargeting/holosoma_retargeting/`, not the repo root) also ignores
  `demo_results*/`, `converted_res/`, `*.pt`, `*.pkl`, `*.sh` — yet `demo_data/OMOMO_new/*.pt` and
  `demo_data/height_dict.pkl` **are** tracked (56 files, added before those rules). New fixtures of those
  types need `git add -f`; real mocap-derived terrain assets must stay local.
- `--retargeter.debug` is not just verbosity: it blocks on `input("Press Enter to exit ...")`
  (`robot_retarget.py:908`), so it breaks unattended/batch runs.

## Conventions

- Commit messages are Conventional-Commits with a scope, scoped to the area changed —
  `feat(climbing): scene_scale - terrain stays at real dimensions`, `fix(n2): align display URDF joint order
  with solver XML order`, `fix(retargeting): support MuJoCo 3.12 joint enums (#198)`. Upstream commits carry
  the PR number in parentheses. Note the retargeting history uses short unprefixed subjects while core
  commits read as sentences; match the subproject you're editing.
- Reverts are done with `git revert` (the message is preserved quoted), not by hand-removing code.
- `docs/writing-extensions.md` is the authoritative contract for presets/robots/plugins/path loaders;
  `src/holosoma/holosoma/bridge/README.md` covers sim-to-real SDK bridges and their transport-cost tuning
  (`unitree_mp` is required only when the simulator process also loads `rclpy` — Unitree SDK and ROS2 both
  bundle CycloneDDS and heap-corrupt together).
- Vendored code: `src/holosoma_retargeting/holosoma_retargeting/src/terrain_reconstruction/` is a pinned
  fork of TERRA (`__init__.py` documents provenance; local edits are import rewrites only) — do not
  refactor it as first-party.
