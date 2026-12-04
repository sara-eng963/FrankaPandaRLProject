# SAC experiment workflow

This document describes SAC research protocols and historical experiments. The
[shared environment](Environment-Design.md) is algorithm-independent and requires
none of these checkpoints or curricula. Its standard interface is normalized 21/7;
SAC experiments retain their own explicitly selected historical representations.

## Scope and validation status

| Configuration | Observations / actions | Task distinction |
|---|---|---|
| Shared general environment | Normalized 21 / normalized 7 | Randomized 3–6 cm spheres, mixed EE-tube/arm-sweep sampling; fixed diagnostic mode also available |
| C04–C08 historical reaching | Raw 14 / normalized 7 | Historical reaching distributions and adapter-owned scaling/joint shaping |
| C09–C12 historical configurations | Normalized 14 / normalized 7 | Reaching or avoidance/reset distributions selected by curriculum/stage |
| C13 | Normalized 14 by default; optional 21 / normalized 7 | Fresh autonomous P25 mixture; optional C09 hyperparameter profile |
| C14–C16 lineage | Normalized 21 / normalized 7 | Protected continuations with curriculum-specific task mixtures |

The shared builder uses progress=20, step=0.01, success/failure=10,
joint-limit weight=0.02 and margin=0.20 rad, obstacle weight=0.10 and safety distance
0.05 m. These must not be projected backward onto every historical configuration:
legacy low-level tests use their own weights, earlier SAC reaching defaults disable
obstacle shaping, and later avoidance stages enable it explicitly. Likewise, a
14-dimensional checkpoint must not be fed the standard 21-dimensional observations.

The maintainer reported post-reorganization, pre-merge environment regressions and
selective loading/single-step use of **C16 Run_001 `final.mat`**. See the
[confirmed validation record](Environment-Design.md#confirmed-runtime-validation).
No independent post-merge rerun, optimizer equivalence, uninterrupted continuation,
full-session restoration, benchmark equivalence or verification of other checkpoints
is claimed. Protocol thresholds below describe selection rules, not new benchmark
measurements. Dated implementation-only and 2026-11-23 verification notes remain
historical evidence, with their original scope.

## C13: autonomous joint reaching and avoidance from scratch

From the project directory, the exact MATLAB training invocation is:

```matlab
addpath('Scripts/SAC');
result = SAC_Experiment(struct('curriculum',13,'mode',"train"));
```

Training starts only when explicitly invoked with `mode="train"`.
It reserves a new `Training_Results/SAC/C13/Run_###` directory and never overwrites
previous runs or protected agents. C13 constructs a fresh SAC agent with empty
replay and fresh optimizer/target states. It never loads a starting agent,
including demonstration-assisted checkpoints. Conflicting configuration overrides
are rejected before any continuation or expert configuration branch is reached.

Episode probabilities are 50% P25 active obstacle, 25% matched P25 inactive
obstacle, 12.5% full-workspace fixed-start reaching and 12.5% full-workspace
randomized-start reaching. Both P25 categories use the same existing feasible
scenario generator and 25%-remaining executable-path start selector. Inactive
cases retain their sampled start, target and sphere radius and move the sphere
to the existing inactive location. Workspace starts use the established ready
pose or original valid-start sampler. Probabilities apply to episode draws;
realized episode and interaction proportions are recorded, not forced equal.
RRT supports scenario generation and initial-state selection only. No expert
coordinator, demonstrations, replay insertion, imitation loss or external training
actions are enabled. Validation scenarios never enter training resets.

By default, observations remain normalized 14-vectors and actions remain seven normalized
joint increments. The robot, collision checks, core reward and joint-limit
penalty are unchanged; existing path-guided clearance shaping remains at weight
0.10 and safety distance 0.05 m. C09's fresh-agent architecture and remaining SAC
settings are reused: 128 hidden units, no RNN or network normalization,
sample time 0.05 s, discount 0.995, replay capacity 100000, batch 128,
target smoothing 0.001, 512 warm-start steps, learning frequency 1, one epoch,
one minibatch per epoch and policy-update frequency 5. C13 sets actor and both
critic learning rates to 3e-4, initial entropy weight to 1, entropy learning rate
to 3e-4 and target entropy to -7. Complete replay, optimizer, target and policy
state saving is enabled.

Training uses 200000 autonomous interactions and evaluates every 100 episodes,
with `Plots="training-progress"` and `Verbose=true`. The existing tracker enforces
the exact interaction limit, truncating the last episode when necessary. There
is no pretrained baseline gate, low-reaching-performance stop, success-based
early stop or automatic progression beyond P25. Evaluation reads only `pathBanks`
from `Training_Results/SAC/C12/Run_007/config.mat`; missing or incompatible banks
cause an error rather than regeneration. All four original seed-2061 levels
(P25/P50/P75/P100, 40 scenarios each), both active/inactive conditions, and the
existing fixed/randomized 120-target reaching benchmarks are reported separately.

Periodic checkpoints contain complete agents, numerical evaluation results,
cumulative training episode returns/outcomes, evaluation information and RNG.
`final.mat` also contains MATLAB training statistics and final evaluation results.
`training_statistics.mat`, `training_episodes.csv` and `training_categories.csv`
contain cumulative numerical statistics, refreshed at each periodic evaluation
and at termination. Each of the four training categories has separate success,
collision, joint-limit, timeout, successful-step and mean-return statistics.
Budget-truncated/unfinished episodes are retained individually and excluded from
completed-episode success rates.

Best selection maximizes **P25 active success**, requiring at least **114/120
fixed-start** and **108/120 randomized-start** reaching successes. These reaching
thresholds affect selection only. Ties retain the earliest eligible snapshot;
starting, periodic and final snapshots are all retained. If none qualifies,
`selectionFound=false`, `bestRate=NaN`, no `best.mat` is written, and the failure
to qualify is explicitly printed and saved in `results.mat`.

### Optional C13 link-clearance observations

`c13LinkClearanceObservations` defaults to `false`. With `true`, C13 creates a
fresh SAC agent with 21 observation inputs and reserves a separate
`Training_Results/SAC/C13_LinkClearance/Run_###` directory. The first 14 normalized
observations, seven actions, rewards, collision policy, SAC hyperparameters,
P25 mixture, 200000-interaction budget, evaluation frequency, exact validation
banks and checkpoint-selection rule remain the same. A 14-input agent cannot
be used with the 21-input representation; evaluation validates the selected shape.
Neither representation loads pretrained or demonstration-assisted agents.

Observations 15–21 are the minimum physical obstacle surface distances for:

| Observation | Explicit body group |
| --- | --- |
| 15 | `panda_link1` |
| 16 | `panda_link2` |
| 17 | `panda_link3` |
| 18 | `panda_link4` |
| 19 | `panda_link5` |
| 20 | `panda_link6` |
| 21 | `panda_link7`, `panda_link8`, `panda_hand`, `panda_leftfinger`, `panda_rightfinger` |

Each appended value is `min(d/0.20,1)`. The inactive distant sphere yields seven
ones. The fixed base `panda_link0` remains included in collision/reward queries
and is excluded from the seven moving-link observation groups. Bodies without
collision geometry contribute `Inf`, which saturates to one; NaNs are rejected,
not interpreted as safe distances.

The mapping resolves names against the actual `rigidBodyTree.BodyNames` and
checks complete body coverage. The existing collision helper returns rows in
`BodyNames` order followed by the base, with the single physical obstacle in
column `NumBodies+2`, following the [MathWorks distance-matrix contract](https://www.mathworks.com/help/robotics/ref/rigidbodytree.checkcollision.html).
Construction verifies that mapping at three asymmetric sphere probes against
independent geometry-level distances in each named body's local frame. The
verified groups, row names and physical-comparison error are saved in provenance.

Reset initializes a cache for the final accepted pose and physical obstacle.
Ordinary valid steps reuse the exact per-body distances already calculated for
collision checking and obstacle reward; encoding performs no collision query.
The cache updates only when the robot candidate is accepted. Invalid actions,
joint-limit failures and collision rejections retain the previous pose's cache.
Accepted timeout/success transitions update it normally. Observation 1–14
normalization and all reward/termination calculations are unchanged.

Exact evaluation-only diagnostic invocation from the project directory:

```matlab
addpath('Scripts/SAC','Scripts/Diagnostics');
diagnostic = diagnoseC13LinkClearanceObservations();
```

The diagnostic uses static scenes, two fresh interface-only agents and bounded
action checks. It performs no training, scenario planning, checkpoint loading,
replay insertion or file writes. It checks 14/21 input dimensions and seven
bounded action outputs, explicit group membership, independent physical distances
at reset and after motion, inactive ones, retained observations after invalid,
nonfinite, joint-limit and collision actions, and identical first-14 observations,
rewards and termination flags with the feature disabled. Success, timeout and
nonzero obstacle shaping are exercised. A boundary-joint diagnostic pose omits
only reset's start-workspace constraint to isolate a physical joint-limit
rejection; both representations use the same physical state and parameters.
All returned observations must be finite. The report contains per-case rewards,
failure codes and numerical comparison errors. The original diagnostic edit was
source-only; no standalone run of this diagnostic is included in the supplied
handover validation evidence.

Exact 21-input training invocation from the project directory:

```matlab
addpath('Scripts/SAC');
result = SAC_Experiment(struct('curriculum',13,'mode',"train", ...
    'c13LinkClearanceObservations',true));
```

Omitting the flag (or supplying `false`) keeps the original 14-input C13 experiment
and its original output directory. These invocations are provided for later use;
no MATLAB, diagnostic, simulation or training execution accompanies these edits.

### Optional C09 hyperparameters for the next 21-input C13 experiment

`c13UseC09Hyperparameters` defaults to `false`, preserving the original C13
settings. Enable it together with `c13LinkClearanceObservations=true` for a fresh
21-input agent using the actual C09 fresh-agent settings:

| Setting | Original C13 | C13 with C09 settings |
| --- | --- | --- |
| Actor learning rate | `3e-4` | `3e-6` |
| Each critic learning rate | `3e-4` | `3e-5` |
| Initial entropy weight | `1` | `0.01` |
| Entropy learning rate | `3e-4` | `1e-8` |

The original fresh-agent construction code now lives in the shared
`freshSACSettings` function inside `Scripts/SAC/SAC_Experiment.m`. C09 and this opt-in
profile enter the same C09 branch. All other previous curricula and the original
C13 profile retain their original construction settings. Before creating the
comparison agent, the function compares **every public SAC and initialization
option**, recursively including optimizer algorithms, thresholds and parameters,
against a separately constructed C09 option set. No defaults are guessed or
copied from documentation. The comparison restores RNG state before fresh
network initialization.

The shared settings include sample time `0.05`, discount `0.995`, replay capacity
`100000`, batch `128`, target smoothing `0.001`, warm-up `512`, learning frequency
`1`, one epoch and one minibatch per epoch, policy update frequency `5`, and
complete optimizer/target/policy/replay serialization. Initialization remains
128 hidden units, no RNN and no network normalization. Other toolbox options are
inherited from the same actual C09 constructor and included in the full option
comparison and saved snapshot. C09 leaves target entropy automatic; the
[documented SAC rule](https://www.mathworks.com/help/releases/R2025b/reinforcement-learning/ref/rl.option.rlsacagentoptions.html)
resolves it to `-7` for seven actions. Both the configured option and effective
target entropy are recorded.

The experiment reads **only `cfg`** from
`Training_Results/SAC/C13_LinkClearance/Run_001/config.mat` and reuses its seed for
the controlled comparison. An explicit conflicting seed is rejected. Missing or
incompatible comparison configuration produces an error; no fallback seed or
pretrained agent is used. The previous seed, configuration source and SHA-256
are saved as `cfg.c13Comparison`. No agent, replay, optimizer state, expert
demonstration or imitation data is loaded from that run.

Before baseline evaluation, C13 prints all effective SAC settings, including
nested optimizer properties, observation/action dimensions, seed and effective
target entropy. `config.mat` records `cfg.agentOptions`,
`cfg.agentInitializationOptions`, `cfg.effectiveSACHyperparameters` and, for the
opt-in profile, `cfg.c09HyperparameterReference` with the complete C09 constructor
snapshot and comparison result.

Exact MATLAB invocation from the project directory:

```matlab
addpath('Scripts/SAC');
result = SAC_Experiment(struct('curriculum',13,'mode',"train", ...
    'c13LinkClearanceObservations',true,'c13UseC09Hyperparameters',true));
```

This reserves the next unused `Training_Results/SAC/C13_LinkClearance/Run_###`.
Previous runs remain intact. The 21-input link-clearance representation, reward,
termination, episode probabilities, P25 restriction, 200000 autonomous
interactions, evaluation every 100 episodes, exact validation bank and best
checkpoint eligibility remain unchanged. Training still uses
`Plots="training-progress"` and `Verbose=true`. Baseline evaluation still runs
before `train` opens the monitor. The original profile edit was source-only; this
documentation revision does not rerun or revalidate that historical experiment.

## C14: protected continuation of the successful 21-input C13 agent

Exact MATLAB invocation from the project directory:

```matlab
addpath('Scripts/SAC');
result = SAC_Experiment(struct('curriculum',14,'mode',"train"));
```

C14 exclusively loads the complete `agent` from
`Training_Results/SAC/C13_LinkClearance/Run_002/best.mat` and recovers its
configuration and exact numerical `pathBanks` from the corresponding
`config.mat`. It requires the autonomous 21-input C13/C09-hyperparameter profile.
The experiment uses seed **2027**, **100000 additional autonomous interactions**,
evaluation every **100 new episodes**, `Plots="training-progress"` and
`Verbose=true`. Other overrides are rejected. C14 never enters the fresh-agent
or transfer branches and never assigns actor/critic weights, agent options,
replay or optimizer states. The original saved environment configuration is
passed to the existing C13 environment implementation, preserving its 21
normalized observations, seven joint actions, P25 episode probabilities, reward,
termination and collision checks. Training remains at P25 throughout.

Before training can start, evaluation must reproduce these exact success counts:

| Benchmark | Required baseline |
| --- | --- |
| P25 active | 25/40 |
| P25 inactive | 40/40 |
| P50 active | 17/40 |
| P75 active | 11/40 |
| P100 active | 4/40 |
| Fixed-start reaching | 115/120 |
| Randomized-start reaching | 110/120 |

All four active/inactive banks, both 120-target reaching sets, and historical
local/workspace baseline benchmarks are evaluated using the existing code.
The loaded complete agent must match all source agent options. Replay length
must match the selected C13 checkpoint's autonomous interaction count, capped at
its original replay capacity. The preflight compares every replay experience,
actor/critic/target parameters and states, actor/critic/entropy optimizer state,
policy state, options and other exposed serialized value fields before and after
baseline evaluation. Optimizer inspection follows the repository's existing
read-only R2025b regression convention. No agent reconstruction, state reset,
expert data, imitation regularization or replay insertion is used. Any baseline,
configuration or preservation mismatch aborts before `train`.

Training reserves the next unused `Training_Results/SAC/C14/Run_###` directory.
Before loading or evaluating the agent, it writes hash-verified exact copies of
the starting checkpoint to `protected_start.mat`, `starting.mat` and
`protected_best.mat`. `protected_start.mat` is never changed. If preflight fails,
the copies remain protected and `preflight_failed.mat` records the failure and
available numerical checks. Evaluation-only mode (`mode="evaluate"`) performs
the same preflight without creating files or training.

Checkpoint eligibility requires **P25 inactive >=38/40**, **fixed-start
>=114/120** and **randomized-start >=108/120**. Among eligible candidates, only
a strict improvement in **P25 active success** replaces `protected_best.mat`;
ties keep the earlier snapshot. The controller stages a copy of an already
saved complete checkpoint, appends selection metadata and replaces the protected
file atomically. An inferior or ineligible candidate never replaces it.

The supported custom training stop criterion stops on:

- **Success:** P25 active >=38/40 while meeting every eligibility requirement.
- **Protection:** two consecutive periodic evaluations each have at least one
  retention metric below 80% (fixed <96/120, random <96/120 or P25 inactive
  <32/40). This follows the existing guarded-continuation rule; the affected
  metric can differ between evaluations. Individual metric streaks are also saved.
- **Budget:** 100000 new autonomous interactions. A new per-run tracker counts
  additional steps independently of the loaded replay and trainer counters,
  truncating the last episode exactly at the limit if needed.

Baseline and final evaluations do not advance the consecutive-evaluation count.
A qualifying final evaluation also records success if the budget ended between
periodic evaluations. All existing immutable periodic checkpoints are retained.
`starting.mat`, periodic checkpoints, `final.mat`, `best.mat` and `results.mat`
retain the existing agent/evaluation/training-statistics fields. C14 additionally
saves `baselineVerification`, `preservation`, `guardState` and protection paths;
`guard_state.mat` records controller history, stop kind/reason and counters.
`best.mat` is copied from the protected best at completion, including the starting
agent when no eligible improvement occurred. The four training categories and
the `training_statistics.mat`, `training_episodes.csv` and
`training_categories.csv` formats are reused unchanged. `config.mat` includes
both experiment `cfg` and the inherited environment `envCfg`, exact banks,
source hashes, runtime options, RNG and preservation evidence.

The starting C13 files, its experiment directory and all earlier curricula remain
untouched by this protocol. At the original implementation handoff, the C14 edit
was source-only and its baseline/protection/training checks were not run as part of
that edit. That historical note is not a current claim that C14 never trained.

### C14 deterministic versus stochastic behavior diagnostic

The evaluation-only diagnostic compares exactly
`Training_Results/SAC/C14/Run_001/starting.mat` and `final.mat`:

```matlab
addpath('Scripts/SAC','Scripts/Diagnostics');
report = diagnoseC14PolicyBehavior();
```

It reads the saved `envCfg` and path banks from that run's `config.mat` and the
actual 120 targets, randomized initial configurations and initial EE positions
from `starting.mat`'s `baseline.pathTraining.Retention`. The fixed ready
configuration comes from the saved P100 parent starts and is verified against
the configured robot. Missing/incompatible saved scenarios cause an error;
scenarios are never regenerated. Both agents and both execution modes reuse
these exact arrays and the existing distant inactive sphere. Static numerical
resets and the existing SAC encoding/step adapter preserve all 21 observations,
normalization, rewards, collision checks and termination behavior.

For each agent, deterministic execution evaluates each scenario once using `getGreedyPolicy`
and stochastic execution uses the actual SAC `getExplorationPolicy` for five
repetitions per scenario. This is **2880 evaluation episodes**: 240 deterministic
and 1200 stochastic per agent. No ad hoc action noise is added, and the saved
agent's exploration setting is never changed. Policy state alone is reset
between episodes. Episode seeds follow
`2089 + 100000*(startSet-1) + 1000*(repetition-1) + scenario`, with fixed starts
indexed as set 1 and randomized starts as set 2. Starting/final comparisons
share episode seeds; the caller's RNG is restored afterward.

`report.Summary` has eight rows, separating agent, policy mode and start set.
Stochastic rows pool all 600 episodes in that combination. `report.PerRepetition`
also reports each repetition separately. Summaries include success rate,
mean/median final error in metres, collision/joint-limit/timeout counts, mean
successful episode steps, and percentage of **all** episodes with
`0.02 < final error <= 0.03` metres. Invalid-action counts are also returned.

For each timed-out episode, the diagnostic averages over its final 50 actions
and corresponding post-action target distances. Action magnitude means the L2
norm of the seven normalized joint actions; the L2 norm of the physical joint
increment vector in radians is reported alongside it. Summary tail statistics
average those per-timeout-episode means. No-timeout or no-success statistics are
`NaN`, rather than zero. `report.Episodes` contains per-episode outcomes/seeds and
tail metrics; aligned entries in `report.Trajectories` contain distance curves
including step zero and both action-magnitude histories.

A four-panel figure compares starting/final distance curves for the same
scenario and repetition in each policy/start-set combination, with a horizontal
line at the **2 cm** success threshold. Selection is deterministic: prefer
near-goal timeouts, then paired failures, then other failures, retaining the
earliest case on ties. Panels with no failures say so. The selected episode rows
are recorded in `report.PlotSelection`.

The diagnostic verifies unchanged actor/critic/target parameters and states,
optimizer states, replay contents/length, policy state, options and the agent's
exploration flag before/after evaluation. SHA-256 comparisons verify that both
checkpoints and `config.mat` remain unchanged. Only one agent and its replay
inspection snapshot are retained at a time. It prints eight concise numerical
summary lines and returns the full report; it does not train, insert replay,
write files or save/modify agents. The original diagnostic edit was source-only;
no standalone diagnostic result is included in the supplied handover evidence.

### C14 active-obstacle policy diagnostic only

Run only the saved active-obstacle comparison with:

```matlab
addpath('Scripts/SAC','Scripts/Diagnostics');
obstacleReport = diagnoseC14PolicyBehavior("obstacles");
```

The no-argument call and explicit `"reaching"` mode retain the existing reaching
diagnostic, seeds, metrics and paired failure plots. `"obstacles"` skips the
reaching scenarios and reaching plots. It loads the same C14 Run_001 starting
and final agents and the exact `config.mat` P25/P50/P75/P100 numerical banks.
The saved arrays are checked against the saved environment configuration and
replayed in their original order, including every initial q, target, sphere
center and radius. Nothing is regenerated and no path or expert action is used.

For each agent and each level, deterministic execution runs 40 episodes and
stochastic execution runs five repetitions of each scenario (200 episodes).
This is **1920 episodes total**. Both agents share the same per-level/scenario/
repetition seeds:
`2099 + 100000*(level-1) + 1000*(repetition-1) + scenario`.
Actual SAC deterministic and stochastic policy extraction is unchanged.

`obstacleReport.Summary` contains **16 aggregate rows**, separating agent,
policy mode and level. `obstacleReport.PerRepetition` contains **48 rows**,
including each stochastic repetition and the single deterministic repetition.
Both tables report success, collisions, obstacle-contact episodes, joint-limit
failures, timeouts, mean final error, minimum physical obstacle clearance and
mean per-episode minimum clearance. Existing episode/timeout-tail metrics remain
available too. `AllLevelsSummary` additionally pools the four levels for each
agent/policy combination. `Episodes`, `Trajectories` and `SavedPathBanks` retain
the underlying results and exact scenario arrays. Distances in returned tables
are metres; console summaries display final error in centimetres and clearance
in metres.

Collision counts use the original environment failure code, so they include
self-collisions. Obstacle-contact episodes are counted independently: a
body-to-physical-sphere distance of zero or `NaN` indicates contact/overlap.
Contact/overlap is reported as zero surface clearance; no penetration depth is
inferred. Minimum clearance includes initial and retained states and the tested
candidate when a collision rejects an action. Thus obstacle contact on a
rejected action is not hidden by the retained observation cache.

Ordinary accepted steps reuse the full-body distances already calculated for
collision checking/reward. Only collision-rejected candidates need an extra
world-only physical-distance query; it never changes the retained state or
observation. Per-step retained and rejected-candidate clearances are returned
separately in each trajectory. Joint-limit/invalid-action rejections use the
actual retained pose, as in the existing path evaluator. These diagnostic
measurements do not alter collision handling, rewards or the 2 cm success rule.

All existing read-only agent-state comparisons, source MAT SHA-256 checks and
caller RNG restoration apply to both modes. The obstacle mode prints concise
aggregate summaries and returns aggregate/per-repetition tables without writing
files, training or changing weights, optimizer state, replay or saved agents.
The extension was originally handed over as source-only; its standalone runtime
verification is not included in the supplied handover evidence.

## C15: native SAC continuation with P25/P50 training

From the project directory, the exact MATLAB training invocation is:

```matlab
addpath('Scripts/SAC');
result = SAC_Experiment(struct('curriculum',15,'mode',"train"));
```

C15 loads only the complete `agent` from
`Training_Results/SAC/C14/Run_001/final.mat`. Its exact environment and agent
configuration comes from that run's `config.mat`; the numerical reaching cases
come from `starting.mat`'s saved baseline. All four existing path-validation
banks are reused in their original order. Missing or inconsistent source data
aborts preflight instead of generating replacement validation tasks. The agent
is never reconstructed or reset, and no options or SAC learning rules are
assigned. Actor, both critics and targets, optimizer states, policy state,
learned entropy and replay contents are inspected before/after preflight and
every evaluation. Replay length is also checked against the C14 initial replay
length plus C14's recorded interactions, capped by its original buffer capacity.

Only the training-task distribution changes:

| Category | Episode probability |
| --- | ---: |
| Fresh P25 active | 25% |
| Fresh P50 active | 25% |
| Matched P25 inactive | 12.5% |
| Matched P50 inactive | 12.5% |
| Workspace fixed-start reaching | 12.5% |
| Workspace randomized-start reaching | 12.5% |

Every path category uses the existing fresh scenario generator and remaining
RRT-step start selector. Inactive categories sample through the same generator
as their active counterpart and move only the sphere center to the established
inactive location. Validation-bank scenarios never supply training resets.
RRT supplies scenarios and initial states only. Every training action comes
from standard MATLAB SAC; there are no demonstrations, injected experiences,
custom samplers, standard-deviation scaling or external control actions.
The 21 normalized observations, seven normalized joint-increment actions,
physical collision checking, reward, 2 cm success tolerance and complete saved
C09 SAC hyperparameters are preserved.

Training uses seed **2027**, at most **100,000 additional autonomous interactions**,
and evaluations every **100 episodes**. The existing interaction tracker ends
the last episode at the exact interaction budget. Its incomplete episode is
reported separately. `Plots="training-progress"` and `Verbose=true` remain
enabled. Conflicting overrides are rejected. `mode="evaluate"` performs the
same read-only baseline preflight without reserving a run or writing files.

Primary evaluation uses MATLAB's `getExplorationPolicy` and `getAction`.
`getGreedyPolicy` supplies a separate deterministic comparison. No policy
parameters, action transformations, action bounds or agent options are changed.
Both policies evaluate P25/P50/P75/P100 active and matched inactive banks plus
the exact 120 fixed-start and 120 randomized-start reaching cases. The native
deterministic comparison uses one repetition. Stochastic screening uses one
repetition per scenario; a screen satisfying the eligibility thresholds triggers
five-repetition stochastic confirmation. Baseline and final results always
receive five-repetition confirmation, even when screening fails. Confirmation
uses repetitions 1--5, including the screening repetition with the same seeds.
Rates pool every scenario/repetition outcome, with aggregate and per-repetition
tables and numerical episode outcomes retained.

Evaluation seeds match the existing diagnostics: **2089** for reaching and
**2099** for obstacle tasks. Each episode uses
`benchmarkSeed + 100000*(set-1) + 1000*(repetition-1) + scenario`.
The ordered sets are fixed/random reaching and P25/P50/P75/P100 obstacles;
active/inactive pairs use identical seeds. These seeds are paired across
policies and checkpoints, and evaluation restores the training RNG afterward.

Only **confirmed native stochastic** results can select a checkpoint:

- P25 active >=90% (180/200).
- Fixed-start reaching >=95% (570/600).
- Randomized-start reaching >=90% (540/600).

Among eligible checkpoints, a strict improvement in P50 active success replaces
the protected best. Success stops training at confirmed P50 active >=95%
(190/200), with all three eligibility requirements met. Protective stopping
retains C14's three monitored reaching benchmarks: fixed, randomized and P25
inactive. It stops after two consecutive periodic evaluations each having any
of those rates below 80%. Confirmation, when available, replaces that screen's
assessment and does not count as a second evaluation. Deterministic results
never affect selection or stopping. A low baseline does not block training or
count toward protective stopping. P50 inactive remains separately reported.

Training reserves the next unused `Training_Results/SAC/C15/Run_###`. Before
loading/evaluating the agent it copies the C14 final checkpoint to immutable,
byte-verified `protected_start.mat` and the new run's `starting.mat`. Starting
evaluation metadata is appended only to the new `starting.mat`. Each periodic
evaluation saves a complete immutable `checkpoints/Evaluation_######.mat`
before selection. Only an eligible, confirmed P50 improvement can create or
replace `protected_best.mat`. `final.mat` always saves the complete terminal
agent and confirmed final evaluation. If an eligible checkpoint exists,
`best.mat` is copied from its protected complete snapshot; otherwise no best
file is created and the result explicitly reports `selectionFound=false`.
`results.mat`, `guard_state.mat`, numerical training statistics and episode/
category CSVs preserve separate outcomes for all six training categories.
Source-file checksums and complete-agent preservation reports are saved.
All C14 source checkpoints and previous experiments remain untouched.

**Historical implementation note:** the original source-edit review did not run
MATLAB, diagnostics, simulations or training. Current reported environment and
final-agent checks are recorded separately in the validation summary above.

## C16: full-path P100-focused continuation of the selected C15 final agent

From the project directory, the exact MATLAB training invocation is:

```matlab
addpath('Scripts/SAC');
result = SAC_Experiment(struct('curriculum',16,'mode',"train"));
```

C16 exclusively loads the complete agent from
`Training_Results/SAC/C15/Run_001/final.mat` and uses that run's `config.mat`,
including its exact numerical reaching bank, four path-validation banks and
evaluation seeds. It skips a dedicated P75 stage and uses the same fixed mixture
throughout the run:

| Fresh training category | Episode probability |
| --- | ---: |
| P25 active | 5% |
| P50 active | 10% |
| P75 active | 10% |
| P100 active | 25% |
| Matched P25 inactive | 2.5% |
| Matched P50 inactive | 5% |
| Matched P75 inactive | 5% |
| Matched P100 inactive | 12.5% |
| Fixed-start workspace reaching | 12.5% |
| Randomized-start workspace reaching | 12.5% |

Each active/inactive pair uses the existing fresh scenario generator with the
specified remaining executable-path fraction. Inactive scenarios retain the
sampled initial configuration, target and sphere radius and move only the
physical sphere center to the established inactive location. Workspace cases
retain the established target and valid-start samplers. RRT is used exclusively
for scenario generation, feasibility verification and initial-state selection.
No validation scenario supplies a training reset or action. Realized episode
and interaction fractions and outcomes are saved for all ten categories.

Before loading/evaluating the agent in training mode, C16 reserves the next
unused `Training_Results/SAC/C16/Run_###` and protects byte-identical copies as
`protected_start.mat` and `starting.mat`. Preflight then requires all of:

- C15 `results.mat`, `final.mat`, `best.mat` and selection history identify
  `final.mat` as the selected eligible native-stochastic P50 best. A tied final
  checkpoint that was never selected is rejected; C16 does not substitute a
  different checkpoint.
- C15 `best.mat` and `protected_best.mat` have identical bytes. The loaded final
  and selected-best agents have identical actor, both critics and targets,
  optimizer states, policy state, learned entropy, options and replay contents.
- C15's saved final/best evaluation reports agree and are confirmed eligible;
  their banks and evaluation seeds match the saved configuration exactly.
- Five native-stochastic repetitions reproduce these exact success counts:
  P25 **194/200**, P50 **174/200**, P75 **141/200**, P100 **43/200**, fixed
  reaching **600/600**, randomized reaching **600/600**.

A selection, state, configuration or baseline mismatch aborts before training.
Failure metadata is retained in the new run without altering any C15 file.
The original complete SAC agent is never reconstructed or reset. Its replay
length is checked against C15's initial replay plus recorded interactions,
capped by the unchanged buffer capacity. Learning state is inspected before and
after every evaluation. The 21 observations, normalization, seven normalized
joint-increment actions, action bounds, reward, collision checks, SAC options
and 2 cm success tolerance remain unchanged. C16 uses a separate reset adapter
around the existing environment template, encoder and normalized step; no prior
curriculum reset, evaluator or training-control implementation is changed.

Training uses seed **2028**, `Plots="training-progress"`, `Verbose=true` and at
most **100,000 additional autonomous interactions**. Existing interaction
accounting enforces the exact budget and reports any final budget-truncated
episode separately. Periodic evaluation occurs every **250 completed training
episodes**, verified against the tracker. A budget-truncated episode cannot
trigger a premature periodic evaluation.

Periodic screens use one native-stochastic repetition per scenario, with no
deterministic rollout. A screen is promising when all retention thresholds pass
and P100 success is at least the protected confirmed best. Any screen with P100
success >=90% also triggers confirmation, including when its retention screen
fails. Confirmation runs five stochastic repetitions and a separate one-pass
native-deterministic comparison. Initial and final evaluations always run this
confirmed evaluation, without an extra screen. Evaluation uses only MATLAB's
`getExplorationPolicy`, `getGreedyPolicy` and `getAction`; it never changes
distribution parameters, action transformations or the SAC algorithm.

The exact saved C15 scenario order and evaluation seeds are reused. The seed
rule remains `benchmarkSeed + 100000*(set-1) + 1000*(repetition-1) + scenario`,
with paired active/inactive seeds. Confirmation includes repetitions 1--5, so
repetition 1 uses the same seed as its screen. Training RNG state is restored
after evaluation. Both policies report all four active/inactive levels and both
reaching benchmarks; aggregate and per-repetition statistics remain separate.

Checkpoint selection maximizes **confirmed native-stochastic P100 active**
success subject to:

- P25 active >=90% (**180/200**).
- P50 active >=85% (**170/200**).
- P75 active >=70% (**140/200**).
- Fixed-start reaching >=95% (**570/600**).
- Randomized-start reaching >=90% (**540/600**).

The verified starting policy already satisfies all five requirements and enters
the protected selection with P100 **43/200**. Only an eligible strict P100
improvement can replace `protected_best.mat`. A screen can never promote a
checkpoint. Successful stopping requires confirmed P100 >=90% (**180/200**)
and all five retention requirements. Protective stopping preserves C15's
monitored reaching benchmarks (fixed, randomized and P25 inactive): any of
those below 80% at each of two consecutive periodic evaluations requests a
stop. Confirmation replaces its screen's assessment and never counts as a
second evaluation. Initial/final evaluations do not advance the protective
streak, and deterministic comparison cannot select a checkpoint or stop a run.

Every periodic screen saves a complete immutable
`checkpoints/Evaluation_######.mat`, including any confirmation and comparison,
before checkpoint selection. `final.mat` is saved before final evaluation and
then receives its confirmed results. `best.mat` is copied from the complete
protected eligible best. Configurations, selection/baseline verification,
source hashes, guard history, numerical training statistics, and episode and
ten-category CSVs are saved under the new C16 run. C15 source files and the
immutable C16 protected starting file are verified unchanged afterward.

`mode="evaluate"` performs the same strict read-only source and baseline
verification without reserving a run or writing results. No demonstrations,
imitation loss, replay injection, custom action sampling or external control
actions are enabled. The original implementation/review was source-only. The later
reported selective C16 `final.mat` load and general-environment step are verified
within their stated scope; they do not revalidate this entire training protocol.

## Active architecture

`Scripts/SAC/SAC_Experiment.m` is a function entry point with a configuration block
near its beginning. It owns agent loading/creation, deterministic and protocol-specific
stochastic evaluation, explicit training, checkpoint selection and provenance. It does not consume base
workspace variables. `Scripts/SAC/SAC_Environment.m` owns normalized actions, the
joint-limit reward term, ready-state construction and nearby-goal resets.
Its file-local callbacks are valid MATLAB function handles; keep the file and
`Scripts/SAC` on the path when restoring saved callbacks.

SAC calls the organized shared low-level callbacks with its explicit historical
interface settings. Its adapter multiplies normalized actions by 0.01 rad, encodes
the selected raw-14/normalized-14/normalized-21 observation representation, and adds
the joint-limit term once. It omits the shared builder's `normalizedInterface=true`
flag, preventing duplicate scaling, encoding and joint shaping. Obstacle shaping is
applied once in the core when enabled. Success, invalid-action, joint-limit,
collision and timeout rules remain as specified by the selected parameters;
proximity terms are skipped for failure codes, including timeout. Early reaching
profiles use a distant sphere; later avoidance curricula use active physical
obstacles and the distributions described in their sections.

## Configure and evaluate

```matlab
addpath('Scripts/SAC');
r = SAC_Experiment();  % mode="evaluate", no files saved and no training
r = SAC_Experiment(struct('curriculum',5,'goalX',[0.03 0.04], ...
    'goalY',[-0.0125 0.005],'goalZ',0, ...
    'extraGoals',[0.03 -0.0125 0; 0.04 -0.0125 0]));
```

All distances are metres. Equal range endpoints provide a fixed target.
Unknown configuration fields are rejected. The workflow seeds its own work and
restores the caller RNG afterward. Environment constructor validation consumes
randomness before training; initialization and pretraining RNG states are saved.

The local benchmark preserves the historical nine grid targets plus five
extensions, their order, ready configuration, 400-step horizon and 2 cm success
criterion. Success also requires failure code zero. Workspace evaluation uses the
reconstructed 25-target grid X=[3,4,5,6,8] cm, Y=[-1.5,-1,-0.5,0,1] cm, Z=0.
Each result contains offsets, success flags, final errors, failure codes and steps.
This reconstruction matches the recorded success count but does not recover the
missing historical evaluator source or independently identify the old result row.

## Explicit training (historical C05 example)

```matlab
r = SAC_Experiment(struct('mode',"train",'curriculum',5, ...
    'maxEpisodes',20,'evaluateEvery',2));
```

Continuation loads the variable `agent` from the standardized C04 checkpoint and
validates its K settings. It does not reconstruct a new agent around actor weights
or reset the replay buffer. Policy update frequency is 5; actor, both critics and
entropy learning rates are 3e-5; gamma=0.995, batch=128, warm start=512,
replay capacity=100000, learning frequency=1, one epoch and one minibatch,
target smoothing=0.001 and target update frequency=1.
Reward weights are progress=20, step=0.01, success=10, failure=10,
joint-limit margin=0.20 rad and weight=0.02. These are not curriculum knobs.

For a fresh C05 experiment, set `startCheckpoint` to the empty string. The
initialization code requests `NumHiddenUnit=128`, `UseRNN=false` and
`Normalization="none"`; it delegates network construction to the toolbox. Other
curricula have their own initialization/continuation restrictions and options,
described above. Evaluation of a fresh agent remains non-training. In this C05
workflow, training a loaded agent requires the local baseline to pass unless
`requireBaselineSuccess=false` is deliberately supplied.

The earlier proposed C05 continuation used Y=[-0.0125,0.005] m, retained in the
explicit evaluation example above. The current configuration block defaults to
X=[0.03,0.10], Y=[-0.05,0.005], Z=0 m offsets, with curriculum 5 and evaluation
mode. Do not confuse the historical proposal with those current defaults. Later
curricula also contain fixed protocol branches rather than being unrestricted
configuration changes. K's exact original training ranges/RNG were not saved;
C04 is its standardized baseline identifier.

## Output and checkpoint policy

The filenames below are common conventions. The local-success selection rule at
the end of this section describes the historical C04/C05 reaching workflow;
C13–C16 use the separate eligibility and selection rules specified in their sections.

Evaluation returns results in memory only. Training atomically reserves the first
unused `Training_Results/SAC/Cxx/Run_NNN` directory; existing directories are never
reused. It writes:

- `config.mat`: full configuration, agent options, seeds/RNG, toolbox versions,
  source commit, runtime source hashes and starting checkpoint SHA-256.
- `starting.mat`: continuation agent and pretraining benchmark results.
- `checkpoints/Evaluation_NNNNNN.mat`: agent, local evaluation, training episode
  information and RNG state, every configured evaluation interval.
- `final.mat`: agent, training statistics and ending RNG.
- `best.mat`: selected agent, score and selected source snapshot.
- `results.mat`: baseline, final local evaluation and selection metadata.

Agent checkpoints use variable `agent`. Replay, optimizer, target and SAC policy
state saving are enabled. In the historical C04/C05 workflow, best selection uses
original local success rate; ties
retain the earliest snapshot, including the starting agent. Thus an already
14/14 baseline may remain selected even when a later policy improves elsewhere.
Use the final and periodic snapshots to investigate curriculum progress; selection
on new-region performance is a separate experimental decision.

A checkpoint preserves learned state, not an identical uninterrupted experiment:
MATLAB's SAC serializer omits some scheduling counters; original K RNG/session
state is unavailable. Recorded commit plus source hashes identify dirty/uncommitted
runtime source. No environment objects or personal absolute paths are deliberately
added to provenance; MATLAB training statistics may still contain its own paths.

## Baseline preservation and verification

Original: `Training_Results/SAC_K_20261120_225730/best_reaching_agent.mat`,
variable `bestReachingAgent`. Standardized:
`Training_Results/SAC/C04/SAC_C04_Agent.mat`, variable `agent`.
Both hashes are in `SAC_Checkpoint_Provenance.json`. A read-only external original
backup and historical source backup were made before standardization. Original
experiment files remain in place. MATLAB reserialization changes checkpoint bytes.

Recorded K evidence: 14/14 local; 18/25 workspace with historical agent association
based on experiment context. Refactoring evaluation independently returned 14/14
and 18/25 on the reconstructed grid. Replay count is 1204. Verification compares
actor/critic/target parameters, target state, Adam moments/update counters via
read-only struct inspection, entropy state, complete replay contents and greedy
actions at every visited workspace-benchmark observation.

```matlab
addpath('tests');
report = runSACVerification();
```

The runner also executes six existing suites: FK, action update, collision,
step/reset (the historical 22-case suite), goal sampling and actual randomized
environment integration. The current scripts have since evolved.
The SAC suite covers physical mapping, reward shaping, failure/termination cases,
fixed/random resets, default and fresh evaluation, local success and migration
comparisons. Historical comparisons run when the original local artifact exists;
the legacy evaluator comparison also requires its preserved local source.
All six existing suites and the SAC suite passed locally on 2026-11-23.
Historical/new evaluator final errors differed by at most 1.94e-10 m in the full
suite (a focused rerun was exact); tests use a 1e-9 m numerical comparison bound.
Task success remains 0.02 m, with identical success, failure codes and step counts.
Tests report whether historical checkpoint comparison occurred. A source-only
checkout must obtain the official checkpoint before policy regression testing.

The 2026-11-23 verification did not exercise training, interrupted-run recovery or
live periodic checkpoint saving. This is a dated limitation of that verification,
not a statement that no subsequent training occurred. The later supplied handover
checks verify the shared environment and selective C16 final-agent use; they do not
establish full-session restoration or uninterrupted continuation. The offline
inspector and reset-reliability diagnostic remain separate tools; the supplied
20-reset reliability result is documented in the current validation record.

## Git and historical files

Bulk research results are ignored by directory, not by a global MAT-file rule.
The historical evaluator and normalized-step helpers live only in `sac.legacy`.
Historical entry points are preserved by Git, not by forwarding files.
Earlier pre-refactor backups remain historical references, not package dependencies.
The standalone viewer is in `Scripts/Visualization/pandaEpisodeViewer.m`. Distribute protected
checkpoints externally with their provenance hashes, separate from source control.

## Package organization and C16 loading

Public `SAC_Experiment(...)` and `SAC_Environment(...)` entry points are unchanged.
Supporting calls directly use `environment.main`, `environment.scenario`,
`environment.curriculum`, `sac.training`, `sac.evaluation` and `sac.legacy`.
Each implementation exists once. The six original class implementations now live
in the SAC packages, inherit directly from `handle`, and use updated qualified self
references. No root environment aliases or compatibility subclasses remain.
Source hashing covers the authoritative package trees. Numerical behavior, curriculum
tables, agent settings and selection protocols are unchanged.

For C16, native agent loading is distinct from restoring a saved training session.
Controller/tracker snapshots are structs, while saved `trainingOptions` captures
historical controller/tracker objects through `StopTrainingValue`. Rebuild controls
and environment callbacks using the current source; do not assume loading those old
session callbacks is necessary for agent continuation. No historical compatibility
file is retained without evidence of an agent-loading dependency. Selective C16
Run_001 `final.mat` agent loading, replay capacity/count, normalized action generation
and a single general-environment step were reported as successful. That result does
not cover optimizer equivalence or other checkpoints. See the
[loading evidence and remaining checks](Environment-Design.md#c16-agent-compatibility-and-remaining-checks).

The existing curriculum-16 invocation still starts from the prescribed C15 checkpoint;
it does not implement arbitrary resumption from a C16 checkpoint. That protocol was
not modified. Saved results, agents, configurations and historical hashes are untouched.

## Ordinary script subfolders

The public entry points are `Scripts/SAC/SAC_Experiment.m` and
`Scripts/SAC/SAC_Environment.m`. Add `Scripts/SAC` before invoking their unchanged
function names. Diagnostics are in `Scripts/Diagnostics`; the standalone viewer is
in `Scripts/Visualization`. Shared `create_rl_environment.m` and `robot_setup.m`
remain directly under `Scripts`. No forwarding files exist at former paths.

SAC and diagnostic functions now climb three directory levels to find the project
root, including the expert branch and all C14/C15/C16 continuation branches. Source
hashing recursively includes every `.m` file under `Scripts` as well as both package
trees. These are path changes only; numerical and training implementations are unchanged.

Add `Scripts/SAC` before selective loading or callback reconstruction. File-local
names are retained, but historical handles may encode old source paths; rebuild
session callbacks from current source. The C16 verification scope and remaining
checks are listed in the preceding section and the linked environment design notes.
