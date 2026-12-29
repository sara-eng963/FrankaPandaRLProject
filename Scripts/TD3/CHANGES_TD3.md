# TD3 work: what changed and where it stands

Covers 27 to 29 December 2026. Updated 29 December, evening.

## Best agent so far: `rot_1`

Files are in `results/test_2029/`: `td3_agent.mat` (standard MATLAB `rlTD3Agent`), `frozen_policy.mat` (raw weights), `config.mat` (its exact settings), the 100 test scenes and the results. Its training log is in `results/rot_1/`.

- **Watch it:** in MATLAB, go to `Scripts/TD3` and run `watchTD3`. Use `watchTD3("new","failed")` for the scenes it failed and `watchTD3("old")` for the first agent.
- **Check it:** `checkTD3Export('rot_1',10)` compares the MATLAB agent with the raw weights on validation scenes.
- **Inputs:** the agent needs 30 inputs, the shared 21 plus the 9 from `td3Features.m`. `td3ReplayEnv.m` shows how to connect it.
- **Retrain it:** use the `rot_1` settings in `start_rotation_runs.ps1` with a new run name, because the trainer will not overwrite an existing run. `start_td3.ps1` expects MATLAB at a fixed path, so change that first if needed.
- **Do not tune on the test scenes** (seeds 2027 and 2029). Use seed 2028 for choosing between agents.

It solved 79 of 100 test scenes and 239 of 300 validation scenes. See "Second attempt" below for how that compares with the first agent.

## First agent: official seed-2027 result

The first TD3 agent solved **25 of 30 unseen test scenes (83%)** in the unmodified course environment (seed 2027, run once, policy frozen beforehand). On 300 larger validation scenes the same agent solved 220 (73%), so report both numbers.

| Final test | Value |
|---|---|
| Success | 25/30 |
| Collisions / joint limits / timeouts | 3 / 2 / 0 |
| Final distance to target, all cases | 0.063 ± 0.137 m |
| Final distance, successful cases | 0.017 m |
| Joint increment per step | mean 0.0063 rad, max 0.0100 rad |
| Sum of squared action changes | 3.60 ± 1.23 |
| Median episode length | 104 steps |

The agent, its test results and a copy of the code are in `Scripts/TD3/FINAL_83_percent/` (read-only). `td3_agent.mat` is a standard MATLAB `rlTD3Agent`.

## What was NOT changed

- **All changes are inside `Scripts/TD3/`.** The shared environment, shared reward, robot, collision, SAC and DDPG files were not edited.
- The simulator step, the success rule, the 7 actions (up to 0.01 rad per joint per step) and the 2 × 128 networks are the same.
- No planner or IK chooses the robot's moves. The shared scene generator uses IK and RRT, as before, only to check that a scene can be solved.

The team's TD3 branch has its own training scripts. They were not used. Four files were copied from it unchanged: `createTD3Agent.m`, `evaluateTD3Agent.m`, `createTD3EvaluationEnvironment.m` and `TD3_Experiment.m`.

## What is different from the shared setup

These need to be stated in the report, and the first three should be cleared with the instructor.

| Item | Shared setup | Final TD3 agent |
|---|---|---|
| Training code | toolbox `train()` | own MATLAB training loop, exported to `rlTD3Agent` |
| Inputs | 21 | 30: adds the direction from link 4, link 6 and the hand to the sphere |
| Penalty for being close to the sphere | weight 0.10, starts at 5 cm | weight 0.30, starts at 10 cm |
| Time limit in training | 400 steps, −10 if it runs out | 250 steps, no −10 (the test still uses 400) |
| Full-task training scenes | any start | arm starts at least 3 cm from the sphere (the test has no such filter) |

Everything else in the reward is the same: 20 × progress, −0.01 per step, +10 for success, −10 for a collision or joint limit, joint-limit weight 0.02.

## How the agent is trained

**Curriculum.** Practice moves in steps from easy to hard:

| Steps | Practice |
|---|---|
| 0 to 25k | reaching, sphere far away |
| 25k to 45k | 70% far sphere, 30% near sphere |
| 45k to 120k | 20% far, 70% near, 10% full task |
| 120k to 240k | 10% far, 30% near, 60% full task |
| 240k to 300k | 15% near, 85% full task, mostly scenes it recently failed |

**Methods added to basic TD3**

1. **Hindsight replay (HER):** a failed attempt is also stored as if the place it reached had been the target.
2. **Safe moves replayed backwards** (idea from CLAMGen, arXiv 2103.13267). Checked against the simulator: 240 moves matched.
3. **After a crash, the last moves are replayed with the sphere elsewhere** (idea from Xu et al. 2024, HER-CA). These simulator steps count towards the 300k.
4. **A quarter of each training batch comes from solved attempts** (idea from Hong et al. 2024).
5. **Gentler learning after 100k steps:** learning rate 3e-4 to 1e-4, and less random exploration.
6. **Smaller memory for the last 60k steps:** only the newest 200,000 stored moves are used.

Other main settings: discount 0.95, batch 256, training seed 2026.

**The 300k steps were built in three parts:** `full_paper_v3` (0 to 100k), then `full_paper_ft` (100k to 240k), then `full_focus_buf` (240k to 300k). Each part continued from the best validation checkpoint of the one before. The first two runs were also trained to 300k on their own, and other runs were tried, so more than 300k steps were spent on tuning overall. One detail to disclose: at the 240k switch, the optimizer's internal state came from slightly later in the previous run.

## Main runs

Success on the full task. The 60-scene scores are the best of many checks, so they look a little too good.

| Run | What was new | Best on 60 scenes | On 150 new scenes |
|---|---|---|---|
| Early pilots (20 to 40 scenes) | first curriculum | 0 to 5% | – |
| `full_g95` | better curriculum, shared reward and inputs | 25/60 | – |
| `full_g95_dir` | sphere-direction inputs (stopped at 260k) | 27/60 | – |
| `full_g95_dir_rew` | stronger closeness penalty (stopped at 280k) | 31/60 | – |
| `full_paper_v3` | methods 2 to 4 | 41/60 | 91/150 |
| `full_paper_ft` | gentler learning from 100k | 47/60 | 103/150 at 300k, 87/150 at its 47/60 checkpoint |
| `full_focus` | practice on failed scenes | 45/60 after 240k | 98/150 |
| **`full_focus_buf`** | **the same, plus smaller memory** | **45/60 after 240k** | **108/150** |

Two later runs from zero (`new_all`, `new_clear`) used 120 validation scenes. On a second set of 150 new scenes their best scores were 110 and 103, against 112 for `full_focus_buf`, so `full_focus_buf` was kept.

## Seeds and data leakage

| Seed | Use |
|---|---|
| 2026 | training |
| 2028 | validation and choosing between agents |
| 2027 | final test, opened once after the policy was frozen |
| 9001 | throwaway checks, never used for training |

No test scene matched any of the 4,550 training and validation scenes. All runs use one training seed, so variation between seeds has not been measured.

## Second attempt (finished 29 December, evening)

Two new agents were trained from zero, 300k steps each. New idea: stored moves are also turned around the robot's base, so each move teaches several directions (`td3Rotate.m`). This matched the simulator on 1,952 moves.

| Agent | 300 validation scenes | Test |
|---|---|---|
| **`rot_1`, at 280k steps** | **239 (80%)** | **79 of 100 (seed 2029, run once)** |
| `rot_2`, two updates per step | 221 (74%) | not tested |
| the first agent (`full_focus_buf`) | 220 (73%) | 25 of 30 (seed 2027, run once) |

`rot_1` failed 21 of its 100 test scenes: 9 collisions, 9 joint limits, 3 timeouts. It is a single run from zero, so its training is simpler to describe than the first agent's three parts. The inputs and training reward are the same as the first agent's.

The two test scores come from different scenes, so they cannot be compared directly. This attempt was started after the 83% result was known; report both results and say so. The 83% stays the official seed-2027 result. The agent is in `results/test_2029/frozen_policy.mat`.

## Still to do

1. Ask the instructor about the custom TD3 code, the extra inputs and the different reward.
2. The second agent, with the same seeds and step limit, and ideally the same inputs and reward. Check the SAC seeds and step totals against the brief first.
3. The IK comparison required by the brief. The repo has a `progress4-ik` branch, not reviewed here.
4. The report.

## Files

All paths are inside `Scripts/TD3/`.

| File | Purpose |
|---|---|
| `trainTD3Paper.m` | main trainer, saves a resumable checkpoint every 5,000 steps |
| `trainTD3HER.m` | first version of the trainer |
| `td3_config.m` | default settings; each run's real settings are in its `config.mat` |
| `start_td3.ps1`, `start_new_runs.ps1`, `start_rotation_runs.ps1` | start or resume runs |
| `buildTD3SceneBank.m`, `sampleSphereScene.m`, `resetScene.m`, `td3FixedTemplate.m` | create and load scenes |
| `td3Features.m` | the 9 extra inputs |
| `td3Rotate.m` | turning moves around the base (second attempt only) |
| `branchTD3Checkpoint.m` | continue from another run's best policy |
| `rolloutTD3.m`, `compareFinalistsTD3.m` | score policies on validation scenes |
| `exportTD3Agent.m`, `td3ReplayEnv.m`, `checkTD3Export.m` | convert to `rlTD3Agent` and check it |
| `finalTestTD3.m` | one-time final test |
| `secondTestTD3.m` | one-time test on seed 2029 |
| `watchTD3.m` | watch an agent in 3D on its test scenes |
| `watch_td3.ps1` | live progress viewer |
| `results/` | the scenes, the main runs, and `experiment_log.md` with the full history, including failed runs |
