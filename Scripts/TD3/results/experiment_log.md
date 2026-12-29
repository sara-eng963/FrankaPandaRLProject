# TD3 experiment log

Shared environment, reward, 21 observations and 7 actions unchanged. Networks 2x128.
Training seed 2026, validation base seed 2028. Test seed 2027 is not opened until a policy is frozen.
No IK or planner acts in training or evaluation. The shared scene generator uses IK/RRT
offline only, to check that a scene is feasible; the route is never stored or shown to the agent.

| Run | Env steps | Settings | Validation result | Conclusion |
|---|---|---|---|---|
| smoke_1, smoke_prof0/1, smoke_2 | 6,000 / 1,400 / 1,400 / 2,400 | pipeline checks | not meaningful | code runs |
| pilot_g95 | 40,000 | gamma 0.95, reach only, sphere parked behind base | reach 30/30, task 0/20 | reaching learned |
| pilot_g98 | 40,000 | gamma 0.98, same | reach 27/30, task 0/20 (best checkpoint 1/20) | reaching learned |
| pilot_obs_g95 | stopped after its 60,079-step report | gamma 0.95, then 80% full task | reach 30/30, task 0/40 | stopped: parked-sphere input was -17.6 scaled vs -0.8 in the task |
| pilot_obs_g98 | stopped after its 75,249-step report | gamma 0.98, same | reach 25/30, task 2/40 | stopped: same flaw |
| full_g95 | 300,000 | gamma 0.95, graded sphere curriculum (td3_config.m), shared reward, 21 observations | 11/60 task at 120k, running | best so far |
| full_g98 | stopped after its 100,105-step report | gamma 0.98, same | 4/60 task | stopped: near-sphere training success 2% |
| full_g98_utd2 | stopped after its 80,030-step report | gamma 0.98, 2 updates per step | 5/60 task | stopped: near-sphere training success 1% |
| full_g95_dir | 300,000 | full_g95 + 9 sphere-direction inputs (td3Features.m, forward kinematics only) | running | tests the inputs |
| full_g95_dir_rew | 300,000 | full_g95_dir + obstacle reward weight 0.3 (was 0.1), distance 0.10 m (was 0.05) | running | tests the reward; differs from the shared reward |

## To disclose in the report
- TD3 is a custom MATLAB loop (hindsight replay, pre-tanh penalty), exported to a toolbox rlTD3Agent; it does not use the toolbox train().
- In training, episodes are cut at 250 steps and time limits are bootstrapped (no -10 for the 400-step timeout). Validation and test use the shared rules.
- Real-task training/validation scenes require >= 0.03 m start clearance. The main test set does not.
- Three 300k variants plus the pilots above were run for tuning; one is selected on validation.

## Paper-based run (started 2026-12-27 13:11)
| Run | Env steps | Settings | Status |
|---|---|---|---|
| smoke_3, smoke_4 | 1,200 / 1,500 | code checks; smoke_4 verified 240 reversed moves against the simulator (observation error 0, reward error 1.4e-6) | done |
| full_paper | 300,000 | full_g95_dir_rew + reversed safe moves (CLAMGen), sphere moved after a crash (HER-CA, Xu et al. 2024), 25% of each batch from solved episodes (after Hong et al. 2024) | running |

- Reversed moves use no simulator steps. Moved-sphere replays do, and are counted inside the 300,000.
- Holdout validation scenes built 14:10-14:15: banks/holdout_full_1/2 (75 each, seed 2028, streams 21 and 22), only for comparing finalists.
- Laptop slept about 13:36 to 14:07 during full_g95_dir, full_g95_dir_rew and full_paper: their logged minutes include sleep, so do not report them as training time.
- Export check, 10 validation scenes each: rlTD3Agent gave the same outcome and step count as the trained weights in 10/10 (21 inputs, full_g95) and 10/10 (30 inputs, full_g95_dir); final-error gap at most 0.0002 m.

## Stopped runs and restart (2026-12-27 evening)
- full_g95_dir (stopped at 260k), full_g95_dir_rew (280k) and full_paper (120k) were paused at the user's request about 14:46; the paused processes were later found gone (cause unknown). Best validation: 27/60, 31/60, 39/60. best.mat files kept.
- trainTD3Paper now saves full checkpoints. smoke_5a/5b failed on a filename bug; smoke_6a vs smoke_6b (stopped and resumed) gave identical weights.
- full_paper_v2 started 20:41: same settings and seed as full_paper, fresh 300,000 steps. This is a second attempt at the same setup; full_paper stays in the record.

## Restart (2026-12-28)
- full_paper_v2 ended before its first checkpoint, no results; probably closed together with the app session that started it.
- Checkpoints now every 5,000 steps. smoke_7 (stopped, resumed) matched smoke_6a exactly.
- full_paper_v3 started 20:23: same settings and seed as full_paper, fresh 300,000 steps. Start or resume with Scripts/TD3/start_td3.ps1.
- Leakage check on all scene files: 4,000 training (seed 2026) and 400 validation (seed 2028, 150 of them holdout) scenes, none shared. Test scenes (seed 2027) not generated.
- full_paper_v3 matched full_paper exactly at all five checks up to 100k steps, so the two are one repeatable run, not two samples.
- full_paper_ft (2026-12-28 21:12): continues the 100,074-step checkpoint of full_paper_v3 (39/60, chosen on validation) with replay memory and optimizer state, actor and critic learning rate 1e-4 (was 3e-4), exploration noise 0.05-0.20 (was 0.05-0.35). Ends at 300,000 total steps including the first 100k. Disclose: branched from a validation-chosen checkpoint, original run also trained to the end.
- Finished 2026-12-28: full_paper_v3 best 41/60 (180k), last 38/60. full_paper_ft best 47/60 (240k), last 44/60. From 220k to 300k full_paper_ft led at every check.
- Failures of the full_paper_ft best policy on 150 TRAINING scenes: 112 solved, 27 collisions (mostly with the hand already near the target), 3 limits, 8 timeouts.
- full_focus and full_focus_buf (22:54): both continue the 47/60 policy at 240,019 steps, 60k steps left. 85% full-task scenes, 15% near-sphere practice, 60% of full-task scenes from recently failed training scenes. full_focus_buf also learns only from the newest 200,000 stored transitions (memory at start: 475,977).
- Disclose: branched from validation-chosen checkpoints twice. Replay cut back to the 240k point (row count verified), but the Adam moments came from full_paper_ft's last checkpoint.

## Finalists on 150 holdout validation scenes (2026-12-29, seed 2028 streams 21 and 22)
Laptop shut down about 23:20 on 12-28; both focus runs resumed from their checkpoints (about 295k) and finished at 300k.
| Policy | 60 usual scenes | 150 new scenes | of the 70 with start clearance >= 0.03 m | collisions / limits / timeouts |
|---|---|---|---|---|
| full_focus_buf, 300k | 45/60 | 108 (72%) | 59 (84%) | 25 / 9 / 8 |
| full_paper_ft, 300k | 44/60 | 103 (69%) | 52 (74%) | 23 / 5 / 19 |
| full_focus, 300k | 44/60 | 98 (65%) | 55 (79%) | 33 / 10 / 9 |
| full_paper_v3, 180k (its best) | 41/60 | 91 (61%) | 48 (69%) | 50 / 2 / 7 |
| full_paper_ft, 240k (its best) | 47/60 | 87 (58%) | 45 (64%) | 29 / 9 / 25 |
- The 47/60 checkpoint did not hold up: it was a lucky peak on the 60 scenes used to choose it.
- The usual 60 scenes all have start clearance >= 0.03 m; 80 of the 150 new ones start closer. The unmodified course test has no such filter.
- The holdout set has now been used to compare these five policies. Test set (seed 2027) still not generated.

## Improved recipe, two fresh 300,000-step runs from zero (started 2026-12-29 12:47)
- Both: seed 2026, direction inputs, gamma 0.95, proximity weight 0.3 within 0.10 m, paper replay ideas, newest 200,000 transitions only, running average of actor weights (rate 5e-4) used for validation and saving.
- Learning rate 3e-4, then 1e-4 from 100k and 3e-5 from 270k. Max noise 0.35, 0.20, 0.10. Failed training scenes: 30% of full-task scenes, 60% from 200k. Near-sphere practice drops to 15% at 200k.
- new_all practises on all 2,000 full scenes; new_clear only on those with start clearance >= 0.03 m. Validation: first 120 validation scenes with no clearance filter, so scores are not comparable with the earlier 60-scene ones.
- smoke_8a/8b: resume exact with the new features. smoke_8c: default settings give the same weights as the earlier trainer.
- New comparison scenes: banks/holdout2_full_1/2 (75 each, seed 2028, streams 23 and 24).
- Both finished 2026-12-29. Best on the 120 validation scenes: new_clear 90/120 (260k), new_all 88/120 (260k); full_focus_buf scores 84/120 there.
- On the 150 unused holdout2 scenes: full_focus_buf final 112 (75%), new_all best 110 (73%), new_all final 109 (73%), new_clear best 103 (69%), new_clear final 101 (67%). The improved recipe did not beat full_focus_buf.
- full_focus_buf over both holdout sets: 220/300 (73%). Holdout 1 was used to choose it; holdout 2 was not, though it has now been used to compare these five.
- Scores of the first comparison moved to results/holdout1/.

## FINAL TEST (run once, 2026-12-29 about 16:28, seed 2027)
Frozen policy: full_focus_buf, 300,000 steps (frozen_policy.mat). Chosen on seed 2028 scenes before any test scene existed. Script rehearsed first on 4 throwaway scenes (seed 9001, results/rehearsal).
| Set | Success | Collision | Limit | Timeout | Final error, mean +/- std | Median steps |
|---|---|---|---|---|---|---|
| A: unmodified shared environment (main result) | 25/30 (83%) | 3 | 2 | 0 | 0.063 +/- 0.137 m | 104 |
| B: start clearance >= 0.03 m | 24/30 (80%) | 1 | 3 | 2 | 0.108 +/- 0.193 m | 108 |
- A and B overlap, so they are not independent. Set A: mean increment 0.0063 rad, max 0.0100 rad, summed squared action change 3.60 +/- 1.23, 18.9 s wall time.
- Leakage check: none of the test scenes among 4,550 used scenes. rlTD3Agent export: 30/30 identical outcomes.
- Broader estimate from 300 holdout validation scenes: 220/300 (73%).
- Training lineage: full_paper_v3 0-100k, full_paper_ft 100k-240k, full_focus_buf 240k-300k; 145.8 min logged. Other runs were also trained and compared (see above).
- No TD3 tuning after this point: the test scenes have been seen.

## New attempt after the final test: rotation runs (started 2026-12-29 evening, from zero, 300,000 steps each)
- The tested policy (25/30) stays the official result; verified read-only copy with code in Scripts/TD3/FINAL_83_percent.
- Decided after seeing the seed-2027 result, so seed 2027 is no longer unseen for these runs. No information about its scenes or failed cases was used. Planned test: 100 scenes from seed 2029, once, for one policy chosen on seed 2028 scenes. Report both results.
- New: 70% of each training batch is turned about the base axis by up to 0.5 rad (td3Rotate). Checked on 1,952 simulator moves: observation gap at most 0.0007, reward gap at most 0.0002, same endings. No extra simulator steps in training.
- rot_1 = new_all settings + rotation. rot_2 = rot_1 with 2 network updates per step. smoke_9a/9b: resume exact. smoke_9c: defaults unchanged.
- Both finished 2026-12-29 (175.0 and 202.6 min). Best on the 120 validation scenes: rot_1 88/120 (280k, 82 at 300k), rot_2 82/120 (300k).
- Selection rule, written before scoring: most solved on the 300 holdout validation scenes (holdout + holdout2, seed 2028). full_focus_buf has 220/300 and stays eligible. Ties go to full_focus_buf.
- 300 holdout validation scenes: rot_1 best (280k) 239 (80%), rot_2 best (300k) 221 (74%), rot_1 final 220 (73%), full_focus_buf 220 (73%). Winner by the rule: rot_1 best, frozen in results/test_2029 before any seed-2029 scene existed. Being the best of several, 239/300 is probably a little optimistic.
- Test script secondTestTD3.m rehearsed on throwaway scenes (seed 9001).

## SECOND TEST (run once, 2026-12-29 about 20:20, seed 2029, 100 scenes, unmodified shared environment)
- rot_1 best (280,223 steps, one run from zero): 79/100 success, 9 collisions, 9 joint limits, 3 timeouts, final error 0.075 +/- 0.131 m, median 122 steps. With start clearance >= 0.03 m: 37/47.
- Leakage check: 0 of 100 scenes among 4,610 used scenes, including the seed-2027 test. Toolbox export check on 10 validation scenes: 10/10 same outcomes.
- This attempt was made after seeing the seed-2027 result (25/30), which stays the official one. The two scores come from different scenes; the 83% policy was not run on seed 2029 and rot_1 was not run on seed 2027.
- Seed 2029 is now used and must not guide more tuning.

## Diagnosis after the second test (2026-12-29 evening, seed 2028 validation scenes only, no training)
- rot_1 best on holdout 1: 119/150. Of its 31 failures, 14 collisions (8 with more than 3 cm to the sphere, so most likely self-collisions), 13 joint limits (8 at joint 4), 4 timeouts.
- 148/150 were solved by at least one of four agents (rot_1 best, rot_1 final, rot_2 best, full_focus_buf final); only 72/150 by all four.
- Averaging those four actors' actions: 128/150 on holdout 1 (rot_1 119) and 129/150 on holdout 2 (rot_1 120), 257/300 in total. No far-from-sphere collisions, 2 joint limits, 25 timeouts. Averaging six agents: 129/150 on holdout 2.
- Letting the critics choose between actors (ACE idea): 117/150. Stopping rot_1's joints at their limits: 123/150.
- The average uses several networks and more than 300,000 training steps in total; disclose if used. Scripts: diag_ensemble.m, diag_mean.m. watchTD3.m replays saved test scenes for viewing only.
