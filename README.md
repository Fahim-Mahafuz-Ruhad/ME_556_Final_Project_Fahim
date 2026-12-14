# Vision-guided, collision-free reach to spruce seedlings with a UFACTORY xArm 6

**ME 556 Robotic Concepts — final project** · Fahim Mahafuz Ruhad · Penn State

A UFACTORY xArm 6 with a ZED X Mini stereo camera on its wrist looks at loose spruce seedlings on a table.
For each seedling it:
1. finds the stem's grasp point;
2. tracks that point over time;
3. plans a collision-free path for the tool and the off-axis camera;
4. turns the path into joint angles with our own inverse kinematics;
5. drives the end effector to the pre-grasp pose (fingers across the stem, just above the grasp point), then comes back.

The project stops at reaching. Closing a gripper and lifting are future work.

**Video:** [https://pennstateoffice365-my.sharepoint.com/:f:/r/personal/fmr5336_psu_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Ffmr5336%5Fpsu%5Fedu%2FDocuments%2FCourses%2FFall%202026%2FME%20556%2FFinal%2FVideo&share=cgolL%5F6O8c3vTqa2AkZYT4AIEgUDNlNn3Hq8OYjSh%5FuprbdcKA] · 
**Write-up:** `ME556_final_writeup.pdf`

## The pipeline at a glance

```
ZED X Mini (left image + NEURAL depth)
  -> YOLOv8m-pose: junction, GRASP POINT, root keypoints              ch. 16, 19
  -> pixel + depth -> 3D (pinhole model) -> robot base frame:
       T_base_cam = T_base_flange(robot pose) · T_flange_cam(hand-eye)  ch. 1.4, 12.1, 12.3
  -> Kalman filter (position) + binary Bayes filter (is it real?)     ch. 7-9
  -> pre-grasp pose: fingers across the stem, wrist turn <= 100 deg, camera clearance
  -> height map from the point cloud; RRT* (A* and straight line as baselines)   ch. 2
       collision model: mount plate, off-axis camera, pointer, wrist
  -> own IK (body-Jacobian Newton / damped least squares)            ch. 1.2-1.5
       -> joint commands (set_servo_angle), cross-checked with the controller's FK/IK
```

## Files

| Phase (proposal) | File | What it does |
|---|---|---|
| 1 Perception + calibration | `handeye.py` | Hand-eye calibration. Subcommands: `calib` (15 robot poses + checkerboard), `solve` (Park & Martin SVD + Levenberg–Marquardt), `check` (aim at board corners), `seedlings`. |
| | `capture_dataset.py` | Takes training images with the wrist camera (auto views, blur check, layout-wise train/valid/test split). |
| 2 Filtering | `seedling_kf.py` | Kalman filter per seedling (base frame, depth noise along the camera axis, Mahalanobis gate) + binary Bayes filter (log-odds) on existence. |
| | `filter_compare.py` | Records real detections; compares median, moving average, Kalman+Bayes and particle+Bayes under clean, dropout, outlier and clutter conditions. |
| | `kalman_demo.py` | Small simulation of the tracker. |
| 3 Kinematics | `xarm_kin.py` | Own FK (product of exponentials, screw axes from UFACTORY's geometry) and numerical IK (body Jacobian, damped least squares, joint limits, several seeds). |
| | `check_rtb.py` | Checks the FK/IK against the Robotics Toolbox for Python, and runs a planned path on the toolbox model. |
| 4 Path planning | `plan_rrt.py` | Height map from the point cloud; sphere model of plate, camera, pointer and wrist; RRT* in (x, y, z, yaw) with rewiring and shortcut smoothing; A* on a 10 mm grid; straight-line baseline. Also: Cartesian path → joint path, with every joint-space segment checked through FK. Simulation and replay modes. |
| | `reach_exec.py` | Plans, checks and executes one reach: own IK + `set_servo_angle`, or the controller's IK + `set_position`. |
| 5 Integration + evaluation | `mimic_pick.py` | The live program: detection, tracking, auto mode, logging, and the `--planner` / `--ik` / `--virtual-box` / `--start-pose` / `--dry` options. |
| | `track3d.py` | Read-only live 3D view of the arm, camera footprint, executed path and **planned** path. |
| | `measure_reach.py` | Measures the real reach error from pen marks, across and along the stem, plus the angle. |
| | `summarize_runs.py` | Checks the proposal's success criteria over several runs: target vs achieved, pass/fail. |
| tests | `tests/run_fake.py` | Runs the whole program end to end with a fake arm, camera and detector, and checks the executed motion against the true world. |

`RUN_STEPS.md` gives the exact commands for every experiment.

## Quick start

```bash
pip3 install --user -r requirements.txt          # plus the ZED SDK (pyzed) on the Jetson
python3 xarm_kin.py                              # kinematics self-test
python3 plan_rrt.py --sim --trials 30            # planner comparison in simulation
python3 filter_compare.py demo                   # filter comparison in simulation
python3 tests/run_fake.py --planner rrt --ik own # whole program, no hardware

# on the robot (arm at the look pose 300, 1.5, 358, 180, 0, 90; TCP offset 0)
python3 handeye.py calib && python3 handeye.py check
python3 mimic_pick.py --planner rrt --ik own --dry        # plan + own IK + controller cross-check, no motion
python3 mimic_pick.py --planner rrt --ik own --auto       # autonomous run
```

## Results

### Simulation (reproducible with the commands above)

| Test | Result |
|---|---|
| Own FK vs DH chain and Robotics Toolbox, 300 random joint sets | max difference 5e-13 (identical) |
| Own IK, 300 random tool-down poses over the table | 300/300 solved; position error < 0.05 mm; median 2 ms |
| Own IK vs toolbox `ikine_LM`, 100 poses | same solution (median 0.04° difference); ours more precise (0.04 vs 1.4 mm max) |
| Planners, 30 scenes with a 150 mm box where the straight line hits the camera | straight line 0/30 collision-free · A* 28/30 (median 0.58 s) · **RRT\* 30/30 (median 0.27 s, max 0.32 s)**; RRT\* path only 5 % longer |
| Planners, 30 scenes with the box beside the way | all collision-free; RRT\* returns the straight segment in < 1 ms |
| Joint-space execution of the RRT\* paths (own IK) | 30/30 converted; joint motion stays within 1.5 mm of the plan |
| Filters, simulated 60 s at 7 fps, 5 seedlings | Kalman+Bayes P95 error 0.8 mm vs 2.3 mm for the 5-frame median; with 40 % dropouts, missed 2 % vs 53 %; particle filter equal accuracy, about 3× the compute |

![planner](results/sim/planner_example_1.png)
![filters](results/sim/filter_compare_sim.png)

### Hardware (xArm 6 + ZED X Mini + Jetson Orin NX, Dec 13 2026)

Final autonomous run (`--planner rrt --ik own --speed 120 --down-speed 25 --hold-s 0.5 --auto`), from `final_results/results_summary.txt`:

| Criterion (proposal) | Target | Achieved |
|---|---|---|
| Seedlings detected and reached in one autonomous run | ≥ 90 % | 5 of 5 (100 %) ✅ |
| Collisions of the tool or wrist camera | 0 | 0 in 18 real reaches over 4 runs ✅ |
| Path planning time per target (Jetson Orin NX) | < 1 s | median 2 ms; max 293 ms with an obstacle in the way ✅ |
| Full reach cycle (look → pre-grasp → look) | ≤ 15 s | 14.1–14.3 s (6.6 s to the stem) ✅ |
| Tip across the stem / angle to the stem | ≤ 3 mm / ≤ 10° | not measured (no pointer fitted); position error estimated at about 1.7 mm from the error budget below |

Error budget (root sum of squares): hand-eye check 1.5 mm, Kalman σ 0.6 mm, our FK vs controller 0.3 mm, reached vs commanded 0.2 mm.

| Experiment | Result | Files |
|---|---|---|
| E1 filters, 3 real layouts × 60 s | Kalman + Bayes P95 0.25–0.46 mm (clean), missed 1.5–3 % with 40 % dropouts; median + vote missed 33–40 % and jumped 13.6 mm to the neighbouring seedling in layout B | `results/hardware/filters/` |
| E2 kinematics | catalogue DH 2.5 mm off the controller → fitted model 0.11 mm at the look pose (0.25 mm mean held-out); IK solutions 0.14–0.35 mm through the controller's FK; reached within 0.11–0.28 mm | `results/hardware/reach_step4/` |
| E3 planning, side start + 120 mm virtual box | straight line hits for 5/5; RRT* detours for the 4 reachable in 280–293 ms (≤ 3 % longer), 5th correctly refused; A* 4/5 at 0.34 s | `results/hardware/e3_live/`, `results/hardware/planning_replay/` |
| Final autonomous runs | run 1: 4/5 (first depth frame had holes → fixed with `--hole-retries`); run 2: 5/5, 14.2 s cycle | `results/hardware/final_auto_run1/`, `results/hardware/final_auto_run2/`, `final_results/` |

Earlier hardware numbers from this setup:
- hand-eye calibration: 0.98 mm RMS; aiming check mean 1.5 mm, max 2.6 mm; repeatability 0.5 mm in XY;
- grasp keypoint error on 181 held-out seedlings: mean 0.73 mm, P95 1.87 mm.

## What worked, what did not (short)

- **Worked:**
  - Our PoE FK and Jacobian IK agree with the controller and the toolbox.
  - Filtering in the robot base frame keeps tracks valid while the arm moves the camera.
  - The Bayes existence filter keeps targets through detector dropouts, where the old 3-of-5 vote lost them.
- **Limits:**
  - The detector misses seedlings rotated 90° (training used only ±10° rotation; new data are being collected).
  - Stereo depth is noisier than the image position (2.5 vs 1 mm).
  - Obstacles taller than about 150 mm under the look pose are inside the camera's minimum range. Large depth holes are therefore treated as tall obstacles.
  - From a high look pose, the straight line is usually already safe; the planner matters when tall objects stand close to the target.
  - The wrist is near a singularity (J5 ≈ 0) above the stem, so the final move is a pure vertical descent.

## Safety notes

- The TCP offset must be 0; the calibration assumes the flange.
- `--dry` plans and checks without moving.
- Own-IK joint paths are refused when:
  - the controller's FK of our solution differs by more than 3 mm;
  - any joint jumps more than 60° between waypoints;
  - the wrist turns more than 100° (camera cable).
- `track3d.py` only reads from the robot.

## Acknowledgements

UFACTORY xArm Python SDK, Stereolabs ZED SDK, Ultralytics YOLOv8, Robotics Toolbox for Python (P. Corke), and the ME 556 course notes. The training images and model weights are not public.
