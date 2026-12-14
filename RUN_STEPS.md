# Final project: what to run, step by step

These steps produce every number, plot and video clip the final submission needs. Run them in order.
Steps 1–3 never move the arm. Keep a hand on the emergency stop whenever the arm moves.

**What you will hand in:**
- the public GitHub repo (this folder);
- a 2–4 minute video (YouTube, unlisted);
- the write-up, 3 pages or less.

---

## 0. Put the new files on the Jetson (5 min)

1. Back up your working folder first:
   ```bash
   cd ~/Desktop/New_Folder
   cp -r YOLO_test YOLO_test_backup_dec13
   ```
2. Copy every `.py` file from this repo into `~/Desktop/New_Folder/YOLO_test/`, plus the `tests/` folder.
   - Replace `mimic_pick.py` and `track3d.py`. Their old behaviour is still the default; nothing changes unless you add the new options.
   - Keep your `handeye.json` and `yolov8m_best.pt` where they are.
3. Set the Jetson to full power: `sudo nvpmodel -m 0`, then `sudo jetson_clocks`.

## 1. Self-tests without the robot (10 min)

```bash
cd ~/Desktop/New_Folder/YOLO_test
python3 xarm_kin.py                          # our FK/IK self-test
python3 plan_rrt.py --sim                    # one simulated scene -> plan_sim.png
python3 filter_compare.py demo               # simulated filter comparison -> filter_demo/
python3 tests/run_fake.py --planner rrt --ik own   # whole program with a fake robot, camera and model
```

What you should see:
- **`xarm_kin.py`:** look pose → joints `[0.3, -34.9, -29.9, 0.0, 64.8, -89.7]`, and "300 solved".
- **`tests/run_fake.py`:** ends with "seedlings visited 3" and "TRUE min clearance ... mm" above 0.

If anything prints `Traceback`, send me the screenshot and stop here.

## 2. Check our kinematics against the xArm controller (E2, 10 min, arm does NOT move)

1. Studio: put the arm at the look pose `[300, 1.5, 358, 180, 0, 90]`, and set the TCP offset to 0.
2. Close Studio's control page and ZED Explorer.
3. Lay out 4–6 seedlings.
4. Run:
   ```bash
   python3 mimic_pick.py --planner rrt --ik own --dry
   ```
5. Press `n` 4–5 times, then `q`.
6. Read the two lines printed for every seedling:
   ```
   plan [rrt]: ok in .. ms, .. waypoints ...  |  straight line: free / WOULD HIT
   own IK: .. joint waypoints in .. ms ...; vs controller: FK x.xx mm, IK x.xx deg; our FK at the current joints x.xx mm from the controller
   ```

**Expected:** FK difference within about 2 mm, IK difference within about 1°.

- **Above 3 mm:** the program refuses to move (`--max-fk-diff 3`). Send me the numbers; the kinematic parameters then need a correction.
- **Below 3 mm:** write the numbers down. They go in the write-up (our model vs the controller).

### 2b. Fit our kinematic model to this robot (arm does NOT move, 1 min)

The first dry run (Dec 13) showed our FK 2.48 mm from the controller at every pose: the controller uses this
arm's own calibrated parameters. Fit ours to it, then repeat the dry run:

```bash
python3 calibrate_kin.py                     # -> xarm_kin_params.json (xarm_kin.py loads it automatically)
python3 mimic_pick.py --planner rrt --ik own --dry
```

Expected after the fit: "FK 0.0x mm" and "IK" under about 0.5 deg in the dry run. Keep the printed
"catalogue -> fitted" numbers for the write-up (ch. 1.7.1, data-driven model parameters).

## 3. Filter comparison on real data (E1, 15 min, arm does NOT move)

The arm stays at the look pose. Record 60 s of detections for three layouts:

```bash
python3 filter_compare.py record --seconds 60 --layout A_sparse      # 5-6 seedlings, well apart
python3 filter_compare.py record --seconds 60 --layout B_touching    # some touching / crossing
python3 filter_compare.py record --seconds 60 --layout C_edges       # some near the image edges / rotated
```

Then analyse each recording (use the folder name it printed):

```bash
python3 filter_compare.py analyze filter_runs/<folder>
```

Each analysis writes `filter_compare.png` and `filter_compare_summary.txt`. Together they compare:
- the median, moving-average, Kalman+Bayes and particle+Bayes filters;
- clean data, and data with dropouts, depth outliers, clutter, and all three together;
- error, jitter, missed and false seedlings, and compute time.

## 4. First real motion with our own IK (15 min)

Start slowly. Hand on the E-stop. One seedling at a time with `n` (no auto yet).

1. Second terminal: `python3 track3d.py` (live 3D view; the orange dashed line is the planned path).
2. First terminal:
   ```bash
   python3 mimic_pick.py --planner rrt --ik own --speed 30 --down-speed 10
   ```
3. Press `n`, watch, then repeat for 3–4 seedlings.
4. Check that each visit prints `arm reports 0.xx mm` and that the arm comes back to the look pose.

If the arm does anything unexpected, press the E-stop and send me the terminal text.

## 5. Path planning experiment (E3, 30 min)

Every run already compares the planners: the straight line is checked for every visit and logged in `log.csv` (`line_free`, `line_min_clear_mm`). The steps below show RRT* actually avoiding something.

**Why a side pose:** from the look pose the move down to a seedling is almost vertical (the seedlings are right under the camera). Any box that blocks such a move also covers the seedling, so there is nothing to plan around. In a real cell the arm comes from a tray or drop-off point beside the seedlings, so `--start-pose X Y Z` makes the arm go (straight, checked against the map) to such a side pose and plan the reach from there. After each visit it goes back the same way and then to the look pose.

**a) Re-plan your real scenes offline** (scene files are saved automatically with `--planner rrt`):

```bash
python3 plan_rrt.py --replay mimic_runs/<run> --block --start 300 150 170
```
This puts a virtual box where the straight line from the side pose would hit the camera and compares line, A* and RRT* on the real point clouds (`NN_plan_block.png`, `planner_compare_block.csv`).

**b) Live run around a virtual box (safe).** The box exists only in the map, but the arm really drives around it. Keep the area beside the paper (robot X 200..400, Y 0..200) clear: the arm passes there at about 170 mm.

```bash
python3 mimic_pick.py --planner rrt --ik own --start-pose 300 150 170 --virtual-box 255 35 120 --speed 40 --down-speed 15 --record
```
Expect `straight line: WOULD HIT (camera)` and an RRT* detour for most seedlings. A seedling right next to the box is refused with `pre-grasp pose blocked` (the tool itself would be inside the box), which is the correct behaviour. Try `--dry` first if the seedlings were moved.

**c) Optional, real box** (at most about 150 mm tall). Use a higher side pose (`--start-pose 300 160 230`), because the shadow behind a real box counts as tall. Run without `--virtual-box`.

## 6. Autonomous runs with the pen (E4, the main result, 45–60 min)

**Pen pointer:**
1. Tape or zip-tie a felt-tip pen to the mount so its tip is on the tool axis, pointing straight down.
   - Check: turn J6 in Studio; the tip should spin in place, not draw a circle.
2. Measure from the flange face (where the mount plate touches the robot) to the pen tip, in mm. Call this L.
3. Put white paper under the seedlings, so a miss leaves a visible dot.

**Runs:** do 4–5 layouts of 5–7 seedlings each. Vary them: spread out, touching, near the edges, rotated.
- Count the visible seedlings before each run and write the number down.
- Test first with `--tip-gap 5`: the pen stops 5 mm above the stem.
- Then use `--tip-gap -1` so the pen just touches the stem and leaves an ink dot:
  ```bash
  python3 track3d.py --video                   # terminal 2
  python3 mimic_pick.py --planner rrt --ik own --tip-mm L --tip-gap -1 --auto --record   # terminal 1
  ```
- Film every run with your phone too, for the video.

**After each run:** measure where the pen really went:

```bash
python3 measure_reach.py mimic_runs/<run>
```

For every visit, the clicks are:
- **left click:** the ink dot;
- **right click:** where you say the grasp point is;
- **SHIFT + left click twice:** along the stem;
- **`n`:** next visit.

**At the end:** compute the proposal's success criteria with pass/fail over all runs:

```bash
python3 summarize_runs.py mimic_runs/<run1> mimic_runs/<run2> mimic_runs/<run3> mimic_runs/<run4> \
        --visible 6,7,5,6 --collisions 0
```

The output goes to `final_results/results_summary.txt` and `final_results/results.png`.

## 7. Optional reference check with the Robotics Toolbox (laptop or Colab)

```bash
pip install roboticstoolbox-python
python3 check_rtb.py        # -> rtb_check.txt, rtb_check.png
```

## 8. Video (2–4 min, YouTube "unlisted")

Suggested order (about 20–30 s each):
1. **Goal:** the arm, the seedlings, one sentence.
2. **Calibration check:** `handeye.py check`, the arm aiming at board corners.
3. **Detection and filtering:** the live view with Kalman rings, plus the filter comparison plot.
4. **Kinematics:** the terminal lines "own IK ... vs controller", with the arm moving on joint commands.
5. **Path planning:** the virtual- or real-box run, side by side with the track3d view (planned in orange, executed in blue).
6. **Autonomous run:** the phone video and the live view, sped up 2–4×.
7. **Results:** `results.png` and the pass/fail table.

Sources for the clips:
- `mimic_runs/<run>/live_*.mp4` (the `--record` option, or the `c` key);
- `track_runs/<run>/live3d.mp4`;
- your phone.

## 9. GitHub (public)

1. Create a new public repo, for example `xarm6-seedling-reach`, and upload this folder.
2. Add your training notebook. **Before uploading it, delete the Roboflow API key in cell 5** and replace it with `os.environ["ROBOFLOW_API_KEY"]`.
3. Do not upload the model weights (`*.pt`) or private images; `.gitignore` already excludes them.
4. Copy your final plots and summaries into `results/hardware/`, and fill in the results table in `README.md`.

## 10. Send me these, and I will write the 3-page write-up

- `final_results/results_summary.txt` and `results.png`
- the three `filter_compare_summary.txt` files (and one `filter_compare.png`)
- the numbers from step 2 (FK/IK vs the controller)
- one `NN_plan.png` from step 5, and what happened in the box run
- what did **not** work or surprised you; this is required in the write-up
