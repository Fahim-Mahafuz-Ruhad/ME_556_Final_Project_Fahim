#!/usr/bin/env python3
"""
measure_reach.py  -  E4 reach accuracy from the pen marks (independent of the robot's own numbers)

How the marks are made: a felt-tip pen is fixed on the tool axis as the pointer (spring / rubber-band
mount so it can give a little), then mimic_pick runs with --tip-mm <pen length below the flange face>
--tip-gap -1 : the pen tip comes down 1 mm "into" the stem top and leaves an ink dot where the robot
really went (on the stem, or on the paper next to it if it missed). After each visit mimic_pick saves
NN_after_raw.jpg from the look pose, with the arm out of the way.

    python3 measure_reach.py mimic_runs/<run>

For every visit a zoomed view opens around the point the robot aimed at (yellow cross):
    LEFT click   the centre of the ink dot          (required)
    RIGHT click  where YOU say the grasp point is   (optional: total error including detection)
    SHIFT + LEFT click twice along the stem          (optional: angle error of the gripper, target 10 deg)
    n / SPACE    next visit       u = undo      s = skip this visit      q = finish
Pixels are turned into millimetres on the plane of the stem (ray from the calibrated camera at the look
pose), and split into ACROSS the stem (along the gripper closing direction: what matters for the
fingers, the proposal's 3 mm target) and ALONG the stem.
Writes reach_accuracy.csv and reach_accuracy_summary.txt in the run folder.
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import cv2

import handeye as he


def pixel_to_plane(K, T_base_cam, uv, z_plane):
    ray_c = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
    R, t = T_base_cam[:3, :3], T_base_cam[:3, 3]
    ray_b = R @ ray_c
    s = (z_plane - t[2]) / ray_b[2]
    return t + s * ray_b


def project(K, T_base_cam, p):
    c = he.inv_T(T_base_cam) @ np.r_[p, 1.0]
    q = K @ c[:3]
    return q[:2] / q[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--calib", default="handeye.json")
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--half", type=int, default=110, help="half size of the zoomed crop, px")
    args = ap.parse_args()
    cal, X = he.load_calib(args.calib)
    K = np.array(cal.get("K", [[1495.4, 0, 982.8], [0, 1495.4, 610.5], [0, 0, 1]]), float)
    rows = json.load(open(os.path.join(args.run, "log.json")))
    out = []
    for r in rows:
        if r.get("moved") is not True or not r.get("after_pose"):
            continue
        n = int(r["n"])
        f = os.path.join(args.run, f"{n:02d}_after_raw.jpg")
        if not os.path.exists(f):
            continue
        img = cv2.imread(f)
        P = [float(v) for v in str(r["after_pose"]).split()]
        T = he.pose_to_T(P) @ X
        g = np.array([r["base_X"], r["base_Y"], r["base_Z"]], float)
        uv = project(K, T, g)
        h0 = args.half
        x0, y0 = int(uv[0]) - h0, int(uv[1]) - h0
        crop = cv2.copyMakeBorder(img, h0, h0, h0, h0, cv2.BORDER_CONSTANT)[y0 + h0:y0 + 3 * h0, x0 + h0:x0 + 3 * h0]
        clicks = {"ink": None, "true": None, "stem": []}

        def on_mouse(ev, x, y, flags, param):
            p = (x0 + x / args.zoom, y0 + y / args.zoom)
            if ev == cv2.EVENT_LBUTTONDOWN and flags & cv2.EVENT_FLAG_SHIFTKEY:
                clicks["stem"] = (clicks["stem"] + [p])[-2:]
            elif ev == cv2.EVENT_LBUTTONDOWN:
                clicks["ink"] = p
            elif ev == cv2.EVENT_RBUTTONDOWN:
                clicks["true"] = p

        win = "measure reach: left = ink dot, right = true grasp point, n = next"
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, on_mouse)
        skip = False
        while True:
            vis = cv2.resize(crop, None, fx=args.zoom, fy=args.zoom, interpolation=cv2.INTER_NEAREST)
            c = ((uv - [x0, y0]) * args.zoom).astype(int)
            cv2.drawMarker(vis, tuple(c), (0, 255, 255), cv2.MARKER_CROSS, 30, 1)
            yaw = math.radians(float(r["yaw_deg"]))
            d = np.array([math.cos(yaw), math.sin(yaw), 0.0])                # gripper closing direction (base)
            e = project(K, T, g + 10 * d)
            ce = ((e - [x0, y0]) * args.zoom).astype(int)
            cv2.line(vis, tuple(c), tuple(ce), (0, 165, 255), 1)
            for key, col in (("ink", (255, 0, 255)), ("true", (0, 255, 0))):
                if clicks[key] is not None:
                    p = ((np.array(clicks[key]) - [x0, y0]) * args.zoom).astype(int)
                    cv2.circle(vis, tuple(p), 6, col, 2)
            for p in clicks["stem"]:
                cv2.circle(vis, tuple(((np.array(p) - [x0, y0]) * args.zoom).astype(int)), 4, (255, 255, 0), -1)
            cv2.putText(vis, f"#{n}  yellow = aimed point, orange = closing direction (10 mm)", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.imshow(win, vis)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("n"), ord(" ")) and clicks["ink"] is not None:
                break
            if k == ord("u"):
                clicks = {"ink": None, "true": None, "stem": []}
            if k == ord("s"):
                skip = True
                break
            if k == ord("q"):
                skip = True
                rows = []
                break
        if skip:
            if not rows:
                break
            continue
        ink = pixel_to_plane(K, T, clicks["ink"], g[2])
        dv = ink - g
        res = {"n": n, "aim_X": round(g[0], 2), "aim_Y": round(g[1], 2), "ink_X": round(ink[0], 2),
               "ink_Y": round(ink[1], 2), "err_mm": round(float(np.hypot(dv[0], dv[1])), 2),
               "across_mm": round(float(dv[:2] @ d[:2]), 2),
               "along_mm": round(float(dv[0] * -d[1] + dv[1] * d[0]), 2)}
        if clicks["true"] is not None:
            tr = pixel_to_plane(K, T, clicks["true"], g[2])
            dt = ink - tr
            res.update({"true_X": round(tr[0], 2), "true_Y": round(tr[1], 2),
                        "total_err_mm": round(float(np.hypot(dt[0], dt[1])), 2),
                        "total_across_mm": round(float(dt[:2] @ d[:2]), 2),
                        "detect_err_mm": round(float(np.linalg.norm((g - tr)[:2])), 2)})
        if len(clicks["stem"]) == 2:
            a, b = (pixel_to_plane(K, T, p, g[2]) for p in clicks["stem"])
            st = (b - a)[:2] / (np.linalg.norm((b - a)[:2]) + 1e-9)
            # fingers should close ACROSS the stem: angle between closing direction and the stem normal
            ang = math.degrees(math.acos(min(1.0, abs(float(st @ d[:2])))))
            res["angle_err_deg"] = round(90.0 - ang, 1)
        out.append(res)
        print(res)
    cv2.destroyAllWindows()
    if not out:
        print("nothing measured")
        return
    keys = sorted({k for r in out for k in r}, key=lambda k: list(out[-1]).index(k) if k in out[-1] else 99)
    with open(os.path.join(args.run, "reach_accuracy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    lines = [f"reach accuracy from pen marks, {len(out)} visits ({args.run})"]
    for key, lab in (("err_mm", "robot vs aimed point"), ("across_mm", "  across the stem"),
                     ("along_mm", "  along the stem"), ("total_err_mm", "robot vs true grasp point"),
                     ("total_across_mm", "  across the stem"), ("detect_err_mm", "detection vs true grasp point"),
                     ("angle_err_deg", "gripper angle error (deg)")):
        v = np.array([r[key] for r in out if key in r], float)
        if len(v) == 0:
            continue
        a = np.abs(v)
        unit = "deg" if "angle" in key else "mm"
        lines.append(f"{lab:32s} mean {a.mean():5.2f}  P95 {np.percentile(a, 95):5.2f}  max {a.max():5.2f} {unit}"
                     + (f"   bias {v.mean():+5.2f}" if "across" in key or "along" in key else "")
                     + (f"   within 3 mm: {100 * np.mean(a <= 3):.0f} %" if "across" in key else "")
                     + (f"   within 10 deg: {100 * np.mean(a <= 10):.0f} %" if "angle" in key else ""))
    txt = "\n".join(lines)
    print("\n" + txt)
    open(os.path.join(args.run, "reach_accuracy_summary.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
