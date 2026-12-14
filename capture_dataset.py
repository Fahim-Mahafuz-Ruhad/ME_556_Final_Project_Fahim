#!/usr/bin/env python3
"""
capture_dataset.py  -  collect a seedling image dataset with the ZED X Mini on the xArm 6 wrist

    python3 capture_dataset.py --session D1                    # arm moves through views for each layout
    python3 capture_dataset.py --session D1 --no-arm           # camera only (you move things / the arm by hand)
    python3 capture_dataset.py --session D1 --prelabel yolov8m_best.pt   # also save the model's guesses as labels
    python3 capture_dataset.py --session D1 --depth            # also save a depth map with every image
    python3 capture_dataset.py --split dataset_raw/D1          # after capturing: train/valid/test by LAYOUT

Start with the arm at the look pose. Lay out seedlings, then in the window:
    a      = AUTO: the arm takes the views listed in --yaws x --dists for this layout and saves one image at each
             (it turns the camera about the point it is looking at, so the seedlings stay in the picture)
    SPACE  = save one image now (from wherever the arm is)
    n      = NEW LAYOUT: arm goes back to the look pose, layout number +1 -> rearrange the seedlings, then a or SPACE
    t      = cycle the scene tag written with each image: normal / pile / edge / touching / sparse
    h      = back to the look pose        q = quit
The window shows a blur score and an exposure warning; an image is refused if it is blurry (--min-sharp).

Saved in dataset_raw/<session>/ :
    images/L003_V02_D1_<time>.jpg   full 1920x1200 left image (the same images the robot sees when working)
    depth/L003_V02_....png           (with --depth) 16-bit PNG, depth in millimetres for every pixel of the
                                     image (0 = no depth there); camera.json holds the camera matrix so
                                     pixel + depth -> 3D point: X = (u-cx)*Z/fx, Y = (v-cy)*Z/fy
    meta.csv                         file, layout, view, tag, camera yaw and height above the table,
                                     robot pose, blur score, brightness, model detections (if --prelabel)
    prelabels/*.txt                  (with --prelabel) YOLO-pose labels: class cx cy w h  + 3 keypoints
                                     (junction, grasp point, root) x y v, normalised; review them, never trust them
Images of one layout look alike, so `--split` keeps every layout in ONE of train/valid/test (no leakage).
"""
import argparse
import csv
import math
import os
import random
import shutil
import time

import numpy as np
import cv2

import handeye as he

TAGS = ["normal", "pile", "edge", "touching", "sparse"]
META_FIELDS = ["file", "session", "layout", "view", "tag", "time", "cam_yaw_deg", "cam_height_mm",
               "X", "Y", "Z", "roll", "pitch", "yaw", "sharpness", "brightness", "saturated_pct", "n_pred",
               "depth_file", "depth_valid_pct", "depth_median_mm"]


class CamDepth:
    """ZED left image + depth map (mm), same resolution and the same rectified left camera."""

    def __init__(self, depth_mode="NEURAL"):
        import pyzed.sl as sl
        self.sl = sl
        self.cam = sl.Camera()
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD1200
        init.camera_fps = 30
        init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode)
        init.coordinate_units = sl.UNIT.MILLIMETER
        init.depth_minimum_distance = 150
        err = self.cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            print(f"Could not open ZED: {err}. Close ZED Explorer / other camera programs first.")
            raise SystemExit(1)
        calib = self.cam.get_camera_information().camera_configuration.calibration_parameters
        lc = calib.left_cam
        self.K = np.array([[lc.fx, 0, lc.cx], [0, lc.fy, lc.cy], [0, 0, 1]], float)
        try:
            self.baseline = float(calib.get_camera_baseline())
        except Exception:  # noqa
            self.baseline = None
        self.mat, self.dep = sl.Mat(), sl.Mat()
        self.rt = sl.RuntimeParameters()
        self.last_depth = None

    def grab(self, n=1, with_depth=False):
        img = None
        for _ in range(n):
            if self.cam.grab(self.rt) == self.sl.ERROR_CODE.SUCCESS:
                self.cam.retrieve_image(self.mat, self.sl.VIEW.LEFT)
                img = self.mat.get_data()[:, :, :3].copy()
        if img is not None and with_depth:
            self.cam.retrieve_measure(self.dep, self.sl.MEASURE.DEPTH)
            self.last_depth = self.dep.get_data().copy()
        return img

    def close(self):
        self.cam.close()


def depth_to_png16(depth):
    d = np.nan_to_num(np.asarray(depth, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(np.round(d), 0, 65535).astype(np.uint16)


# ----------------------------------------------------------------------------------------------
# image quality
# ----------------------------------------------------------------------------------------------

def quality(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
    return sharp, float(g.mean()), float((g >= 250).mean() * 100.0)


# ----------------------------------------------------------------------------------------------
# camera views for one layout
# ----------------------------------------------------------------------------------------------

def view_poses(P_look, X, table_z, yaws, dists, jitter, rng):
    """Flange poses that look at the same table point as the look pose, from other yaws / heights."""
    T_c0 = he.pose_to_T(P_look) @ X
    c0, z0 = T_c0[:3, 3], T_c0[:3, 2]
    if z0[2] > -0.5:
        raise RuntimeError("camera is not looking down at the look pose")
    s = (table_z - c0[2]) / z0[2]
    target0 = c0 + z0 * s                                   # where the camera's centre line hits the table
    out = []
    for d in dists:
        for dy in yaws:
            target = target0 + np.array([rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter), 0.0])
            R_c = he.rpy_to_R(0, 0, dy) @ T_c0[:3, :3]
            out.append((dy, d, he.aim_pose(X, R_c, target, d)))
    return out, target0


def cam_yaw_height(pose, X, table_z):
    T_c = he.pose_to_T(pose) @ X
    x = T_c[:3, 0]
    return math.degrees(math.atan2(x[1], x[0])), float(T_c[2, 3] - table_z)


# ----------------------------------------------------------------------------------------------
# optional pre-labels from the current model (same 640x640 stretch as training)
# ----------------------------------------------------------------------------------------------

def prelabel(model, img, conf):
    H, W = img.shape[:2]
    r = model.predict(cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA), imgsz=640, conf=conf,
                      verbose=False)[0]
    lines = []
    if r.boxes is None or len(r.boxes) == 0:
        return lines
    b = r.boxes.xyxy.cpu().numpy() / 640.0
    k = r.keypoints.xy.cpu().numpy() / 640.0 if r.keypoints is not None else None
    for i in range(len(b)):
        x0, y0, x1, y1 = np.clip(b[i], 0, 1)
        vals = [0, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
        if k is not None:
            for kx, ky in k[i][:3]:
                vals += [float(np.clip(kx, 0, 1)), float(np.clip(ky, 0, 1)), 2]
        lines.append(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals))
    return lines


# ----------------------------------------------------------------------------------------------
# split by layout
# ----------------------------------------------------------------------------------------------

def make_split(folder, frac_valid, frac_test, seed):
    rows = list(csv.DictReader(open(os.path.join(folder, "meta.csv"))))
    layouts = sorted({(r["session"], r["layout"]) for r in rows})
    rng = random.Random(seed)
    rng.shuffle(layouts)
    n = len(layouts)
    n_test = max(1, round(n * frac_test)) if n >= 3 else 0
    n_valid = max(1, round(n * frac_valid)) if n >= 3 else 0
    split = {}
    for i, L in enumerate(layouts):
        split[L] = "test" if i < n_test else ("valid" if i < n_test + n_valid else "train")
    counts = {"train": 0, "valid": 0, "test": 0}
    for r in rows:
        s = split[(r["session"], r["layout"])]
        for sub in ("images", "prelabels", "depth"):
            ext = {"images": "", "prelabels": ".txt", "depth": ".png"}[sub]
            src = os.path.join(folder, sub, r["file"] if sub == "images" else os.path.splitext(r["file"])[0] + ext)
            if os.path.exists(src):
                dst = os.path.join(folder, "split", s, sub)
                os.makedirs(dst, exist_ok=True)
                shutil.copy2(src, dst)
        counts[s] += 1
    with open(os.path.join(folder, "split.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "layout", "split"])
        for (se, L), s in sorted(split.items()):
            w.writerow([se, L, s])
    print(f"{len(layouts)} layouts -> train {sum(v == 'train' for v in split.values())}, "
          f"valid {sum(v == 'valid' for v in split.values())}, test {sum(v == 'test' for v in split.values())}")
    print(f"images: train {counts['train']}, valid {counts['valid']}, test {counts['test']}")
    print(f"copied into {os.path.join(folder, 'split')}/<train|valid|test>/images  (+ prelabels, depth if any)")


# ----------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=time.strftime("S%m%d"), help="short name, e.g. D1 (goes in file names)")
    ap.add_argument("--out", default="dataset_raw")
    ap.add_argument("--no-arm", action="store_true", help="camera only, the arm is not moved or read")
    ap.add_argument("--ip", default="192.168.1.210")
    ap.add_argument("--calib", default="handeye.json")
    ap.add_argument("--yaws", default="0,-90,-45,45", help="camera turns (deg) relative to the look pose, per layout")
    ap.add_argument("--dists", default="330,270", help="camera-to-table distances (mm) per layout")
    ap.add_argument("--jitter", type=float, default=25.0, help="random shift of the aim point per view, mm")
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--max-travel", type=float, default=220.0)
    ap.add_argument("--min-clear", type=float, default=200.0, help="flange never closer than this to the table, mm")
    ap.add_argument("--min-sharp", type=float, default=40.0, help="refuse images blurrier than this score")
    ap.add_argument("--prelabel", default=None, help="model .pt/.engine: save its detections as YOLO-pose labels")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--jpg", type=int, default=95)
    ap.add_argument("--depth", action="store_true", help="also save a 16-bit depth PNG (mm) with each image")
    ap.add_argument("--depth-mode", default="NEURAL", help="ZED depth mode for --depth (NEURAL, NEURAL_LIGHT, ...)")
    ap.add_argument("--seed", type=int, default=597)
    ap.add_argument("--split", default=None, help="only split an existing session folder by layout and exit")
    ap.add_argument("--valid", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    args = ap.parse_args()

    if args.split:
        make_split(args.split, args.valid, args.test, args.seed)
        return

    folder = os.path.join(args.out, args.session)
    img_dir = os.path.join(folder, "images")
    os.makedirs(img_dir, exist_ok=True)
    meta_path = os.path.join(folder, "meta.csv")
    new_meta = not os.path.exists(meta_path)
    meta_f = open(meta_path, "a", newline="")
    meta = csv.DictWriter(meta_f, fieldnames=META_FIELDS)
    if new_meta:
        meta.writeheader()
    layout = 1
    if not new_meta:                                       # continue numbering in an existing session
        prev = [int(r["layout"]) for r in csv.DictReader(open(meta_path))] or [0]
        layout = max(prev) + 1
    model = None
    if args.prelabel:
        from ultralytics import YOLO
        model = YOLO(args.prelabel)
        os.makedirs(os.path.join(folder, "prelabels"), exist_ok=True)

    if args.depth:
        cam = CamDepth(args.depth_mode)
        os.makedirs(os.path.join(folder, "depth"), exist_ok=True)
        import json
        with open(os.path.join(folder, "camera.json"), "w") as f:
            json.dump({"K": cam.K.tolist(), "width": 1920, "height": 1200, "depth_unit": "mm",
                       "depth_format": "uint16 PNG, 0 = invalid, same pixels as the left image",
                       "baseline_mm": cam.baseline}, f, indent=1)
    else:
        cam = he.Cam("HD1200")

    def grab_save(n):
        """n frames to settle, then the image (and its depth when --depth)."""
        if args.depth:
            return cam.grab(n, with_depth=True)
        return cam.grab(n)
    arm, X, table_z, P_look = None, None, 0.0, None
    if not args.no_arm:
        cal, X = he.load_calib(args.calib)
        table_z = float(cal.get("table_z_mm", 0.0))
        arm = he.Arm(args.ip, args.speed)
        P_look = arm.pose()
        print(f"Look pose {np.round(P_look, 1).tolist()}  (camera {cam_yaw_height(P_look, X, table_z)[1]:.0f} mm "
              f"above the table)")
    yaws = [float(v) for v in args.yaws.split(",") if v.strip()]
    dists = [float(v) for v in args.dists.split(",") if v.strip()]
    rng = np.random.default_rng(args.seed + layout)
    tag_i, n_saved, view_i, msg = 0, 0, 0, ""
    print(f"Saving to {folder}/   layout {layout}")
    print("Keys: a auto views   SPACE save   n new layout   t tag   h look pose   q quit")

    def save(img, view):
        nonlocal n_saved
        sharp, bright, sat = quality(img)
        if sharp < args.min_sharp:
            return f"NOT saved: blurry (score {sharp:.0f} < {args.min_sharp:.0f})"
        name = f"L{layout:03d}_V{view:02d}_{args.session}_{time.strftime('%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg"
        cv2.imwrite(os.path.join(img_dir, name), img, [cv2.IMWRITE_JPEG_QUALITY, args.jpg])
        row = {"file": name, "session": args.session, "layout": layout, "view": view, "tag": TAGS[tag_i],
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), "sharpness": round(sharp, 1),
               "brightness": round(bright, 1), "saturated_pct": round(sat, 2), "n_pred": ""}
        if arm is not None:
            pose = arm.pose()
            cy, ch = cam_yaw_height(pose, X, table_z)
            row.update({"cam_yaw_deg": round(cy, 1), "cam_height_mm": round(ch, 1),
                        **{k: round(v, 2) for k, v in zip(["X", "Y", "Z", "roll", "pitch", "yaw"], pose)}})
        if model is not None:
            lines = prelabel(model, img, args.conf)
            row["n_pred"] = len(lines)
            with open(os.path.join(folder, "prelabels", os.path.splitext(name)[0] + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
        if args.depth and getattr(cam, "last_depth", None) is not None:
            dname = os.path.splitext(name)[0] + ".png"
            d16 = depth_to_png16(cam.last_depth)
            cv2.imwrite(os.path.join(folder, "depth", dname), d16)
            valid = d16 > 0
            row.update({"depth_file": dname, "depth_valid_pct": round(100.0 * valid.mean(), 1),
                        "depth_median_mm": int(np.median(d16[valid])) if valid.any() else ""})
        meta.writerow(row)
        meta_f.flush()
        n_saved += 1
        return f"saved {name}" + (f"  ({row['n_pred']} seedlings pre-labelled)" if model is not None else "")

    try:
        while True:
            img = cam.grab()
            if img is None:
                continue
            sharp, bright, sat = quality(img)
            warn = []
            if sharp < args.min_sharp:
                warn.append("BLURRY")
            if sat > 2.0:
                warn.append(f"OVEREXPOSED {sat:.1f}%")
            if bright < 60:
                warn.append("DARK")
            vis = img.copy()
            H, W = vis.shape[:2]
            for f in (1 / 3, 2 / 3):                       # thirds grid: keep stems off the very edges
                cv2.line(vis, (int(W * f), 0), (int(W * f), H), (200, 200, 200), 1)
                cv2.line(vis, (0, int(H * f)), (W, int(H * f)), (200, 200, 200), 1)
            cv2.rectangle(vis, (40, 40), (W - 40, H - 40), (0, 165, 255), 2)
            lines = [f"session {args.session}   layout {layout}   tag {TAGS[tag_i]}   saved {n_saved}",
                     f"blur score {sharp:.0f}   brightness {bright:.0f}   " + ("  ".join(warn) if warn else "OK"),
                     "a auto views  SPACE save  n new layout  t tag  h look pose  q quit", msg]
            k = he.show(vis, lines)
            if k in (ord("q"), 27):
                break
            elif k == ord(" "):
                msg = save(grab_save(3), view_i)
                view_i += 1
                print("  " + msg)
            elif k == ord("t"):
                tag_i = (tag_i + 1) % len(TAGS)
                msg = f"tag now: {TAGS[tag_i]}"
            elif k == ord("n"):
                if arm is not None:
                    arm.move(P_look)
                layout += 1
                view_i = 0
                rng = np.random.default_rng(args.seed + layout)
                msg = f"LAYOUT {layout}: rearrange the seedlings, then press a (or SPACE)"
                print("\n" + msg)
            elif k == ord("h") and arm is not None:
                arm.move(P_look)
                msg = "at the look pose"
            elif k == ord("a"):
                if arm is None:
                    msg = "auto needs the arm (started with --no-arm)"
                    continue
                views, _ = view_poses(P_look, X, table_z, yaws, dists, args.jitter, rng)
                min_z = table_z + args.min_clear
                for dy, d, P in views:
                    why = he.check_move(P_look, P, args.max_travel, min_z)
                    if why:
                        print(f"  view yaw {dy:+.0f} / {d:.0f} mm skipped: {why}")
                        continue
                    if abs(he.wrap180(P[5] - P_look[5])) > 100:
                        print(f"  view yaw {dy:+.0f} skipped: would turn the wrist > 100 deg (camera cable)")
                        continue
                    if not arm.move(P):
                        print("  move failed - stopping this layout")
                        break
                    time.sleep(0.4)
                    m = save(grab_save(4), view_i)
                    view_i += 1
                    print(f"  view yaw {dy:+4.0f}  {d:.0f} mm: {m}")
                    if he.show(cam.grab(), [f"layout {layout}: view {view_i}", m,
                                            "q / ESC / SPACE = stop this layout"]) in (ord("q"), 27, ord(" ")):
                        print("  stopped by you")
                        break
                arm.move(P_look)
                msg = f"layout {layout} done ({view_i} images) - press n for the next layout"
    finally:
        meta_f.close()
        if arm is not None:
            try:
                arm.move(P_look)
            except Exception:  # noqa
                pass
            arm.close()
        cam.close()
        cv2.destroyAllWindows()
        print(f"\n{n_saved} images saved this run in {img_dir}/   (metadata: {meta_path})")
        print(f"When the session is finished:  python3 capture_dataset.py --split {folder}")


if __name__ == "__main__":
    main()
