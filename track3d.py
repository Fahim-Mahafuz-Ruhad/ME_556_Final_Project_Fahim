#!/usr/bin/env python3
"""
track3d.py  -  live 3D view of the xArm 6: where it is, where it goes, and the path it took

    python3 track3d.py                 # run in a SECOND terminal while mimic_pick.py (or Studio) moves the arm
    python3 track3d.py --video         # also record the 3D view to an mp4

It only READS from the robot (joint angles + pose, ~20 times a second). It never sends a motion
command, so it is safe to run next to mimic_pick.py, Studio or anything else.

What you see:
    grey links        the arm, from the joint angles (xArm 6 kinematics)
    {F} axes          the flange (red X, green Y, blue Z)
    {C} axes + cone   the ZED camera (from handeye.json) and what it sees on the table
    blue line         the path of the flange (last --trail seconds; c clears it)
    orange dashed     the PLANNED path of the newest visit (mimic_pick.py --planner rrt/astar), thin orange =
                      planned camera path, red dotted = the straight line when it would have collided,
                      brown wire box = --virtual-box obstacles. Blue on top of orange = planned vs executed.
    orange / magenta  seedling targets from the newest mimic_runs/*/log.json (magenta = visited),
                      x above each = where the flange was told to stop
Keys in the window:  a/d rotate   w/s tilt   z/x zoom   1 = side view   2 = top view   3 = 3D view
                     c = clear the path   v = video on/off   p = save a picture   q = quit
When you quit it saves in track_runs/<date_time>/:
    trajectory.csv   time, 6 joint angles, flange X Y Z roll pitch yaw, speed
    final_3d.png     the last 3D view
    results.png      X/Y/Z and speed over time, top view of the path with the targets
    summary.txt      duration, path length, speeds, and how close the arm came to each target
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import threading
import time
from collections import deque

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")                       # draw off-screen, show with OpenCV (works on any Jetson setup)


def _use_matching_mplot3d():
    """Ubuntu's old python3-matplotlib ships mpl_toolkits as a regular package in /usr/lib/python3/dist-packages.
    It then hides the pip matplotlib's own mpl_toolkits, and the 3D projection fails to load
    ("Unknown projection '3d'"). Point mpl_toolkits at the copy that belongs to the matplotlib in use."""
    try:
        import mpl_toolkits
    except ImportError:
        return
    mine = os.path.join(os.path.dirname(os.path.dirname(matplotlib.__file__)), "mpl_toolkits")
    paths = list(getattr(mpl_toolkits, "__path__", []))
    if os.path.isdir(mine) and (not paths or os.path.realpath(paths[0]) != os.path.realpath(mine)):
        mpl_toolkits.__path__ = [mine] + [p for p in paths if os.path.realpath(p) != os.path.realpath(mine)]
        for k in [k for k in sys.modules if k.startswith("mpl_toolkits.")]:
            del sys.modules[k]


_use_matching_mplot3d()
import matplotlib.pyplot as plt             # noqa: E402
from matplotlib import projections as _proj  # noqa: E402
if "3d" not in _proj.get_projection_names():
    from mpl_toolkits.mplot3d import Axes3D  # noqa: E402
    _proj.register_projection(Axes3D)

import handeye as he                        # noqa: E402

# ----------------------------------------------------------------------------------------------
# xArm 6 kinematics (modified DH, UFACTORY nominal values). Checked against Studio:
# all joints 0 -> (207, 0, 112); the look pose joints -> within ~2 mm of the reported pose.
# Only used to DRAW the links; the flange itself is drawn where the robot reports it.
# ----------------------------------------------------------------------------------------------
_T2 = math.atan2(284.5, 53.5)
DH = [(0, 0, 267, 0), (0, -math.pi / 2, 0, -_T2), (289.48866, 0, 0, _T2),
      (77.5, -math.pi / 2, 342.5, 0), (0, math.pi / 2, 0, 0), (76, -math.pi / 2, 97, 0)]


def _mdh(a, al, d, th):
    ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d], [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])


def link_points(q_deg):
    """Points along the arm for drawing: base, shoulder, elbow, wrist, flange."""
    T = np.eye(4)
    pts = [np.zeros(3)]
    for (a, al, d, off), qi in zip(DH, q_deg):
        T = T @ _mdh(a, al, d, math.radians(qi) + off)
        pts.append(T[:3, 3].copy())
    # drop repeated points (frames 1/2 and 4/5 share an origin)
    out = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - out[-1]) > 1.0:
            out.append(p)
    return np.array(out), T


# ----------------------------------------------------------------------------------------------
# robot reader (read-only, background thread)
# ----------------------------------------------------------------------------------------------

class Reader(threading.Thread):
    def __init__(self, ip, hz):
        super().__init__(daemon=True)
        from xarm.wrapper import XArmAPI
        self.a = XArmAPI(ip, is_radian=False)
        self.dt = 1.0 / hz
        self.lock = threading.Lock()
        self.samples = []            # (t, q[6], pose[6])
        self.latest = None
        self.running = True
        self.t0 = time.time()

    def run(self):
        while self.running:
            t = time.time()
            try:
                c1, q = self.a.get_servo_angle(is_radian=False)
                c2, p = self.a.get_position(is_radian=False)
            except Exception:  # noqa
                time.sleep(0.2)
                continue
            if c1 == 0 and c2 == 0:
                s = (t - self.t0, [float(v) for v in q[:6]], [float(v) for v in p[:6]])
                with self.lock:
                    self.samples.append(s)
                    self.latest = s
            time.sleep(max(0.0, self.dt - (time.time() - t)))

    def state(self):
        try:
            return {0: "", 1: "moving", 2: "sleeping", 3: "paused", 4: "stopped"}.get(self.a.state, str(self.a.state)), \
                self.a.mode, self.a.error_code
        except Exception:  # noqa
            return "?", "?", "?"

    def stop(self):
        self.running = False
        self.a.disconnect()


# ----------------------------------------------------------------------------------------------
# targets from mimic_pick logs
# ----------------------------------------------------------------------------------------------

def newest_log(runs_dir):
    files = glob.glob(os.path.join(runs_dir, "*", "log.json"))
    return max(files, key=os.path.getmtime) if files else None


def load_targets(path, since_mtime):
    if not path:
        return [], None
    try:
        rows = json.load(open(path))
    except Exception:  # noqa  (file being written)
        return None, since_mtime
    return rows, os.path.getmtime(path)


# ----------------------------------------------------------------------------------------------
# drawing
# ----------------------------------------------------------------------------------------------

def axes_lines(ax, T, length, lw=2.5):
    o = T[:3, 3]
    for k, col in enumerate(["#d62728", "#2ca02c", "#1f77b4"]):
        e = o + T[:3, k] * length
        ax.plot([o[0], e[0]], [o[1], e[1]], [o[2], e[2]], color=col, lw=lw)


def camera_footprint(T_base_cam, K, W, H, plane_z):
    c = T_base_cam[:3, 3]
    out = []
    for u, v in [(0, 0), (W, 0), (W, H), (0, H)]:
        d = T_base_cam[:3, :3] @ (np.linalg.inv(K) @ np.array([u, v, 1.0]))
        if d[2] >= -1e-6:
            return None
        s = (plane_z - c[2]) / d[2]
        out.append(c + d * s)
    return np.array(out)


def draw_planned(ax, planned, table_z):
    """Planned path from mimic_pick.py --planner (planned_path.json): chosen path orange, straight line red
    dotted when it would collide, the camera's planned path thin, virtual boxes as wire frames."""
    if not planned:
        return
    ch = planned.get(planned.get("planner", ""), {})
    ln = planned.get("line", {})
    if ln and planned.get("planner") != "line" and not ln.get("ok", True):
        P = np.array(ln["flange"])
        ax.plot(P[:, 0], P[:, 1], P[:, 2], ":", color="#d62728", lw=1.6)
    if ch:
        P = np.array(ch["flange"])
        ax.plot(P[:, 0], P[:, 1], P[:, 2], "--", color="#ff7f0e", lw=2.2)
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], color="#ff7f0e", s=12, depthshade=False)
        C = np.array(ch["camera"])
        ax.plot(C[:, 0], C[:, 1], C[:, 2], "-", color="#ff7f0e", lw=0.8, alpha=0.6)
    for b in planned.get("virtual_box", []):
        x, y, h = b
        xs = [x - 25, x + 25, x + 25, x - 25, x - 25]
        ys = [y - 25, y - 25, y + 25, y + 25, y - 25]
        for z in (table_z, table_z + h):
            ax.plot(xs, ys, [z] * 5, color="#8c564b", lw=1.2)
        for i in range(4):
            ax.plot([xs[i]] * 2, [ys[i]] * 2, [table_z, table_z + h], color="#8c564b", lw=1.2)


def render(fig, ax, view, sample, X, K, W, H, table_z, trail, targets, info_lines, lim, planned=None):
    ax.cla()
    t, q, pose = sample
    pts, _ = link_points(q)
    T_f = he.pose_to_T(pose)
    # table
    xs = [lim["x"][0] + 60, lim["x"][1]]
    ys = [lim["y"][0], lim["y"][1]]
    ax.plot_surface(np.array([[xs[0], xs[1]], [xs[0], xs[1]]]), np.array([[ys[0], ys[0]], [ys[1], ys[1]]]),
                    np.full((2, 2), table_z), color="#c8c3b4", alpha=0.35, linewidth=0)
    # arm
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#a9b0ba", lw=9, solid_capstyle="round")
    ax.scatter(pts[:-1, 0], pts[:-1, 1], pts[:-1, 2], color="#7f8792", s=40, depthshade=False)
    ax.plot([pts[-1, 0], T_f[0, 3]], [pts[-1, 1], T_f[1, 3]], [pts[-1, 2], T_f[2, 3]], color="#a9b0ba", lw=6)
    axes_lines(ax, np.eye(4), 60)
    axes_lines(ax, T_f, 45)
    ax.text(T_f[0, 3], T_f[1, 3], T_f[2, 3] + 25, "{F}", color="#222", fontsize=10, weight="bold")
    # camera, its cone and footprint
    if X is not None:
        T_c = T_f @ X
        axes_lines(ax, T_c, 30, 2)
        c = T_c[:3, 3]
        ax.plot([T_f[0, 3], c[0]], [T_f[1, 3], c[1]], [T_f[2, 3], c[2]], color="#555", lw=3)
        ax.text(c[0], c[1], c[2] - 30, "{C}", color="#2a8a4a", fontsize=10, weight="bold")
        fp = camera_footprint(T_c, K, W, H, table_z)
        if fp is not None:
            loop = np.vstack([fp, fp[:1]])
            ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color="#2a8a4a", lw=1.5)
            for p in fp:
                ax.plot([c[0], p[0]], [c[1], p[1]], [c[2], p[2]], color="#2a8a4a", lw=0.6, alpha=0.5)
            hit = c + T_c[:3, 2] * ((table_z - c[2]) / T_c[2, 2]) if abs(T_c[2, 2]) > 1e-3 else None
            if hit is not None:
                ax.plot([c[0], hit[0]], [c[1], hit[1]], [c[2], hit[2]], "--", color="#2a8a4a", lw=1)
    # path of the flange
    if len(trail) > 1:
        tr = np.array(trail)
        ax.plot(tr[:, 0], tr[:, 1], tr[:, 2], color="#1f5fbf", lw=1.8)
        ax.plot(tr[:, 0], tr[:, 1], np.full(len(tr), table_z), color="#1f5fbf", lw=0.8, alpha=0.35)
    draw_planned(ax, planned, table_z)
    # seedling targets
    for r in targets or []:
        g = [r.get("base_X"), r.get("base_Y"), r.get("base_Z")]
        if None in g or "" in g:
            continue
        col = "#d026b0" if r.get("moved") is True else "#ff8c1a"
        ax.scatter([g[0]], [g[1]], [g[2]], color=col, s=55, depthshade=False)
        ax.text(g[0], g[1], g[2] + 12, f"#{r.get('n')}", color=col, fontsize=9, weight="bold")
        h = [r.get("hover_X"), r.get("hover_Y"), r.get("hover_Z")]
        if None not in h and "" not in h:
            ax.scatter([h[0]], [h[1]], [h[2]], marker="x", color=col, s=40)
            ax.plot([g[0], h[0]], [g[1], h[1]], [g[2], h[2]], ":", color=col, lw=1)
    ax.set_xlim(*lim["x"])
    ax.set_ylim(*lim["y"])
    ax.set_zlim(*lim["z"])
    ax.set_box_aspect((lim["x"][1] - lim["x"][0], lim["y"][1] - lim["y"][0], lim["z"][1] - lim["z"][0]))
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.view_init(elev=view["elev"], azim=view["azim"])
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    y = 26
    for ln in info_lines:
        cv2.putText(img, ln, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 4)
        cv2.putText(img, ln, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)
        y += 22
    return img


# ----------------------------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------------------------

def save_results(folder, samples, targets, table_z):
    if len(samples) < 2:
        print("No samples recorded.")
        return
    t = np.array([s[0] for s in samples])
    t = t - t[0]
    Q = np.array([s[1] for s in samples])
    P = np.array([s[2] for s in samples])
    step = np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)
    # speed over a 0.25 s window: sample-to-sample speed is noisy because the reading times jitter
    j = np.searchsorted(t, t - 0.25)
    v = np.linalg.norm(P[:, :3] - P[j, :3], axis=1) / np.maximum(t - t[j], 1e-3)
    v[j == np.arange(len(t))] = 0.0
    with open(os.path.join(folder, "trajectory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "J1", "J2", "J3", "J4", "J5", "J6", "X", "Y", "Z", "roll", "pitch", "yaw", "speed_mm_s"])
        for i in range(len(t)):
            w.writerow([round(t[i], 3)] + [round(x, 3) for x in Q[i]] + [round(x, 3) for x in P[i]] + [round(v[i], 1)])
    moving = v > 2.0
    lines = [f"duration          {t[-1]:.1f} s, {len(t)} samples ({len(t) / max(t[-1], 1e-3):.1f} per s)",
             f"path length       {step.sum():.0f} mm (flange)",
             f"time moving       {np.sum(np.diff(t)[moving[1:]]):.1f} s",
             f"max speed         {v.max():.0f} mm/s",
             f"mean speed moving {v[moving].mean() if moving.any() else 0:.0f} mm/s",
             f"lowest flange Z   {P[:, 2].min():.1f} mm  (table {table_z:.1f})"]
    rows = []
    for r in targets or []:
        try:
            h = np.array([float(r["hover_X"]), float(r["hover_Y"]), float(r["hover_Z"])])
        except (KeyError, TypeError, ValueError):
            continue
        d = np.linalg.norm(P[:, :3] - h, axis=1)
        i = int(np.argmin(d))
        rows.append((r.get("n"), d[i], t[i], P[i, :3]))
    if rows:
        lines.append("")
        lines.append("closest approach to each commanded stop point (from the robot's own position readings):")
        for n, d, ti, p in rows:
            lines.append(f"  #{n}: {d:.2f} mm at t = {ti:.1f} s  (flange at {p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})")
        lines.append("  (this checks the arm went where it was told; camera-to-robot accuracy is the 1.5 mm from handeye check)")
    open(os.path.join(folder, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig = plt.figure(figsize=(13, 8))
    a1 = fig.add_subplot(2, 2, 1)
    for k, (lab, col) in enumerate([("X", "#d62728"), ("Y", "#2ca02c"), ("Z", "#1f77b4")]):
        a1.plot(t, P[:, k], color=col, label=lab)
    a1.set_xlabel("time (s)")
    a1.set_ylabel("flange position (mm)")
    a1.legend()
    a1.grid(alpha=0.3)
    a2 = fig.add_subplot(2, 2, 3)
    a2.plot(t, v, color="#444")
    a2.set_xlabel("time (s)")
    a2.set_ylabel("flange speed (mm/s)")
    a2.grid(alpha=0.3)
    a3 = fig.add_subplot(2, 2, (2, 4))
    a3.plot(P[:, 0], P[:, 1], color="#1f5fbf", lw=1.2, label="flange path")
    for r in targets or []:
        try:
            g = (float(r["base_X"]), float(r["base_Y"]))
        except (KeyError, TypeError, ValueError):
            continue
        col = "#d026b0" if r.get("moved") is True else "#ff8c1a"
        a3.scatter(*g, color=col, s=50, zorder=3)
        a3.annotate(f"#{r.get('n')}", g, textcoords="offset points", xytext=(6, 6), color=col)
    a3.set_aspect("equal")
    a3.set_xlabel("X (mm)")
    a3.set_ylabel("Y (mm)")
    a3.set_title("top view: flange path and seedling grasp points")
    a3.grid(alpha=0.3)
    a3.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "results.png"), dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default="192.168.1.210")
    ap.add_argument("--calib", default="handeye.json", help="for drawing the camera (optional)")
    ap.add_argument("--runs", default="mimic_runs", help="where mimic_pick.py writes its logs")
    ap.add_argument("--out", default="track_runs")
    ap.add_argument("--hz", type=float, default=20.0, help="how often to read the robot")
    ap.add_argument("--trail", type=float, default=120.0, help="seconds of path to show")
    ap.add_argument("--table-z", type=float, default=None, help="table height in robot Z (default from calib)")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--size", default="1000x760", help="window size in pixels")
    args = ap.parse_args()

    X, K, W, H, table_z = None, None, 1920, 1200, 0.0
    if os.path.exists(args.calib):
        cal = json.load(open(args.calib))
        X = np.array(cal["T_flange_cam"])
        K = np.array(cal.get("K", [[1495, 0, 960], [0, 1495, 600], [0, 0, 1]]))
        W, H = int(round(K[0, 2] * 2)), int(round(K[1, 2] * 2))
        table_z = float(cal.get("table_z_mm", 0.0))
    else:
        print(f"{args.calib} not found - drawing without the camera")
    if args.table_z is not None:
        table_z = args.table_z

    folder = os.path.join(args.out, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    rd = Reader(args.ip, args.hz)
    rd.start()
    w_px, h_px = [int(v) for v in args.size.split("x")]
    fig = plt.figure(figsize=(w_px / 100, h_px / 100), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(0, 0, 1, 1)
    view = {"elev": 22, "azim": -60}
    lim = {"x": [-150, 500], "y": [-260, 260], "z": [-20, 650]}
    trail = deque()
    log_path, log_mtime, targets = None, None, []
    planned, plan_mtime = None, None
    writer = None
    last_check = 0.0
    print(f"Reading the robot at {args.hz:.0f} Hz (read-only). Saving to {folder}/")
    print("Keys: a/d rotate  w/s tilt  z/x zoom  1 side  2 top  3 3D  c clear path  v video  p picture  q quit")
    try:
        while True:
            with rd.lock:
                s = rd.latest
                new = rd.samples[-int(args.hz * 2):] if rd.samples else []
            if s is None:
                time.sleep(0.1)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            for smp in new:
                if not trail or smp[0] > trail[-1][3]:
                    trail.append((smp[2][0], smp[2][1], smp[2][2], smp[0]))
            while trail and trail[-1][3] - trail[0][3] > args.trail:
                trail.popleft()
            if time.time() - last_check > 1.0:          # pick up mimic_pick's newest log
                last_check = time.time()
                p = newest_log(args.runs)
                if p != log_path or (p and os.path.getmtime(p) != log_mtime):
                    rows, mt = load_targets(p, log_mtime)
                    if rows is not None:
                        targets, log_path, log_mtime = rows, p, mt
                if p:
                    pp = os.path.join(os.path.dirname(p), "planned_path.json")
                    if os.path.exists(pp) and os.path.getmtime(pp) != plan_mtime:
                        try:
                            planned, plan_mtime = json.load(open(pp)), os.path.getmtime(pp)
                        except (ValueError, OSError):
                            pass
            # speed from the last second
            with rd.lock:
                recent = [x for x in rd.samples[-int(args.hz):]]
            spd = 0.0
            if len(recent) > 2:
                a, b = recent[-3], recent[-1]
                spd = float(np.linalg.norm(np.subtract(b[2][:3], a[2][:3])) / max(b[0] - a[0], 1e-3))
            st, mode, err = rd.state()
            t, q, pose = s
            info = [f"t {t:6.1f} s   state {st or 'ready'}   mode {mode}   error {err}   speed {spd:5.0f} mm/s",
                    f"flange  X {pose[0]:7.1f}  Y {pose[1]:7.1f}  Z {pose[2]:7.1f}   "
                    f"R {pose[3]:6.1f}  P {pose[4]:6.1f}  Y {pose[5]:6.1f}",
                    "joints  " + "  ".join(f"{v:6.1f}" for v in q),
                    f"targets: {len(targets)} from {os.path.basename(os.path.dirname(log_path)) if log_path else '-'}"
                    + ("   REC" if writer is not None else "")]
            img = render(fig, ax, view, s, X, K, W, H, table_z, [tr[:3] for tr in trail], targets, info, lim, planned)
            cv2.imshow("xArm 6 live 3D", img)
            if writer is not None:
                writer.write(img)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord("a"):
                view["azim"] -= 10
            elif k == ord("d"):
                view["azim"] += 10
            elif k == ord("w"):
                view["elev"] = min(89, view["elev"] + 5)
            elif k == ord("s"):
                view["elev"] = max(-10, view["elev"] - 5)
            elif k in (ord("z"), ord("x")):
                f = 0.85 if k == ord("z") else 1 / 0.85
                for key in lim:
                    m = sum(lim[key]) / 2
                    h = (lim[key][1] - lim[key][0]) / 2 * f
                    lim[key] = [m - h, m + h]
            elif k == ord("1"):
                view.update(elev=0, azim=-90)
            elif k == ord("2"):
                view.update(elev=89, azim=-90)
            elif k == ord("3"):
                view.update(elev=22, azim=-60)
            elif k == ord("c"):
                trail.clear()
            elif k == ord("p"):
                cv2.imwrite(os.path.join(folder, time.strftime("view_%H%M%S.png")), img)
            elif k == ord("v"):
                if writer is None:
                    path = os.path.join(folder, time.strftime("live3d_%H%M%S.mp4"))
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (img.shape[1], img.shape[0]))
                    print("  recording ->", path)
                else:
                    writer.release()
                    writer = None
            if args.video and writer is None and k == 255 and not hasattr(main, "_v"):
                main._v = True
                path = os.path.join(folder, "live3d.mp4")
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (img.shape[1], img.shape[0]))
                print("  recording ->", path)
    finally:
        rd.stop()
        if writer is not None:
            writer.release()
        try:
            cv2.imwrite(os.path.join(folder, "final_3d.png"), img)  # noqa
        except Exception:  # noqa
            pass
        with rd.lock:
            samples = list(rd.samples)
        save_results(folder, samples, targets, table_z)
        print(f"\nSaved to {folder}/ (trajectory.csv, results.png, summary.txt, final_3d.png)")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
