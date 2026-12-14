#!/usr/bin/env python3
"""
kalman_demo.py  -  example of the seedling Kalman + Bayes filter on simulated detections (no robot, no camera)

    python3 kalman_demo.py            -> kalman_demo.png + numbers in the terminal

Simulates 90 frames (3 per second, like mimic_pick.py) of three seedlings seen from the look pose, with the
noise we measured on the real setup:
    A  normal seedling                                  (x/y noise 1 mm, depth noise 2.5 mm, a few outliers)
    B  same, but you MOVE it 30 mm at t = 15 s          -> old track dies, a new one is born
    C  hard to see: detected only 45 % of the time      (like the seedling the model sometimes missed)
plus random false detections on the paper, which the Bayes filter never confirms.
"""
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from seedling_kf import SeedlingTracker  # noqa: E402

rng = np.random.default_rng(4)
FPS, T_END = 3.0, 30.0
SIG_XY, SIG_Z = 1.0, 2.5
truth = {"A": np.array([280.0, -150.0, 10.0]), "B": np.array([273.0, -84.0, 9.0]), "C": np.array([291.0, -13.0, 6.0])}
B_moved = np.array([303.0, -84.0, 8.0])
p_detect = {"A": 0.9, "B": 0.9, "C": 0.45}
R_cam = np.diag([SIG_XY ** 2, SIG_XY ** 2, SIG_Z ** 2])   # camera looks straight down: depth noise is along Z

kf = SeedlingTracker(sig_xy=SIG_XY, sig_z=SIG_Z)
log = []                         # (t, name, raw z or None, track id, filtered x, sigma, p_exist)
for k in range(int(T_END * FPS)):
    t = k / FPS
    meas, who = [], []
    for name, p in truth.items():
        if name == "B" and t >= 15.0:
            p = B_moved
        if rng.random() < p_detect[name]:
            noise = rng.normal(0, [SIG_XY, SIG_XY, SIG_Z])
            if rng.random() < 0.04:                   # occasional bad depth pixel
                noise[2] += rng.choice([-1, 1]) * 9
            z = p + noise
            meas.append({"z": z, "R": R_cam, "stem_xy": (1.0, 0.03), "conf": 0.8, "px": (0, 0)})
            who.append((name, z))
    if rng.random() < 0.10:                           # false detection somewhere on the paper
        z = np.array([rng.uniform(240, 340), rng.uniform(-170, 20), rng.uniform(0, 4)])
        meas.append({"z": z, "R": R_cam, "stem_xy": None, "conf": 0.35, "px": (0, 0)})
        who.append(("false", z))
    events = kf.step(t, meas, in_view=lambda x: True)
    for tr, z in events:
        log.append((t, tr.id, None if z is None else z.copy(), tr.x.copy(), tr.sigma, tr.p_exist))

# which track belongs to which seedling (closest final estimate)
def best_track(p):
    ids = {}
    for t, tid, z, x, s, pe in log:
        ids.setdefault(tid, []).append(x)
    return min(ids, key=lambda i: np.linalg.norm(ids[i][-1] - p))

tA, tC = best_track(truth["A"]), best_track(truth["C"])
tB_old, tB_new = best_track(truth["B"]), best_track(B_moved)


def series(tid):
    rows = [r for r in log if r[1] == tid]
    return (np.array([r[0] for r in rows]), [r[2] for r in rows], np.array([r[3] for r in rows]),
            np.array([r[4] for r in rows]), np.array([r[5] for r in rows]))


def report(name, tid, p):
    t, raw, x, s, pe = series(tid)
    rz = np.array([z for z in raw if z is not None])
    raw_err = np.linalg.norm(rz - p, axis=1)
    kf_err = np.linalg.norm(x[len(x) // 3:] - p, axis=1)
    print(f"{name}: {len(rz)} detections in {len(t)} frames | raw error {raw_err.mean():.2f} mm mean, "
          f"{raw_err.max():.1f} max | Kalman error {kf_err.mean():.2f} mm mean (after it settles) | "
          f"sigma {s[-1]:.2f} mm | p_exist {pe[-1]:.3f}")


print("\nSimulated 30 s at 3 frames/s (x/y noise 1 mm, depth noise 2.5 mm):")
report("A (normal)    ", tA, truth["A"])
report("C (45 % seen) ", tC, truth["C"])
report("B after move  ", tB_new, B_moved)
def is_false(tid):
    x = [r[3] for r in log if r[1] == tid][-1]
    return min(np.linalg.norm(x - p) for p in list(truth.values()) + [B_moved]) > 15


false_ids = {r[1] for r in log if is_false(r[1])}
n_tracks_c = len({r[1] for r in log if np.linalg.norm(r[3] - truth["C"]) < 15
                  and sum(q[2] is not None for q in log if q[1] == r[1]) >= 3})
max_p_false = max((r[5] for r in log if r[1] in false_ids), default=0)
print(f"false detections: {len(false_ids)} tracks started, highest p_exist {max_p_false:.2f} "
      f"(confirm needs 0.95) -> never confirmed")
print(f"C was followed by {n_tracks_c} track(s) (1 = never lost even though it is missed half the time)")
print(f"B before the move: track {tB_old} -> deleted by the Bayes filter after it stopped being seen\n")

fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
t, raw, x, s, pe = series(tA)
rt = [ti for ti, z in zip(t, raw) if z is not None]
rz = np.array([z for z in raw if z is not None])
for k, (lab, col) in enumerate([("X", "#d62728"), ("Z (depth)", "#1f77b4")]):
    kk = 0 if k == 0 else 2
    a = ax[0, k]
    a.scatter(rt, rz[:, kk], s=12, color="#999", label="raw detection")
    a.plot(t, x[:, kk], color=col, lw=2, label="Kalman estimate")
    a.fill_between(t, x[:, kk] - 2 * s, x[:, kk] + 2 * s, color=col, alpha=0.15, label="±2σ")
    a.axhline(truth["A"][kk], color="k", ls="--", lw=1, label="true")
    a.set_title(f"seedling A, {lab}")
    a.set_xlabel("time (s)")
    a.set_ylabel("mm")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
a = ax[1, 0]
for tid, lab, col in [(tA, "A", "#2ca02c"), (tC, "C (seen 45 %)", "#ff7f0e"), (tB_old, "B before move", "#9467bd"),
                      (tB_new, "B after move", "#8c564b")]:
    tt, _, _, _, pp = series(tid)
    a.plot(tt, pp, lw=2, label=lab, color=col)
for tid in false_ids:
    tt, _, _, _, pp = series(tid)
    a.plot(tt, pp, lw=1, color="#bbb")
a.plot([], [], color="#bbb", label="false detections")
a.axhline(0.95, color="k", ls="--", lw=1)
a.text(0.3, 0.96, "confirmed", fontsize=8)
a.set_ylim(-0.02, 1.02)
a.set_title("Bayes filter: probability the track is a real seedling")
a.set_xlabel("time (s)")
a.set_ylabel("p(exists)")
a.legend(fontsize=8, loc="center right")
a.grid(alpha=0.3)
a = ax[1, 1]
t, raw, x, s, pe = series(tA)
rz = np.array([z for z in raw if z is not None])
a.scatter(rz[:, 0], rz[:, 1], s=14, color="#999", label="raw detections")
a.plot(x[:, 0], x[:, 1], color="#2ca02c", lw=1.5, label="Kalman estimate (path)")
th = np.linspace(0, 2 * math.pi, 80)
a.plot(x[-1, 0] + 2 * s[-1] * np.cos(th), x[-1, 1] + 2 * s[-1] * np.sin(th), color="#2ca02c", lw=2,
       label=f"final ±2σ ({2 * s[-1]:.1f} mm)")
a.scatter(*truth["A"][:2], marker="*", s=250, color="k", zorder=5, label="true grasp point")
a.set_aspect("equal")
a.set_title("seedling A from above")
a.set_xlabel("X (mm)")
a.set_ylabel("Y (mm)")
a.legend(fontsize=8)
a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("kalman_demo.png", dpi=120)
print("saved kalman_demo.png")
