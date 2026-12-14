#!/usr/bin/env python3
"""
filter_compare.py  -  Phase 2 of the final project: which filter gives the best grasp point?
(ME 556 ch. 7-9: Kalman filter, binary Bayes filter, particle filter; compared with a median filter)

Same recorded detections -> four trackers, same association rules, same metrics:
    median   last 5 measurements, median; a seedling counts when seen in >= 3 of the last 5 frames
             (this was mimic_pick's old "5-frame lock")
    mean     moving average of the last 10 measurements, same 3-of-5 vote
    kalman   Kalman filter (constant position, depth noise along the camera axis) + binary Bayes filter on
             existence - exactly the model in seedling_kf.py, which mimic_pick uses
    particle particle filter (300 particles per seedling, likelihood with an outlier term, systematic
             resampling) + the same Bayes existence filter
Recorded data are also corrupted on purpose, so the filters can be compared where it matters:
    clean | dropout (40 % of detections deleted) | outliers (10 % get a depth error of 8-40 mm) |
    clutter (0.5 false detections per frame at random places) | all three together
Metrics per filter and condition (after a 3 s warm-up), against the reference grasp points (median of all
clean detections of a seedling, or the true points in the demo):
    error mean / P95 (mm, 3D and XY), jitter (frame-to-frame std of the estimate = how much the arm's target
    wanders), missed (% of frames a seedling has no confirmed track), false (confirmed tracks that are not
    seedlings, per minute), track breaks (extra track IDs per seedling), compute time per frame (ms)

    python3 filter_compare.py demo                         # simulated recording -> filter_demo/ (no hardware)
    python3 filter_compare.py record --seconds 60          # on the Jetson, arm still at the look pose
    python3 filter_compare.py analyze filter_runs/<stamp>  # -> filter_compare.png / .csv / _summary.txt
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np

CONDITIONS = ["clean", "dropout", "outliers", "clutter", "all"]
FILTERS = ["median", "mean", "kalman", "particle"]
LABELS = {"raw": "raw detection", "median": "median (5) + 3-of-5 vote", "mean": "moving avg (10) + vote",
          "kalman": "Kalman + Bayes", "particle": "particle + Bayes"}


# ================================================================ estimators (one per track)
class MedianEst:
    def __init__(self, z, R, n=5, fn=np.median):
        self.buf = [np.asarray(z, float)]
        self.n, self.fn = n, fn
        self.R = R

    def predict(self, dt):
        pass

    def update(self, z, R):
        self.buf.append(np.asarray(z, float))
        self.buf = self.buf[-self.n:]

    @property
    def x(self):
        return self.fn(np.array(self.buf), axis=0)

    def gate_d2(self, z, R):
        d = np.linalg.norm(np.asarray(z) - self.x)
        return (d / 12.0) ** 2 * 11.34                  # 12 mm radius, scaled to the same gate number


class MeanEst(MedianEst):
    def __init__(self, z, R):
        super().__init__(z, R, n=10, fn=np.mean)


class KalmanEst:
    def __init__(self, z, R, q=0.3):
        self.xv = np.asarray(z, float).copy()
        self.P = np.asarray(R, float).copy()
        self.q2 = q * q

    def predict(self, dt):
        self.P = self.P + np.eye(3) * self.q2 * dt

    def gate_d2(self, z, R):
        nu = z - self.xv
        return float(nu @ np.linalg.solve(self.P + R, nu))

    def update(self, z, R):
        S = self.P + R
        K = self.P @ np.linalg.inv(S)
        I_K = np.eye(3) - K
        self.xv = self.xv + K @ (z - self.xv)
        self.P = I_K @ self.P @ I_K.T + K @ R @ K.T

    @property
    def x(self):
        return self.xv


class ParticleEst:
    """Static target, random-walk process noise; likelihood = (1-eps) N(z; p, R) + eps * uniform
    (so one depth outlier cannot drag the cloud), systematic resampling when ESS < N/2."""

    def __init__(self, z, R, n=300, q=0.3, eps=0.10, rng=None):
        self.rng = rng or np.random.default_rng(0)
        L = np.linalg.cholesky(R)
        self.p = np.asarray(z, float) + self.rng.standard_normal((n, 3)) @ L.T
        self.w = np.full(n, 1.0 / n)
        self.q2, self.eps, self.n = q * q, eps, n
        self.u = 1.0 / (80.0 ** 3)             # uniform density over an 80 mm cube

    def predict(self, dt):
        if dt > 0:
            self.p += self.rng.standard_normal(self.p.shape) * math.sqrt(self.q2 * dt)

    @property
    def x(self):
        return self.w @ self.p

    @property
    def P(self):
        d = self.p - self.x
        return (d * self.w[:, None]).T @ d + np.eye(3) * 1e-6

    def gate_d2(self, z, R):
        nu = z - self.x
        return float(nu @ np.linalg.solve(self.P + R, nu))

    def update(self, z, R):
        Ri = np.linalg.inv(R)
        d = self.p - z
        m2 = np.einsum("ni,ij,nj->n", d, Ri, d)
        g = np.exp(-0.5 * m2) / math.sqrt((2 * math.pi) ** 3 * np.linalg.det(R))
        lik = (1 - self.eps) * g + self.eps * self.u
        w = self.w * lik
        s = w.sum()
        self.w = w / s if s > 0 else np.full(self.n, 1.0 / self.n)
        ess = 1.0 / np.sum(self.w ** 2)
        if ess < self.n / 2:
            pos = (self.rng.random() + np.arange(self.n)) / self.n
            idx = np.minimum(np.searchsorted(np.cumsum(self.w), pos), self.n - 1)
            self.p = self.p[idx] + self.rng.standard_normal((self.n, 3)) * 0.05   # small roughening
            self.w = np.full(self.n, 1.0 / self.n)


# ================================================================ generic multi-seedling tracker
class Tracker:
    def __init__(self, kind, rng, p_d=0.6, p_fa=0.05, p0=0.2, p_confirm=0.95, p_delete=0.05, gate=11.34):
        self.kind = kind
        self.rng = rng
        self.tracks = []
        self.next_id = 1
        self.gate = gate
        self.l_hit, self.l_miss = math.log(p_d / p_fa), math.log((1 - p_d) / (1 - p_fa))
        self.l0 = math.log(p0 / (1 - p0))
        self.p_confirm, self.p_delete = p_confirm, p_delete
        self.vote = kind in ("median", "mean")

    def _new_est(self, z, R):
        if self.kind == "median":
            return MedianEst(z, R)
        if self.kind == "mean":
            return MeanEst(z, R)
        if self.kind == "kalman":
            return KalmanEst(z, R)
        return ParticleEst(z, R, rng=self.rng)

    def step(self, t, Z, R):
        for tr in self.tracks:
            tr["est"].predict(max(0.0, t - tr["t"]))
            tr["t"] = t
        cand = []
        for i, tr in enumerate(self.tracks):
            for j, z in enumerate(Z):
                d2 = tr["est"].gate_d2(z, R)
                if d2 < self.gate:
                    cand.append((d2, i, j))
        cand.sort()
        ut, um = set(), set()
        for d2, i, j in cand:
            if i in ut or j in um:
                continue
            ut.add(i)
            um.add(j)
            tr = self.tracks[i]
            tr["est"].update(Z[j], R)
            tr["hist"].append(1)
            tr["l"] = min(8.0, tr["l"] + self.l_hit)
        for i, tr in enumerate(self.tracks):
            if i not in ut:
                tr["hist"].append(0)
                tr["l"] = max(-8.0, tr["l"] + self.l_miss)
        for j, z in enumerate(Z):
            if j not in um:
                self.tracks.append({"id": self.next_id, "est": self._new_est(z, R), "t": t, "hist": [1],
                                    "l": self.l0 + self.l_hit})
                self.next_id += 1
        for tr in self.tracks:
            tr["hist"] = tr["hist"][-10:]
        if self.vote:
            self.tracks = [tr for tr in self.tracks if sum(tr["hist"]) > 0 or len(tr["hist"]) < 10]
        else:
            self.tracks = [tr for tr in self.tracks if 1 / (1 + math.exp(-tr["l"])) >= self.p_delete]

    def confirmed(self):
        out = []
        for tr in self.tracks:
            if self.vote:
                ok = sum(tr["hist"][-5:]) >= 3
            else:
                ok = 1 / (1 + math.exp(-tr["l"])) >= self.p_confirm
            if ok:
                out.append((tr["id"], tr["est"].x))
        return out


# ================================================================ data: corrupt, reference, evaluate
def load_run(folder):
    rows = list(csv.DictReader(open(os.path.join(folder, "raw_detections.csv"))))
    frames = list(csv.DictReader(open(os.path.join(folder, "frames.csv"))))
    meta = json.load(open(os.path.join(folder, "meta.json")))
    det = {}
    for r in rows:
        det.setdefault(int(r["frame"]), []).append(np.array([float(r["X"]), float(r["Y"]), float(r["Z"])]))
    seq = [(float(f["t"]), det.get(int(f["frame"]), [])) for f in frames]
    return seq, meta


def corrupt(seq, cond, rng, area):
    out = []
    for t, Z in seq:
        Z = [z.copy() for z in Z]
        if cond in ("dropout", "all"):
            Z = [z for z in Z if rng.random() > 0.4]
        if cond in ("outliers", "all"):
            for z in Z:
                if rng.random() < 0.10:
                    z[2] += rng.choice([-1, 1]) * rng.uniform(8, 40)
                    z[:2] += rng.normal(0, 4, 2)
        if cond in ("clutter", "all"):
            for _ in range(rng.poisson(0.5)):
                Z.append(np.array([rng.uniform(area[0], area[1]), rng.uniform(area[2], area[3]),
                                   rng.uniform(area[4], area[5])]))
        rng.shuffle(Z)
        out.append((t, Z))
    return out


def reference_points(seq, min_frac=0.4, radius=10.0):
    pts = [z for _, Z in seq for z in Z]
    clusters = []
    for z in pts:
        for c in clusters:
            if np.linalg.norm(c["m"] - z) < radius:
                c["pts"].append(z)
                if len(c["pts"]) % 5 == 0:
                    c["m"] = np.median(c["pts"], axis=0)
                break
        else:
            clusters.append({"m": z.copy(), "pts": [z]})
    n = len(seq)
    return [np.median(c["pts"], axis=0) for c in clusters if len(c["pts"]) >= min_frac * n]


def evaluate(seq, refs, kind, rng, warm=3.0, R=None, match_mm=15.0):
    R = np.diag([1.0, 1.0, 2.5 ** 2]) if R is None else R
    trk = Tracker(kind, rng) if kind != "raw" else None
    t0 = seq[0][0]
    err, err_xy, est_series, missed, false_frames, ids = [], [], {i: [] for i in range(len(refs))}, 0, 0, {}
    false_ids = set()
    n_eval, t_ms = 0, []
    for t, Z in seq:
        tic = time.perf_counter()
        if trk is not None:
            trk.step(t, Z, R)
            conf = trk.confirmed()
        else:
            conf = [(-1, z) for z in Z]
        t_ms.append((time.perf_counter() - tic) * 1000)
        if t - t0 < warm:
            continue
        n_eval += 1
        used = set()
        for i, r in enumerate(refs):
            best, bd = None, match_mm
            for k, (tid, x) in enumerate(conf):
                d = np.linalg.norm(x - r)
                if d < bd and k not in used:
                    best, bd = k, d
            if best is None:
                missed += 1
                continue
            used.add(best)
            tid, x = conf[best]
            err.append(bd)
            err_xy.append(float(np.linalg.norm(x[:2] - r[:2])))
            est_series[i].append(x)
            ids.setdefault(i, set()).add(tid)
        extra = [conf[k] for k in range(len(conf)) if k not in used and
                 all(np.linalg.norm(conf[k][1] - r) > match_mm for r in refs)]
        false_frames += len(extra)
        false_ids |= {tid for tid, _ in extra}
    dur_min = max(1e-9, (seq[-1][0] - t0 - warm) / 60.0)
    jit = [float(np.mean(np.linalg.norm(np.diff(np.array(s), axis=0), axis=1))) for s in est_series.values() if len(s) > 2]
    return {"filter": kind, "frames": n_eval,
            "err_mean_mm": float(np.mean(err)) if err else float("nan"),
            "err_p95_mm": float(np.percentile(err, 95)) if err else float("nan"),
            "err_xy_p95_mm": float(np.percentile(err_xy, 95)) if err_xy else float("nan"),
            "jitter_mm": float(np.mean(jit)) if jit else float("nan"),
            "missed_pct": 100.0 * missed / max(1, n_eval * len(refs)),
            "false_per_min": (len(false_ids) / dur_min) if kind != "raw" else false_frames / dur_min,
            "track_breaks": (float(np.mean([len(v) - 1 for v in ids.values()])) if ids and kind != "raw" else 0.0),
            "ms_per_frame": float(np.mean(t_ms))}


def analyze(seq, refs, out_dir, seeds=3, R=None, title=""):
    os.makedirs(out_dir, exist_ok=True)
    allz = np.array([z for _, Z in seq for z in Z])
    area = (allz[:, 0].min() - 50, allz[:, 0].max() + 50, allz[:, 1].min() - 50, allz[:, 1].max() + 50,
            allz[:, 2].min() - 5, allz[:, 2].max() + 20)
    rows = []
    for cond in CONDITIONS:
        for kind in ["raw"] + FILTERS:
            res = []
            for s in range(seeds if cond != "clean" else 1):
                rng = np.random.default_rng(1000 + s)
                cs = corrupt(seq, cond, rng, area) if cond != "clean" else seq
                res.append(evaluate(cs, refs, kind, np.random.default_rng(s), R=R))
            row = {"condition": cond, "filter": kind}
            for k in res[0]:
                if k not in ("filter",):
                    row[k] = float(np.nanmean([r[k] for r in res]))
            rows.append(row)
            print(f"  {cond:9s} {LABELS[kind]:26s} err mean {row['err_mean_mm']:5.2f}  P95 {row['err_p95_mm']:5.2f} mm   "
                  f"jitter {row['jitter_mm']:5.2f}   missed {row['missed_pct']:5.1f} %   false {row['false_per_min']:6.1f}/min   "
                  f"breaks {row['track_breaks']:4.2f}   {row['ms_per_frame']:6.2f} ms")
    with open(os.path.join(out_dir, "filter_compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    plot(rows, seq, refs, out_dir, area, R, title)
    lines = [title, f"{len(seq)} frames, {len(refs)} seedlings, "
                    f"{seq[-1][0] - seq[0][0]:.0f} s", ""]
    hdr = f"{'condition':10s}{'filter':27s}{'err mean':>9s}{'P95':>7s}{'XY P95':>8s}{'jitter':>8s}{'missed%':>9s}{'false/min':>10s}{'breaks':>8s}{'ms':>7s}"
    lines.append(hdr)
    for r in rows:
        lines.append(f"{r['condition']:10s}{LABELS[r['filter']]:27s}{r['err_mean_mm']:9.2f}{r['err_p95_mm']:7.2f}"
                     f"{r['err_xy_p95_mm']:8.2f}{r['jitter_mm']:8.2f}{r['missed_pct']:9.1f}{r['false_per_min']:10.1f}"
                     f"{r['track_breaks']:8.2f}{r['ms_per_frame']:7.2f}")
    with open(os.path.join(out_dir, "filter_compare_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {out_dir}/filter_compare.png, filter_compare.csv, filter_compare_summary.txt")
    return rows


def plot(rows, seq, refs, out_dir, area, R, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"raw": "#9e9e9e", "median": "#e6a23c", "mean": "#b07cc6", "kalman": "#1f77b4", "particle": "#2ca02c"}
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
    metrics = [("err_p95_mm", "grasp-point error, P95 (mm)"), ("jitter_mm", "jitter: frame-to-frame target change (mm)"),
               ("missed_pct", "missed: seedling without a confirmed track (% frames)"),
               ("false_per_min", "false seedlings confirmed (per minute)"), ("ms_per_frame", "compute time (ms per frame)")]
    xs = np.arange(len(CONDITIONS))
    kinds = ["raw"] + FILTERS
    wbar = 0.8 / len(kinds)
    for ax, (m, lab) in zip(axs.ravel(), metrics):
        for k, kind in enumerate(kinds):
            if kind == "raw" and m in ("missed_pct", "jitter_mm"):
                continue
            v = [next(r[m] for r in rows if r["condition"] == c and r["filter"] == kind) for c in CONDITIONS]
            ax.bar(xs + (k - len(kinds) / 2 + 0.5) * wbar, v, wbar, color=cols[kind], label=LABELS[kind])
        ax.set_xticks(xs)
        ax.set_xticklabels(CONDITIONS)
        ax.set_title(lab, fontsize=10)
        if m == "false_per_min":
            ax.set_yscale("symlog", linthresh=1)
        ax.grid(axis="y", alpha=0.3)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 0.955), frameon=False)
    # time series of one seedling under outliers
    ax = axs[1, 2]
    if refs:
        rng = np.random.default_rng(1000)
        cs = corrupt(seq, "outliers", rng, area)
        r0 = refs[0]
        t0 = cs[0][0]
        raw_t, raw_z = [], []
        for t, Z in cs:
            for z in Z:
                if np.linalg.norm(z[:2] - r0[:2]) < 12:
                    raw_t.append(t - t0)
                    raw_z.append(z[2] - r0[2])
        ax.plot(raw_t, raw_z, ".", color=cols["raw"], ms=4, label="raw detections")
        for kind in FILTERS:
            trk = Tracker(kind, np.random.default_rng(0))
            tt, zz = [], []
            for t, Z in cs:
                trk.step(t, Z, R if R is not None else np.diag([1.0, 1.0, 6.25]))
                c = [x for _, x in trk.confirmed() if np.linalg.norm(x[:2] - r0[:2]) < 12]
                if c:
                    tt.append(t - t0)
                    zz.append(c[0][2] - r0[2])
            ax.plot(tt, zz, "-", color=cols[kind], lw=1.6, label=LABELS[kind])
        ax.set_ylim(-15, 15)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("height error of seedling 1 (mm)")
        ax.set_title("one seedling, 10 % depth outliers injected", fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(title or "filter comparison", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out_dir, "filter_compare.png"), dpi=110)
    plt.close(fig)


# ================================================================ demo (no hardware)
def demo_sequence(seed=556, seconds=60, fps=7.0, n=5, p_det=0.8, sig_xy=0.7, sig_z=2.0, p_bad_depth=0.03):
    """A simulated recording that looks like the real one: 5 seedlings, detected ~80 % of frames,
    0.7 mm across / 2 mm depth noise, 3 % depth blunders (needles behind the stem)."""
    rng = np.random.default_rng(seed)
    truth = []
    while len(truth) < n:                      # seedlings at least 50 mm apart, like a real layout
        g = np.array([rng.uniform(220, 400), rng.uniform(-150, 60), rng.uniform(-3, 1)])
        if all(np.linalg.norm(g[:2] - h[:2]) > 50 for h in truth):
            truth.append(g)
    seq = []
    for k in range(int(seconds * fps)):
        t = k / fps + rng.normal(0, 0.01)
        Z = []
        for g in truth:
            if rng.random() < p_det:
                z = g + rng.normal(0, [sig_xy, sig_xy, sig_z])
                if rng.random() < p_bad_depth:
                    z[2] += rng.uniform(5, 15)
                Z.append(z)
        seq.append((t, Z))
    return seq, truth


# ================================================================ record on the robot
def record(args):
    import cv2
    import handeye as he
    import mimic_pick as mp
    cal, X = he.load_calib(args.calib)
    from ultralytics import YOLO
    model = YOLO(args.model)
    cam = mp.CamRGBD(args.depth_mode)
    if args.pose:
        P = [float(v) for v in args.pose.split(",")]
    else:
        arm = he.Arm(args.ip, 50)
        P = arm.pose()
        arm.close()
    T_base_cam = he.pose_to_T(P) @ X
    folder = os.path.join(args.out, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    fd = open(os.path.join(folder, "raw_detections.csv"), "w", newline="")
    wd = csv.writer(fd)
    wd.writerow(["t", "frame", "X", "Y", "Z", "cam_X", "cam_Y", "cam_Z", "conf", "kp_conf", "u", "v"])
    ff = open(os.path.join(folder, "frames.csv"), "w", newline="")
    wf = csv.writer(ff)
    wf.writerow(["t", "frame", "n_dets"])
    json.dump({"pose": P, "T_base_cam": T_base_cam.tolist(), "layout": args.layout, "note": args.note,
               "model": args.model, "conf": args.conf, "seconds": args.seconds},
              open(os.path.join(folder, "meta.json"), "w"), indent=1)
    print(f"Recording {args.seconds:.0f} s of detections at pose {np.round(P, 1).tolist()} -> {folder}/")
    print("The arm must NOT move. Ctrl+C stops early.")
    t0 = time.time()
    k = 0
    try:
        while time.time() - t0 < args.seconds:
            img, pc = cam.grab_rgbd()
            if img is None:
                continue
            t = time.time() - t0
            dets = mp.detect(model, img, args.conf)
            n = 0
            for d in dets:
                if d["kp_conf"][mp.KP_GRASP] < 0.5:
                    continue
                r = mp.grasp_3d(d, pc)
                if r is None:
                    continue
                g = r[0]
                b = T_base_cam[:3, :3] @ g + T_base_cam[:3, 3]
                u, v = d["kp"][mp.KP_GRASP]
                wd.writerow([round(t, 3), k] + [round(float(x), 2) for x in b] + [round(float(x), 2) for x in g] +
                            [round(d["conf"], 3), round(float(d["kp_conf"][mp.KP_GRASP]), 3), round(float(u), 1),
                             round(float(v), 1)])
                n += 1
            wf.writerow([round(t, 3), k, n])
            if k == 0:
                vis = img.copy()
                for d in dets:
                    u, v = d["kp"][mp.KP_GRASP]
                    cv2.circle(vis, (int(u), int(v)), 10, (0, 255, 255), 3)
                cv2.imwrite(os.path.join(folder, "first_frame.jpg"), vis)
            k += 1
            if k % 20 == 0:
                print(f"  {t:5.1f} s  frame {k}  ({k / t:.1f} fps)  {n} detections")
    except KeyboardInterrupt:
        pass
    fd.close()
    ff.close()
    cam.close()
    print(f"Saved {k} frames. Now: python3 filter_compare.py analyze {folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("demo")
    d.add_argument("--out", default="filter_demo")
    r = sub.add_parser("record")
    r.add_argument("--seconds", type=float, default=60)
    r.add_argument("--model", default="yolov8m_best.pt")
    r.add_argument("--calib", default="handeye.json")
    r.add_argument("--ip", default="192.168.1.210")
    r.add_argument("--pose", help="x,y,z,roll,pitch,yaw instead of reading the arm")
    r.add_argument("--conf", type=float, default=0.30)
    r.add_argument("--depth-mode", default="NEURAL")
    r.add_argument("--layout", default="", help="e.g. A_sparse, B_touching, C_pile")
    r.add_argument("--note", default="")
    r.add_argument("--out", default="filter_runs")
    a = sub.add_parser("analyze")
    a.add_argument("folder")
    a.add_argument("--seeds", type=int, default=3, help="repeats of each random corruption")
    a.add_argument("--sig-xy", type=float, default=1.0)
    a.add_argument("--sig-z", type=float, default=2.5)
    args = ap.parse_args()
    if args.cmd == "demo":
        seq, truth = demo_sequence()
        print(f"demo: {len(seq)} frames, {len(truth)} seedlings (true positions known)")
        analyze(seq, truth, args.out, title="filter comparison - SIMULATED recording (60 s, 7 fps, 5 seedlings)")
    elif args.cmd == "record":
        record(args)
    elif args.cmd == "analyze":
        seq, meta = load_run(args.folder)
        Rbc = np.array(meta["T_base_cam"])[:3, :3]
        R = Rbc @ np.diag([args.sig_xy ** 2, args.sig_xy ** 2, args.sig_z ** 2]) @ Rbc.T
        refs = reference_points(seq)
        print(f"{len(seq)} frames, {len(refs)} reference seedlings (median of all clean detections)")
        analyze(seq, refs, args.folder, seeds=args.seeds, R=R,
                title=f"filter comparison - real recording {os.path.basename(os.path.normpath(args.folder))} "
                      f"{meta.get('layout', '')}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
