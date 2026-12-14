#!/usr/bin/env python3
"""
summarize_runs.py  -  E4: the proposal's success criteria, measured over several autonomous runs

    python3 summarize_runs.py mimic_runs/<run1> mimic_runs/<run2> ... --visible 6,7,5,6 --collisions 0
        --visible     how many seedlings were visible in each layout (count them by eye; same order as the runs)
        --collisions  how many times the tool / camera touched anything (watch the runs / the video)

Reads log.csv (+ reach_accuracy.csv from measure_reach.py, if present) of every run and writes
final_results/results.png and final_results/results_summary.txt: target vs achieved, pass / fail.
"""
import argparse
import csv
import os

import numpy as np


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--visible", help="comma list, seedlings visible per run")
    ap.add_argument("--collisions", type=int, default=None)
    ap.add_argument("--out", default="final_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    vis = [int(v) for v in args.visible.split(",")] if args.visible else None
    visits, acc, per_run = [], [], []
    for i, r in enumerate(args.runs):
        rows = list(csv.DictReader(open(os.path.join(r, "log.csv"))))
        for x in rows:
            x["_run"] = os.path.basename(os.path.normpath(r))
        visits += rows
        moved = sum(1 for x in rows if x["moved"] == "True")
        per_run.append({"run": os.path.basename(os.path.normpath(r)), "attempted": len(rows), "reached": moved,
                        "visible": vis[i] if vis and i < len(vis) else None})
        f = os.path.join(r, "reach_accuracy.csv")
        if os.path.exists(f):
            acc += list(csv.DictReader(open(f)))
    moved = [x for x in visits if x["moved"] == "True"]

    def col(rows, k):
        return np.array([fnum(x.get(k)) for x in rows if fnum(x.get(k)) is not None], float)

    lines = [f"{len(args.runs)} runs, {len(visits)} attempted visits, {len(moved)} reached", ""]
    for p in per_run:
        lines.append(f"  {p['run']}: reached {p['reached']} of {p['visible'] if p['visible'] else '?'} visible "
                     f"({p['attempted']} attempted)")
    lines.append("")
    crit = []
    if vis:
        rate = 100.0 * sum(p["reached"] for p in per_run) / max(1, sum(p["visible"] or 0 for p in per_run))
        worst = min(100.0 * p["reached"] / p["visible"] for p in per_run if p["visible"])
        crit.append(("seedlings detected and reached in one run", ">= 90 %", f"{rate:.0f} % overall, worst run {worst:.0f} %",
                     worst >= 90))
    across = np.abs(col(acc, "across_mm"))
    if len(across):
        crit.append(("tip sideways (across stem) from grasp point", "<= 3 mm",
                     f"mean {across.mean():.2f}, P95 {np.percentile(across, 95):.2f}, max {across.max():.2f} mm "
                     f"({100 * np.mean(across <= 3):.0f} % within)", across.max() <= 3))
    tot = np.abs(col(acc, "total_across_mm"))
    if len(tot):
        crit.append(("  same, vs your own grasp point (incl. detection)", "<= 3 mm",
                     f"mean {tot.mean():.2f}, P95 {np.percentile(tot, 95):.2f}, max {tot.max():.2f} mm", tot.max() <= 3))
    ang = np.abs(col(acc, "angle_err_deg"))
    if len(ang):
        crit.append(("gripper angle to the stem's cross direction", "<= 10 deg",
                     f"mean {ang.mean():.1f}, max {ang.max():.1f} deg", ang.max() <= 10))
    if not len(across):
        crit.append(("tip sideways (across stem) from grasp point", "<= 3 mm",
                     "not measured (no pointer; run measure_reach.py)", None))
        crit.append(("gripper angle to the stem's cross direction", "<= 10 deg", "not measured", None))
    if args.collisions is not None:
        crit.append(("collisions of tool or wrist camera", "0", str(args.collisions), args.collisions == 0))
    pm = col(moved, "plan_ms")
    if len(pm):
        crit.append(("path planning time per target", "< 1 s", f"median {np.median(pm):.0f} ms, max {pm.max():.0f} ms",
                     pm.max() < 1000))
    cy = col(moved, "cycle_s")
    if len(cy):
        crit.append(("full reach cycle", "<= 15 s", f"mean {cy.mean():.1f} s, max {cy.max():.1f} s", cy.max() <= 15))
    lines.append(f"{'criterion':50s}{'target':>10s}   {'achieved':55s} result")
    for c in crit:
        lines.append(f"{c[0]:50s}{c[1]:>10s}   {c[2]:55s} {'-' if c[3] is None else ('PASS' if c[3] else 'not met')}")
    lines.append("")
    # kinematics and planning details
    for k, lab, u in (("fk_now_vs_ctrl_mm", "our FK vs controller at the look pose", "mm"),
                      ("fk_vs_ctrl_mm", "our IK solutions through the controller's FK", "mm"),
                      ("ik_vs_ctrl_deg", "our IK vs controller IK (max joint diff)", "deg"),
                      ("ik_ms", "own IK time per path", "ms"), ("joint_dev_mm", "joint motion off the planned line", "mm"),
                      ("joint_err_deg", "commanded vs reached joints", "deg"),
                      ("reach_vs_ownfk_mm", "reached pose vs our FK of the command", "mm"),
                      ("reach_error_mm", "robot-reported reach error", "mm"),
                      ("path_min_clear_mm", "planned min clearance", "mm"),
                      ("path_len_mm", "planned path length", "mm"), ("kf_sigma_mm", "Kalman sigma at the visit", "mm"),
                      ("to_stem_s", "look pose -> pre-grasp", "s")):
        v = col(moved, k)
        if len(v):
            lines.append(f"{lab:48s} median {np.median(v):8.2f}  max {v.max():8.2f} {u}   (n={len(v)})")
    lf = [x for x in moved if x.get("line_free") in ("True", "False")]
    if lf:
        lines.append(f"straight line would have collided on {sum(x['line_free'] == 'False' for x in lf)} of {len(lf)} reached visits")
    sk = [x for x in visits if x["moved"] == "skipped"]
    if sk:
        lines.append(f"skipped for safety: {len(sk)} (e.g. {sk[0].get('plan_why') or sk[0].get('ik_fail') or ''})")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(args.out, "results_summary.txt"), "w").write(txt + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
    ax = axs[0]
    if len(cy):
        ax.bar(np.arange(len(cy)), cy, color="#1f77b4")
        ax.axhline(15, color="r", ls="--", label="target 15 s")
        ax.set_xlabel("visit")
        ax.set_ylabel("cycle time (s)")
        ax.set_title("reach cycle per visit")
        ax.legend()
    ax = axs[1]
    if len(pm):
        ax.bar(np.arange(len(pm)), pm, color="#2ca02c")
        ax.axhline(1000, color="r", ls="--", label="target 1 s")
        ax.set_yscale("log")
        ax.set_xlabel("visit")
        ax.set_ylabel("planning time (ms)")
        ax.set_title("planning time per target")
        ax.legend()
    ax = axs[2]
    if len(acc):
        a = col(acc, "across_mm")
        b = col(acc, "along_mm")
        ax.scatter(b, a, color="#d62728", zorder=3, label="pen mark vs aimed point")
        t = col(acc, "total_across_mm")
        if len(t):
            tb = np.array([fnum(x.get("total_err_mm")) for x in acc if fnum(x.get("total_across_mm")) is not None])
            ax.scatter(np.sqrt(np.maximum(tb ** 2 - t ** 2, 0)), t, marker="x", color="k", label="vs your grasp point")
        ax.axhspan(-3, 3, color="g", alpha=0.12, label="+-3 mm target")
        ax.set_xlabel("along the stem (mm)")
        ax.set_ylabel("across the stem (mm)")
        ax.set_title("where the tool really went (pen marks)")
        ax.legend(fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
    else:
        # no pointer measurements: show the planned clearance per visit instead
        cl = col(moved, "path_min_clear_mm")
        if len(cl):
            ax.bar(range(len(cl)), cl, color="#ff7f0e")
            ax.axhline(5, color="r", ls="--", label="required margin 5 mm")
            ax.set_xlabel("visit")
            ax.set_ylabel("closest approach of tool/camera/wrist (mm)")
            ax.set_title("planned clearance per visit")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "tip accuracy not measured\n(no pointer)", ha="center", va="center", transform=ax.transAxes)
    ax = axs[3]
    for k, lab, c in (("fk_vs_ctrl_mm", "IK solution: our FK vs controller FK (mm)", "#9467bd"),
                      ("reach_vs_ownfk_mm", "reached vs our FK (mm)", "#8c564b"),
                      ("reach_error_mm", "robot-reported reach error (mm)", "#7f7f7f")):
        v = col(moved, k)
        if len(v):
            ax.plot(np.arange(len(v)), v, "o-", color=c, label=lab, ms=4)
    ax.set_xlabel("visit")
    ax.set_title("own kinematics vs the xArm controller")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "results.png"), dpi=110)
    print(f"\nwrote {args.out}/results.png and results_summary.txt")


if __name__ == "__main__":
    main()
