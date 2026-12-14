#!/usr/bin/env python3
"""
plan_rrt.py  -  collision-free path for the tool + wrist camera, from the look pose to the pre-grasp pose
(ME 556 ch. 2: RRT*, A*; ch. 12.3: point clouds)

What it plans: the flange pose c = (x, y, z, yaw) with the tool pointing straight down (roll 180, pitch 0).
Obstacles: a HEIGHT MAP built from the ZED point cloud (robot base frame, 2 mm cells, highest point per
cell). Robot body: spheres on the mount plate (D80.6 x 10), the off-axis ZED X Mini (from the hand-eye
calibration, so the camera swings around the tool axis when the wrist turns), an optional pointer and
the wrist. A pose is free when every sphere is >= --margin above the highest point under it.

Planners (same scene, same collision check, so they can be compared):
    line   the old way: straight line look pose -> above the stem -> down (what set_position does)
    astar  A* on a 10 mm 3D grid (26 neighbours), yaw blended from start to goal (checked at 5 yaws)
    rrt    RRT* in (x, y, z, yaw): goal bias, rewiring, then shortcut smoothing
Every path ends with the same straight vertical descent to the pre-grasp pose (fingers across the stem).

    python3 plan_rrt.py --sim                     # simulated table + seedlings + an 8 cm box -> plan_sim.png
    python3 plan_rrt.py --sim --trials 50         # E3 in simulation: table of success / time / length
    python3 plan_rrt.py --replay mimic_runs/<run> # re-plan the scenes saved by mimic_pick (--planner) + plots
"""
import argparse
import glob
import heapq
import json
import math
import os
import time

import numpy as np
import cv2

import xarm_kin as kin

YAW_W = 1.2            # mm per degree of wrist yaw in the distance metric (camera sits ~73 mm off axis)


# ================================================================ robot body model (flange frame, mm)
def body_spheres(T_flange_cam, tip_mm=0.0, plate_r=40.3, plate_t=10.0):
    """Spheres (centre xyz in the flange frame, radius, part name) covering tool, camera and wrist.
    Flange frame: z out of the flange face (= down when roll is 180)."""
    S = []
    # mount plate D80.6 x 10 below the flange face
    S.append(([0, 0, plate_t / 2], plate_t / 2 + 1, "plate"))
    for k in range(10):
        a = 2 * math.pi * k / 10
        rr = plate_r - plate_t / 2
        S.append(([rr * math.cos(a), rr * math.sin(a), plate_t / 2], plate_t / 2 + 1, "plate"))
    for k in range(6):
        a = 2 * math.pi * k / 6
        S.append(([20 * math.cos(a), 20 * math.sin(a), plate_t / 2], plate_t / 2 + 1, "plate"))
    # ZED X Mini (94 x 32 x 37 mm, left lens at the camera origin, right lens +50 mm along camera x,
    # body behind the glass = -z in the camera frame)
    X = np.asarray(T_flange_cam)
    for cx in np.linspace(-6, 56, 6):
        p = X @ np.array([cx, 0.0, -16.0, 1.0])
        S.append((p[:3].tolist(), 20.0, "camera"))
    # bracket arm between plate and camera
    p0 = X @ np.array([25.0, 0.0, -40.0, 1.0])
    for f in (0.35, 0.7):
        S.append(([p0[0] * f, p0[1] * f, max(p0[2] * f, 5.0)], 9.0, "camera"))
    # pointer (stand-in end effector) along the tool axis
    if tip_mm > 0:
        for z in np.arange(plate_t + 4, tip_mm - 4 + 0.1, 6.0):
            S.append(([0, 0, float(z)], 4.0, "pointer"))
        S.append(([0, 0, float(tip_mm - 4)], 4.0, "pointer"))
    # wrist above the flange face
    S.append(([0, 0, -48.0], 44.0, "wrist"))
    c = np.array([s[0] for s in S], float)
    r = np.array([s[1] for s in S], float)
    names = [s[2] for s in S]
    return c, r, names


def flange_R(yaw_deg):
    """R = Rz(yaw) Ry(0) Rx(180): tool pointing down."""
    y = np.radians(yaw_deg)
    c, s = np.cos(y), np.sin(y)
    # Rz(y) @ diag(1, -1, -1)
    R = np.zeros(np.shape(y) + (3, 3))
    R[..., 0, 0] = c
    R[..., 0, 1] = s
    R[..., 1, 0] = s
    R[..., 1, 1] = -c
    R[..., 2, 2] = -1
    return R


def cfg_to_pose(c):
    return [float(c[0]), float(c[1]), float(c[2]), 180.0, 0.0, float(c[3])]


def pose_to_cfg(p):
    return np.array([p[0], p[1], p[2], p[5]], float)


# ================================================================ scene (height map)
class Scene:
    def __init__(self, cloud, bounds, res=2.0, table_z=None, unknown="tall", cam_min_mm=150.0,
                 cam_z=None, unknown_h=40.0, min_hole_mm2=900.0):
        """cloud: (N, 3) points in the robot base frame (mm). bounds: (x0, x1, y0, y1)."""
        self.res = res
        self.x0, self.x1, self.y0, self.y1 = bounds
        nx = int(math.ceil((self.x1 - self.x0) / res))
        ny = int(math.ceil((self.y1 - self.y0) / res))
        cloud = np.asarray(cloud, float)
        cloud = cloud[np.isfinite(cloud).all(axis=1)]
        self.table_z = float(np.percentile(cloud[:, 2], 20)) if table_z is None else float(table_z)
        H = np.full((ny, nx), -np.inf, np.float32)
        ix = ((cloud[:, 0] - self.x0) / res).astype(int)
        iy = ((cloud[:, 1] - self.y0) / res).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        np.maximum.at(H, (iy[ok], ix[ok]), cloud[ok, 2].astype(np.float32))
        known = np.isfinite(H)
        # flying pixels: a cell much higher than the median of its 5x5 neighbourhood, with few points, is noise
        Hk = np.where(known, H, self.table_z).astype(np.float32)
        med = cv2.medianBlur(Hk, 5)
        spike = known & (Hk - med > 25.0)
        cnt = np.zeros_like(H, np.int32)
        np.add.at(cnt, (iy[ok], ix[ok]), 1)
        spike &= cnt < 3
        H[spike] = med[spike]
        # small depth holes (needle edges): fill with the highest neighbour, a few times
        k5 = np.ones((5, 5), np.uint8)
        for _ in range(3):
            known = np.isfinite(H)
            if known.all():
                break
            Hd = cv2.dilate(np.where(known, H, -1e6).astype(np.float32), k5)
            fill = ~known & (Hd > -1e5)
            H[fill] = Hd[fill]
        known = np.isfinite(H)
        # what is still unknown: outside the view, or closer than the camera's minimum range
        # outside the camera view: assumed table + unknown_h (as mimic_pick does for the camera footprint).
        # holes INSIDE the view (no depth although the camera looked there): with unknown="tall" something
        # may be closer than the camera's minimum range, so assume it is that tall.
        h_out = self.table_z + unknown_h
        Hf = np.where(known, H, h_out).astype(np.float32)
        if unknown == "tall" and cam_z is not None and known.any() and not known.all():
            pts = np.argwhere(known)[:, ::-1].astype(np.int32)
            hull = cv2.convexHull(pts)
            inside = np.zeros(H.shape, np.uint8)
            cv2.fillConvexPoly(inside, hull, 1)
            inside = cv2.erode(inside, np.ones((7, 7), np.uint8))           # ignore the ragged view border
            hole = ((~known) & (inside > 0)).astype(np.uint8)
            n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
            big = np.zeros(H.shape, bool)
            for i in range(1, n_lab):
                if stats[i, cv2.CC_STAT_AREA] * res * res >= min_hole_mm2:       # e.g. a box top too close to see
                    big |= lab == i
            Hf[big] = max(cam_z - cam_min_mm, h_out)
            self.hole_cells = int(big.sum())
        else:
            self.hole_cells = 0
        self.unknown_cells = int((~known).sum())
        self.H = Hf
        self.h_unknown = float(h_out)
        self._dil = {}

    # --- edits
    def add_box(self, cx, cy, sx, sy, top_z):
        ix0, ix1 = self._ix(cx - sx / 2), self._ix(cx + sx / 2)
        iy0, iy1 = self._iy(cy - sy / 2), self._iy(cy + sy / 2)
        self.H[max(iy0, 0):iy1 + 1, max(ix0, 0):ix1 + 1] = np.maximum(
            self.H[max(iy0, 0):iy1 + 1, max(ix0, 0):ix1 + 1], top_z)
        self._dil = {}

    def clamp_disc(self, xy, r, z):
        """The target itself: inside r of the grasp point nothing is higher than the stem top z."""
        yy, xx = np.mgrid[0:self.H.shape[0], 0:self.H.shape[1]]
        d = np.hypot(self.x0 + (xx + 0.5) * self.res - xy[0], self.y0 + (yy + 0.5) * self.res - xy[1])
        m = d <= r
        self.H[m] = np.minimum(self.H[m], z)
        self._dil = {}

    def _ix(self, x):
        return int(math.floor((x - self.x0) / self.res))

    def _iy(self, y):
        return int(math.floor((y - self.y0) / self.res))

    def dilated(self, r):
        """Highest point within a disc of radius r around every cell."""
        key = round(r, 1)
        if key not in self._dil:
            k = int(math.ceil(r / self.res))
            yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
            ker = ((xx ** 2 + yy ** 2) * self.res ** 2 <= (r + self.res * 0.71) ** 2).astype(np.uint8)
            self._dil[key] = cv2.dilate(self.H, ker, borderType=cv2.BORDER_CONSTANT, borderValue=self.h_unknown)
        return self._dil[key]

    def height_at(self, x, y, r=0.0):
        Hr = self.dilated(r) if r > 0 else self.H
        ix = np.floor((np.asarray(x) - self.x0) / self.res).astype(int)
        iy = np.floor((np.asarray(y) - self.y0) / self.res).astype(int)
        inside = (ix >= 0) & (ix < Hr.shape[1]) & (iy >= 0) & (iy < Hr.shape[0])
        out = np.full(np.shape(ix), self.h_unknown, np.float32)
        out[inside] = Hr[iy[inside], ix[inside]]
        return out


class Checker:
    """Clearance of the robot body over the height map for many flange configs at once."""

    def __init__(self, scene, spheres, margin=5.0, r_min=185.0):
        self.scene = scene
        self.r_min = r_min
        self.c, self.r, self.names = spheres
        self.margin = margin
        self.groups = {}
        for i, r in enumerate(self.r):
            self.groups.setdefault(float(r), []).append(i)
        self.n_checks = 0

    def clearance(self, cfgs, per_part=False):
        cfgs = np.atleast_2d(np.asarray(cfgs, float))
        self.n_checks += len(cfgs)
        R = flange_R(cfgs[:, 3])                                      # (M, 3, 3)
        P = cfgs[:, None, :3] + np.einsum("mij,sj->msi", R, self.c)   # (M, S, 3)
        clr = np.empty(P.shape[:2], np.float32)
        for r, idx in self.groups.items():
            h = self.scene.height_at(P[:, idx, 0], P[:, idx, 1], r)
            clr[:, idx] = P[:, idx, 2] - r - h
        if per_part:
            return clr
        return clr.min(axis=1)

    def worst_part(self, cfg):
        clr = self.clearance(cfg, per_part=True)[0]
        i = int(np.argmin(clr))
        return self.names[i], float(clr[i])

    def free(self, cfgs):
        cfgs = np.atleast_2d(np.asarray(cfgs, float))
        reach = np.hypot(cfgs[:, 0], cfgs[:, 1]) >= self.r_min      # too close to the base: elbow (J3) limit
        return (self.clearance(cfgs) >= self.margin) & reach

    def edge_samples(self, a, b, step=4.0):
        d = np.linalg.norm(b[:3] - a[:3]) + abs(b[3] - a[3]) * math.pi / 180 * 110.0   # spheres up to ~110 mm off axis
        n = max(2, int(math.ceil(d / step)) + 1)
        t = np.linspace(0, 1, n)[:, None]
        return a[None, :] * (1 - t) + b[None, :] * t

    def edge_free(self, a, b):
        return bool(self.free(self.edge_samples(a, b)).all())

    def path_clearance(self, path, step=2.0):
        pts, s = [], []
        acc = 0.0
        for a, b in zip(path[:-1], path[1:]):
            e = self.edge_samples(a, b, step)
            seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e[:, :3], axis=0), axis=1))] + acc
            pts.append(e)
            s.append(seg)
            acc = seg[-1]
        pts = np.vstack(pts)
        return np.concatenate(s), self.clearance(pts), pts


def dist(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    return float(np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + (YAW_W * d[3]) ** 2))


def path_length(path):
    return float(sum(np.linalg.norm(np.asarray(b[:3]) - np.asarray(a[:3])) for a, b in zip(path[:-1], path[1:])))


# ================================================================ planners
def plan_line(chk, start, approach, goal):
    path = [start, approach, goal]
    ok = chk.edge_free(start, approach) and chk.edge_free(approach, goal)
    return {"name": "line", "ok": ok, "path": path, "time_s": 0.0, "iters": 0}


def shortcut(chk, path, rng, tries=60):
    path = [np.asarray(p, float) for p in path]
    for _ in range(tries):
        if len(path) <= 2:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        if chk.edge_free(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path


def plan_rrt_star(chk, start, goal, bounds, time_budget=0.8, max_iter=4000, step=40.0, goal_bias=0.12,
                  seed=0, refine_s=0.25):
    """RRT* in (x, y, z, yaw). bounds = [(lo, hi)] * 4. Returns a dict with path (or None)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    res = {"name": "rrt", "ok": False, "path": None, "iters": 0, "nodes": 1, "direct": False, "tree": []}
    if not chk.free(start)[0]:
        res["why"] = "start in collision"
        res["time_s"] = time.perf_counter() - t0
        return res
    if not chk.free(goal)[0]:
        res["why"] = "goal in collision"
        res["time_s"] = time.perf_counter() - t0
        return res
    if chk.edge_free(start, goal):                        # visible goal: the straight segment is optimal
        res.update(ok=True, path=[start, goal], direct=True, time_s=time.perf_counter() - t0,
                   t_first_s=time.perf_counter() - t0, cost=dist(start, goal))
        return res
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    W = np.array([1, 1, 1, YAW_W])
    nodes = np.zeros((max_iter + 2, 4))
    parent = np.full(max_iter + 2, -1, int)
    cost = np.zeros(max_iter + 2)
    nodes[0] = start
    n = 1
    best_goal, best_cost, t_first = -1, math.inf, None
    it = 0
    for it in range(max_iter):
        el = time.perf_counter() - t0
        if el > time_budget or (t_first is not None and el - t_first > refine_s):
            break
        x = goal if rng.random() < goal_bias else lo + rng.random(4) * (hi - lo)
        dd = np.sqrt((((nodes[:n] - x) * W) ** 2).sum(axis=1))
        i_near = int(np.argmin(dd))
        d = dd[i_near]
        if d < 1e-6:
            continue
        new = nodes[i_near] + (x - nodes[i_near]) * min(1.0, step / d)
        if not chk.free(new)[0]:
            continue
        rad = min(3.0 * step, 160.0 * (math.log(n + 1) / (n + 1)) ** 0.25)
        dn = np.sqrt((((nodes[:n] - new) * W) ** 2).sum(axis=1))
        near = np.where(dn <= max(rad, step * 1.01))[0]
        # choose the cheapest valid parent
        order = near[np.argsort(cost[near] + dn[near])]
        par = -1
        for j in order:
            if chk.edge_free(nodes[j], new):
                par = j
                break
        if par < 0:
            continue
        nodes[n] = new
        parent[n] = par
        cost[n] = cost[par] + dn[par]
        k = n
        n += 1
        # rewire
        for j in near:
            if j == par:
                continue
            c_new = cost[k] + dn[j]
            if c_new + 1e-9 < cost[j] and chk.edge_free(new, nodes[j]):
                parent[j] = k
                delta = c_new - cost[j]
                # push the improvement to the subtree
                stack = [j]
                while stack:
                    q = stack.pop()
                    cost[q] += delta
                    stack.extend(np.where(parent[:n] == q)[0].tolist())
        # try the goal
        dg = dist(new, goal)
        if dg <= 2.5 * step and cost[k] + dg < best_cost and chk.edge_free(new, goal):
            best_goal, best_cost = k, cost[k] + dg
            if t_first is None:
                t_first = time.perf_counter() - t0
    res["iters"] = it + 1
    res["nodes"] = n
    res["tree"] = [(nodes[parent[i]].copy(), nodes[i].copy()) for i in range(1, n)]
    res["time_s"] = time.perf_counter() - t0
    if best_goal < 0:
        res["why"] = "no path within the time budget"
        return res
    path = [goal]
    k = best_goal
    while k >= 0:
        path.append(nodes[k].copy())
        k = parent[k]
    path = path[::-1]
    res["raw_path"] = [p.copy() for p in path]
    res["raw_len"] = path_length(path)
    path = shortcut(chk, path, rng)
    res.update(ok=True, path=path, cost=best_cost, t_first_s=t_first, time_s=time.perf_counter() - t0)
    return res


def plan_astar(chk, start, goal, bounds, res_mm=10.0, n_yaw=5):
    """A* on a 3D grid; the yaw goes from start to goal in proportion to the distance travelled, and a
    cell is free only if it is free at n_yaw wrist angles between the two (conservative)."""
    t0 = time.perf_counter()
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    out = {"name": "astar", "ok": False, "path": None, "iters": 0}
    xs = np.arange(bounds[0][0], bounds[0][1] + 1e-6, res_mm)
    ys = np.arange(bounds[1][0], bounds[1][1] + 1e-6, res_mm)
    zs = np.arange(bounds[2][0], bounds[2][1] + 1e-6, res_mm)
    G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    yaws = np.linspace(start[3], goal[3], n_yaw)
    free = np.ones(len(G), bool)
    for yw in yaws:
        cf = np.c_[G, np.full(len(G), yw)]
        free &= chk.free(cf)
    free = free.reshape(len(xs), len(ys), len(zs))
    out["grid_cells"] = int(free.size)
    out["free_frac"] = float(free.mean())

    def idx(p):
        return (int(round((p[0] - xs[0]) / res_mm)), int(round((p[1] - ys[0]) / res_mm)), int(round((p[2] - zs[0]) / res_mm)))

    def ok(c):
        return 0 <= c[0] < len(xs) and 0 <= c[1] < len(ys) and 0 <= c[2] < len(zs) and free[c]

    s, g = idx(start), idx(goal)
    if not ok(s) or not ok(g):
        # nearest free cells to start / goal
        fi = np.argwhere(free)
        if len(fi) == 0:
            out["why"] = "no free cell"
            out["time_s"] = time.perf_counter() - t0
            return out
        if not ok(s):
            s = tuple(fi[np.argmin(((fi - np.array(s)) ** 2).sum(1))])
        if not ok(g):
            g = tuple(fi[np.argmin(((fi - np.array(g)) ** 2).sum(1))])
    nbr = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
    nlen = {d: math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) for d in nbr}
    gs = np.array(g, float)
    h = lambda c: math.sqrt((c[0] - gs[0]) ** 2 + (c[1] - gs[1]) ** 2 + (c[2] - gs[2]) ** 2)
    openq = [(h(s), 0.0, s)]
    came = {s: None}
    gcost = {s: 0.0}
    closed = set()
    expanded = 0
    while openq:
        f, gc, c = heapq.heappop(openq)
        if c in closed:
            continue
        closed.add(c)
        expanded += 1
        if c == g:
            break
        for d in nbr:
            nb = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
            if nb in closed or not ok(nb):
                continue
            ng = gc + nlen[d]
            if ng < gcost.get(nb, math.inf):
                gcost[nb] = ng
                came[nb] = c
                heapq.heappush(openq, (ng + h(nb), ng, nb))
    out["iters"] = expanded
    if g not in came or (g != s and came.get(g) is None):
        out["why"] = "no path on the grid"
        out["time_s"] = time.perf_counter() - t0
        return out
    cells = []
    c = g
    while c is not None:
        cells.append(c)
        c = came[c]
    cells = cells[::-1]
    pts = [np.array([xs[c[0]], ys[c[1]], zs[c[2]]]) for c in cells]
    # yaw blended by distance travelled
    dl = np.r_[0, np.cumsum([np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])])]
    frac = dl / dl[-1] if dl[-1] > 0 else np.zeros_like(dl)
    path = [start] + [np.r_[p, start[3] + f_ * (goal[3] - start[3])] for p, f_ in zip(pts, frac)] + [goal]
    # remove collinear grid steps, then shortcut with the exact check
    path = shortcut(chk, path, np.random.default_rng(0), tries=80)
    good = all(chk.edge_free(a, b) for a, b in zip(path[:-1], path[1:]))
    out.update(ok=good, path=path, time_s=time.perf_counter() - t0, raw_len=path_length(pts))
    if not good:
        out["why"] = "grid path not free with the exact check"
    return out


# ================================================================ one complete reach problem
def workspace_bounds(start, goal, scene, pad=120.0, z_top_pad=30.0, max_yaw_change=100.0, look_yaw=None):
    xs = [start[0], goal[0]]
    ys = [start[1], goal[1]]
    look_yaw = start[3] if look_yaw is None else look_yaw
    zlo = scene.table_z + 15.0
    return [(max(min(xs) - pad, scene.x0), min(max(xs) + pad, scene.x1)),
            (max(min(ys) - pad, scene.y0), min(max(ys) + pad, scene.y1)),
            (zlo, max(start[2], goal[2]) + z_top_pad),
            (look_yaw - max_yaw_change, look_yaw + max_yaw_change)]


def solve_reach(scene, spheres, start_pose, hover_pose, approach_mm=60.0, margin=5.0, planners=("line", "rrt", "astar"),
                rrt_time=0.8, seed=0, target_xy=None, target_z=None, target_r=12.0, lift_goal_mm=60.0,
                max_yaw_change=100.0):
    """Plan from start_pose (look pose) to hover_pose (pre-grasp) with each planner.
    The last part (approach -> hover) is always a straight vertical descent."""
    if target_xy is not None:
        # the seedling being reached is not an obstacle within target_r of the grasp point: how close the
        # tool comes to it is decided by the pre-grasp pose itself (plate gap / pointer gap in mimic_pick)
        scene.clamp_disc(target_xy, target_r, target_z)
    chk = Checker(scene, spheres, margin)
    start = pose_to_cfg(start_pose)
    goal = pose_to_cfg(hover_pose)
    lifted = 0.0
    while not chk.free(goal)[0] and lifted < lift_goal_mm:     # raise the pre-grasp pose until it is clear
        goal[2] += 2.0
        lifted += 2.0
    approach = goal.copy()
    approach[2] += approach_mm
    out = {"start": start, "goal": goal, "approach": approach, "goal_lifted_mm": lifted, "results": {},
           "goal_free": bool(chk.free(goal)[0]), "descent_free": chk.edge_free(approach, goal)}
    if not out["goal_free"]:
        part, c = chk.worst_part(goal)
        out["goal_block"] = f"{part} {c:.1f} mm"
    bounds = workspace_bounds(start, approach, scene, max_yaw_change=max_yaw_change, look_yaw=start[3])
    for name in planners:
        chk.n_checks = 0
        if name == "line":
            r = plan_line(chk, start, approach, goal)
        elif name == "rrt":
            r = plan_rrt_star(chk, start, approach, bounds, time_budget=rrt_time, seed=seed)
            if r["ok"]:
                r["path"] = list(r["path"]) + [goal]
                r["ok"] = out["descent_free"]
        elif name == "astar":
            r = plan_astar(chk, start, approach, bounds)
            if r["ok"]:
                r["path"] = list(r["path"]) + [goal]
                r["ok"] = out["descent_free"]
        else:
            continue
        r["checks"] = chk.n_checks
        if r.get("path") is not None:
            s, clr, _ = chk.path_clearance(r["path"])
            r["length_mm"] = path_length(r["path"])
            r["min_clear_mm"] = float(clr.min())
            r["clear_profile"] = (s, clr)
            r["waypoints"] = len(r["path"])
            if name == "line" and not r["ok"]:
                k = int(np.argmin(clr))
                _, _, pts = chk.path_clearance(r["path"])
                r["hit_part"] = chk.worst_part(pts[k])[0]
        out["results"][name] = r
    out["checker"] = chk
    return out


# ================================================================ Cartesian path -> joint path (own IK)
def to_joint_path(path_cfgs, q_start, max_dev_mm=1.5, chk=None, depth=0):
    """Joint angles for every waypoint with our IK (seeded by the previous one). The controller moves
    joints linearly between waypoints, so each segment is checked through FK: if the joint-space
    motion leaves the planned straight line by more than max_dev_mm (or comes too close to an
    obstacle) the segment is split. Returns (list of q, info)."""
    qs = [np.asarray(q_start, float)]
    T0 = kin.fk(qs[0])
    info = {"ik_ms": [], "max_dev_mm": 0.0, "splits": 0, "fail": None, "min_clear_mm": math.inf}
    # first waypoint should be where the arm is
    p0 = cfg_to_pose(path_cfgs[0])
    d0 = np.linalg.norm(T0[:3, 3] - np.array(p0[:3]))
    if d0 > 3.0:
        info["fail"] = f"start joints are {d0:.1f} mm from the path start (FK)"
        return None, info
    todo = [np.asarray(c, float) for c in path_cfgs[1:]]
    prev_c = np.asarray(path_cfgs[0], float)
    while todo:
        c = todo.pop(0)
        T_d = kin.pose_to_T(cfg_to_pose(c))
        q, ik_info = kin.ik(T_d, qs[-1])
        info["ik_ms"].append(ik_info["time_ms"])
        if q is None:
            info["fail"] = f"IK failed at {np.round(c, 1).tolist()}: {ik_info.get('why', '')} ({ik_info['pos_err_mm']:.1f} mm)"
            return None, info
        # joint-linear segment vs the straight Cartesian segment
        ts = np.linspace(0, 1, 9)[1:-1]
        dev = 0.0
        mids = []
        for t in ts:
            qt = qs[-1] * (1 - t) + q * t
            p = kin.fk(qt)[:3, 3]
            line = prev_c[:3] * (1 - t) + c[:3] * t
            dev = max(dev, float(np.linalg.norm(p - line)))
            yaw = math.degrees(math.atan2(kin.fk(qt)[1, 0], kin.fk(qt)[0, 0]))
            mids.append([p[0], p[1], p[2], yaw])
        if chk is not None:
            mids = np.array(mids)
            mids[:, 3] = prev_c[3] + (((mids[:, 3] - prev_c[3]) + 180) % 360 - 180)
            info["min_clear_mm"] = min(info["min_clear_mm"], float(chk.clearance(mids).min()))
        if dev > max_dev_mm and np.linalg.norm(c[:3] - prev_c[:3]) > 4.0 and info["splits"] < 200:
            info["splits"] += 1
            todo.insert(0, c)
            todo.insert(0, (prev_c + c) / 2)
            continue
        info["max_dev_mm"] = max(info["max_dev_mm"], dev)
        qs.append(q)
        prev_c = c
    info["ik_ms_total"] = float(sum(info["ik_ms"]))
    return qs, info


# ================================================================ drawing
def plot_problem(prob, scene, fname, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import mpl3d_fix
    mpl3d_fix.enable_3d()
    import matplotlib.pyplot as plt
    res = prob["results"]
    cols = {"line": "#d62728", "astar": "#2ca02c", "rrt": "#1f77b4"}
    labels = {"line": "straight line", "astar": "A* (grid)", "rrt": "RRT* (smoothed)"}
    fig = plt.figure(figsize=(15, 5.2))
    ax1 = fig.add_subplot(1, 3, 1)
    ext = [scene.x0, scene.x0 + scene.H.shape[1] * scene.res, scene.y0, scene.y0 + scene.H.shape[0] * scene.res]
    im = ax1.imshow(scene.H - scene.table_z, origin="lower", extent=ext, cmap="viridis", vmin=0,
                    vmax=max(20, float(np.percentile(scene.H - scene.table_z, 99.5))))
    plt.colorbar(im, ax=ax1, fraction=0.046, label="height above table (mm)")
    if "rrt" in res and res["rrt"].get("tree"):
        for a, b in res["rrt"]["tree"][:1500]:
            ax1.plot([a[0], b[0]], [a[1], b[1]], color="w", lw=0.3, alpha=0.35)
    chk = prob["checker"]
    for name, r in res.items():
        if r.get("path") is None:
            continue
        P = np.array(r["path"])
        ax1.plot(P[:, 0], P[:, 1], "-o", color=cols[name], ms=3, lw=2,
                 label=f"{labels[name]}{'' if r['ok'] else ' - COLLIDES'}")
    # camera footprint at start and goal
    for cfg, ls in ((prob["start"], ":"), (prob["goal"], "--")):
        R = flange_R(cfg[3])
        cam = cfg[:3] + R @ chk.c[[i for i, n in enumerate(chk.names) if n == "camera"]].T.T.mean(axis=0)
        ax1.add_patch(plt.Circle(cam[:2], 47, fill=False, color="w", ls=ls, lw=1.2))
    ax1.plot(*prob["goal"][:2], "*", color="orange", ms=14, label="pre-grasp")
    ax1.set_xlabel("robot X (mm)")
    ax1.set_ylabel("robot Y (mm)")
    ax1.set_title("top view: height map + paths (circles: camera)")
    ax1.legend(fontsize=7, loc="upper left")
    ax1.set_xlim(ext[0], ext[1])
    ax1.set_ylim(ext[2], ext[3])

    ax2 = fig.add_subplot(1, 3, 2)
    for name, r in res.items():
        if "clear_profile" not in r:
            continue
        s, c = r["clear_profile"]
        ax2.plot(s, c, color=cols[name], lw=2, label=f"{labels[name]}: min {c.min():.0f} mm")
    ax2.axhline(chk.margin, color="k", ls="--", lw=1, label=f"required margin {chk.margin:.0f} mm")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("distance along the path (mm)")
    ax2.set_ylabel("lowest clearance of tool / camera / wrist (mm)")
    ax2.set_title("clearance along each path (below 0 = collision)")
    ax2.legend(fontsize=7)
    ax2.set_ylim(min(-20, ax2.get_ylim()[0]), None)

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    step = max(1, int(8 / scene.res))
    Hs = scene.H[::step, ::step]
    xx = np.linspace(ext[0], ext[1], Hs.shape[1])
    yy = np.linspace(ext[2], ext[3], Hs.shape[0])
    X, Y = np.meshgrid(xx, yy)
    ax3.plot_surface(X, Y, Hs, cmap="viridis", alpha=0.55, linewidth=0, rstride=1, cstride=1)
    for name, r in res.items():
        if r.get("path") is None:
            continue
        P = np.array(r["path"])
        ax3.plot(P[:, 0], P[:, 1], P[:, 2], "-o", color=cols[name], ms=2, lw=2)
        # camera centre along the path
        s, c, pts = chk.path_clearance(r["path"], step=8.0)
        Rk = flange_R(pts[:, 3])
        camc = chk.c[[i for i, n in enumerate(chk.names) if n == "camera"]].mean(axis=0)
        cp = pts[:, :3] + np.einsum("mij,j->mi", Rk, camc)
        ax3.plot(cp[:, 0], cp[:, 1], cp[:, 2], ":", color=cols[name], lw=1.2)
    ax3.set_xlabel("X")
    ax3.set_ylabel("Y")
    ax3.set_zlabel("Z (mm)")
    ax3.set_title("3D: flange path (solid), camera path (dotted)")
    ax3.view_init(elev=22, azim=-60)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(fname, dpi=110)
    plt.close(fig)


# ================================================================ simulated scenes
def default_calib():
    """Hand-eye result from the real calibration (T_flange_cam), used for simulations."""
    X = np.eye(4)
    R = kin.rpy_to_R(0.0, 0.8, 0.0)
    # camera looks along the tool axis, 72.9 mm off axis (see handeye.json)
    X[:3, :3] = R
    X[:3, 3] = [-69.3, 22.3, 41.3]
    return X


def sim_scene(rng, n_seedlings=5, box=True, look=(300, 1.5, 358, 180, 0, 90), X=None, table_z=-6.7,
              box_h=150.0, res=2.0):
    """A table with lying seedlings (stem + needle clump + root ball) and optionally a box (8 cm) placed
    beside the chosen target, on the side the arm comes from."""
    X = default_calib() if X is None else X
    Tl = kin.pose_to_T(list(look)) @ X
    cam_c = Tl[:3, 3]
    bounds = (cam_c[0] - 230, cam_c[0] + 230, cam_c[1] - 160, cam_c[1] + 160)
    nx = int((bounds[1] - bounds[0]) / res)
    ny = int((bounds[3] - bounds[2]) / res)
    H = np.full((ny, nx), table_z, np.float32)
    seeds = []
    for k in range(n_seedlings):
        for _ in range(50):
            c = np.array([rng.uniform(bounds[0] + 70, bounds[1] - 70), rng.uniform(bounds[2] + 50, bounds[3] - 50)])
            if all(np.linalg.norm(c - s["c"]) > 70 for s in seeds):
                break
        a = rng.uniform(0, math.pi)
        d = np.array([math.cos(a), math.sin(a)])
        L = rng.uniform(110, 150)
        junction, root = c - d * L / 2, c + d * L / 2
        grasp = junction + d * L * 0.4
        stem_r, stem_h = 2.5, 5.0
        needle_r, needle_h = rng.uniform(16, 24), rng.uniform(20, 35)
        root_r, root_h = 9.0, 9.0
        yy, xx = np.mgrid[0:ny, 0:nx]
        P = np.stack([bounds[0] + (xx + 0.5) * res, bounds[2] + (yy + 0.5) * res], -1)
        v = P - junction
        t = np.clip((v @ d) / L, 0, 1)
        dst = np.linalg.norm(P - (junction + t[..., None] * d * L), axis=-1)
        H = np.maximum(H, np.where(dst < stem_r, table_z + stem_h, table_z))
        # needle clump beyond the junction
        nc = junction - d * needle_r * 0.8
        dn = np.linalg.norm(P - nc, axis=-1)
        H = np.maximum(H, np.where(dn < needle_r, table_z + needle_h * np.sqrt(np.clip(1 - (dn / needle_r) ** 2, 0, 1)), table_z))
        dr = np.linalg.norm(P - root, axis=-1)
        H = np.maximum(H, np.where(dr < root_r, table_z + root_h, table_z))
        seeds.append({"c": c, "grasp": np.r_[grasp, table_z + stem_h], "dir": d})
    # an obstacle (box, tray wall, mug) standing between the look pose and the target, on the side the arm
    # comes from, but clear of the plate, wrist and camera at the pre-grasp pose (else the seedling is unreachable)
    camc = (X @ np.array([25.0, 0, 0, 1]))[:3]
    order = rng.permutation(len(seeds))
    target, box_info = seeds[order[0]], None
    for ti in order:
        cand = seeds[ti]
        g2 = cand["grasp"][:2]
        L = np.linalg.norm(g2 - np.array(look[:2]))
        if L < 130 or np.linalg.norm(g2) < 215:
            continue
        target = cand
        if not box:
            break
        u = (np.array(look[:2]) - g2) / L
        nrm = np.array([-u[1], u[0]])
        for _ in range(200):
            bc = g2 + u * rng.uniform(95, min(160, L)) + nrm * rng.uniform(-30, 30)
            if np.linalg.norm(bc - g2) < 100:
                continue
            if all(np.linalg.norm(bc - (g2 + (flange_R(yw) @ camc)[:2])) > 105 for yw in np.arange(-10, 200, 10)):
                box_info = {"c": bc, "size": (50.0, 50.0), "top": table_z + box_h * rng.uniform(0.8, 1.0)}
                break
        if box_info is not None:
            break
    # points: one per cell + depth noise
    yy, xx = np.mgrid[0:ny, 0:nx]
    pts = np.c_[bounds[0] + (xx.ravel() + rng.random(xx.size)) * res,
                bounds[2] + (yy.ravel() + rng.random(xx.size)) * res,
                H.ravel() + rng.normal(0, 0.8, xx.size)]
    return {"cloud": pts, "bounds": bounds, "target": target, "seeds": seeds, "box": box_info, "table_z": table_z,
            "look": list(look), "X": X}


def hover_for(target, X, look, table_z, tip_mm=0.0, plate_gap=15.0, clear_mm=15.0, scene=None):
    """Same rule as mimic_pick.plan_pick: fingers across the stem, the wrist turned the least, flange as low
    as the plate gap and the camera clearance allow."""
    d = target["dir"]
    closing = np.array([-d[1], d[0]])
    phi = math.degrees(math.atan2(closing[1], closing[0]))
    g = target["grasp"]
    best = None
    for yaw in (phi, phi + 180):
        yaw = (yaw - look[5] + 180) % 360 - 180 + look[5]
        if abs(yaw - look[5]) > 100:
            continue
        cam = X[:3, 3]
        camc = (X @ np.array([25.0, 0, 0, 1.0]))[:3]
        cxy = g[:2] + (flange_R(yaw) @ camc)[:2]
        top = float(scene.height_at(np.array([cxy[0]]), np.array([cxy[1]]), 55.0)[0]) if scene else table_z
        z = max(g[2] + 10 + plate_gap, top + cam[2] + 3 + clear_mm)
        if tip_mm > 0:
            z = max(g[2] + 10 + tip_mm, top + cam[2] + 3 + clear_mm)
        if best is None or z < best[0] - 0.5:
            best = (z, yaw)
    return [float(g[0]), float(g[1]), best[0], 180.0, 0.0, best[1]]


def block_line(scene, spheres, look, hover, grasp, args, rng, max_top=150.0):
    """Put a 50 x 50 mm box where the straight-line move would hit it with the camera (worst case for
    the straight line), but where the start, the approach column and the pre-grasp pose stay free.
    Returns the box or None (e.g. when the straight line is almost vertical above the target: then any
    box under the line also covers the target, so no reach is possible at all)."""
    chk = Checker(scene, spheres, args.margin)
    start, goal = pose_to_cfg(look), pose_to_cfg(hover)
    appr = goal.copy()
    appr[2] += args.approach_mm
    pts = chk.edge_samples(start, appr, 4.0)
    cam_i = np.array([i for i, n in enumerate(chk.names) if n == "camera"])
    cands = []
    # 1) under the camera's middle, late on the line (works when the line comes down from far away)
    for f in rng.permutation(np.linspace(0.5, 0.97, 25)):
        p = pts[int(f * (len(pts) - 1))]
        cam = p[:3] + flange_R(p[3]) @ chk.c[cam_i].mean(axis=0)
        cands.append((cam[:2], min(cam[2] - 30.0, scene.table_z + max_top), 8.0))
    # 2) under the camera's lowest sphere anywhere on the line (flatter lines, e.g. from a side pose)
    fr = np.linspace(0.15, 0.95, 33)
    for f in fr[rng.permutation(len(fr))]:
        p = pts[int(f * (len(pts) - 1))]
        cs = p[:3] + (flange_R(p[3]) @ chk.c[cam_i].T).T            # camera spheres in the base frame
        low = cs[:, 2] - chk.r[cam_i]
        j = int(np.argmin(low))
        cands.append((cs[j, :2], min(low[j] + 15.0, scene.table_z + max_top), 6.0))   # 15 mm into its lower edge
    for cxy, top, sd in cands:
        if top < scene.table_z + 40:
            continue
        for _ in range(3):
            c = cxy + rng.normal(0, sd, 2)
            H0 = scene.H.copy()
            scene.add_box(c[0], c[1], 50, 50, top)
            line_hits = not chk.edge_free(start, appr)
            ok = (chk.free(goal)[0] and chk.free(appr)[0] and chk.edge_free(appr, goal) and chk.free(start)[0])
            if line_hits and ok:
                return {"c": c, "size": (50.0, 50.0), "top": top}
            scene.H = H0
            scene._dil = {}
    return None


def run_sim(args):
    rng = np.random.default_rng(args.seed)
    rows = []
    X = default_calib()
    sph = body_spheres(X, tip_mm=args.tip_mm)
    for k in range(args.trials):
        for attempt in range(30):              # block scenario: redraw until a blocking box fits
            sc = sim_scene(rng, box=(not args.no_box and args.scenario == "random"), box_h=args.box_h)
            scene = Scene(sc["cloud"], sc["bounds"], table_z=sc["table_z"], unknown="low")
            if sc["box"] is not None:
                b = sc["box"]
                scene.add_box(b["c"][0], b["c"][1], b["size"][0], b["size"][1], b["top"])
            hover = hover_for(sc["target"], X, sc["look"], sc["table_z"], tip_mm=args.tip_mm, scene=scene)
            if args.scenario == "block" and not args.no_box:
                sc["box"] = block_line(scene, sph, sc["look"], hover, sc["target"]["grasp"], args, rng,
                                       max_top=args.box_h)
                if sc["box"] is None:
                    continue
            break
        prob = solve_reach(scene, sph, sc["look"], hover, approach_mm=args.approach_mm, margin=args.margin,
                           rrt_time=args.rrt_time, seed=k, target_xy=sc["target"]["grasp"][:2],
                           target_z=sc["table_z"])
        row = {"trial": k, "goal_free": prob["goal_free"], "goal_lifted_mm": prob["goal_lifted_mm"],
               "box_h": (sc["box"]["top"] - sc["table_z"]) if sc["box"] else 0.0}
        for name, r in prob["results"].items():
            row[f"{name}_ok"] = r["ok"]
            row[f"{name}_ms"] = 1000 * r.get("time_s", 0)
            row[f"{name}_len"] = r.get("length_mm", float("nan"))
            row[f"{name}_clear"] = r.get("min_clear_mm", float("nan"))
        if prob["results"]["rrt"]["ok"]:
            qs, ji = to_joint_path(prob["results"]["rrt"]["path"],
                                   kin.ik(kin.pose_to_T(sc["look"]), np.array([0.3, -34.9, -29.9, 0, 64.8, -89.7]))[0],
                                   chk=prob["checker"])
            row["joint_ok"] = qs is not None
            row["joint_fail"] = ji["fail"] or ""
            row["joint_dev_mm"] = ji["max_dev_mm"]
            row["joint_clear"] = ji["min_clear_mm"]
            row["ik_ms"] = ji.get("ik_ms_total", float("nan"))
            row["n_joint_wp"] = len(qs) if qs is not None else 0
        rows.append(row)
        if k < args.plots:
            fn = "plan_sim.png" if args.trials == 1 else f"plan_sim_{k:02d}.png"
            plot_problem(prob, scene, fn, title=f"simulated scene {k}: " + (f"box {sc['box']['top'] - sc['table_z']:.0f} mm tall" if sc['box'] else "no box"))
            print(f"  wrote {fn}")
    return rows


def summarize(rows, fname=None):
    import csv
    n = len(rows)
    lines = [f"{n} scenes"]
    for name, lab in (("line", "straight line"), ("astar", "A* grid"), ("rrt", "RRT*")):
        ok = [r for r in rows if r.get(f"{name}_ok")]
        ms = [r[f"{name}_ms"] for r in rows if f"{name}_ms" in r]
        ln = [r[f"{name}_len"] for r in (rows if name == "line" else ok) if np.isfinite(r.get(f"{name}_len", np.nan))]
        cl = [r[f"{name}_clear"] for r in rows if np.isfinite(r.get(f"{name}_clear", np.nan))]
        lines.append(f"  {lab:14s} collision-free {len(ok):3d}/{n}  time median {np.median(ms):7.1f} ms  "
                     f"max {np.max(ms):7.1f} ms   length {np.mean(ln) if ln else float('nan'):6.0f} mm   "
                     f"min clearance median {np.median(cl) if cl else float('nan'):5.1f} mm")
    jj = [r for r in rows if "joint_ok" in r]
    if jj:
        lines.append(f"  own IK on the RRT* paths: {sum(r['joint_ok'] for r in jj)}/{len(jj)} converted, "
                     f"joint-motion deviation max {max(r['joint_dev_mm'] for r in jj):.2f} mm, "
                     f"IK time median {np.nanmedian([r.get('ik_ms', np.nan) for r in jj]):.0f} ms per path")
    txt = "\n".join(lines)
    print(txt)
    if fname:
        keys = sorted({k for r in rows for k in r})
        with open(fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        with open(os.path.splitext(fname)[0] + "_summary.txt", "w") as f:
            f.write(txt + "\n")
    return txt


# ================================================================ replay scenes saved by mimic_pick
def save_problem_npz(fname, cloud, start_pose, hover_pose, grasp, X, table_z, args_dict):
    np.savez_compressed(fname, cloud=np.asarray(cloud, np.float32), start=np.asarray(start_pose),
                        hover=np.asarray(hover_pose), grasp=np.asarray(grasp), X=np.asarray(X),
                        table_z=float(table_z), args=json.dumps(args_dict))


def make_scene_from_cloud(cloud, start_pose, hover_pose, table_z, X, pad=200.0, unknown="tall", look_pose=None):
    """look_pose = where the cloud was taken from (default: the start pose)."""
    xs = [start_pose[0], hover_pose[0]]
    ys = [start_pose[1], hover_pose[1]]
    bounds = (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)
    cam_z = (kin.pose_to_T(list(look_pose if look_pose is not None else start_pose)) @ X)[2, 3]
    return Scene(cloud, bounds, table_z=table_z, unknown=unknown, cam_z=cam_z)


def replay(folder, args):
    files = sorted(glob.glob(os.path.join(folder, "*_scene.npz")))
    if not files:
        print(f"no *_scene.npz in {folder} (run mimic_pick.py with --planner rrt or --save-scenes)")
        return
    rows = []
    for k, fn in enumerate(files):
        d = np.load(fn)
        X = d["X"]
        a = json.loads(str(d["args"]))
        start = [float(v) for v in d["start"]]
        if args.start:                      # reach from a side pose (e.g. a drop-off tray) instead
            start[:3] = list(args.start)
        hover = [float(v) for v in d["hover"]]
        hover[5] = start[5] + ((hover[5] - start[5] + 180.0) % 360.0 - 180.0)
        scene = make_scene_from_cloud(d["cloud"], start, hover, float(d["table_z"]), X,
                                      look_pose=a.get("look_pose", [float(v) for v in d["start"]]))
        for b in (a.get("virtual_box") or []):          # boxes used in the live run
            if not args.box and not args.block:
                scene.add_box(b[0], b[1], 50, 50, scene.table_z + b[2])
        if args.box:
            bx, by, bh = args.box
            scene.add_box(bx, by, 50, 50, scene.table_z + bh)
        sph = body_spheres(X, tip_mm=a.get("tip_mm", 0.0))
        box = None
        if args.block:
            # E3 on real scenes: a virtual box where the straight line would hit the camera
            box = block_line(scene, sph, start, hover, d["grasp"], args,
                             np.random.default_rng(k), max_top=args.box_h)
            print(f"  {os.path.basename(fn)}: " + (f"virtual box {box['top'] - scene.table_z:.0f} mm tall at "
                                                   f"X {box['c'][0]:.0f} Y {box['c'][1]:.0f}" if box else
                                                   "no box position blocks the straight line"))
        prob = solve_reach(scene, sph, start, hover, approach_mm=a.get("approach_mm", 60.0),
                           margin=a.get("margin", 5.0), rrt_time=args.rrt_time, seed=k,
                           target_xy=d["grasp"][:2], target_z=float(d["table_z"]))
        row = {"scene": os.path.basename(fn), "box": "" if box is None else
               f"{box['c'][0]:.0f},{box['c'][1]:.0f},{box['top'] - scene.table_z:.0f}"}
        for name, r in prob["results"].items():
            row[f"{name}_ok"] = r["ok"]
            row[f"{name}_ms"] = 1000 * r.get("time_s", 0)
            row[f"{name}_len"] = r.get("length_mm", float("nan"))
            row[f"{name}_clear"] = r.get("min_clear_mm", float("nan"))
        rows.append(row)
        png = fn.replace("_scene.npz", "_plan_block.png" if args.block else "_plan.png")
        plot_problem(prob, scene, png, title=os.path.basename(fn))
        print(f"  {os.path.basename(fn)}: " + "  ".join(
            f"{n} {'ok' if r['ok'] else 'COLLIDES/FAIL'} {1000 * r.get('time_s', 0):.0f} ms"
            for n, r in prob["results"].items()) + f"  -> {os.path.basename(png)}")
    summarize(rows, os.path.join(folder, "planner_compare_block.csv" if args.block else "planner_compare.csv"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="simulated scenes")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--plots", type=int, default=3, help="how many scenes to draw")
    ap.add_argument("--no-box", action="store_true", help="simulation without an obstacle")
    ap.add_argument("--scenario", choices=["block", "random"], default="block",
                    help="block = obstacle put where the straight line would hit it; random = obstacle beside the way")
    ap.add_argument("--box-h", type=float, default=150.0, help="simulated obstacle: (max) height, mm")
    ap.add_argument("--replay", help="folder of a mimic_pick run with *_scene.npz files")
    ap.add_argument("--box", type=float, nargs=3, metavar=("X", "Y", "H"),
                    help="replay: add a virtual 50x50 mm box at robot X, Y, H mm tall")
    ap.add_argument("--block", action="store_true",
                    help="replay: put a virtual box where the straight line would hit the camera (E3 on real scenes)")
    ap.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="replay: plan from this side pose (same orientation as the look pose) instead of the look pose")
    ap.add_argument("--tip-mm", type=float, default=0.0)
    ap.add_argument("--approach-mm", type=float, default=60.0)
    ap.add_argument("--margin", type=float, default=5.0)
    ap.add_argument("--rrt-time", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=556)
    args = ap.parse_args()
    if args.replay:
        replay(args.replay, args)
        return
    if args.sim:
        rows = run_sim(args)
        summarize(rows, "plan_sim_results.csv" if args.trials > 1 else None)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
