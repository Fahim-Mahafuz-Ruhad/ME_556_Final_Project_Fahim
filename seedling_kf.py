#!/usr/bin/env python3
"""
seedling_kf.py  -  Kalman filter (where is each seedling's grasp point?) +
                   binary Bayes filter (is this track really a seedling?)

One Track per seedling, kept in the ROBOT BASE frame, so tracks stay valid when the arm moves the camera.

Kalman filter, per track
    state      x = [X, Y, Z]  (grasp point, mm)                 seedlings lie still -> constant-position model
    predict    x = x,          P = P + Q*dt,   Q = q^2 * I      (q mm per sqrt(s): allows slow drift)
    measure    z = grasp point from YOLO + ZED depth, turned into the base frame
               R = Rbc * diag(sxy^2, sxy^2, sz^2) * Rbc^T        (depth, the camera's z, is noisier than x/y)
    update     S = P + R,  K = P S^-1,  x = x + K (z - x),  P = (I - K) P (I - K)^T + K R K^T
    gating     a detection only belongs to a track if (z - x)^T S^-1 (z - x) < 11.34   (chi-square, 3 dof, 99 %)

Binary Bayes filter (log-odds) on "this track is a real seedling", per track
    detected while in view   l += log(Pd / Pfa)            (Pd = 0.60, Pfa = 0.05  ->  +2.48)
    missed while in view     l += log((1-Pd) / (1-Pfa))    (                        ->  -0.86)
    (Pd = 0.6 on purpose: a seedling the model finds only half the time still gains belief on average,
     while a one-off false detection is deleted after ~5 frames without a repeat)
    p = 1 / (1 + exp(-l))    confirmed when p >= 0.95, deleted when p < 0.05; starts at p0 = 0.2

Stem direction (for the gripper yaw) is averaged as a doubled angle, because a stem at a and a+180 deg is the same.
"""
import math

import numpy as np


def logit(p):
    return math.log(p / (1.0 - p))


class Track:
    _next_id = 1

    def __init__(self, z, R, stem_xy, conf, px, t, l0):
        self.id = Track._next_id
        Track._next_id += 1
        self.x = np.asarray(z, float).copy()
        self.P = np.asarray(R, float).copy()
        self.l = l0
        self.t = t
        self.t_first = t
        self.hits = 0
        self.misses = 0
        self.d2 = np.zeros(2)
        self.conf = conf
        self.px = np.asarray(px, float)
        self.visited = False
        self.last_z = None
        self.last_nis = None
        self._add_dir(stem_xy)

    @property
    def p_exist(self):
        return 1.0 / (1.0 + math.exp(-self.l))

    @property
    def sigma(self):
        """Largest standard deviation of the position estimate, mm."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.P))))

    def _add_dir(self, stem_xy, w=0.3):
        if stem_xy is None:
            return
        a = math.atan2(stem_xy[1], stem_xy[0])
        v = np.array([math.cos(2 * a), math.sin(2 * a)])
        self.d2 = v if not self.d2.any() else (1 - w) * self.d2 + w * v

    def stem_dir(self):
        a = 0.5 * math.atan2(self.d2[1], self.d2[0])
        return np.array([math.cos(a), math.sin(a), 0.0])


class SeedlingTracker:
    def __init__(self, q=0.3, sig_xy=1.0, sig_z=2.5, gate=11.34, p_d=0.60, p_fa=0.05, p0=0.20,
                 p_confirm=0.95, p_delete=0.05):
        self.q2 = q * q
        self.sig_xy, self.sig_z = sig_xy, sig_z
        self.gate = gate
        self.l_hit = math.log(p_d / p_fa)
        self.l_miss = math.log((1 - p_d) / (1 - p_fa))
        self.l0 = logit(p0)
        self.p_confirm, self.p_delete = p_confirm, p_delete
        self.tracks = []

    def meas_cov(self, R_base_cam):
        D = np.diag([self.sig_xy ** 2, self.sig_xy ** 2, self.sig_z ** 2])
        return R_base_cam @ D @ R_base_cam.T

    def step(self, t, meas, in_view=lambda x: True):
        """meas: list of dicts {z (3,), R (3x3), stem_xy (2,) or None, conf, px}. Returns per-track events."""
        # 1. predict (constant position: only the uncertainty grows)
        for tr in self.tracks:
            dt = max(0.0, t - tr.t)
            tr.P = tr.P + np.eye(3) * self.q2 * dt
            tr.t = t
        # 2. associate: greedy on Mahalanobis distance, inside the gate
        cand = []
        for i, tr in enumerate(self.tracks):
            for j, m in enumerate(meas):
                nu = m["z"] - tr.x
                S = tr.P + m["R"]
                d2 = float(nu @ np.linalg.solve(S, nu))
                if d2 < self.gate:
                    cand.append((d2, i, j))
        cand.sort()
        used_t, used_m, events = set(), set(), []
        for d2, i, j in cand:
            if i in used_t or j in used_m:
                continue
            used_t.add(i)
            used_m.add(j)
            tr, m = self.tracks[i], meas[j]
            # 3. Kalman update (Joseph form keeps P symmetric and positive)
            S = tr.P + m["R"]
            K = tr.P @ np.linalg.inv(S)
            I_K = np.eye(3) - K @ np.eye(3)
            tr.x = tr.x + K @ (m["z"] - tr.x)
            tr.P = I_K @ tr.P @ I_K.T + K @ m["R"] @ K.T
            tr.l = min(8.0, tr.l + self.l_hit)
            tr.hits += 1
            tr.conf = 0.8 * tr.conf + 0.2 * m["conf"]
            tr.px = np.asarray(m["px"], float)
            tr.last_z = m["z"]
            tr.last_nis = d2
            tr._add_dir(m.get("stem_xy"))
            events.append((tr, m["z"]))
        # 4. tracks that were in view but not detected
        for i, tr in enumerate(self.tracks):
            if i not in used_t:
                tr.last_z = None
                if in_view(tr.x):
                    tr.l = max(-8.0, tr.l + self.l_miss)
                    tr.misses += 1
                events.append((tr, None))
        # 5. new tracks from detections nobody claimed
        for j, m in enumerate(meas):
            if j not in used_m:
                tr = Track(m["z"], m["R"], m.get("stem_xy"), m["conf"], m["px"], t, self.l0)
                tr.l = self.l0 + self.l_hit
                tr.hits = 1
                tr.last_z = m["z"]
                self.tracks.append(tr)
                events.append((tr, m["z"]))
        # 6. forget tracks the Bayes filter no longer believes in
        self.tracks = [tr for tr in self.tracks if tr.p_exist >= self.p_delete or tr.visited]
        return events

    def confirmed(self):
        return [tr for tr in self.tracks if tr.p_exist >= self.p_confirm]
