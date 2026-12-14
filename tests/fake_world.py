"""Fake xArm + ZED + YOLO world: runs mimic_pick.py --planner/--ik end to end without hardware.
The fake arm moves with our own FK/IK, the fake ZED renders a point cloud of a height map (table, three
seedlings, optional box) by ray marching, the fake YOLO projects the true keypoints (+1.5 px noise).
Every executed motion is checked against the TRUE world afterwards (true_collisions)."""
import sys, types, math, json, time, os
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import xarm_kin as kin
import plan_rrt as pr

TABLE = -6.7
K = np.array([[1495.0, 0, 960.0], [0, 1495.0, 600.0], [0, 0, 1]])
X = np.array(json.load(open(os.path.join(HERE, 'fake_handeye.json')))['T_flange_cam'])
RES = 2.0
BX = (120.0, 520.0, -260.0, 220.0)


class World:
    def __init__(self, seed=3, box=None, ctrl_err_mm=0.0):
        rng = np.random.default_rng(seed)
        nx, ny = int((BX[1] - BX[0]) / RES), int((BX[3] - BX[2]) / RES)
        self.H = np.full((ny, nx), TABLE, np.float32)
        yy, xx = np.mgrid[0:ny, 0:nx]
        self.P = np.stack([BX[0] + (xx + .5) * RES, BX[2] + (yy + .5) * RES], -1)
        self.seeds = []
        for c, a in [((350, -60), 0.3), ((420, -120), 1.2), ((300, 40), 2.0)]:
            d = np.array([math.cos(a), math.sin(a)]); c = np.array(c, float); L = 120
            j, r = c - d * L / 2, c + d * L / 2
            t = np.clip(((self.P - j) @ d) / L, 0, 1)
            dst = np.linalg.norm(self.P - (j + t[..., None] * d * L), axis=-1)
            self.H = np.maximum(self.H, np.where(dst < 2.5, TABLE + 5, TABLE))
            nc = j - d * 15
            dn = np.linalg.norm(self.P - nc, axis=-1)
            self.H = np.maximum(self.H, np.where(dn < 18, TABLE + 25 * np.sqrt(np.clip(1 - (dn / 18) ** 2, 0, 1)), TABLE))
            g = j + d * L * 0.4
            self.seeds.append({"kp": [np.r_[j, TABLE + 5], np.r_[g, TABLE + 5], np.r_[r, TABLE + 5]]})
        if box is not None:
            bx, by, bh = box
            m = (np.abs(self.P[..., 0] - bx) < 25) & (np.abs(self.P[..., 1] - by) < 25)
            self.H[m] = TABLE + bh
        self.q = kin.ik(kin.pose_to_T([300, 1.5, 358, 180, 0, 90]), np.array([0.3, -34.9, -29.9, 0, 64.8, -89.7]))[0]
        self.trace = []          # flange poses along every motion (for true-collision checks)
        self.ctrl_err = ctrl_err_mm
        self.cmds = []

    def height(self, x, y):
        ix = np.clip(((x - BX[0]) / RES).astype(int), 0, self.H.shape[1] - 1)
        iy = np.clip(((y - BX[2]) / RES).astype(int), 0, self.H.shape[0] - 1)
        return self.H[iy, ix]

    def pose(self):
        return kin.T_to_pose(kin.fk(self.q))


W = None


class FakeAPI:
    def __init__(self):
        self.error_code = 0
        self.tcp_offset = [0] * 6

    def get_position(self, is_radian=False):
        return 0, W.pose()

    def get_servo_angle(self, is_radian=False):
        return 0, list(W.q) + [0.0]

    def get_forward_kinematics(self, angles, input_is_radian=False, return_is_radian=False):
        p = kin.T_to_pose(kin.fk(np.array(angles[:6])))
        p[0] += W.ctrl_err
        return 0, p

    def get_inverse_kinematics(self, pose, input_is_radian=False, return_is_radian=False):
        q, _ = kin.ik(kin.pose_to_T(pose), W.q)
        return (0, list(q)) if q is not None else (1, None)

    def _go_joints(self, q1, n=30):
        q0 = W.q.copy()
        for t in np.linspace(0, 1, n):
            W.trace.append(kin.T_to_pose(kin.fk(q0 * (1 - t) + q1 * t)))
        W.q = np.array(q1, float)

    def set_servo_angle(self, angle=None, speed=None, mvacc=None, wait=False, is_radian=False, radius=None, **k):
        W.cmds.append(("joint", list(angle), speed))
        self._go_joints(np.array(angle[:6], float))
        return 0

    def set_position(self, x, y, z, roll, pitch, yaw, speed=None, mvacc=None, wait=True, is_radian=False):
        W.cmds.append(("line", [x, y, z, roll, pitch, yaw], speed))
        p0 = np.array(W.pose()); p1 = np.array([x, y, z, roll, pitch, yaw])
        p1[3:] = p0[3:] + (((p1[3:] - p0[3:]) + 180) % 360 - 180)
        for t in np.linspace(0, 1, 30)[1:]:
            p = p0 * (1 - t) + p1 * t
            q, _ = kin.ik(kin.pose_to_T(list(p)), W.q, extra_seeds=False)
            if q is None:
                return 1
            W.q = q
            W.trace.append(list(p))
        return 0

    def get_state(self):
        return 0, 0

    def clean_error(self): pass
    def clean_warn(self): pass
    def motion_enable(self, x): pass
    def set_mode(self, m): pass
    def set_state(self, s): pass
    def disconnect(self): pass


class FakeArm:
    def __init__(self, ip, speed):
        self.a = FakeAPI(); self.speed = speed

    def ready(self): pass

    def pose(self):
        return W.pose()

    def move(self, pose, speed=None):
        return self.a.set_position(*pose, speed=speed) == 0

    def close(self): pass


class FakeCam:
    def __init__(self, *a):
        self.K = K
        self.T_base_cam = None
        self.rng = np.random.default_rng(1)

    def grab_rgbd(self):
        T = kin.pose_to_T(W.pose()) @ X
        self.T_base_cam = T
        h, w = 300, 480
        uu, vv = np.meshgrid((np.arange(w) + .5) * 4, (np.arange(h) + .5) * 4)
        rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
        Rw = rays @ T[:3, :3].T
        o = T[:3, 3]
        # ray marching from above the highest object down to the table: first hit
        zmax = float(W.H.max()) + 1
        s = np.full(uu.shape, np.nan)
        for zl in np.arange(zmax, TABLE - 1, -1.5):
            st = (zl - o[2]) / Rw[..., 2]
            p = o + st[..., None] * Rw
            hit = np.isnan(s) & (W.height(p[..., 0], p[..., 1]) >= zl)
            s[hit] = st[hit]
        s[np.isnan(s)] = ((TABLE - o[2]) / Rw[..., 2])[np.isnan(s)]
        Zc = s + self.rng.normal(0, 0.5, s.shape)
        pc = np.stack([rays[..., 0] * Zc, rays[..., 1] * Zc, Zc], -1).astype(np.float32)
        pc = cv2.resize(pc, (1920, 1200), interpolation=cv2.INTER_NEAREST)
        img = np.full((1200, 1920, 3), 200, np.uint8)
        return img, pc

    def close(self): pass


class _Arr:
    def __init__(self, a): self.a = a
    def cpu(self): return self
    def numpy(self): return self.a


class FakeYOLO:
    def __init__(self, path): pass

    def predict(self, small, imgsz=640, conf=0.3, verbose=False):
        T = CAM.T_base_cam
        Tcb = kin.inv_T(T)
        kps, boxes = [], []
        for sd in W.seeds:
            uv = []
            for p in sd["kp"]:
                c = Tcb @ np.r_[p, 1]
                q = K @ c[:3]
                uv.append(q[:2] / q[2] + np.random.normal(0, 1.5, 2))
            uv = np.array(uv)
            if (uv[:, 0] < 0).any() or (uv[:, 0] > 1920).any() or (uv[:, 1] < 0).any() or (uv[:, 1] > 1200).any():
                continue
            kps.append(uv * [640 / 1920, 640 / 1200])
            mn, mx = kps[-1].min(0) - 10, kps[-1].max(0) + 10
            boxes.append([mn[0], mn[1], mx[0], mx[1]])
        r = types.SimpleNamespace()
        n = len(kps)
        r.keypoints = types.SimpleNamespace(xy=_Arr(np.array(kps).reshape(n, 3, 2)), conf=_Arr(np.full((n, 3), .95)))
        r.boxes = types.SimpleNamespace(conf=_Arr(np.full(n, .9)), xyxy=_Arr(np.array(boxes).reshape(n, 4)))
        r.boxes.__len__ = lambda: n
        class B(list):
            pass
        bx = B(range(n)); bx.conf = r.boxes.conf; bx.xyxy = r.boxes.xyxy
        r.boxes = bx
        return [r]


CAM = None


def install(world):
    global W, CAM
    W = world
    um = types.ModuleType('ultralytics'); um.YOLO = FakeYOLO; sys.modules['ultralytics'] = um
    import handeye as he
    he.Arm = FakeArm
    import mimic_pick as mp

    def mk(*a):
        global CAM
        CAM = FakeCam()
        return CAM
    mp.CamRGBD = mk
    return mp


def true_collisions(spheres_X, tip_mm=0.0, margin=0.0):
    """Min clearance of the real (fake) motion trace against the true world."""
    sc = types.SimpleNamespace()
    scene = pr.Scene(np.c_[W.P.reshape(-1, 2), W.H.reshape(-1)], BX, table_z=TABLE, unknown="low")
    chk = pr.Checker(scene, pr.body_spheres(spheres_X, tip_mm), margin, r_min=0)
    tr = np.array(W.trace)
    cf = np.c_[tr[:, :3], tr[:, 5]]
    return chk.clearance(cf)
