"""End-to-end test without hardware:
    python3 tests/run_fake.py --planner rrt --ik own
    python3 tests/run_fake.py --box 330 -150 100 --planner rrt --ik own --tip-mm 130 --tip-gap -1
Prints the log rows and the TRUE minimum clearance of everything the fake arm did."""
import sys, time, numpy as np, cv2, glob, json, csv
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
open('yolov8m_best.pt', 'a').close()
import fake_world as fw
box = None
argv = sys.argv[1:]
if argv and argv[0] == '--box':
    box = tuple(map(float, argv[1:4])); argv = argv[4:]
world = fw.World(box=box)
mp = fw.install(world)
cv2.destroyAllWindows = lambda: None
state = {"f": 0}
def show(vis, scale=0.5, wait=1):
    state["f"] += 1
    f = state["f"]
    small = cv2.resize(vis, None, fx=scale, fy=scale)
    k = 255
    if f == 6: k = ord('a')
    if f > 160: k = ord('q')
    return small, k
mp.show = show
sys.argv = ['mimic_pick.py', '--out', 'runs', '--calib', 'fake_handeye.json'] + argv
t0 = time.time()
mp.main()
print(f"wall {time.time()-t0:.0f} s")
run = sorted(glob.glob('runs/*'))[-1]
rows = list(csv.DictReader(open(run + '/log.csv')))
keys = ['n','moved','planner','plan_ms','line_free','line_hit_part','path_min_clear_mm','ik_ms','joint_dev_mm','fk_vs_ctrl_mm','ik_vs_ctrl_deg','reach_error_mm','joint_err_deg','cycle_s']
for r in rows: print({k: r.get(k) for k in keys})
clr = fw.true_collisions(fw.X)
print(f"TRUE min clearance along the executed motion: {clr.min():.1f} mm over {len(clr)} samples; commands: {len(world.cmds)} ({sorted(set(c[0] for c in world.cmds))})")
print(sorted(glob.glob(run + '/*')))
tr = np.array(world.trace)
i = int(np.argmin(clr))
print("worst at trace", i, "pose", np.round(tr[i], 1))
import plan_rrt as pr
scene = pr.Scene(np.c_[world.P.reshape(-1, 2), world.H.reshape(-1)], fw.BX, table_z=fw.TABLE, unknown="low")
chk = pr.Checker(scene, pr.body_spheres(fw.X), 0, r_min=0)
print(chk.worst_part(np.r_[tr[i, :3], tr[i, 5]]))
# which command
n = 0
for c in world.cmds:
    print(c[0], np.round(c[1], 1).tolist()[:6], c[2])
