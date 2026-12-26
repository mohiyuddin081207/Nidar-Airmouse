import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid , Odometry  ,Path
from geometry_msgs.msg import Twist  ,PoseStamped
from sensor_msgs.msg import LaserScan
from drone_interfaces.msg import MissionComplete
import heapq , math 
import scipy.interpolate as si
from scipy.ndimage import distance_transform_edt ,binary_dilation ,uniform_filter, label
from scipy.sparse.csgraph import dijkstra as _sp_dijkstra
from scipy.sparse import csr_matrix
import  threading , time
from enum import Enum, auto
import heapq
import numpy as np


 
 ## remember need to add the thing if surrounded by walls check if costmap walls? then if yes go out even though walls and then add it in recovary mode 

 


class RobotState(Enum):
    EXPLORING = auto()       # 1. Calculates next target 
    TRACKING = auto()        # 2. drives the drone toward   target point (Pure Pursuit)
    RECOVERY = auto()        # 3. backs up & spins if stuck or surrounded by obstacles
    RETURNING_HOME = auto()  # 4. navigates back to recorded starting pose (x0, y0)
    MISSION_COMPLETE = auto()# 5. mission finished stops motors  & holds position
    CUSTOM_TASK =auto()  # 6 .any custom task

 






lookahead_distance = 0.15
speed = 0.18
inflation_radius = 0.45
target_error = 0.25
robot_radius = 0.38# keep robot_r as the lethal radius and think about how to make it precise at turns as diagonal hitting possible  idea can change the radius dynamically but risky.
previous_target=None
pathGlobal = 0
step_friction=3.0
corridr_frontier_dist = 4



PP_V_MIN = 0.06                    # slowest forward speed while driving (m/s)
PP_W_MAX = 1.0                     # max turn rate (rad/s)
PP_A_MAX = 0.4                     # max speed-up (m/s^2); braking is not limited
PP_K_L = 1.0                       # lookahead grows by this much per m/s of speed
PP_ROT_ON = math.radians(45)       # spin in place only above this heading error
PP_ROT_OFF = math.radians(25)      # ...and drive again below this (hysteresis)
PP_W_ROT = 0.4                    # max in-place spin rate (rad/s)
PP_K_END = 1.0                     # slow-down near the goal (1/s)
PP_WINDOW_M = 1.5                  # nearest-point search looks this far ahead only

_pp = {"key": None, "pts": None, "s": None, "rot": False, "v": 0.0, "t": None}



# ---------------- tuning ----------------
USE_DIJKSTRA_ABOVE = 2      # more groups than this -> one Dijkstra, otherwise A* per candidate
FGROUPS_MAX = None          # None = keep all groups (needed for Dijkstra to matter); 5 = old behaviour
MIN_GROUP_CELLS = 4         # same as your old  len(g[1]) > 8
H_WEIGHT = 1.3              # A* heuristic weight (1.0 = exact; 1.3 is faster, same paths in tests)
MAX_CANDIDATES = 3          # A* branch: stop after this many paths found
MAX_ATTEMPTS = 6            # A* branch: never more than this many A* calls
LOCAL_RADIUS_M = 3.0        # frontiers within this path cost compete first ("local first")
GAIN_RADIUS_M = 0.8         # unknown density is measured around the target
SIZE_CAP = 40
D0 = 1.0                    # metres, keeps tiny distances from dominating
W_TURN = 0.5                # 0 = ignore heading
W_CONT = 0.5                # bonus for targets near the previous one
D_CONT = 2.0
HYST_RADIUS_M = 0.6
HYST_BONUS = 1.25           # a new target must beat the previous one by ~25%
MIN_GOAL_DIST_M = 0.45      # never target something right under the robot
PREFIX_M = 1.0              # turn penalty uses the first ~1 m of the path
MAX_REPEAT_TARGETS = 3      # a spot chosen this many times is dropped (stops "same target forever")
REPEAT_RADIUS_M = 0.30
PRINT_SELECTION = True      # one debug line per decision

_SQRT2 = 1.41421356
_NEIGHBORS = [(0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0),
              (1, 1, _SQRT2), (1, -1, _SQRT2), (-1, 1, _SQRT2), (-1, -1, _SQRT2)]
_chosen_targets = []        # [(x, y, count)]  memory used by MAX_REPEAT_TARGETS










def check_room(msg):
    scan_range=msg.ranges

    # add conditions to check 

    return False







def euler_from_quaternion(x,y,z,w):
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = math.atan2(t0, t1)
    t2 = +2.0 * (w * y - z * x)
    t2 = +1.0 if t2 > +1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch_y = math.asin(t2)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = math.atan2(t3, t4)
    
    return yaw_z


  

def reset_target_memory():
    """Call at the start of a mission if you restart exploration without restarting the node."""
    del _chosen_targets[:]

 
def heuristic(a, b):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return (dx + dy) + (_SQRT2 - 2.0) * min(dx, dy)          # octile distance


def astar(array, start, goal, max_nodes=None, h_weight=H_WEIGHT, allow_partial=False):
    """array: 100 = lethal, 0..99 = traversable (gradient cost). Returns [(row, col), ...] or None."""
    rows, cols = array.shape
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    if max_nodes is None:
        max_nodes = int(rows * cols * 0.5)
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols) or array[goal] >= 100:
        return None

    g_score, came_from, closed = {start: 0.0}, {}, set()
    heap = [(h_weight * heuristic(start, goal), start)]
    expanded = 0
    best_node, best_h = start, heuristic(start, goal)

    while heap:
        _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        if cur == goal:
            return _reconstruct(came_from, cur)
        closed.add(cur)
        expanded += 1
        if expanded > max_nodes:
            break
        h_cur = heuristic(cur, goal)
        if h_cur < best_h:
            best_node, best_h = cur, h_cur
        g_cur = g_score[cur]
        for di, dj, step in _NEIGHBORS:
            nb = (cur[0] + di, cur[1] + dj)
            if not (0 <= nb[0] < rows and 0 <= nb[1] < cols):
                continue
            cell = array[nb[0], nb[1]]
            if cell >= 100 or nb in closed:
                continue
            g = g_cur + step * (1.0 + (float(cell) / 99.0) * step_friction)
            if g < g_score.get(nb, float("inf")):
                g_score[nb] = g
                came_from[nb] = cur
                heapq.heappush(heap, (g + h_weight * heuristic(nb, goal), nb))

    if allow_partial and best_node != start:
        return _reconstruct(came_from, best_node)
    return None


def _reconstruct(came_from, node):
    path = [node]
    while node in came_from:
        node = came_from[node]
        path.append(node)
    path.reverse()
    return path

 
class _CostField:
    def __init__(self, matrix, source_rc, friction):
        rows, cols = matrix.shape
        trav = matrix < 100
        self.idx = -np.ones((rows, cols), dtype=np.int64)
        n = int(trav.sum())
        self.idx[trav] = np.arange(n)
        self.coords = np.argwhere(trav)
        self.source = None
        self.dist = None
        self.pred = None
        sr, sc = int(source_rc[0]), int(source_rc[1])
        if n == 0 or not (0 <= sr < rows and 0 <= sc < cols) or not trav[sr, sc]:
            return
        enter = 1.0 + matrix.astype(np.float32) / 99.0 * float(friction)
        src, dst, wgt = [], [], []
        for di, dj, step in _NEIGHBORS:
            r0, r1 = max(0, -di), rows - max(0, di)
            c0, c1 = max(0, -dj), cols - max(0, dj)
            ok = trav[r0:r1, c0:c1] & trav[r0 + di:r1 + di, c0 + dj:c1 + dj]
            src.append(self.idx[r0:r1, c0:c1][ok])
            dst.append(self.idx[r0 + di:r1 + di, c0 + dj:c1 + dj][ok])
            wgt.append(step * enter[r0 + di:r1 + di, c0 + dj:c1 + dj][ok])
        graph = csr_matrix((np.concatenate(wgt), (np.concatenate(src), np.concatenate(dst))), shape=(n, n))
        self.source = int(self.idx[sr, sc])
        self.dist, self.pred = _sp_dijkstra(graph, directed=True, indices=self.source,
                                            return_predecessors=True)

    @property
    def valid(self):
        return self.dist is not None

    def path_to(self, rc):
        j = int(self.idx[rc[0], rc[1]])
        if j < 0 or not np.isfinite(self.dist[j]):
            return None
        nodes = [j]
        while j != self.source:
            j = int(self.pred[j])
            if j < 0:
                return None
            nodes.append(j)
        nodes.reverse()
        return [(int(self.coords[k][0]), int(self.coords[k][1])) for k in nodes]


def dijkstra(array, start, goal):
    """Drop-in alternative to astar(): same arguments, same return ([(row, col), ...] or None)."""
    field = _CostField(array, start, step_friction)
    if not field.valid:
        return None
    return field.path_to((int(goal[0]), int(goal[1])))


# ======================================================================
#  Groups
# ======================================================================
def fGroups(groups):
    sorted_groups = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)
    kept = [g for g in sorted_groups if len(g[1]) >= MIN_GROUP_CELLS]
    if FGROUPS_MAX is not None:
        kept = kept[:FGROUPS_MAX]
    print(f"length of groups{len(sorted_groups)} kept{len(kept)}")
    return kept


def _path_cost_m(cell_path, matrix, resolution):
    total = 0.0
    for a, b in zip(cell_path, cell_path[1:]):
        step = _SQRT2 if (a[0] != b[0] and a[1] != b[1]) else 1.0
        total += step * (1.0 + float(matrix[b]) / 99.0 * step_friction)
    return total * resolution


def _repeat_count(x, y):
    for cx, cy, n in _chosen_targets:
        if math.hypot(x - cx, y - cy) < REPEAT_RADIUS_M:
            return n
    return 0


def _remember(x, y):
    for k, (cx, cy, n) in enumerate(_chosen_targets):
        if math.hypot(x - cx, y - cy) < REPEAT_RADIUS_M:
            _chosen_targets[k] = (cx, cy, n + 1)
            return
    _chosen_targets.append((x, y, 1))


# ======================================================================
#  findClosestGroup: the controller
# ======================================================================
def findClosestGroup(matrix, groups, current, resolution, originX, originY,
                     heading=None, unknown=None, prev_target=None, blacklist=None, now=None):
    """Returns a world-coordinate path [(x, y), ...] or None (nothing reachable / nothing worth going to)."""
    t_start = time.perf_counter()
    rows, cols = matrix.shape
    cur = (int(current[0]), int(current[1]))
    if not (0 <= cur[0] < rows and 0 <= cur[1] < cols) or not groups:
        print(f"[SELECT] NONE: robot cell {cur} outside map {rows}x{cols} or no groups ({len(groups)})")   # add this
        
        return None
    
    if now is None:
        now = time.time()
    prev = prev_target if prev_target is not None else previous_target

    robot_x = cur[1] * resolution + originX
    robot_y = cur[0] * resolution + originY
    min_cells = MIN_GOAL_DIST_M / resolution
    use_dijkstra = len(groups) > USE_DIJKSTRA_ABOVE

    def goal_ok(gx, gy):
        if blacklist is not None and blacklist.contains(gx, gy, now):
            return False
        return _repeat_count(gx, gy) < MAX_REPEAT_TARGETS

    cands = []

    # ---------------- candidate generation ----------------
    if use_dijkstra:
        field = _CostField(matrix, cur, step_friction)
        if not field.valid:
            print(f"[SELECT] NONE: robot cell {cur} is lethal/unknown, value={matrix[cur]}") 
            return None
        for gid, cells in groups:
            arr = np.asarray(cells)
            far = np.hypot(arr[:, 0] - cur[0], arr[:, 1] - cur[1]) >= min_cells    # not under the robot
            if not np.any(far):
                continue
            arr = arr[far]
            j = field.idx[arr[:, 0], arr[:, 1]]
            d = np.where(j >= 0, field.dist[np.maximum(j, 0)], np.inf)
            k = int(np.argmin(d))
            if not np.isfinite(d[k]):
                continue                                                           # sealed pocket
            goal = (int(arr[k][0]), int(arr[k][1]))
            gx, gy = goal[1] * resolution + originX, goal[0] * resolution + originY
            if goal_ok(gx, gy):
                cands.append({"goal": goal, "xy": (gx, gy), "size": len(cells),
                              "cost_m": float(d[k]) * resolution, "path": field.path_to(goal)})
    else:
        lab, _ = label(matrix < 100, structure=np.ones((3, 3)))                    # skips sealed pockets
        robot_lab = lab[cur[0], cur[1]]
        if robot_lab == 0:
            print(f"[SELECT] NONE: robot cell {cur} is lethal, value={matrix[cur]}") 
            return None
        ranked = []
        for gid, cells in groups:
            arr = np.asarray(cells)
            eu = np.hypot(arr[:, 0] - cur[0], arr[:, 1] - cur[1])
            far = eu >= min_cells
            if not np.any(far):
                continue
            arr, eu = arr[far], eu[far]
            k = int(np.argmin(eu))                                                 # nearest real frontier cell
            goal = (int(arr[k][0]), int(arr[k][1]))
            if lab[goal[0], goal[1]] != robot_lab:
                continue
            gx, gy = goal[1] * resolution + originX, goal[0] * resolution + originY
            if goal_ok(gx, gy):
                ranked.append((len(cells) / (eu[k] * resolution), len(cells), goal, (gx, gy)))
        ranked.sort(key=lambda r: r[0], reverse=True)
        found = attempts = 0
        for _, size, goal, xy in ranked:
            if found >= MAX_CANDIDATES or attempts >= MAX_ATTEMPTS:
                break
            attempts += 1
            cp = astar(matrix, cur, goal)
            if cp and len(cp) > 1:
                found += 1
                cands.append({"goal": goal, "xy": xy, "size": size,
                              "cost_m": _path_cost_m(cp, matrix, resolution), "path": cp})

    if not cands:
        findClosestGroup.last = {"branch": "dijkstra" if use_dijkstra else "astar",
                                 "groups": len(groups), "candidates": 0}
        print(f"[SELECT] NONE: {len(groups)} groups, all rejected") 
        return None

    # ---------------- scoring (identical for both branches) ----------------
    local = [c for c in cands if c["cost_m"] <= LOCAL_RADIUS_M]
    pool = local if local else cands

    gain_map = None
    if unknown is not None:
        w = 2 * max(1, int(round(GAIN_RADIUS_M / resolution))) + 1
        gain_map = uniform_filter(unknown.astype(np.float32), size=w, mode="constant")

    best, best_score = None, -1.0
    for c in pool:
        gain = float(gain_map[c["goal"][0], c["goal"][1]]) if gain_map is not None else 1.0
        info = gain * (0.5 + 0.5 * min(c["size"], SIZE_CAP) / SIZE_CAP)

        turn_f = 1.0
        if heading is not None:
            k = min(len(c["path"]) - 1, max(1, int(round(PREFIX_M / resolution))))
            ang = math.atan2(c["path"][k][0] - cur[0], c["path"][k][1] - cur[1])
            diff = abs((ang - heading + math.pi) % (2 * math.pi) - math.pi)
            turn_f = 1.0 - W_TURN * diff / math.pi

        cont, hyst = 0.0, 1.0
        if prev is not None:
            dp = math.hypot(c["xy"][0] - prev[0], c["xy"][1] - prev[1])
            cont = W_CONT * math.exp(-dp / D_CONT)
            if dp < HYST_RADIUS_M:
                hyst = HYST_BONUS

        c["score"] = info / (c["cost_m"] + D0) * turn_f * (1.0 + cont) * hyst
        if c["score"] > best_score:
            best, best_score = c, c["score"]

    _remember(best["xy"][0], best["xy"][1])
    world = [(p[1] * resolution + originX, p[0] * resolution + originY) for p in best["path"]]

    findClosestGroup.last = {"branch": "dijkstra" if use_dijkstra else "astar", "groups": len(groups),
                             "candidates": len(cands), "local": bool(local), "goal_xy": best["xy"],
                             "cost_m": best["cost_m"], "score": best_score}
    if PRINT_SELECTION:
        print(f"[SELECT] {findClosestGroup.last['branch']} groups={len(groups)} cand={len(cands)} "
              f"local={bool(local)} goal=({best['xy'][0]:.2f},{best['xy'][1]:.2f}) "
              f"cost={best['cost_m']:.1f}m score={best_score:.3f} "
              f"{(time.perf_counter() - t_start) * 1000:.0f}ms")
    return world





def bspline_planning(array, sn):
     
    try:
        pts = np.array(array)
        if len(pts) < 5:
            return array  # Need at least 3 points to curve
            
        # Fit a 2nd-degree B-Spline directly through X and Y
        tck, u = si.splprep([pts[:, 0], pts[:, 1]], k=2, s=0)
        
        # Generate 'sn' smooth points along the curve
        u_fine = np.linspace(0, 1, sn)
        rx, ry = si.splev(u_fine, tck)
        
        return list(zip(rx, ry))
    except Exception as e:
        print(f"Smoothing failed: {e}")
        return array






def _pp_wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pp_chord_clear(costmap, res, ox, oy, p0, p1):
    n = max(2, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / res))
    xs = np.linspace(p0[0], p1[0], n)
    ys = np.linspace(p0[1], p1[1], n)
    cols = np.clip(((xs - ox) / res).astype(int), 0, costmap.shape[1] - 1)
    rows = np.clip(((ys - oy) / res).astype(int), 0, costmap.shape[0] - 1)
    return not np.any(costmap[rows, cols] >= 100)


def pure_pursuit(current_x, current_y, current_heading, path, index,
                 costmap=None, res=None, ox=None, oy=None):
    st = _pp
    n_path = len(path)
    if n_path < 2:
        return 0.0, 0.0, 0

    # ---- new path?  (cache arrays; reset spin state; keep speed so legs can be stitched)
    key = (id(path), n_path, path[0][0], path[0][1], path[-1][0], path[-1][1])
    if st["key"] != key:
        pts = np.asarray([(p[0], p[1]) for p in path], dtype=float)
        seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        st["key"], st["pts"] = key, pts
        st["s"] = np.concatenate([[0.0], np.cumsum(seg)])
        st["rot"] = False
        index = 0
    pts, s = st["pts"], st["s"]

    # ---- time step (a long gap means we were stopped: forget the old speed)
    now = time.time()
    dt = 0.1 if st["t"] is None else now - st["t"]
    if dt > 0.5 or dt < 0.0:
        st["v"], dt = 0.0, 0.1
    st["t"] = now

    v_max = speed
    goal_tol = target_error * 0.9                      # inside your own arrival box (target_error)

    # ---- 1. nearest point, searching only a short window ahead of the last index
    i0 = int(min(max(index, 0), n_path - 1))
    j_end = int(np.searchsorted(s, s[i0] + PP_WINDOW_M)) + 1
    seg_pts = pts[i0:j_end]
    i = i0 + int(np.argmin((seg_pts[:, 0] - current_x) ** 2 + (seg_pts[:, 1] - current_y) ** 2))

    # ---- 2. clean ending: inside tolerance of the last point -> stop, no orbiting
    dist_end = math.hypot(pts[-1][0] - current_x, pts[-1][1] - current_y)
    if dist_end <= goal_tol:
        st["v"] = 0.0
        return 0.0, 0.0, n_path - 1

    # ---- 3. adaptive lookahead (shrinks if the straight line to it would cross a lethal cell)
    l_min = max(lookahead_distance, 0.15)
    l_max = max(0.6, 2.0 * l_min)

    def lookahead_point(L):
        s_t = s[i] + L
        if s_t >= s[-1]:
            return pts[-1]
        return pts[min(int(np.searchsorted(s, s_t)), n_path - 1)]

    L = min(l_max, max(l_min, l_min + PP_K_L * st["v"]))
    target = lookahead_point(L)
    if costmap is not None:
        for _ in range(3):
            if L <= l_min or _pp_chord_clear(costmap, res, ox, oy, (current_x, current_y), target):
                break
            L = max(l_min, L * 0.7)
            target = lookahead_point(L)

    dx, dy = target[0] - current_x, target[1] - current_y
    Ld = max(math.hypot(dx, dy), 1e-3)
    alpha = _pp_wrap(math.atan2(dy, dx) - current_heading)

    # ---- 4. spin in place only for big errors, with hysteresis (no chatter at one threshold)
    if st["rot"]:
        if abs(alpha) < PP_ROT_OFF:
            st["rot"] = False
    elif abs(alpha) > PP_ROT_ON:
        st["rot"] = True

    if st["rot"]:
        w = math.copysign(max(0.15, min(PP_W_ROT, 1.5 * abs(alpha))), alpha)
        st["v"] = 0.0
        return 0.0, float(w), int(i)

    # ---- 5. curvature steering + speed profile
    kappa = 2.0 * math.sin(alpha) / Ld
    v = v_max * min(1.0, max(0.25, 1.0 - abs(alpha) / PP_ROT_ON))        # slower when misaligned
    v = min(v, max(PP_V_MIN, PP_K_END * (dist_end - goal_tol)))          # slower near the end
    if costmap is not None:                                              # slower in high-cost cells
        r = int(np.clip((current_y - oy) / res, 0, costmap.shape[0] - 1))
        c = int(np.clip((current_x - ox) / res, 0, costmap.shape[1] - 1))
        v *= 1.0 - 0.5 * min(float(costmap[r, c]), 99.0) / 99.0
    v = max(v, PP_V_MIN)
    if abs(kappa) * v > PP_W_MAX:                                        # never ask for more than PP_W_MAX
        v = max(PP_V_MIN * 0.5, PP_W_MAX / abs(kappa))
    v = min(v, st["v"] + PP_A_MAX * dt)                                  # smooth speed-up
    w = max(-PP_W_MAX, min(PP_W_MAX, v * kappa))

    st["v"] = v
    return float(v), float(w), int(i)






 

def frontierB(matrix):
    """
    Finds frontier cells (-2) on free space (0) adjacent to unknown space (-1),
    while discarding cells that touch walls or lethal inflation (>= 99).
    """
     
    free_mask =  (matrix >= 0) & (matrix < 100)
    unknown_mask = (matrix == -1)
    
    
    struct_4 = np.array([[0, 1, 0],
                         [1, 0, 1],
                         [0, 1, 0]], dtype=bool)
    
    adjacent_to_unknown = binary_dilation(unknown_mask, structure=struct_4) # basically the frontires are erpanded in these directions and we check if they overlapp with the clear ones in boolian
    raw_frontiers = free_mask & adjacent_to_unknown

     
    lethal_mask = (matrix >= 99) 
    
    # 8-connected expansion to catch diagonal wall proximity
    struct_8 = np.ones((3, 3), dtype=bool)
    wall_danger_zone = binary_dilation(lethal_mask, structure=struct_8)

    # 4. Filter out frontiers that touch walls
    valid_frontiers = raw_frontiers & (~wall_danger_zone)
    # r = corridr_frontier_dist
    # yy, xx = np.ogrid[-r:r+1, -r:r+1]
    # circle = (xx*xx + yy*yy) <= r*r
    # near_frontier = binary_dilation(valid_frontiers, structure=circle)
    # not_wall = (matrix >= 0) & (matrix < 100)      # free or inflation, never wall or unknown
    # valid_frontiers = valid_frontiers | (near_frontier & not_wall)
     
    matrix[valid_frontiers] = -2

    return matrix
def assign_groups(matrix):
    lab, n = label(matrix == -2, structure=np.ones((3, 3)))
    groups = {}
    if n:
        coords = np.argwhere(lab > 0)
        ids = lab[coords[:, 0], coords[:, 1]]
        order = np.argsort(ids, kind="stable")
        coords, ids = coords[order], ids[order]
        splits = np.flatnonzero(np.diff(ids)) + 1
        for g, part in enumerate(np.split(coords, splits), start=1):
            groups[g] = part            # ndarray; len() and np.asarray() still work downstream
    matrix[matrix == -2] = 0
    return matrix, groups
 
 


def pathLength(path):
    # for i in range(len(path)):
    #     path[i] = (path[i][0],path[i][1])
    #     points = np.array(path)
    points = np.array([(p[0], p[1]) for p in path])
    differences = np.diff(points, axis=0)
    distances = np.hypot(differences[:,0], differences[:,1])
    total_distance = np.sum(distances)
    
    return total_distance
 
def inflate_costmap_gradient(grid, resolution):
    """
    Inflates a 2D occupancy grid with a smooth exponential gradient (0 to 100).
    Preserves unknown space (-1) while inflating obstacles.
    """
    costmap = np.copy(grid)
    
    
    obstacles = (grid >= 100) | (grid == 1)
    
    if not np.any(obstacles):
        return costmap

    
    dist_map_meters = distance_transform_edt(~obstacles) * resolution

     
    lethal_mask = dist_map_meters <= robot_radius
    costmap[lethal_mask] = 100

     
    inflation_mask = (dist_map_meters > robot_radius) & (dist_map_meters <= inflation_radius)
    
   
    valid_inflation = inflation_mask & (grid != -1)
    
    decay_factor = 5.0
    normalized_dist = dist_map_meters[valid_inflation] - robot_radius
    
    gradient_costs = 99.0 * np.exp(-decay_factor * normalized_dist)
    costmap[valid_inflation] = np.clip(gradient_costs, 1, 99).astype(np.int8)

   

    return costmap

def exploration(data,width,height,resolution,column,row,originX,originY,yaw=None, prev_target=None):
        global pathGlobal #Global degisken
        grid = np.array(data, dtype=np.int8).reshape((height, width)).copy()
        data = inflate_costmap_gradient(grid,resolution) #inflates the obstacles
        data[row][column] = 0 #makes robots position feee
        costmap =data
        unknown_mask = (grid == -1)
        frontier_grid = frontierB(np.copy(costmap))
        frontier_grid, groups = assign_groups(frontier_grid)
        groups = fGroups(groups)
        if len(groups) == 0: #see if frontiers left to search in that groups 

            path = -1
        else:
            astar_matrix = np.copy(costmap)
            astar_matrix[astar_matrix < 0] = 100  # Treat unexplored areas as walls
            
            # 3. Pass heading, unknown mask, and previous target into controller
            path = findClosestGroup(
                matrix=astar_matrix,
                groups=groups,
                current=(row, column),
                resolution=resolution,
                originX=originX,
                originY=originY,
                heading=yaw,
                unknown=unknown_mask,
                prev_target=prev_target
            )
        
            if path is not None:
                path = bspline_planning(path, len(path) * 5)
            else:
                path = -1

        pathGlobal = path
        return costmap

def localControl(scan):
    
    # ranges = np.asarray(scan, dtype=float)
    # n = len(ranges)
    # if n == 0:
    #     return None, None

     
    # ranges = np.where(np.isfinite(ranges) & (ranges > 0.05), ranges, 10.0)

    # # Front arc: +/- 45 degrees around index 0
    # front_idx = np.r_[0:int(n * 0.125), int(n * 0.875):n]
    # left_idx = np.arange(int(n * 0.05), int(n * 0.25))     # +18° to +90°
    # right_idx = np.arange(int(n * 0.75), int(n * 0.95))    # -90° to -18°

    # min_front = float(np.min(ranges[front_idx]))
    # min_left = float(np.min(ranges[left_idx]))
    # min_right = float(np.min(ranges[right_idx]))

    # emergency_dist = robot_radius + 0.05   # e.g., 0.45 m
    # warn_dist = inflation_radius + 0.10    # e.g., 0.57 m

    # # 1. Dead-end / very close front wall -> stop forward motion, turn toward open side
    # if min_front < emergency_dist:
    #     turn_dir = 1.0 if min_left > min_right else -1.0
    #     return -0.04, turn_dir * 0.8

    # # 2. Side grazing -> steer away proportionally while creeping forward
    # if min_left < warn_dist or min_right < warn_dist:
    #     # Repulsive angular velocity proportional to clearance difference
    #     w = np.clip((min_left - min_right) * 2.5, -0.9, 0.9)
    #     v = 0.08 if min_front < warn_dist else 0.14
    #     return float(v), float(w)

    return None, None


class navigationControl(Node):
    def __init__(self):
        super().__init__('Exploration')
        self.subscription = self.create_subscription(OccupancyGrid,'map',self.map_callback,10)
        self.subscription = self.create_subscription(Odometry,'odom',self.odom_callback,10)
        self.subscription = self.create_subscription(LaserScan,'scan',self.scan_callback,10)
        self.subscription =self.create_subscription(MissionComplete,'mission_complete',self.mission_complete_callback,10)
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        # Publisher for the updated costmap gradient
        self.costmap_pub = self.create_publisher(OccupancyGrid, '/custom_costmap', 10)
          
        # Publisher for the active A* / BSpline path
        self.path_pub = self.create_publisher(Path, '/global_plan', 10)
        self.costmap=None
        self.initial_pose=None
        self.returning_home=False
        self.Mission_complete=False
        print("[INFO] EXPLORATION MODE ACTIVE2")
        self.enter_room=False
        threading.Thread(target=self.exp).start() #run a thread parallel to the topics data flow .

    
    def exp(self):
        global pathGlobal
        global previous_target
        twist = Twist()
        rate = self.create_rate(10)

        self.state= RobotState.EXPLORING

        if self.Mission_complete:
            self.state =RobotState.RETURNING_HOME
            self.stop_robot()


        
        if self.enter_room:
            self.state=RobotState.CUSTOM_TASK



        while rclpy.ok(): #Sensor data available.
            if not hasattr(self,'map_data') or not hasattr(self,'odom_data') or not hasattr(self,'scan_data'):
                rate.sleep()
                continue
            if self.state == RobotState.EXPLORING:
                 
                column = int((self.x - self.originX)/self.resolution)
                row = int((self.y- self.originY)/self.resolution)
                self.costmap=exploration(self.data,self.width,self.height,self.resolution,column,row,self.originX,self.originY,yaw=self.yaw, prev_target=previous_target)
                self.publish_costmap(self.costmap)
                self.path = pathGlobal

                
                if (isinstance(self.path, int) and self.path == -1)   or self.Mission_complete:
                    print(f"[INFO] EXPLORATION COMPLETED FRONTIERS NOT LEFT OR MISSION COMPLETE OVERRIDE {self.Mission_complete}")
                    self.state=RobotState.RETURNING_HOME
                    continue

                if isinstance(self.path, (list, np.ndarray)) and len(self.path) > 0:
                    self.c = int((self.path[-1][0] - self.originX)/self.resolution) 
                    self.r = int((self.path[-1][1] - self.originY)/self.resolution) 
                    self.publish_path(self.path)
                    self.state = RobotState.TRACKING
                    self.i = 0   # path index for pure pursuit

                    if isinstance(self.path, list):
                        dist_to_target = math.hypot(
                            self.x - self.path[-1][0],
                            self.y - self.path[-1][1])
                        
                        if dist_to_target < target_error*3:
                            pathGlobal = 0
                            rate.sleep()
                            continue

                    print("[INFO] NEW TARGET SET")   # "[INFO] NEW TARGET SET"
                    print(f"[FRONTIER TARGET] World (X, Y): ({self.path[-1][0]:.2f}m, {self.path[-1][1]:.2f}m) | "
                                                    f"Grid (Row, Col): ({self.r}, {self.c}),bots coordinates,{self.x},{self.y}")
                    t = pathLength(self.path)/speed
                    if t>0.4 :
                        t =  t -0.2 # from the time computed by x = v * t, subtract 0.2 seconds. The exploration function is run after this time.
                        self.t = threading.Timer(t,self.target_callback) # runs exploration   before reaching the target to not wait after reaching the target 
                        self.t.start()

            elif self.state ==RobotState.TRACKING:
                            v , w = localControl(self.scan)
                            if v == None:
                                previous_target = (self.path[-1][0],self.path[-1][1])
                                v, w,self.i = pure_pursuit(self.x,self.y,self.yaw,self.path,self.i,costmap=getattr(self, 'costmap', None), res=self.resolution, ox=self.originX, oy=self.originY)

                            if(abs(self.x - self.path[-1][0]) < target_error and abs(self.y - self.path[-1][1]) < target_error):
                                v = 0.0
                                w = 0.0
                                twist.linear.x = v
                                twist.angular.z = w
                                self.state = RobotState.EXPLORING
                                print("[INFO] TARGET REACHED")
                                self.publisher.publish(twist)
                                if hasattr(self, 't') and self.t.is_alive():
   
                                   self.t.join() #Thread bitene kadar bekle.
                            twist.linear.x = v
                            twist.angular.z = w
                            self.publisher.publish(twist)
                            rate.sleep()
 

            elif self.state ==RobotState.RECOVERY:
                self.get_logger().warn("[info] Executing recoverY ")
                self.stop_robot()
                rate.sleep()
                self.path=0
                



                continue  


                    
            elif self.state==RobotState.RETURNING_HOME:

                if not self.returning_home:    
                    self.get_logger().info("EXPLORATION COMPLETED. PLANNING RETURN TO STARTING POSE...")
                    self.returning_home = True
                    self.Mission_complete = False
                    
                    start_col = int((self.initial_pose[0] - self.originX) / self.resolution)
                    start_row = int((self.initial_pose[1] - self.originY) / self.resolution)
                    curr_col = int((self.x - self.originX) / self.resolution)
                    curr_row = int((self.y - self.originY) / self.resolution)
                    grid = np.array(self.data, dtype=np.int8).reshape((self.height, self.width))

                    grid_data = inflate_costmap_gradient(grid, self.resolution)
                    grid_data[curr_row][curr_col] = 0
                    grid_data[grid_data < 0] = 100
                    
                    home_path = astar(grid_data, (curr_row, curr_col), (start_row, start_col))
                    if home_path:
                        self.path = [(p[1] * self.resolution + self.originX, p[0] * self.resolution + self.originY) for p in home_path]
                        self.path = bspline_planning(self.path, len(self.path) * 3)
                        self.i = 0
                    else:
                        self.get_logger().warn("Could not plan home trajectory directly. Stopping.")
                        self.stop_robot()
                        break
                    
                    self.c = int((self.path[-1][0] - self.originX) / self.resolution) 
                    self.r = int((self.path[-1][1] - self.originY) / self.resolution) 
                    print(f"[HOME TARGET] World (X, Y): ({self.path[-1][0]:.2f}m, {self.path[-1][1]:.2f}m) | "
                          f"Grid (Row, Col): ({self.r}, {self.c})")
                else:
                    if isinstance(self.path, (list, np.ndarray)) and len(self.path) > 0:
                        v, w, self.i = pure_pursuit(
                            self.x, self.y, self.yaw, self.path, self.i,
                            costmap=getattr(self, 'costmap', None),
                            res=self.resolution, ox=self.originX, oy=self.originY
                        )
                        
                        if abs(self.x - self.initial_pose[0]) < target_error and abs(self.y - self.initial_pose[1]) < target_error:
                            self.get_logger().info("[FSM] SAFELY ARRIVED HOME! Transitioning to MISSION_COMPLETE...")
                            self.stop_robot()
                            self.state = RobotState.MISSION_COMPLETE
                            continue

                        twist.linear.x = float(v)
                        twist.angular.z = float(w)
                        self.publisher.publish(twist)
                        rate.sleep()

            elif self.state==RobotState.MISSION_COMPLETE:

                self.stop_robot()
                rate.sleep()
                break



            elif self.state==RobotState.CUSTOM_TASK:

                self.custom_task()
                rate.sleep()
            
            
             

    def target_callback(self):
        self.costmap=exploration(self.data,self.width,self.height,self.resolution,self.c,self.r,self.originX,self.originY)
        
    def scan_callback(self,msg):
        self.scan_data = msg
        self.scan = msg.ranges
        if check_room(msg):
            self.enter_room=True

    def map_callback(self,msg):
        self.map_data = msg
        self.resolution = self.map_data.info.resolution
        self.originX = self.map_data.info.origin.position.x
        self.originY = self.map_data.info.origin.position.y
        self.width = self.map_data.info.width
        self.height = self.map_data.info.height
        self.data = self.map_data.data

    def odom_callback(self,msg):
    
        self.odom_data = msg
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        self.yaw = euler_from_quaternion(msg.pose.pose.orientation.x,msg.pose.pose.orientation.y,
        msg.pose.pose.orientation.z,msg.pose.pose.orientation.w)

        if self.initial_pose is None:
            self.initial_pose = (self.x, self.y)
            self.get_logger().info(f"Recorded Start Pose: x={self.x:.2f}, y={self.y:.2f}")


    def mission_complete_callback(self,msg):
        
        self.Mission_complete= msg.status
     

    def stop_robot(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.publisher.publish(twist)
            



    def custom_task(self):
         twist = Twist()
         twist.linear.x = 0.0
         twist.angular.z = 0.0
         self.publisher.publish(twist)


    def publish_costmap(self, costmap_grid):
        if costmap_grid is None or not hasattr(self, 'resolution'):
            return

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'

        msg.info.resolution = float(self.resolution)
        msg.info.width = int(self.width)
        msg.info.height = int(self.height)
        
        msg.info.origin.position.x = float(self.originX)
        msg.info.origin.position.y = float(self.originY)
        msg.info.origin.position.z = 0.0
        
        msg.info.origin.orientation.x = 0.0
        msg.info.origin.orientation.y = 0.0
        msg.info.origin.orientation.z = 0.0
        msg.info.origin.orientation.w = 1.0

        # Ensure costmap data matches int8 bounds [-128, 127]
        display_grid = np.copy(costmap_grid)
        
        
        msg.data = display_grid.astype(np.int8).ravel().tolist()
        self.costmap_pub.publish(msg)

    def publish_path(self, path_points):
        if not isinstance(path_points, (list, np.ndarray)) or len(path_points) == 0:
            return

        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = 'map'

        for pt in path_points:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = float(pt[0])
            pose.pose.position.y = float(pt[1])
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)

        self.path_pub.publish(path_msg)
    

def main(args=None):
    rclpy.init(args=args)
    navigation_control = navigationControl()
    rclpy.spin(navigation_control)
    navigation_control.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()