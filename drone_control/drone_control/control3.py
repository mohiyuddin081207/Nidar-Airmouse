import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from geometry_msgs.msg import Twist, PoseStamped
from sensor_msgs.msg import LaserScan, BatteryState
from std_msgs.msg import Bool
from drone_interfaces.msg import MissionComplete
import heapq, math, threading, time
from collections import deque
from enum import Enum, auto
import numpy as np
import scipy.interpolate as si
from scipy.ndimage import distance_transform_edt, binary_dilation, uniform_filter, label
from scipy.sparse.csgraph import dijkstra as _sp_dijkstra
from scipy.sparse import csr_matrix


class RobotState(Enum):
    EXPLORING = auto()       # 1. Calculates next target
    TRACKING = auto()        # 2. drives the drone toward   target point (Pure Pursuit)
    RECOVERY = auto()        # 3. gets clear of walls / inflation, then re-plans from scratch
    RETURNING_HOME = auto()  # 4. navigates back to recorded starting pose (x0, y0)
    MISSION_COMPLETE = auto()# 5. mission finished stops motors  & holds position
    CUSTOM_TASK =auto()  # 6 .any custom task


lookahead_distance = 0.15
speed = 0.15
inflation_radius = 0.45     # kept at 0.45: with 1 m corridors a wider band puts the whole corridor at cost >= 69 (3x path cost, 65% speed)
INFLATION_DECAY = 5.0       # same value as before, just moved out of inflate_costmap_gradient()
OCC_THRESH = 65             # NEW: occupancy value counted as a wall (old code also counted value 1 as a wall)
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
USE_DIJKSTRA_ABOVE = 0      # more groups than this -> one Dijkstra, otherwise A* per candidate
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

# ---------------- NEW-A: arena entry + time limit ----------------
ENTRY_ANGLE = 0.0           # arena direction from the start heading: 0 = front, +90 deg (radians) = left
ENTRY_DIST = 2.0            # start -> arena entry line (m). MEASURE THIS
ENTRY_INSIDE = 1.0          # first goal, this far past the line
LANE_HALVES = (1.0, 2.0, 3.0)  # half width of the entry lane (m), tried in this order
ENTRY_TIMEOUT = 60.0        # s; not inside by then -> go home
ARENA_SIZE = 15.0           # depth and width (m), entry in the middle of one side
ZONE_MARGIN = 0.3           # tolerance for drift
MIN_MISSION_TIME = 180.0    # s; running out before this -> allow small frontiers
MIN_GROUP_CELLS_LAST = 2

# ---------------- NEW-B: battery safety ----------------
BATTERY_REQUIRED = True     # do not start exploring without a battery reading
RESERVE_PCT = 10.0          # wanted battery when it arrives home
LANDING_PCT = 3.0           # extra for landing
CRITICAL_PCT = 7.0          # land immediately, wherever it is
DRAIN_DEFAULT = 0.17        # % per second (about 10 min per full battery). MEASURE THIS
RETURN_SAFETY = 1.5         # multiplies the estimated return time
MIN_RETURN_SPEED = 0.06     # m/s, limits on the measured average speed
BATTERY_CHECK_PERIOD = 2.0  # s
LAND_AT_END = True          # also land after a normal mission

# ---------------- recovery (NEW; replaces localControl) ----------------
TRIG_R = 0.28               # laser: obstacle closer than this in front -> RECOVERY. Set to real half-width + 5-8 cm
TRIG_ARC = math.radians(60) # "in front" = +/- this angle
RELEASE_R = 0.36            # laser phase ends when the nearest obstacle (any direction) is at least this far
HARD_RADIUS = 0.22          # real half-width + margin: the only inflation used while escaping
ESCAPE_CLEAR = robot_radius + 0.05   # map phase ends when map clearance at the robot is at least this
ESCAPE_MARGIN = 0.08        # escape goal is this much deeper into clear space, so the robot really crosses the line
REC_V = 0.06                # recovery speeds
REC_W = 0.5
REC_TIMEOUT = 8.0           # s; give up, blacklist the target, re-plan
MAX_REC_PER_TARGET = 2      # recoveries for the same target before it is blacklisted
MAX_NO_PATH = 3             # consecutive "frontiers exist but no path" before going home
STUCK_TIME = 4.0            # s without STUCK_DIST progress while commanding forward -> RECOVERY
STUCK_DIST = 0.05
PATH_CHECK_PERIOD = 1.0     # s; re-check the path ahead against the newest map
PATH_CHECK_AHEAD_M = 1.5
BLACKLIST_RADIUS_M = 0.5
BLACKLIST_TTL = 60.0        # s; blacklisted targets become available again after this
HOME_NEAR_M = 1.0           # if the start pose is inside inflation, stop at the nearest safe cell within this

# ---------------- room detection + room task (NEW) ----------------
ROOM_HALF = 1.0             # expected distance from the room centre to each of the 3 walls (2 x 2 m room)
ROOM_TOL = 0.25             # accepted error on that distance
ROOM_SIDE_OFFSETS = (-0.8, -0.4, 0.0, 0.4, 0.8)   # parallel rays per closed side: the wall must be seen along its length
ROOM_MIN_HITS = 4           # rays (of the 5) that must hit the wall for a side to count as closed
ROOM_END_CHECK = 0.4        # side walls must stop at the opening: no side wall this far past it (rejects dead-end corridors)
ROOM_OPEN_MIN = 1.4         # open side: no wall closer than this along the centre ray
ROOM_OPEN_KNOWN = 1.0       # ...and at least this much of it already mapped as free
ROOM_SEARCH_R = 3.0         # look for room centres within this distance of the robot
ROOM_ANGLE_STEP = math.pi / 2   # orientations tried; use math.radians(15) if rooms are not aligned with the map axes
ROOM_CHECK_PERIOD = 1.0     # s; how often the check runs (EXPLORING / TRACKING only)
ROOM_SPIN_W = 0.5           # rad/s for the 360 deg turn
ROOM_VISITED_R = 1.0        # a room centre within this of a finished/abandoned room is ignored
ROOM_MAX_ATTEMPTS = 2       # tries per room (a recovery on the way counts as a failed try)

_SQRT2 = 1.41421356
_NEIGHBORS = [(0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0),
              (1, 1, _SQRT2), (1, -1, _SQRT2), (-1, 1, _SQRT2), (-1, -1, _SQRT2)]
_chosen_targets = []        # [(x, y, count)]  memory used by MAX_REPEAT_TARGETS




def euler_from_quaternion(x,y,z,w):
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = math.atan2(t3, t4)
    return yaw_z


def reset_target_memory():
    """Call at the start of a mission if you restart exploration without restarting the node."""
    del _chosen_targets[:]


class TargetBlacklist:
    """NEW: targets that caused repeated recoveries. findClosestGroup already calls .contains()."""
    def __init__(self, radius=BLACKLIST_RADIUS_M, ttl=BLACKLIST_TTL):
        self.radius, self.ttl, self.items = radius, ttl, []

    def add(self, x, y, now=None):
        self.items.append((x, y, (now if now is not None else time.time()) + self.ttl))

    def contains(self, x, y, now=None):
        now = now if now is not None else time.time()
        self.items = [it for it in self.items if it[2] > now]
        return any(math.hypot(x - bx, y - by) < self.radius for bx, by, _ in self.items)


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
def fGroups(groups, min_cells=MIN_GROUP_CELLS):          # NEW-A: min_cells
    sorted_groups = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)
    kept = [g for g in sorted_groups if len(g[1]) >= min_cells]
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
        print(f"[SELECT] NONE: robot cell {cur} outside map {rows}x{cols} or no groups ({len(groups)})")
        return None

    if now is None:
        now = time.time()
    prev = prev_target if prev_target is not None else previous_target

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
    # CHANGED: cell centres (+0.5) instead of cell corners, so world -> cell -> world round-trips exactly
    world = [((p[1] + 0.5) * resolution + originX, (p[0] + 0.5) * resolution + originY) for p in best["path"]]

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


def path_blocked(costmap, res, ox, oy, path, start_index=0, robot_xy=None,
                 ahead_m=float("inf"), skip_m=0.0):
    """NEW: True if the path (from start_index, up to ahead_m along it) crosses a lethal cell (>= 100).
    The lethal stretch at the very start is ignored: that is the robot getting out of inflation, not a new wall."""
    pts = np.asarray([(p[0], p[1]) for p in path[start_index:]], dtype=float)
    if len(pts) < 2:
        return False
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    pts = pts[s <= ahead_m]
    if robot_xy is not None and skip_m > 0:
        pts = pts[np.hypot(pts[:, 0] - robot_xy[0], pts[:, 1] - robot_xy[1]) > skip_m]
    if len(pts) == 0:
        return False
    cols = np.clip(np.floor((pts[:, 0] - ox) / res).astype(int), 0, costmap.shape[1] - 1)
    rows = np.clip(np.floor((pts[:, 1] - oy) / res).astype(int), 0, costmap.shape[0] - 1)
    lethal = costmap[rows, cols] >= 100
    free_idx = np.flatnonzero(~lethal)
    if free_idx.size == 0:
        return False
    return bool(np.any(lethal[free_idx[0]:]))


def smooth_checked(path, matrix, res, ox, oy, factor):
    """NEW: B-spline smoothing, but fall back to the raw path if the smoothed one cuts a lethal cell."""
    sm = bspline_planning(path, len(path) * factor)
    if sm is path:
        return path
    if path_blocked(matrix, res, ox, oy, sm):
        print("[PATH] smoothed path cuts a lethal cell -> using raw path")
        return list(path)
    return sm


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

    adjacent_to_unknown = binary_dilation(unknown_mask, structure=struct_4)
    raw_frontiers = free_mask & adjacent_to_unknown

    lethal_mask = (matrix >= 99)

    # 8-connected expansion to catch diagonal wall proximity
    struct_8 = np.ones((3, 3), dtype=bool)
    wall_danger_zone = binary_dilation(lethal_mask, structure=struct_8)

    # 4. Filter out frontiers that touch walls
    valid_frontiers = raw_frontiers & (~wall_danger_zone)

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

    obstacles = grid >= OCC_THRESH          # CHANGED (was: (grid >= 100) | (grid == 1))

    if not np.any(obstacles):
        return costmap

    dist_map_meters = distance_transform_edt(~obstacles) * resolution

    lethal_mask = dist_map_meters <= robot_radius
    costmap[lethal_mask] = 100

    inflation_mask = (dist_map_meters > robot_radius) & (dist_map_meters <= inflation_radius)

    valid_inflation = inflation_mask & (grid != -1)

    normalized_dist = dist_map_meters[valid_inflation] - robot_radius

    gradient_costs = 99.0 * np.exp(-INFLATION_DECAY * normalized_dist)
    costmap[valid_inflation] = np.clip(gradient_costs, 1, 99).astype(np.int8)

    return costmap


def clearance_map(grid, resolution):
    """NEW: distance (m) from every cell to the nearest real wall (no inflation)."""
    obstacles = grid >= OCC_THRESH
    if not np.any(obstacles):
        return np.full(grid.shape, np.inf)
    return distance_transform_edt(~obstacles) * resolution


def plan_escape(grid, clear, row, col):
    """NEW: shortest path out of the inflation, planned on a map inflated only by HARD_RADIUS.
    Returns [(row, col), ...] or None."""
    m = np.where(clear < HARD_RADIUS, 100, 0).astype(np.int16)
    m[grid == -1] = 100
    m[row, col] = 0
    f = _CostField(m, (row, col), 0.0)
    if not f.valid:
        return None
    rr, cc = np.nonzero((clear >= ESCAPE_CLEAR + ESCAPE_MARGIN) & (f.idx >= 0) & (grid != -1))   # aim a bit past the line
    if rr.size == 0:
        return None
    d = f.dist[f.idx[rr, cc]]
    k = int(np.argmin(d))
    if not np.isfinite(d[k]):
        return None
    return f.path_to((int(rr[k]), int(cc[k])))


def _ray(grid, res, ox, oy, x, y, ang, max_d):
    """Walk along a ray on the occupancy grid.
    Returns (distance to the first wall cell or inf, distance to the first unknown cell or inf)."""
    d = np.arange(0.0, max_d, res * 0.5)
    cols = np.floor((x + d * math.cos(ang) - ox) / res).astype(int)
    rows = np.floor((y + d * math.sin(ang) - oy) / res).astype(int)
    inside = (rows >= 0) & (rows < grid.shape[0]) & (cols >= 0) & (cols < grid.shape[1])
    vals = np.full(d.size, -1, dtype=np.int16)
    vals[inside] = grid[rows[inside], cols[inside]]
    wall = vals >= OCC_THRESH
    unknown = vals < 0
    wall_d = float(d[np.argmax(wall)]) if wall.any() else float("inf")
    unknown_d = float(d[np.argmax(unknown)]) if unknown.any() else float("inf")
    return wall_d, unknown_d


def _u_shape(grid, res, ox, oy, x, y, theta):
    """Is (x, y) the centre of a room that is closed on 3 sides and open towards angle theta?
    Checks: back + both side walls at ~ROOM_HALF along most of their length, the open side free,
    and the side walls ending at the opening.
    Returns (error, (cx, cy)) with a refined centre, or None."""
    dist = {}
    for name, a in (("back", theta + math.pi), ("left", theta + math.pi / 2), ("right", theta - math.pi / 2)):
        hits = []
        for off in ROOM_SIDE_OFFSETS:                       # parallel rays, shifted along the wall
            px = x + off * math.cos(a + math.pi / 2)
            py = y + off * math.sin(a + math.pi / 2)
            wd, ud = _ray(grid, res, ox, oy, px, py, a, ROOM_HALF + ROOM_TOL + 0.1)
            if abs(wd - ROOM_HALF) <= ROOM_TOL and ud > wd:  # wall at ~1 m, seen through mapped free space
                hits.append(wd)
        if len(hits) < ROOM_MIN_HITS:
            return None
        dist[name] = float(np.median(hits))

    wd, ud = _ray(grid, res, ox, oy, x, y, theta, ROOM_OPEN_MIN)   # the open side
    if wd < ROOM_OPEN_MIN or ud < ROOM_OPEN_KNOWN:
        return None

    # a room's side walls end at the opening; a dead-end corridor's walls keep going
    ex = x + (ROOM_HALF + ROOM_END_CHECK) * math.cos(theta)
    ey = y + (ROOM_HALF + ROOM_END_CHECK) * math.sin(theta)
    for a in (theta + math.pi / 2, theta - math.pi / 2):
        wd, ud = _ray(grid, res, ox, oy, ex, ey, a, ROOM_HALF + ROOM_TOL)
        if wd < ROOM_HALF + ROOM_TOL or ud < ROOM_HALF + ROOM_TOL:   # wall continues, or not mapped yet
            return None

    shift_lr = (dist["left"] - dist["right"]) / 2.0        # move to the middle between the side walls
    shift_back = dist["back"] - ROOM_HALF                  # and ROOM_HALF from the back wall
    cx = x + shift_lr * math.cos(theta + math.pi / 2) + shift_back * math.cos(theta + math.pi)
    cy = y + shift_lr * math.sin(theta + math.pi / 2) + shift_back * math.sin(theta + math.pi)
    err = abs((dist["left"] + dist["right"]) / 2.0 - ROOM_HALF) + abs(shift_lr) + abs(shift_back)
    return err, (cx, cy)


def check_room(grid, res, ox, oy, rx, ry, skip=()):
    """Look for a ~2 x 2 m room closed on 3 sides near the robot (rx, ry).
    skip: [(x, y), ...] room centres already done or abandoned.
    Returns the room centre (x, y) in world coordinates, or None."""
    from scipy.ndimage import maximum_filter
    clear = clearance_map(grid, res)
    H, W = grid.shape
    rc = int(math.floor((ry - oy) / res)); cc = int(math.floor((rx - ox) / res))
    R = int(ROOM_SEARCH_R / res)
    r0, r1, c0, c1 = max(0, rc - R), min(H, rc + R + 1), max(0, cc - R), min(W, cc + R + 1)
    if r0 >= r1 or c0 >= c1:
        return None
    sub = clear[r0:r1, c0:c1]
    g = grid[r0:r1, c0:c1]
    # candidate centres: mapped free, about ROOM_HALF from the nearest wall, on the clearance ridge
    ridge = sub >= maximum_filter(sub, size=7) - 1e-6
    cand = (g >= 0) & (g < OCC_THRESH) & (np.abs(sub - ROOM_HALF) <= ROOM_TOL) & ridge
    rr, ccs = np.nonzero(cand)
    keep = (rr % 2 == 0) & (ccs % 2 == 0)                   # every 2nd cell is enough
    rr, ccs = rr[keep] + r0, ccs[keep] + c0

    best = None
    thetas = np.arange(0.0, 2 * math.pi - 1e-6, ROOM_ANGLE_STEP)
    for r, c in zip(rr, ccs):
        x, y = (c + 0.5) * res + ox, (r + 0.5) * res + oy
        for th in thetas:
            out = _u_shape(grid, res, ox, oy, x, y, float(th))
            if out is None:
                continue
            err, (cx, cy) = out
            if any(math.hypot(cx - sx, cy - sy) < ROOM_VISITED_R for sx, sy in skip):
                continue
            if best is None or err < best[0]:
                best = (err, (cx, cy))
    return best[1] if best else None


def scan_sector_min(msg, center, half_width):
    """NEW: smallest valid range in the sector [center - half_width, center + half_width] (robot frame, rad).
    Uses angle_min / angle_increment and ignores inf, nan and out-of-range readings (e.g. 0.0)."""
    r = np.asarray(msg.ranges, dtype=float)
    if r.size == 0:
        return float("inf")
    a = msg.angle_min + np.arange(r.size) * msg.angle_increment
    ok = (np.isfinite(r) & (r > max(msg.range_min, 0.01)) & (r < msg.range_max)
          & (np.abs(_pp_wrap(a - center)) <= half_width))
    return float(r[ok].min()) if ok.any() else float("inf")


def closest_obstacle(msg):
    """NEW: (range, angle) of the nearest valid laser return, angle in the robot frame."""
    r = np.asarray(msg.ranges, dtype=float)
    if r.size == 0:
        return float("inf"), 0.0
    a = msg.angle_min + np.arange(r.size) * msg.angle_increment
    ok = np.isfinite(r) & (r > max(msg.range_min, 0.01)) & (r < msg.range_max)
    if not ok.any():
        return float("inf"), 0.0
    k = int(np.argmin(np.where(ok, r, np.inf)))
    return float(r[k]), _pp_wrap(float(a[k]))


# ======================================================================
#  NEW-A: arena zone.  zone = (entry_x, entry_y, direction into the arena)
# ======================================================================
def zone_uv(shape, res, ox, oy, zone):
    """For every cell: u = metres past the entry line, v = metres left of the centre line."""
    ex, ey, th = zone
    rows, cols = np.indices(shape)
    dx = (cols + 0.5) * res + ox - ex
    dy = (rows + 0.5) * res + oy - ey
    return (dx * math.cos(th) + dy * math.sin(th),
            -dx * math.sin(th) + dy * math.cos(th))


def arena_mask(shape, res, ox, oy, zone):
    u, v = zone_uv(shape, res, ox, oy, zone)
    return ((u >= -ZONE_MARGIN) & (u <= ARENA_SIZE + ZONE_MARGIN)
            & (np.abs(v) <= ARENA_SIZE / 2 + ZONE_MARGIN))


def lane_mask(shape, res, ox, oy, zone, half):
    u, v = zone_uv(shape, res, ox, oy, zone)
    return (u >= -(ENTRY_DIST + 0.5)) & (u <= ENTRY_INSIDE + 1.0) & (np.abs(v) <= half)


def exploration(data,width,height,resolution,column,row,originX,originY,yaw=None, prev_target=None,
                blacklist=None, mask=None, min_cells=MIN_GROUP_CELLS):
    """CHANGED: returns (costmap, path, status) with status in "OK", "NO_FRONTIERS", "NO_PATH".
    Before, "frontiers exist but none reachable" also returned -1 and the robot went home."""
    global pathGlobal
    grid = np.array(data, dtype=np.int8).reshape((height, width)).copy()
    costmap = inflate_costmap_gradient(grid, resolution) #inflates the obstacles
    costmap[row][column] = 0 #makes robots position free
    unknown_mask = (grid == -1)
    frontier_grid = frontierB(np.copy(costmap))
    if mask is not None:                                   # NEW-A: no frontiers outside the arena
        frontier_grid[(~mask) & (frontier_grid == -2)] = 0
    frontier_grid, groups = assign_groups(frontier_grid)
    groups = fGroups(groups, min_cells)
    if len(groups) == 0: #see if frontiers left to search in that groups
        path, status = -1, "NO_FRONTIERS"
    else:
        astar_matrix = np.copy(costmap)
        astar_matrix[astar_matrix < 0] = 100  # Treat unexplored areas as walls
        if mask is not None:                               # NEW-A: no paths outside the arena
            astar_matrix[~mask] = 100
            astar_matrix[row, column] = 0

        path = findClosestGroup(
            matrix=astar_matrix,
            groups=groups,
            current=(row, column),
            resolution=resolution,
            originX=originX,
            originY=originY,
            heading=yaw,
            unknown=unknown_mask,
            prev_target=prev_target,
            blacklist=blacklist
        )

        if path is not None:
            path = smooth_checked(path, astar_matrix, resolution, originX, originY, 5)
            status = "OK"
        else:
            path, status = -1, "NO_PATH"

    pathGlobal = path
    return costmap, path, status


class navigationControl(Node):
    def __init__(self):
        super().__init__('Exploration')
        self.subscription = self.create_subscription(OccupancyGrid,'map',self.map_callback,10)
        self.subscription = self.create_subscription(Odometry,'odom',self.odom_callback,qos_profile_sensor_data)
        self.subscription = self.create_subscription(LaserScan,'scan',self.scan_callback,qos_profile_sensor_data)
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
        self.enter_room=False

        # NEW
        self.map_data = None
        self.odom_data = None
        self.scan_data = None
        self._map_msg = None          # map message currently unpacked into self.grid etc.
        self.grid = None
        self.path = None
        self.i = 0
        self.state = RobotState.EXPLORING
        self.blacklist = TargetBlacklist()
        self.rec_counts = {}          # target (rounded) -> number of recoveries
        self.no_path_count = 0
        self.home_fail = 0
        self.resume_state = RobotState.EXPLORING
        self.rec_phase = None
        self.rec_t0 = 0.0
        self.rec_path = None
        self.rec_target = None
        self.stuck_anchor = None
        self.last_path_check = 0.0
        self.last_room_check = 0.0
        self.rooms_done = []          # [(x, y)] rooms visited (or given up on)
        self.room_attempts = []       # [[x, y, n]]
        self.room_centre = None
        self.room_phase = None
        self.spin_acc = 0.0
        self.spin_last = 0.0
        # NEW-A
        self.initial_yaw = 0.0
        self.zone = None
        self.entered = False
        self.t_start = None
        self.min_cells = MIN_GROUP_CELLS
        # NEW-B
        self.drone_ready = False
        self.battery = None           # smoothed percent, 0..100
        self.battery_raw = deque(maxlen=10)
        self.battery_start = None     # (time, percent)
        self.battery_return = False
        self.last_battery_check = 0.0
        self.travelled = 0.0
        self.last_xy = None
        self.create_subscription(Bool, 'drone_ready', self.ready_callback, 10)
        self.create_subscription(BatteryState, 'battery', self.battery_callback, qos_profile_sensor_data)
        self.land_pub = self.create_publisher(Bool, 'land_request', 10)

        print("[INFO] EXPLORATION MODE ACTIVE2")
        threading.Thread(target=self.exp, daemon=True).start() #run a thread parallel to the topics data flow .


    def exp(self):
        global previous_target
        rate = self.create_rate(10)

        while rclpy.ok():
            if self.state == RobotState.MISSION_COMPLETE:      # NEW-B: keep asking to land
                self.stop_robot()
                msg = Bool()
                msg.data = bool(LAND_AT_END or self.battery_return)
                self.land_pub.publish(msg)
                rate.sleep()
                continue

            if self.map_data is None or self.odom_data is None or self.scan_data is None \
                    or self.initial_pose is None or not self.drone_ready \
                    or (BATTERY_REQUIRED and self.battery is None):
                rate.sleep()
                continue
            self._load_map()     # NEW: one consistent map snapshot per loop
            self.update_zone()   # NEW-A
            self.battery_check() # NEW-B

            # # NEW: room check, ~1 Hz, only while exploring
            # if self.state in (RobotState.EXPLORING, RobotState.TRACKING) and \
            #         time.time() - self.last_room_check > ROOM_CHECK_PERIOD:
            #     self.last_room_check = time.time()
            #     centre = check_room(self.grid, self.resolution, self.originX, self.originY,
            #                         self.x, self.y, skip=self.rooms_done)
            #     if centre is not None:
            #         self.start_room_task(centre)

            if self.state == RobotState.EXPLORING:
                if not self.entered and not self.Mission_complete:      # NEW-A
                    self.entry_step()
                else:
                    self.explore_step()

            elif self.state == RobotState.TRACKING:
                previous_target = (self.path[-1][0], self.path[-1][1])
                result = self.follow_path()
                if result == "arrived":
                    print("[INFO] TARGET REACHED")
                    self.state = RobotState.EXPLORING
                elif result == "replan":
                    print("[INFO] path ahead is blocked on the new map -> re-planning")
                    self.state = RobotState.EXPLORING

            elif self.state == RobotState.RECOVERY:
                self.recovery_step()

            elif self.state == RobotState.RETURNING_HOME:
                if not self.returning_home:
                    self.get_logger().info("PLANNING RETURN TO STARTING POSE...")
                    self.returning_home = True
                    self.Mission_complete = False

                    if math.hypot(self.x - self.initial_pose[0], self.y - self.initial_pose[1]) < target_error:
                        self.get_logger().info("[FSM] already at the start pose")
                        self.stop_robot()
                        self.state = RobotState.MISSION_COMPLETE
                        continue

                    start_row, start_col = self.world_to_cell(self.initial_pose[0], self.initial_pose[1])
                    curr_row, curr_col = self.world_to_cell(self.x, self.y)

                    grid_data = inflate_costmap_gradient(self.grid, self.resolution)
                    self.costmap = grid_data.copy()
                    grid_data[curr_row][curr_col] = 0
                    grid_data[grid_data < 0] = 100

                    home_path = astar(grid_data, (curr_row, curr_col), (start_row, start_col))
                    if not home_path:
                        # start pose itself is lethal (e.g. robot started next to a wall) or cut off:
                        # go to the reachable cell nearest to it, if that is within HOME_NEAR_M
                        field = _CostField(grid_data, (curr_row, curr_col), step_friction)
                        if field.valid:
                            reach = np.isfinite(field.dist)
                            rc = field.coords[reach]
                            if len(rc):
                                eu = np.hypot(rc[:, 0] - start_row, rc[:, 1] - start_col) * self.resolution
                                k = int(np.argmin(eu))
                                if eu[k] <= HOME_NEAR_M:
                                    self.get_logger().warn(f"start pose not reachable; stopping {eu[k]:.2f} m from it")
                                    home_path = field.path_to((int(rc[k][0]), int(rc[k][1])))
                    if home_path and len(home_path) > 1:
                        self.home_fail = 0
                        self.path = [((p[1] + 0.5) * self.resolution + self.originX,
                                      (p[0] + 0.5) * self.resolution + self.originY) for p in home_path]
                        self.path = smooth_checked(self.path, grid_data, self.resolution,
                                                   self.originX, self.originY, 3)
                        self.i = 0
                        self.stuck_anchor = None
                        self.last_path_check = time.time()
                        self.publish_path(self.path)
                        self.r, self.c = self.world_to_cell(self.path[-1][0], self.path[-1][1])
                        print(f"[HOME TARGET] World (X, Y): ({self.path[-1][0]:.2f}m, {self.path[-1][1]:.2f}m) | "
                              f"Grid (Row, Col): ({self.r}, {self.c})")
                    else:
                        self.home_fail += 1
                        if self.home_fail > MAX_NO_PATH:
                            self.get_logger().warn("Could not plan home trajectory. Stopping.")
                            self.stop_robot()
                            self.state = RobotState.MISSION_COMPLETE
                        else:
                            self.enter_recovery("no path home")   # resumes RETURNING_HOME and re-plans
                else:
                    if isinstance(self.path, list) and len(self.path) > 1:
                        result = self.follow_path()
                        if result == "arrived":
                            self.get_logger().info("[FSM] SAFELY ARRIVED HOME! Transitioning to MISSION_COMPLETE...")
                            self.state = RobotState.MISSION_COMPLETE
                        elif result == "replan":
                            self.returning_home = False
                    else:
                        self.returning_home = False

            elif self.state == RobotState.CUSTOM_TASK:
                self.custom_task()

            rate.sleep()     # CHANGED: one sleep per loop for every state (some branches used to spin without sleeping)


    # ------------------------------------------------------------------
    #  NEW-B: battery safety
    # ------------------------------------------------------------------
    def ready_callback(self, msg):
        self.drone_ready = msg.data

    def battery_callback(self, msg):
        p = msg.percentage                        # 0..1
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            return
        self.battery_raw.append(p * 100.0)
        self.battery = float(np.median(self.battery_raw))

    def home_distance(self):
        """Path length home in metres (straight line x 1.5 if no path is known)."""
        hx, hy = self.initial_pose
        fallback = 1.5 * math.hypot(self.x - hx, self.y - hy)
        row, col = self.world_to_cell(self.x, self.y)
        cm = inflate_costmap_gradient(self.grid, self.resolution)
        cm[cm < 0] = 100
        cm[row, col] = 0
        field = _CostField(cm, (row, col), 0.0)
        if not field.valid:
            return fallback
        reach = np.isfinite(field.dist)
        rc, dist = field.coords[reach], field.dist[reach]
        hr, hc = self.world_to_cell(hx, hy)
        eu = np.hypot(rc[:, 0] - hr, rc[:, 1] - hc) * self.resolution
        k = int(np.argmin(eu))
        if eu[k] > HOME_NEAR_M:
            return fallback
        return float(dist[k]) * self.resolution

    def battery_check(self):
        if self.battery is None:
            return
        now = time.time()
        if self.last_xy is not None:
            step = math.hypot(self.x - self.last_xy[0], self.y - self.last_xy[1])
            if step < 0.5:                        # ignore map jumps
                self.travelled += step
        self.last_xy = (self.x, self.y)
        if now - self.last_battery_check < BATTERY_CHECK_PERIOD:
            return
        self.last_battery_check = now
        if self.battery_start is None:
            self.battery_start = (now, self.battery)

        if self.battery <= CRITICAL_PCT:
            self.get_logger().warn(f"[BATTERY] {self.battery:.0f}% CRITICAL -> landing here")
            self.battery_return = True
            self.stop_robot()
            self.state = RobotState.MISSION_COMPLETE
            return
        if self.battery_return or self.state == RobotState.RETURNING_HOME:
            return

        t0, p0 = self.battery_start
        flying = now - t0
        drain = DRAIN_DEFAULT
        if flying > 60.0:
            drain = max(drain, (p0 - self.battery) / flying)
        avg_speed = self.travelled / flying if flying > 30.0 else MIN_RETURN_SPEED
        avg_speed = min(speed, max(MIN_RETURN_SPEED, avg_speed))
        dist = self.home_distance()
        seconds = RETURN_SAFETY * dist / avg_speed
        needed = RESERVE_PCT + LANDING_PCT + drain * seconds

        if self.battery <= needed:
            self.get_logger().warn(f"[BATTERY] {self.battery:.0f}% <= {needed:.0f}% needed "
                                   f"({dist:.1f} m from home) -> RETURNING")
            self.battery_return = True
            self.returning_home = False
            self.stop_robot()
            if self.state == RobotState.RECOVERY:
                self.resume_state = RobotState.RETURNING_HOME
            else:
                self.path = None
                self.room_phase = None
                self.state = RobotState.RETURNING_HOME

    # ------------------------------------------------------------------
    #  NEW-A: arena entry and exploring
    # ------------------------------------------------------------------
    def update_zone(self):
        if self.zone is None:
            th = self.initial_yaw + ENTRY_ANGLE
            self.zone = (self.initial_pose[0] + ENTRY_DIST * math.cos(th),
                         self.initial_pose[1] + ENTRY_DIST * math.sin(th), th)
            self.t_start = time.time()
        ex, ey, th = self.zone
        u = (self.x - ex) * math.cos(th) + (self.y - ey) * math.sin(th)
        v = -(self.x - ex) * math.sin(th) + (self.y - ey) * math.cos(th)
        if not self.entered and u >= 0.5 and abs(v) <= ARENA_SIZE / 2:
            self.entered = True
            print("[ENTRY] inside the arena")

    def start_path(self, path):
        self.path = path
        self.i = 0
        self.stuck_anchor = None
        self.last_path_check = time.time()
        self.r, self.c = self.world_to_cell(path[-1][0], path[-1][1])
        self.publish_path(path)
        self.state = RobotState.TRACKING
        print(f"[TARGET] World ({path[-1][0]:.2f}, {path[-1][1]:.2f}), robot ({self.x:.2f}, {self.y:.2f})")

    def entry_step(self):
        """Drive to a point just inside the arena, planning only inside the entry lane."""
        if time.time() - self.t_start > ENTRY_TIMEOUT:
            print("[ENTRY] could not get into the arena -> going home")
            self.state = RobotState.RETURNING_HOME
            return

        row, col = self.world_to_cell(self.x, self.y)
        self.costmap = inflate_costmap_gradient(self.grid, self.resolution)
        self.publish_costmap(self.costmap)
        ex, ey, th = self.zone
        gx = ex + ENTRY_INSIDE * math.cos(th)
        gy = ey + ENTRY_INSIDE * math.sin(th)
        now_d = math.hypot(gx - self.x, gy - self.y)

        for half in LANE_HALVES:
            m = self.costmap.copy()
            m[m < 0] = 100
            m[~lane_mask(m.shape, self.resolution, self.originX, self.originY, self.zone, half)] = 100
            m[row, col] = 0
            field = _CostField(m, (row, col), step_friction)
            if not field.valid:
                continue
            rc = field.coords[np.isfinite(field.dist)]
            d = np.hypot((rc[:, 1] + 0.5) * self.resolution + self.originX - gx,
                         (rc[:, 0] + 0.5) * self.resolution + self.originY - gy)
            k = int(np.argmin(d))
            if d[k] > now_d - 0.3:          # this lane gets us no closer: try a wider one
                continue
            cells = field.path_to((int(rc[k][0]), int(rc[k][1])))
            if not cells or len(cells) < 2:
                continue
            path = [self.cell_to_world(r, c) for r, c in cells]
            self.start_path(smooth_checked(path, m, self.resolution, self.originX, self.originY, 3))
            return

        self.stop_robot()                   # nothing yet: wait for the map, until ENTRY_TIMEOUT

    def explore_step(self):
        row, column = self.world_to_cell(self.x, self.y)
        mask = None
        if self.entered:
            mask = arena_mask(self.grid.shape, self.resolution, self.originX, self.originY, self.zone)
        self.costmap, path, status = exploration(
            self.grid, self.width, self.height, self.resolution, column, row,
            self.originX, self.originY, yaw=self.yaw, prev_target=previous_target,
            blacklist=self.blacklist, mask=mask, min_cells=self.min_cells)
        self.publish_costmap(self.costmap)

        if self.Mission_complete:
            print("[INFO] MISSION COMPLETE OVERRIDE -> going home")
            self.state = RobotState.RETURNING_HOME
            return

        if status == "OK":
            self.no_path_count = 0
            self.start_path(path)
            return

        # last cutoff: ran out too early, so allow small frontiers and forget rejected targets
        if time.time() - self.t_start < MIN_MISSION_TIME and self.min_cells > MIN_GROUP_CELLS_LAST:
            print(f"[INFO] {status} too early -> allowing small frontiers")
            self.min_cells = MIN_GROUP_CELLS_LAST
            self.blacklist.items.clear()
            self.rec_counts.clear()
            reset_target_memory()
            self.no_path_count = 0
            return

        if status == "NO_PATH":
            self.no_path_count += 1
            if self.no_path_count <= MAX_NO_PATH:
                self.enter_recovery("no path to any frontier")
                return
        print(f"[INFO] EXPLORATION COMPLETED ({status}) -> going home")
        self.state = RobotState.RETURNING_HOME

    # ------------------------------------------------------------------
    #  NEW helpers
    # ------------------------------------------------------------------
    def _load_map(self):
        """Unpack the newest map message once, so width/height/data always belong to the same message."""
        m = self.map_data
        if m is self._map_msg:
            return
        self._map_msg = m
        self.resolution = m.info.resolution
        self.originX = m.info.origin.position.x
        self.originY = m.info.origin.position.y
        self.width = m.info.width
        self.height = m.info.height
        self.data = m.data
        self.grid = np.array(m.data, dtype=np.int8).reshape((self.height, self.width))

    def world_to_cell(self, x, y):
        """floor + clamp (int() rounds toward zero, which is one cell off for negative coordinates)."""
        c = int(math.floor((x - self.originX) / self.resolution))
        r = int(math.floor((y - self.originY) / self.resolution))
        return min(max(r, 0), self.height - 1), min(max(c, 0), self.width - 1)

    def cell_to_world(self, r, c):
        return (c + 0.5) * self.resolution + self.originX, (r + 0.5) * self.resolution + self.originY

    def publish_vw(self, v, w):
        twist = Twist()
        twist.linear.x = float(v)
        twist.angular.z = float(w)
        self.publisher.publish(twist)

    def update_stuck(self, v_cmd):
        """True if the robot has been told to drive forward for STUCK_TIME without moving STUCK_DIST."""
        now = time.time()
        if v_cmd < 0.03 or self.stuck_anchor is None:          # spinning / stopped: restart the window
            self.stuck_anchor = (now, self.x, self.y)
            return False
        t0, x0, y0 = self.stuck_anchor
        if math.hypot(self.x - x0, self.y - y0) > STUCK_DIST:
            self.stuck_anchor = (now, self.x, self.y)
            return False
        return now - t0 > STUCK_TIME

    def follow_path(self):
        """Shared by TRACKING and RETURNING_HOME. Returns "arrived", "recovery", "replan" or "ok"."""
        end = self.path[-1]
        if abs(self.x - end[0]) < target_error and abs(self.y - end[1]) < target_error:
            self.stop_robot()
            return "arrived"

        if scan_sector_min(self.scan_data, 0.0, TRIG_ARC) < TRIG_R:
            self.enter_recovery("obstacle ahead (laser)")
            return "recovery"

        now = time.time()
        if now - self.last_path_check > PATH_CHECK_PERIOD:
            self.last_path_check = now
            self.costmap = inflate_costmap_gradient(self.grid, self.resolution)
            self.publish_costmap(self.costmap)
            if path_blocked(self.costmap, self.resolution, self.originX, self.originY, self.path,
                            start_index=self.i, robot_xy=(self.x, self.y),
                            ahead_m=PATH_CHECK_AHEAD_M, skip_m=0.3):
                self.stop_robot()
                return "replan"

        v, w, self.i = pure_pursuit(self.x, self.y, self.yaw, self.path, self.i,
                                    costmap=self.costmap, res=self.resolution,
                                    ox=self.originX, oy=self.originY)
        if self.update_stuck(v):
            self.enter_recovery("stuck: no progress")
            return "recovery"
        self.publish_vw(v, w)
        return "ok"

    # ------------------------------------------------------------------
    #  NEW: RECOVERY (replaces localControl)
    #  LASER phase: move away from the nearest real obstacle until it is RELEASE_R away
    #  MAP phase:   if still inside lethal inflation, follow an escape path planned with HARD_RADIUS only
    #  then:        drop the old path and go back to EXPLORING / RETURNING_HOME, which re-plans from scratch
    # ------------------------------------------------------------------
    def enter_recovery(self, reason):
        self.get_logger().warn(f"[RECOVERY] {reason}")
        self.resume_state = (RobotState.RETURNING_HOME if self.state == RobotState.RETURNING_HOME
                             else RobotState.EXPLORING)
        self.rec_target = None
        if self.state == RobotState.TRACKING and isinstance(self.path, list) and self.path:
            tx, ty = self.path[-1]
            self.rec_target = (tx, ty)
            key = (round(tx / 0.3), round(ty / 0.3))
            self.rec_counts[key] = self.rec_counts.get(key, 0) + 1
            if self.rec_counts[key] >= MAX_REC_PER_TARGET:
                print(f"[RECOVERY] target ({tx:.2f},{ty:.2f}) caused {self.rec_counts[key]} recoveries -> blacklisted")
                self.blacklist.add(tx, ty)
                self.rec_counts[key] = 0
        self.path = None
        self.rec_path = None
        _pp["v"] = 0.0
        _pp["key"] = None
        self.stop_robot()
        self.rec_phase = "LASER"
        self.rec_t0 = time.time()
        self.stuck_anchor = None
        self.state = RobotState.RECOVERY

    def finish_recovery(self):
        self.stop_robot()
        self.path = None
        self.rec_path = None
        self.rec_phase = None
        if self.resume_state == RobotState.RETURNING_HOME:
            self.returning_home = False          # forces the home path to be planned again
        self.get_logger().info(f"[RECOVERY] done -> {self.resume_state.name}")
        self.state = self.resume_state

    def drive_to(self, tx, ty):
        """Small go-to-point controller for recovery: turn, then drive; reverses if the point is behind."""
        alpha = _pp_wrap(math.atan2(ty - self.y, tx - self.x) - self.yaw)
        if abs(alpha) > math.radians(135):
            return -REC_V, max(-REC_W, min(REC_W, 1.5 * _pp_wrap(alpha - math.pi)))
        if abs(alpha) > math.radians(45):
            return 0.0, math.copysign(REC_W, alpha)
        return REC_V, max(-REC_W, min(REC_W, 1.5 * alpha))

    def recovery_step(self):
        now = time.time()
        if now - self.rec_t0 > REC_TIMEOUT:
            self.get_logger().warn("[RECOVERY] timeout")
            if self.rec_target is not None:
                self.blacklist.add(*self.rec_target)
            return self.finish_recovery()

        # ---- LASER phase: get physical clearance
        if self.rec_phase == "LASER":
            d, a = closest_obstacle(self.scan_data)
            if d >= RELEASE_R:
                self.rec_phase = "MAP"
                self.stop_robot()
                return
            away = _pp_wrap(a + math.pi)                      # direction away from the obstacle
            if abs(away) < math.radians(60):                  # away is roughly ahead -> drive forward
                v, w = REC_V, 1.5 * away
            elif abs(away) > math.radians(120) and \
                    scan_sector_min(self.scan_data, math.pi, math.radians(35)) > TRIG_R * 0.8:
                v, w = -REC_V, 1.5 * _pp_wrap(away - math.pi)  # away is behind and rear is clear -> reverse
            else:
                v, w = 0.0, math.copysign(REC_W, away)        # turn until "away" is ahead or behind
            self.publish_vw(v, max(-REC_W, min(REC_W, w)))
            return

        # ---- MAP phase: get out of the lethal inflation if still inside it
        row, col = self.world_to_cell(self.x, self.y)
        clear = clearance_map(self.grid, self.resolution)
        if clear[row, col] >= ESCAPE_CLEAR:
            return self.finish_recovery()

        if self.rec_path is None:
            cells = plan_escape(self.grid, clear, row, col)
            if not cells or len(cells) < 2:
                self.get_logger().warn("[RECOVERY] no escape path")
                if self.rec_target is not None:
                    self.blacklist.add(*self.rec_target)
                return self.finish_recovery()
            self.rec_path = [self.cell_to_world(r, c) for r, c in cells]

        # follow the escape path: aim at the first point at least 0.15 m away
        tx, ty = self.rec_path[-1]
        for px, py in self.rec_path:
            if math.hypot(px - self.x, py - self.y) >= 0.15:
                tx, ty = px, py
                break
        if math.hypot(self.rec_path[-1][0] - self.x, self.rec_path[-1][1] - self.y) < 0.03:
            self.rec_path = None                              # reached its end but still not clear: plan again
            self.stop_robot()
            return
        v, w = self.drive_to(tx, ty)
        self.publish_vw(v, w)

    # ------------------------------------------------------------------
    #  callbacks
    # ------------------------------------------------------------------
    def scan_callback(self,msg):
        self.scan_data = msg
        self.scan = msg.ranges

    def map_callback(self,msg):
        self.map_data = msg            # CHANGED: unpacked in _load_map() by the planning thread

    def odom_callback(self,msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        self.yaw = euler_from_quaternion(msg.pose.pose.orientation.x,msg.pose.pose.orientation.y,
        msg.pose.pose.orientation.z,msg.pose.pose.orientation.w)
        self.odom_data = msg           # set last, so x/y/yaw exist once the loop sees odom_data

        if self.initial_pose is None:
            self.initial_yaw = self.yaw        # NEW-A: set before initial_pose
            self.initial_pose = (self.x, self.y)
            self.get_logger().info(f"Recorded Start Pose: x={self.x:.2f}, y={self.y:.2f}")

    def mission_complete_callback(self,msg):
        self.Mission_complete= msg.status

    def stop_robot(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.publisher.publish(twist)

    # ------------------------------------------------------------------
    #  NEW: room task (CUSTOM_TASK): go to the room centre, turn 360 deg, back to EXPLORING
    # ------------------------------------------------------------------
    def start_room_task(self, centre):
        for rec in self.room_attempts:
            if math.hypot(centre[0] - rec[0], centre[1] - rec[1]) < ROOM_VISITED_R:
                rec[2] += 1
                n = rec[2]
                break
        else:
            self.room_attempts.append([centre[0], centre[1], 1])
            n = 1
        if n >= ROOM_MAX_ATTEMPTS:
            self.rooms_done.append(centre)          # last try: never pick this room again
        self.get_logger().info(f"[ROOM] room found, centre ({centre[0]:.2f},{centre[1]:.2f}), try {n}")
        self.room_centre = centre
        self.room_phase = "GOTO"
        self.path = None
        _pp["v"] = 0.0
        self.stop_robot()
        self.state = RobotState.CUSTOM_TASK

    def finish_room_task(self, ok):
        self.stop_robot()
        if ok:
            self.rooms_done.append(self.room_centre)
            self.get_logger().info(f"[ROOM] done at ({self.room_centre[0]:.2f},{self.room_centre[1]:.2f}) -> EXPLORING")
        else:
            self.get_logger().warn("[ROOM] could not reach the room centre -> EXPLORING")
        self.path = None
        self.room_phase = None
        self.state = RobotState.EXPLORING

    def custom_task(self):
        if self.room_phase == "GOTO":
            if self.path is None:
                curr_row, curr_col = self.world_to_cell(self.x, self.y)
                goal_row, goal_col = self.world_to_cell(*self.room_centre)
                cm = inflate_costmap_gradient(self.grid, self.resolution)
                self.costmap = cm.copy()
                cm[curr_row][curr_col] = 0
                cm[cm < 0] = 100
                cells = astar(cm, (curr_row, curr_col), (goal_row, goal_col))
                if not cells or len(cells) < 2:
                    if cells and len(cells) == 1:              # already on the centre cell
                        self.room_phase, self.spin_acc, self.spin_last = "SPIN", 0.0, self.yaw
                        return
                    return self.finish_room_task(False)
                self.path = smooth_checked([self.cell_to_world(r, c) for r, c in cells], cm,
                                           self.resolution, self.originX, self.originY, 3)
                self.i = 0
                self.stuck_anchor = None
                self.last_path_check = time.time()
                self.publish_path(self.path)

            result = self.follow_path()                         # same safety checks / recovery as TRACKING
            if result == "arrived":
                self.get_logger().info("[ROOM] at centre, turning 360 deg")
                self.room_phase, self.spin_acc, self.spin_last = "SPIN", 0.0, self.yaw
            elif result == "replan":
                self.path = None
            # "recovery": follow_path already switched to RECOVERY, which resumes EXPLORING;
            # the room is found again by check_room (up to ROOM_MAX_ATTEMPTS tries)

        elif self.room_phase == "SPIN":
            self.spin_acc += abs(_pp_wrap(self.yaw - self.spin_last))
            self.spin_last = self.yaw
            if self.spin_acc >= 2 * math.pi:
                return self.finish_room_task(True)
            self.publish_vw(0.0, ROOM_SPIN_W)

        else:
            self.stop_robot()
            self.state = RobotState.EXPLORING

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

        msg.data = np.asarray(costmap_grid).astype(np.int8).ravel().tolist()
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