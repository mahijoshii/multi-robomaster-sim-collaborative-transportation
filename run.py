import sys
sys.path.append('../')
import itertools
import math
import numpy as np
from multi_dji_robomaster_ep_sim import MultiDJIRoboMasterEPSim


# -----------------------------------------------------------------------------
# CONFIG

ROBOT_IDS = [8, 7, 3, 1, 2, 9, 4, 5, 6]
N = len(ROBOT_IDS)

# Environment (matches MultiDJIRoboMasterEP.ENV)
ENV_X_MIN = -2.0
ENV_Y_MIN = -2.0
ENV_SIZE = 4.0
ENV_X_MAX = ENV_X_MIN + ENV_SIZE
ENV_Y_MAX = ENV_Y_MIN + ENV_SIZE

# Robot dimensions (matches MultiDJIRoboMasterEP.ROBOT_SIZE = [w, l])
ROBOT_WIDTH = 0.24
ROBOT_LENGTH = 0.32

# Baseline: robots start on the BOTTOM edge (same behavior as your working script)
BASELINE_THETA = math.pi / 2.0  # facing upward (into the square)
BASELINE_CENTER_Y = ENV_Y_MIN + ROBOT_LENGTH / 2.0
BASELINE_CENTERS_X = np.linspace(ENV_X_MIN, ENV_X_MAX, N)

# Formation: regular nonagon around the middle
POLY_N = N
POLY_CENTER = np.array([0.0, 0.0]) # Center of formation is the center of sim
POLY_RADIUS = 1.0    # change later to shrink/grow the cage - connect this value to senseglove
POLY_ANGLE0 = -math.pi / 2.0  # vertex 0 at the bottom

# --- Motion / controller
T_TOTAL = 60.0    # Simulation duration
K_POS = 2.0   # proportional gain for x,y
K_THETA = 2.0 # proportional gain for theta
POS_TOL = 0.03    # meters
THETA_TOL = 10.0 * math.pi / 180.0  # radians

# If True, we save baseline + formation data to a file in the same folder.
SAVE_FORMATION_DATA = True
FORMATION_DATA_FILE = 'formation_data_nonagon.npz'

# -----------------------------------------------------------------------------
# Helpers

def wrap_to_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))

def boundary_s_from_xy_q(x: float, y: float, eps: float = 1e-6) -> float:
    """Perimeter parameter s in [0, 16) for a point (x,y) on the OUTER boundary.

    Parameterize the square boundary (in q-coordinates) clockwise starting at
    bottom-left (-2,-2):
      s in [0,4):   bottom edge  (-2,-2) -> (2,-2)
      s in [4,8):   right edge   (2,-2)  -> (2,2)
      s in [8,12):  top edge     (2,2)   -> (-2,2)
      s in [12,16): left edge    (-2,2)  -> (-2,-2)
    """
    if abs(y - ENV_Y_MIN) < eps:
        # bottom
        return (x - ENV_X_MIN)
    if abs(x - ENV_X_MAX) < eps:
        # right
        return 4.0 + (y - ENV_Y_MIN)
    if abs(y - ENV_Y_MAX) < eps:
        # top
        return 8.0 + (ENV_X_MAX - x)
    if abs(x - ENV_X_MIN) < eps:
        # left
        return 12.0 + (ENV_Y_MAX - y)

    # If we're not *exactly* on the boundary due to numerical/controller error,
    # snap to the nearest boundary and try again.  
    # THINK ISSUE IS HERE - snapping to try agai might be issue
    d_bottom = abs(y - ENV_Y_MIN)
    d_top = abs(y - ENV_Y_MAX)
    d_left = abs(x - ENV_X_MIN)
    d_right = abs(x - ENV_X_MAX)
    dmin = min(d_bottom, d_top, d_left, d_right)
    if dmin == d_bottom:
        return (x - ENV_X_MIN)
    if dmin == d_right:
        return 4.0 + (y - ENV_Y_MIN)
    if dmin == d_top:
        return 8.0 + (ENV_X_MAX - x)
    return 12.0 + (ENV_Y_MAX - y)

def boundary_xy_from_s_q(s: float) -> tuple[float, float]:
    """Inverse of boundary_s_from_xy_q."""
    s = s % 16.0
    if 0.0 <= s < 4.0:
        return (ENV_X_MIN + s, ENV_Y_MIN)
    if 4.0 <= s < 8.0:
        return (ENV_X_MAX, ENV_Y_MIN + (s - 4.0))
    if 8.0 <= s < 12.0:
        return (ENV_X_MAX - (s - 8.0), ENV_Y_MAX)
    # 12..16
    return (ENV_X_MIN, ENV_Y_MAX - (s - 12.0))

def inward_theta_for_edge(edge_idx: int) -> float:
    """Edge indexing: 0 bottom, 1 right, 2 top, 3 left."""
    if edge_idx == 0:
        return math.pi / 2.0
    if edge_idx == 1:
        return math.pi
    if edge_idx == 2:
        return -math.pi / 2.0
    return 0.0


def edge_idx_from_s_mod(s_mod: float, direction: str, eps: float = 1e-6) -> int:
    """Which edge we are on at parameter s_mod, with corner handling."""
    s_mod = s_mod % 16.0
    # Corner?
    if abs((s_mod % 4.0)) < eps:
        k = int(round(s_mod / 4.0))  # 0,1,2,3,4
        if direction == 'cw':
            # after the corner when going cw
            return (k % 4)
        # ccw
        return ((k - 1) % 4)
    return int(math.floor(s_mod / 4.0))


def ray_intersection_with_square_boundary(angle: float) -> tuple[float, float, int]:
    """Intersect a ray from origin at given angle with the OUTER square boundary.
    Returns: (qx, qy, edge_idx) where edge_idx is 0 bottom, 1 right, 2 top, 3 left.
    """
    dx = math.cos(angle)
    dy = math.sin(angle)

    tx = float('inf') if abs(dx) < 1e-12 else (ENV_X_MAX / abs(dx))
    ty = float('inf') if abs(dy) < 1e-12 else (ENV_Y_MAX / abs(dy))
    t = min(tx, ty)

    qx = t * dx
    qy = t * dy

    # Decide which edge we hit
    if tx < ty:
        # vertical edge
        edge = 1 if qx > 0 else 3
        qx = ENV_X_MAX if qx > 0 else ENV_X_MIN
    else:
        # horizontal edge
        edge = 2 if qy > 0 else 0
        qy = ENV_Y_MAX if qy > 0 else ENV_Y_MIN

    return qx, qy, edge

def shortest_perimeter_distance(s0: float, s1: float) -> float:
    """Shortest distance along the perimeter between s0 and s1."""
    cw = (s1 - s0) % 16.0
    ccw = (s0 - s1) % 16.0
    return min(cw, ccw)

def build_perimeter_waypoints_s(s_start: float, s_goal: float) -> tuple[list[float], str]:
    """Build a list of perimeter s-waypoints from start to goal.

    The list includes corners (multiples of 4) we must pass to stay on edges.
    Returns (s_waypoints_unwrapped, direction) where direction is 'cw' or 'ccw'.
    """
    cw_dist = (s_goal - s_start) % 16.0
    ccw_dist = (s_start - s_goal) % 16.0

    if cw_dist <= ccw_dist:
        direction = 'cw'
        s_goal_u = s_start + cw_dist
        waypoints = []
        # next corner after s_start
        k = math.floor(s_start / 4.0) + 1
        while 4.0 * k <= s_goal_u + 1e-9:
            waypoints.append(4.0 * k)
            k += 1
        waypoints.append(s_goal_u)
        return waypoints, direction

    direction = 'ccw'
    s_goal_u = s_start - ccw_dist
    waypoints = []
    # previous corner before s_start
    k = math.ceil((s_start - 1e-9) / 4.0) - 1
    while 4.0 * k >= s_goal_u - 1e-9:
        waypoints.append(4.0 * k)
        k -= 1
    waypoints.append(s_goal_u)
    return waypoints, direction

def pose_reached(cur_pose: np.ndarray, des_pose: np.ndarray, pos_tol: float, th_tol: float) -> bool:
    pos_err = np.linalg.norm(cur_pose[:2] - des_pose[:2])
    th_err = wrap_to_pi(float(des_pose[2] - cur_pose[2]))
    return (pos_err < pos_tol) and (abs(th_err) < th_tol)

# -----------------------------------------------------------------------------
# 1) INITIAL BASELINE (bottom edge)
# -----------------------------------------------------------------------------
INITIAL_ROBOTS_POSES = np.vstack(
    (
        BASELINE_CENTERS_X.reshape(1, N),
        (BASELINE_CENTER_Y * np.ones((1, N))),
        (BASELINE_THETA * np.ones((1, N))),
    )
)

mrs = MultiDJIRoboMasterEPSim(
    ROBOT_IDS,
    backend_server_ip=None,
    initial_robots_poses=INITIAL_ROBOTS_POSES,
    safety_layer=True,   # setting to false fixes issue - this needs to be dubugged
    safety_radius=0.5,
)

# Store baseline poses (center) and baseline poses as returned by get_robots_poses() (back edge)
baseline_centers = mrs.robots_poses.copy()  # center poses used internally by the sim
baseline_q = mrs.get_robots_poses().copy()  # what you print in your test file

print('\n================ BASELINE STORED ================')
print('Baseline centers (x_center, y_center, theta) =\n', baseline_centers)
print('Baseline get_robots_poses() (x_back, y_back, theta) =\n', baseline_q)
print('=================================================\n')


# -----------------------------------------------------------------------------
# 2) BUILD TARGET NONAGON - perfect regular polygon
# -----------------------------------------------------------------------------
angles = POLY_ANGLE0 + 2.0 * math.pi * np.arange(POLY_N) / POLY_N
vertices_centers = np.vstack(
    (
        POLY_CENTER[0] + POLY_RADIUS * np.cos(angles),
        POLY_CENTER[1] + POLY_RADIUS * np.sin(angles),
    )
)  # 2xN

# Face inward (toward the center) to grab object later on
vertices_theta = np.arctan2(POLY_CENTER[1] - vertices_centers[1, :], POLY_CENTER[0] - vertices_centers[0, :])
vertices_pose = np.vstack((vertices_centers, vertices_theta))  # 3xN

# Perfect neighbor distance for a regular N-gon
neighbor_distance = 2.0 * POLY_RADIUS * math.sin(math.pi / POLY_N)

print('================ TARGET FORMATION ==============')
print(f'Regular {POLY_N}-gon radius R = {POLY_RADIUS:.3f}')
print(f'Expected adjacent distance (all equal): d = 2*R*sin(pi/N) = {neighbor_distance:.6f}')
print('Target vertex center poses (x_center, y_center, theta_inward) =\n', vertices_pose)
print('================================================\n')

# -----------------------------------------------------------------------------
# 3) COMPUTE "GATE" POINTS ON THE BOUNDARY (move along edges first, then go inward)
# -----------------------------------------------------------------------------
# Gate points are computed in q-coordinates on the OUTER boundary, using the ray direction of each vertex.
# Then we convert (q_gate, theta_edge) -> center_gate.

gates_q = np.zeros((2, POLY_N))
gates_center_pose = np.zeros((3, POLY_N))
gates_s = np.zeros((POLY_N,))

for k in range(POLY_N):
    phi = math.atan2(float(vertices_centers[1, k]), float(vertices_centers[0, k]))
    qx, qy, edge = ray_intersection_with_square_boundary(phi)
    theta_edge = inward_theta_for_edge(edge)

    # Convert to CENTER pose at the gate (since the sim integrates the center pose)
    cx = qx + (ROBOT_LENGTH / 2.0) * math.cos(theta_edge)
    cy = qy + (ROBOT_LENGTH / 2.0) * math.sin(theta_edge)

    gates_q[:, k] = [qx, qy]
    gates_center_pose[:, k] = [cx, cy, theta_edge]
    gates_s[k] = boundary_s_from_xy_q(qx, qy)

print('================ GATES (boundary) ==============')
print('Gate q-points on outer boundary (x_back, y_back) =\n', gates_q)
print('Gate center poses (x_center, y_center, theta_edge_inward) =\n', gates_center_pose)
print('================================================\n')

# -----------------------------------------------------------------------------
# 4) ASSIGN ROBOTS -> VERTICES (minimize perimeter travel)

# ISSUE MIGHT BE HERE - ASSIGNING TO VERTICES BUT CANT MOVE TO THE SPECIFIED LOCATION
# -----------------------------------------------------------------------------
# Robots start on the bottom edge (in q coords), so we measure their start_s on the boundary
start_s = np.zeros((N,))
for i in range(N):
    start_s[i] = boundary_s_from_xy_q(float(baseline_q[0, i]), float(baseline_q[1, i]))

# Cost matrix: shortest perimeter distance from robot i start_s to gate k
cost = np.zeros((N, POLY_N))
for i in range(N):
    for k in range(POLY_N):
        cost[i, k] = shortest_perimeter_distance(start_s[i], float(gates_s[k]))

best_perm = None
best_cost = float('inf')
for perm in itertools.permutations(range(POLY_N)):
    c = 0.0
    for i in range(N):
        c += cost[i, perm[i]]
    if c < best_cost:
        best_cost = c
        best_perm = perm

# Mapping: robot index i -> vertex index best_perm[i]
robot_to_vertex = {ROBOT_IDS[i]: int(best_perm[i]) for i in range(N)}

print('================ ASSIGNMENT ====================')
print('Robot start_s (along boundary) =', np.round(start_s, 3))
print('Gate_s (along boundary, per vertex k) =', np.round(gates_s, 3))
print('Best assignment (min total perimeter distance)')
for i in range(N):
    rid = ROBOT_IDS[i]
    vk = int(best_perm[i])
    print(f'  Robot {rid:>2} -> vertex {vk} (gate_s={gates_s[vk]:.3f}, target_center=({vertices_centers[0,vk]:.3f},{vertices_centers[1,vk]:.3f}))')
print(f'Total perimeter cost (lower is better): {best_cost:.6f}')
print('================================================\n')

# Adjacent pairs (in vertex order) -> which robot IDs will be neighbors in the nonagon
vertex_to_robot = {int(best_perm[i]): ROBOT_IDS[i] for i in range(N)}
adjacent_robot_pairs = []
for k in range(POLY_N):
    a = vertex_to_robot[k]
    b = vertex_to_robot[(k + 1) % POLY_N]
    adjacent_robot_pairs.append((a, b))

print('============== STORED DISTANCES ================')
print('Adjacent robot pairs around the nonagon (in order):')
print(adjacent_robot_pairs)
print(f'Expected distance between each adjacent pair: {neighbor_distance:.6f} m')
print('Formula for later radius changes: d(R)=2*R*sin(pi/N)')
print('================================================\n')
# -----------------------------------------------------------------------------
# 5) BUILD WAYPOINTS (edges first, then inward to vertex)
# -----------------------------------------------------------------------------
# For each robot i: list of desired CENTER poses [x, y, theta]
waypoints = [[] for _ in range(N)]
wp_index = np.zeros((N,), dtype=int)

for i in range(N):
    vk = int(best_perm[i])

    # Build perimeter path in q-coordinates
    s0 = float(start_s[i])
    s1 = float(gates_s[vk])
    s_waypoints_u, direction = build_perimeter_waypoints_s(s0, s1)

    # Convert each s waypoint -> q_xy -> center pose with inward edge theta
    for s_u in s_waypoints_u:
        s_mod = s_u % 16.0
        edge_idx = edge_idx_from_s_mod(s_mod, direction)
        theta_edge = inward_theta_for_edge(edge_idx)

        qx, qy = boundary_xy_from_s_q(s_mod)
        cx = qx + (ROBOT_LENGTH / 2.0) * math.cos(theta_edge)
        cy = qy + (ROBOT_LENGTH / 2.0) * math.sin(theta_edge)
        waypoints[i].append(np.array([cx, cy, theta_edge], dtype=float))

    # Rotate-in-place at the gate to face inward toward the center (nice for the "cage" look)
    gate_center = waypoints[i][-1].copy()
    theta_in = float(vertices_theta[vk])
    waypoints[i].append(np.array([gate_center[0], gate_center[1], theta_in], dtype=float))

    # Final target vertex center pose
    waypoints[i].append(vertices_pose[:, vk].astype(float))

# -----------------------------------------------------------------------------
# 6) RUN SIM: follow waypoints, print u (speeds) + poses
# -----------------------------------------------------------------------------
for t in np.arange(0.0, T_TOTAL, mrs.DT):
    # q is what your original test prints (back-of-robot pose)
    q = mrs.get_robots_poses()
    print('t=', round(float(t), 3))
    print('robot poses (get_robots_poses)', q)

    # Current CENTER poses (what the simulator integrates)
    cur_center = mrs.robots_poses.copy()

    # Build desired speeds u (global frame)
    robots_speeds = np.zeros((3, N), dtype=float)

    all_done = True

    for i in range(N):
        if wp_index[i] >= len(waypoints[i]):
            # Finished
            robots_speeds[:, i] = 0.0
            continue

        all_done = False

        des_pose = waypoints[i][wp_index[i]]
        cur_pose = cur_center[:, i]

        # Advance waypoint if reached
        if pose_reached(cur_pose, des_pose, POS_TOL, THETA_TOL):
            wp_index[i] += 1
            if wp_index[i] >= len(waypoints[i]):
                robots_speeds[:, i] = 0.0
                continue
            des_pose = waypoints[i][wp_index[i]]

        # Proportional control on pose error (center pose)
        err = des_pose - cur_pose
        err[2] = wrap_to_pi(float(err[2]))

        robots_speeds[0, i] = K_POS * float(err[0])
        robots_speeds[1, i] = K_POS * float(err[1])
        robots_speeds[2, i] = K_THETA * float(err[2])

    print('robots_speeds (u)', robots_speeds)

    # Keep the same extra calls as your test (grippers/arms are no-ops in sim; LEDs show color)
    robots_grippers_powers = np.random.random((1, N))
    robots_leds = np.random.randint(0, 255, (3, N))
    robots_arms_poses = np.random.random((2, N))

    mrs.set_robots_speeds_and_grippers_powers(robots_speeds, robots_grippers_powers, local_frame=False)
    mrs.set_leds(robots_leds)
    mrs.set_robots_arms_poses(robots_arms_poses, wait_s=5.0)

    # If everyone is done, print a quick distance check once and stop moving
    if all_done:
        print('\n================ FORMATION REACHED ==============')
        # Compute actual adjacent distances between CENTER positions
        centers_now = mrs.robots_poses[:2, :]
        d_actual = []
        for k in range(POLY_N):
            rid_a = vertex_to_robot[k]
            rid_b = vertex_to_robot[(k + 1) % POLY_N]
            ia = ROBOT_IDS.index(rid_a)
            ib = ROBOT_IDS.index(rid_b)
            d = float(np.linalg.norm(centers_now[:, ia] - centers_now[:, ib]))
            d_actual.append(d)
        d_actual = np.array(d_actual)
        print('Adjacent distances (actual, center-to-center) =', np.round(d_actual, 4))
        print(f'Expected adjacent distance = {neighbor_distance:.6f}')
        print(f'Mean abs error = {float(np.mean(np.abs(d_actual - neighbor_distance))):.6f}')
        print('=================================================\n')

        # Save formation info for later radius changes
        if SAVE_FORMATION_DATA:
            np.savez(
                FORMATION_DATA_FILE,
                robot_ids=np.array(ROBOT_IDS, dtype=int),
                baseline_centers=baseline_centers,
                baseline_q=baseline_q,
                poly_radius=float(POLY_RADIUS),
                poly_center=POLY_CENTER.astype(float),
                vertices_pose=vertices_pose.astype(float),
                robot_to_vertex=np.array([robot_to_vertex[rid] for rid in ROBOT_IDS], dtype=int),
                neighbor_distance=float(neighbor_distance),
                adjacent_pairs=np.array(adjacent_robot_pairs, dtype=int),
            )
            print(f'Saved formation data to: {FORMATION_DATA_FILE}')

        # Hold position for the rest of the sim
        for _ in range(int(5.0 / mrs.DT)):
            zeros = np.zeros((3, N))
            mrs.set_robots_speeds_and_grippers_powers(zeros, np.zeros((1, N)), local_frame=False)
        break