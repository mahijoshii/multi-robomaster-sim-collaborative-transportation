import sys
sys.path.append("../")

import os
import itertools
import math
import random
import numpy as np
from multi_dji_robomaster_ep_sim import MultiDJIRoboMasterEPSim


# -----------------------------------------------------------------------------
# CONFIG

#ROBOT_IDS = [8, 7, 3, 1, 2, 9, 4, 5, 6]
ROBOT_IDS = [8, 7, 3, 1]
N = len(ROBOT_IDS)

ENV_X_MIN = -2.0
ENV_Y_MIN = -2.0
ENV_SIZE = 4.0
ENV_X_MAX = ENV_X_MIN + ENV_SIZE
ENV_Y_MAX = ENV_Y_MIN + ENV_SIZE

ROBOT_LENGTH = 0.32

# Boundary safety margin – robot centres must stay this far inside each edge
BNDRY_MARGIN = ROBOT_LENGTH / 2.0          # 0.16 m
X_SAFE_MIN   = ENV_X_MIN + BNDRY_MARGIN    # -1.84
X_SAFE_MAX   = ENV_X_MAX - BNDRY_MARGIN    #  1.84
Y_SAFE_MIN   = ENV_Y_MIN + BNDRY_MARGIN    # -1.84
Y_SAFE_MAX   = ENV_Y_MAX - BNDRY_MARGIN    #  1.84

# Nonagon target
POLY_CENTER = np.array([0.0, 0.0], dtype=float)
POLY_RADIUS = 1.0
POLY_ANGLE0 = -math.pi / 2.0

# Motion
T_TOTAL = 140.0
K_POS = 2.0
K_THETA = 2.0
POS_TOL = 0.03
THETA_TOL = 10.0 * math.pi / 180.0

# Safety / no-cross motion
SAFETY_RADIUS = 0.5
NO_CROSS_RADIUS = POLY_RADIUS + 0.10
R_OUT_BASE = max(NO_CROSS_RADIUS + 0.25, 1.55)

ARC_STEP = 0.10
MAX_WP_SPEED = 0.10

# Stuck detection / recovery
STUCK_TIME = 1.2
MIN_MOVE_PER_STEP = 0.002
STUCK_R_OUT_BONUS = 0.45
ESCAPE_DPHI = 0.35

# STRICT EXIT TOLERANCES
PAIR_DIST_TOL = 0.07
PAIR_ANG_TOL  = 0.05
VERT_POS_TOL  = 0.05
INWARD_TH_TOL = 0.12

# Save
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FORMATION_DATA_FILE = os.path.join(SCRIPT_DIR, "formation_data_nonagon.npz")

# Random boundary spawn
RANDOM_SEED = 7


# -----------------------------------------------------------------------------
# Helpers

def wrap_to_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))

def angle_of(p: np.ndarray) -> float:
    return math.atan2(float(p[1]), float(p[0]))

def clamp_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return v
    if n > max_norm:
        return v * (max_norm / n)
    return v

def clamp_speed_to_boundary(pos_xy: np.ndarray, vel_xy: np.ndarray) -> np.ndarray:
    vx, vy = float(vel_xy[0]), float(vel_xy[1])
    px, py = float(pos_xy[0]), float(pos_xy[1])

    if (px <= X_SAFE_MIN and vx < 0.0) or (px >= X_SAFE_MAX and vx > 0.0):
        vx = 0.0
    if (py <= Y_SAFE_MIN and vy < 0.0) or (py >= Y_SAFE_MAX and vy > 0.0):
        vy = 0.0

    return np.array([vx, vy], dtype=float)

def clip_point_to_safe_box(p_xy: np.ndarray) -> np.ndarray:
    return np.clip(
        p_xy,
        np.array([X_SAFE_MIN, Y_SAFE_MIN], dtype=float),
        np.array([X_SAFE_MAX, Y_SAFE_MAX], dtype=float)
    )

def clip_pose_to_safe_box(pose: np.ndarray) -> np.ndarray:
    out = pose.copy().astype(float)
    out[:2] = clip_point_to_safe_box(out[:2])
    return out

def pose_reached(cur_pose: np.ndarray, des_pose: np.ndarray) -> bool:
    pos_err = float(np.linalg.norm(cur_pose[:2] - des_pose[:2]))
    th_err  = wrap_to_pi(float(des_pose[2] - cur_pose[2]))
    return (pos_err < POS_TOL) and (abs(th_err) < THETA_TOL)

def build_arc_angles(phi0: float, phi1: float, step: float) -> list:
    d = wrap_to_pi(phi1 - phi0)
    n = int(math.ceil(abs(d) / step))
    if n <= 1:
        return [phi1]
    return [wrap_to_pi(phi0 + d * (k / n)) for k in range(1, n + 1)]

def center_pose_from_polar(r: float, phi: float, theta: float) -> np.ndarray:
    return np.array([r * math.cos(phi), r * math.sin(phi), theta], dtype=float)

def choose_outer_radius(cur_xy: np.ndarray) -> float:
    r = float(np.linalg.norm(cur_xy))
    return max(R_OUT_BASE, r + 0.05)

def inward_theta(center_xy: np.ndarray, poly_center: np.ndarray) -> float:
    v = poly_center - center_xy
    return math.atan2(float(v[1]), float(v[0]))

def safe_boundary_spawn_poses(n: int, seed: int = 0) -> np.ndarray:
    """
    Create n starting poses placed evenly around the boundary.
    Works for ANY n (including 4).
    """
    rng = random.Random(seed)

    pts = []

    # distribute points evenly along the perimeter
    per_side = max(1, n // 4)
    remainder = n - 4 * per_side

    counts = [per_side] * 4
    for i in range(remainder):
        counts[i] += 1

    # bottom
    xs = np.linspace(X_SAFE_MIN + 0.2, X_SAFE_MAX - 0.2, counts[0])
    for x in xs:
        pts.append(np.array([x, Y_SAFE_MIN], dtype=float))

    # right
    ys = np.linspace(Y_SAFE_MIN + 0.2, Y_SAFE_MAX - 0.2, counts[1])
    for y in ys:
        pts.append(np.array([X_SAFE_MAX, y], dtype=float))

    # top
    xs = np.linspace(X_SAFE_MAX - 0.2, X_SAFE_MIN + 0.2, counts[2])
    for x in xs:
        pts.append(np.array([x, Y_SAFE_MAX], dtype=float))

    # left
    ys = np.linspace(Y_SAFE_MAX - 0.2, Y_SAFE_MIN + 0.2, counts[3])
    for y in ys:
        pts.append(np.array([X_SAFE_MIN, y], dtype=float))

    pts = pts[:n]  # trim if extra

    rng.shuffle(pts)

    poses = np.zeros((3, n), dtype=float)
    for i, p in enumerate(pts):
        th = inward_theta(p, POLY_CENTER)
        poses[:, i] = np.array([p[0], p[1], th], dtype=float)

    return poses

def build_no_cross_waypoints(cur_pose: np.ndarray, target_pose: np.ndarray) -> list:
    """
    Boundary-first / no-middle-cross plan:
      1) move outward to r_out
      2) move along arc on r_out to target angle
      3) move radially inward to just outside NO_CROSS_RADIUS
      4) rotate to target theta
      5) move to final vertex pose

    This avoids cutting through the middle of the nonagon.
    """
    cur_xy = cur_pose[:2]
    tar_xy = target_pose[:2]

    phi_cur = angle_of(cur_xy)
    phi_tar = angle_of(tar_xy)

    r_out = choose_outer_radius(cur_xy)
    wps = []

    if np.linalg.norm(cur_xy) < 1e-3:
        phi_cur = phi_tar

    # radial out
    wp = center_pose_from_polar(r_out, phi_cur, float(cur_pose[2]))
    wps.append(clip_pose_to_safe_box(wp))

    # arc around outside
    for a in build_arc_angles(phi_cur, phi_tar, ARC_STEP):
        wp = center_pose_from_polar(r_out, a, float(cur_pose[2]))
        wps.append(clip_pose_to_safe_box(wp))

    # radial inward but stay outside center exclusion region
    r_mid = max(NO_CROSS_RADIUS, float(np.linalg.norm(tar_xy)) + 0.05)
    wp = center_pose_from_polar(r_mid, phi_tar, float(cur_pose[2]))
    wps.append(clip_pose_to_safe_box(wp))

    # rotate in place to desired heading
    wp = np.array([wps[-1][0], wps[-1][1], float(target_pose[2])], dtype=float)
    wps.append(clip_pose_to_safe_box(wp))

    # final target
    wps.append(clip_pose_to_safe_box(np.array(
        [float(target_pose[0]), float(target_pose[1]), float(target_pose[2])],
        dtype=float
    )))

    return wps

def greedy_vertex_occupancy(centers: np.ndarray, vertices: np.ndarray) -> tuple:
    N = centers.shape[1]
    pairs = []
    for i in range(N):
        for v in range(N):
            d = float(np.linalg.norm(centers[:, i] - vertices[:, v]))
            pairs.append((d, i, v))
    pairs.sort(key=lambda x: x[0])

    assigned_robot = set()
    assigned_vertex = set()
    assignment = np.full(N, -1, dtype=int)
    max_pos_err = 0.0

    for d, i, v in pairs:
        if i in assigned_robot or v in assigned_vertex:
            continue
        assignment[i] = v
        assigned_robot.add(i)
        assigned_vertex.add(v)
        max_pos_err = max(max_pos_err, d)
        if len(assigned_robot) == N:
            break

    if np.any(assignment < 0):
        return assignment, float("inf")
    return assignment, max_pos_err

def pairwise_geometry_errors(centers: np.ndarray, center_ref: np.ndarray, R: float, N: int) -> tuple:
    rel = centers - center_ref.reshape(2, 1)
    ang = np.arctan2(rel[1, :], rel[0, :])

    step = 2.0 * math.pi / N
    k_max = N // 2

    max_de = 0.0
    max_ae = 0.0
    sum_de = 0.0
    sum_ae = 0.0
    cnt = 0

    for i in range(N):
        for j in range(i + 1, N):
            dtheta = abs(wrap_to_pi(float(ang[j] - ang[i])))
            dtheta = min(dtheta, 2.0 * math.pi - dtheta)

            k = int(round(dtheta / step))
            k = max(1, min(k, k_max))

            expected_theta = k * step
            ae = abs(dtheta - expected_theta)

            expected_d = 2.0 * R * math.sin(k * math.pi / N)
            actual_d = float(np.linalg.norm(centers[:, i] - centers[:, j]))
            de = abs(actual_d - expected_d)

            max_de = max(max_de, de)
            max_ae = max(max_ae, ae)
            sum_de += de
            sum_ae += ae
            cnt += 1

    mean_de = sum_de / max(cnt, 1)
    mean_ae = sum_ae / max(cnt, 1)
    return max_de, max_ae, mean_de, mean_ae

def strict_exit_check(mrs, vertices_centers, poly_center, R, N):
    centers = mrs.robots_poses[:2, :]
    thetas  = mrs.robots_poses[2, :]

    max_de, max_ae, mean_de, mean_ae = pairwise_geometry_errors(centers, poly_center, R, N)
    assignment, max_pos_err = greedy_vertex_occupancy(centers, vertices_centers)

    max_th_err = 0.0
    for i in range(N):
        des = inward_theta(centers[:, i], poly_center)
        th_err = abs(wrap_to_pi(des - float(thetas[i])))
        max_th_err = max(max_th_err, th_err)

    ok = (
        max_de <= PAIR_DIST_TOL and
        max_ae <= PAIR_ANG_TOL and
        max_pos_err <= VERT_POS_TOL and
        max_th_err <= INWARD_TH_TOL
    )

    info = {
        "max_d_err": max_de,
        "mean_d_err": mean_de,
        "max_a_err": max_ae,
        "mean_a_err": mean_ae,
        "max_pos_err": max_pos_err,
        "max_th_err": max_th_err,
        "assignment": assignment.tolist()
    }
    return ok, info


# -----------------------------------------------------------------------------
# 1) RANDOMIZED BOUNDARY STARTS (NO BOTTOM LINEUP)

INITIAL_ROBOTS_POSES = safe_boundary_spawn_poses(N, seed=RANDOM_SEED)

mrs = MultiDJIRoboMasterEPSim(
    ROBOT_IDS,
    backend_server_ip=None,
    initial_robots_poses=INITIAL_ROBOTS_POSES,
    safety_layer=True,
    safety_radius=SAFETY_RADIUS,
)

print("\nWORKING DIRECTORY:", os.getcwd())
print("FILE WILL SAVE TO:", FORMATION_DATA_FILE)
print("ROBOT_IDS:", ROBOT_IDS)
print("INITIAL RANDOM BOUNDARY POSES:\n", np.round(INITIAL_ROBOTS_POSES, 3))
print("mrs.robots_poses init:\n", np.round(mrs.robots_poses, 3))


# -----------------------------------------------------------------------------
# 2) BUILD TARGET NONAGON

angles = POLY_ANGLE0 + 2.0 * math.pi * np.arange(N) / N
vertices_centers = np.vstack((
    POLY_CENTER[0] + POLY_RADIUS * np.cos(angles),
    POLY_CENTER[1] + POLY_RADIUS * np.sin(angles),
))
vertices_theta = np.arctan2(
    POLY_CENTER[1] - vertices_centers[1, :],
    POLY_CENTER[0] - vertices_centers[0, :]
)
vertices_pose = np.vstack((vertices_centers, vertices_theta))

neighbor_distance = 2.0 * POLY_RADIUS * math.sin(math.pi / N)
print(f"\nExpected adjacent distance = {neighbor_distance:.6f}")


# -----------------------------------------------------------------------------
# 3) ASSIGN EACH ROBOT TO A NONAGON VERTEX FROM ITS RANDOM BOUNDARY START

cur_centers = mrs.robots_poses[:2, :].copy()

cost = np.zeros((N, N))
for i in range(N):
    for k in range(N):
        cost[i, k] = float(np.linalg.norm(cur_centers[:, i] - vertices_centers[:, k]))

best_perm = None
best_cost = float("inf")
for perm in itertools.permutations(range(N)):
    c = 0.0
    for i in range(N):
        c += cost[i, perm[i]]
    if c < best_cost:
        best_cost = c
        best_perm = perm

print("\nAssignment from randomized boundary starts:")
for i in range(N):
    print(f"  col{i:2d} (rid {ROBOT_IDS[i]:2d}) -> vertex {best_perm[i]}")


# -----------------------------------------------------------------------------
# 4) BUILD WAYPOINTS (NO CROSSING THROUGH CENTER)

waypoints = [[] for _ in range(N)]
wp_index = np.zeros(N, dtype=int)

for i in range(N):
    cur_pose = mrs.robots_poses[:, i].astype(float)
    tgt_pose = vertices_pose[:, best_perm[i]].astype(float)
    waypoints[i] = build_no_cross_waypoints(cur_pose, tgt_pose)


# -----------------------------------------------------------------------------
# 5) RUN SIM

formation_achieved = False
stuck_timer = np.zeros(N)
prev_center_xy = mrs.robots_poses[:2, :].copy()

for t in np.arange(0.0, T_TOTAL, mrs.DT):

    cur_center = mrs.robots_poses.copy()
    robots_speeds = np.zeros((3, N), dtype=float)

    step_move = np.linalg.norm(cur_center[:2, :] - prev_center_xy, axis=0)
    prev_center_xy = cur_center[:2, :].copy()

    for i in range(N):

        if wp_index[i] >= len(waypoints[i]):
            continue

        des_pose = waypoints[i][wp_index[i]]
        cur_pose = cur_center[:, i]

        if pose_reached(cur_pose, des_pose):
            wp_index[i] += 1
            if wp_index[i] >= len(waypoints[i]):
                continue
            des_pose = waypoints[i][wp_index[i]]

        dist_to_wp = float(np.linalg.norm(des_pose[:2] - cur_pose[:2]))
        if dist_to_wp > POS_TOL and step_move[i] < MIN_MOVE_PER_STEP:
            stuck_timer[i] += mrs.DT
        else:
            stuck_timer[i] = 0.0

        if stuck_timer[i] > STUCK_TIME:
            stuck_timer[i] = 0.0

            cur_xy = cur_pose[:2]
            phi_cur = angle_of(cur_xy)

            vk = int(best_perm[i])
            phi_tar = angle_of(vertices_centers[:, vk])

            r_out = choose_outer_radius(cur_xy) + STUCK_R_OUT_BONUS

            escape1 = clip_pose_to_safe_box(
                center_pose_from_polar(r_out, phi_cur, float(cur_pose[2]))
            )

            dphi = wrap_to_pi(phi_tar - phi_cur)
            phi_n = wrap_to_pi(phi_cur + (ESCAPE_DPHI if dphi >= 0 else -ESCAPE_DPHI))
            escape2 = clip_pose_to_safe_box(
                center_pose_from_polar(r_out, phi_n, float(cur_pose[2]))
            )

            waypoints[i].insert(wp_index[i], escape1)
            waypoints[i].insert(wp_index[i] + 1, escape2)
            des_pose = waypoints[i][wp_index[i]]

        err = des_pose - cur_pose
        err[2] = wrap_to_pi(float(err[2]))

        v_xy = clamp_norm(K_POS * err[:2], MAX_WP_SPEED)
        v_xy = clamp_speed_to_boundary(cur_pose[:2], v_xy)

        robots_speeds[0, i] = float(v_xy[0])
        robots_speeds[1, i] = float(v_xy[1])
        robots_speeds[2, i] = float(np.clip(
            K_THETA * err[2],
            -mrs.MAX_ANGULAR_SPEED,
            mrs.MAX_ANGULAR_SPEED
        ))

    mrs.set_robots_speeds_and_grippers_powers(
        robots_speeds,
        np.zeros((1, N)),
        local_frame=False
    )

    if int(t / mrs.DT) % 50 == 0:
        done_count = int(np.sum(wp_index >= np.array([len(w) for w in waypoints])))
        print(f"t={t:6.2f}s | wp_done={done_count}/{N} | wp_index={wp_index.tolist()}")

    done, info = strict_exit_check(mrs, vertices_centers, POLY_CENTER, POLY_RADIUS, N)

    if int(t / mrs.DT) % 50 == 0:
        print(
            f"   errs: max_d={info['max_d_err']:.4f} max_a={info['max_a_err']:.4f} "
            f"max_pos={info['max_pos_err']:.4f} max_th={info['max_th_err']:.4f}"
        )

    if done:
        centers_now = mrs.robots_poses[:2, :].copy()
        thetas_now  = mrs.robots_poses[2, :].copy()

        print("\n***** STRICT EXIT TRIGGERED *****")
        print(f"max_d_err   = {info['max_d_err']:.6f} m (all pairs)")
        print(f"max_a_err   = {info['max_a_err']:.6f} rad (all pairs)")
        print(f"max_pos_err = {info['max_pos_err']:.6f} m (unique vertex occupancy)")
        print(f"max_th_err  = {info['max_th_err']:.6f} rad (inward headings)")
        print("assignment (sim-col -> vertex):", info["assignment"])

        print("\n>>> ABOUT TO SAVE FILE <<<")
        print("Absolute path:", FORMATION_DATA_FILE)

        np.savez(
            FORMATION_DATA_FILE,
            robot_ids=np.array(ROBOT_IDS, dtype=int),
            centers=centers_now,
            thetas=thetas_now,
            poly_center=POLY_CENTER.astype(float),
            poly_radius=float(POLY_RADIUS),
            vertices_centers=vertices_centers.astype(float),
            vertices_theta=vertices_theta.astype(float),
            assignment=np.array(info["assignment"], dtype=int),
        )
        print("FILE SAVED.")

        for _ in range(int(2.0 / mrs.DT)):
            zeros = np.zeros((3, N))
            mrs.set_robots_speeds_and_grippers_powers(
                zeros,
                np.zeros((1, N)),
                local_frame=False
            )

        formation_achieved = True
        break

else:
    done_mask = (wp_index >= np.array([len(w) for w in waypoints]))
    print("\n=== TIMEOUT: formation not completed within T_TOTAL ===")
    print("wp_done:", int(np.sum(done_mask)), "/", N)
    print("unfinished sim-cols:", [i for i in range(N) if not done_mask[i]])
    print("wp_index:", wp_index.tolist())
    print("wp_lengths:", [len(w) for w in waypoints])


# =============================================================================
# FORMATION CONTROL MODE
# =============================================================================

if formation_achieved:

    print("\n=== SWITCHING TO FORMATION CONTROL MODE ===")
    print("Mouse move = MOVE mode (leader follows mouse)")
    print("Scroll      = RESIZE mode (formation expands/shrinks)")
    print("Modes are exclusive (scroll cancels move; mouse cancels resize).")
    print("Press Q     = quit")

    centers0 = mrs.robots_poses[:2, :].copy()

    desired_dist = np.zeros((N, N), dtype=float)
    for i in range(N):
        for j in range(N):
            if i != j:
                desired_dist[i, j] = float(np.linalg.norm(centers0[:, i] - centers0[:, j]))

    LEADER = 0
    K_LEADER = 4.0
    K_FORM = 6.0
    MAX_SPEED = 0.15

    RADIUS_SCALE = 1.0
    RADIUS_MIN = 0.70
    RADIUS_MAX = 1.60

    MOUSE_ALPHA = 0.25

    running = True
    control_mode = "move"

    mouse_target = centers0[:, LEADER].copy()
    mouse_target_f = mouse_target.copy()

    def on_move(event):
        global mouse_target, control_mode
        if event.xdata is None or event.ydata is None:
            return
        control_mode = "move"
        raw = np.array([float(event.xdata), float(event.ydata)], dtype=float)
        mouse_target = np.clip(raw, [X_SAFE_MIN, Y_SAFE_MIN], [X_SAFE_MAX, Y_SAFE_MAX])

    def on_scroll(event):
        global RADIUS_SCALE, control_mode
        control_mode = "resize"

        if event.button == 'up':
            any_at_boundary = any(
                mrs.robots_poses[0, i] <= X_SAFE_MIN or
                mrs.robots_poses[0, i] >= X_SAFE_MAX or
                mrs.robots_poses[1, i] <= Y_SAFE_MIN or
                mrs.robots_poses[1, i] >= Y_SAFE_MAX
                for i in range(N)
            )
            if not any_at_boundary:
                RADIUS_SCALE *= 1.05
        elif event.button == 'down':
            RADIUS_SCALE *= 0.95

        RADIUS_SCALE = float(np.clip(RADIUS_SCALE, RADIUS_MIN, RADIUS_MAX))
        print(f"[radius_scale] {RADIUS_SCALE:.3f}")

    def on_key(event):
        global running
        if event.key in ('q', 'Q'):
            running = False

    mrs.figure.canvas.mpl_connect("motion_notify_event", on_move)
    mrs.figure.canvas.mpl_connect("scroll_event", on_scroll)
    mrs.figure.canvas.mpl_connect("key_press_event", on_key)

    while running:

        cur = mrs.robots_poses.copy()
        robots_speeds = np.zeros((3, N), dtype=float)

        if control_mode == "move":

            mouse_target_f = (
                MOUSE_ALPHA * mouse_target +
                (1.0 - MOUSE_ALPHA) * mouse_target_f
            )

            eL = mouse_target_f - cur[:2, LEADER]
            vL = clamp_norm(K_LEADER * eL, MAX_SPEED)

            robots_speeds[0, LEADER] = float(vL[0])
            robots_speeds[1, LEADER] = float(vL[1])

            for i in range(N):
                if i == LEADER:
                    continue

                ui = np.zeros(2, dtype=float)
                for j in range(N):
                    if j == i:
                        continue

                    dij = desired_dist[i, j] * RADIUS_SCALE
                    diff = cur[:2, j] - cur[:2, i]
                    norm2 = float(diff[0] * diff[0] + diff[1] * diff[1])

                    ui += K_FORM * ((norm2 - dij * dij) * diff)

                ui = clamp_norm(ui, MAX_SPEED)
                robots_speeds[0, i] = float(ui[0])
                robots_speeds[1, i] = float(ui[1])

        else:
            for i in range(N):
                ui = np.zeros(2, dtype=float)
                for j in range(N):
                    if j == i:
                        continue

                    dij = desired_dist[i, j] * RADIUS_SCALE
                    diff = cur[:2, j] - cur[:2, i]
                    norm2 = float(diff[0] * diff[0] + diff[1] * diff[1])

                    ui += K_FORM * ((norm2 - dij * dij) * diff)

                ui = clamp_norm(ui, MAX_SPEED)
                robots_speeds[0, i] = float(ui[0])
                robots_speeds[1, i] = float(ui[1])

        centroid = np.mean(cur[:2, :], axis=1)
        for i in range(N):
            des_th = math.atan2(
                float(centroid[1] - cur[1, i]),
                float(centroid[0] - cur[0, i])
            )
            th_err = wrap_to_pi(des_th - float(cur[2, i]))
            robots_speeds[2, i] = float(np.clip(
                1.5 * th_err,
                -mrs.MAX_ANGULAR_SPEED,
                mrs.MAX_ANGULAR_SPEED
            ))

        for i in range(N):
            robots_speeds[:2, i] = clamp_speed_to_boundary(cur[:2, i], robots_speeds[:2, i])

        if control_mode == "move":
            block_left  = any(cur[0, i] <= X_SAFE_MIN for i in range(N) if i != LEADER)
            block_right = any(cur[0, i] >= X_SAFE_MAX for i in range(N) if i != LEADER)
            block_down  = any(cur[1, i] <= Y_SAFE_MIN for i in range(N) if i != LEADER)
            block_up    = any(cur[1, i] >= Y_SAFE_MAX for i in range(N) if i != LEADER)

            lx = robots_speeds[0, LEADER]
            ly = robots_speeds[1, LEADER]
            if block_left and lx < 0.0:
                lx = 0.0
            if block_right and lx > 0.0:
                lx = 0.0
            if block_down and ly < 0.0:
                ly = 0.0
            if block_up and ly > 0.0:
                ly = 0.0
            robots_speeds[0, LEADER] = lx
            robots_speeds[1, LEADER] = ly

        mrs.set_robots_speeds_and_grippers_powers(
            robots_speeds,
            np.zeros((1, N)),
            local_frame=False
        )

    zeros = np.zeros((3, N), dtype=float)
    for _ in range(int(0.5 / mrs.DT)):
        mrs.set_robots_speeds_and_grippers_powers(
            zeros,
            np.zeros((1, N)),
            local_frame=False
        )

    print("Exited formation control mode. Done.")