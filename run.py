import sys
sys.path.append("../")

import os
import itertools
import math
import numpy as np
from multi_dji_robomaster_ep_sim import MultiDJIRoboMasterEPSim


# -----------------------------------------------------------------------------
# CONFIG

ROBOT_IDS = [8, 7, 3, 1, 2, 9, 4, 5, 6]
N = len(ROBOT_IDS)

ENV_X_MIN = -2.0
ENV_Y_MIN = -2.0
ENV_SIZE = 4.0
ENV_X_MAX = ENV_X_MIN + ENV_SIZE
ENV_Y_MAX = ENV_Y_MIN + ENV_SIZE

ROBOT_LENGTH = 0.32

# Baseline (bottom edge)
BASELINE_THETA = math.pi / 2.0
BASELINE_CENTER_Y = ENV_Y_MIN + ROBOT_LENGTH / 2.0
BASELINE_CENTERS_X = np.linspace(ENV_X_MIN, ENV_X_MAX, N)

# Nonagon target
POLY_CENTER = np.array([0.0, 0.0], dtype=float)
POLY_RADIUS = 1.0
POLY_ANGLE0 = -math.pi / 2.0

# Motion
T_TOTAL = 120.0  # <-- IMPORTANT: give enough time; your logs show 60s wasn't enough
K_POS = 2.0
K_THETA = 2.0
POS_TOL = 0.03
THETA_TOL = 10.0 * math.pi / 180.0

# Safety / no-cross motion
SAFETY_RADIUS = 0.5
NO_CROSS_RADIUS = POLY_RADIUS + 0.10
R_OUT_BASE = max(NO_CROSS_RADIUS + 0.25, 1.45)

ARC_STEP = 0.12       # smaller = smoother + fewer jams
MAX_WP_SPEED = 0.10   # sim max

# Stuck detection / recovery
STUCK_TIME = 1.2
MIN_MOVE_PER_STEP = 0.002
STUCK_R_OUT_BONUS = 0.45
ESCAPE_DPHI = 0.35

# STRICT EXIT TOLERANCES (tight but achievable)
PAIR_DIST_TOL = 0.07   # meters
PAIR_ANG_TOL  = 0.05   # radians (~2.9 deg)
VERT_POS_TOL  = 0.05   # meters
INWARD_TH_TOL = 0.12   # radians (~6.9 deg)

# Save (guaranteed next to this file)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FORMATION_DATA_FILE = os.path.join(SCRIPT_DIR, "formation_data_nonagon.npz")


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

def build_no_cross_waypoints(cur_pose: np.ndarray, target_pose: np.ndarray) -> list:
    """
    No-cross plan:
      1) radial to r_out
      2) arc on r_out to target angle
      3) radial in to just outside NO_CROSS_RADIUS
      4) rotate to target theta
      5) final vertex pose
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
    wps.append(center_pose_from_polar(r_out, phi_cur, float(cur_pose[2])))

    # arc
    for a in build_arc_angles(phi_cur, phi_tar, ARC_STEP):
        wps.append(center_pose_from_polar(r_out, a, float(cur_pose[2])))

    # radial in (still outside)
    wps.append(center_pose_from_polar(
        max(NO_CROSS_RADIUS, float(np.linalg.norm(tar_xy)) + 0.05),
        phi_tar,
        float(cur_pose[2])
    ))

    # rotate to desired theta (inward)
    wps.append(np.array([wps[-1][0], wps[-1][1], float(target_pose[2])], dtype=float))

    # final
    wps.append(np.array([float(target_pose[0]), float(target_pose[1]), float(target_pose[2])], dtype=float))
    return wps

def inward_theta(center_xy: np.ndarray, poly_center: np.ndarray) -> float:
    v = poly_center - center_xy
    return math.atan2(float(v[1]), float(v[0]))

def greedy_vertex_occupancy(centers: np.ndarray, vertices: np.ndarray) -> tuple:
    """
    Enforce unique vertex occupancy: pick the closest unique assignment greedily.
    Returns (assignment, max_pos_err) where assignment[i]=vertex index.
    """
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

    # If something went wrong (shouldn't), fail hard
    if np.any(assignment < 0):
        return assignment, float("inf")
    return assignment, max_pos_err

def pairwise_geometry_errors(centers: np.ndarray, center_ref: np.ndarray, R: float, N: int) -> tuple:
    """
    FULL pairwise checks, independent of robot ordering:
      - For each pair i<j compute central angle delta
      - infer chord index k = round(delta / (2π/N)) (clamped to [1..floor(N/2)])
      - expected angle = k*(2π/N)
      - expected chord = 2R sin(kπ/N)
    Returns (max_dist_err, max_ang_err, mean_dist_err, mean_ang_err)
    """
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
            dtheta = min(dtheta, 2.0 * math.pi - dtheta)  # in [0, pi]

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

    # 1) full pairwise distances + angles (all pairs)
    max_de, max_ae, mean_de, mean_ae = pairwise_geometry_errors(centers, poly_center, R, N)

    # 2) unique vertex occupancy + per-robot vertex error
    assignment, max_pos_err = greedy_vertex_occupancy(centers, vertices_centers)

    # 3) inward heading check (all robots)
    max_th_err = 0.0
    for i in range(N):
        des = inward_theta(centers[:, i], poly_center)
        th_err = abs(wrap_to_pi(des - float(thetas[i])))
        max_th_err = max(max_th_err, th_err)

    ok = (max_de <= PAIR_DIST_TOL and
          max_ae <= PAIR_ANG_TOL and
          max_pos_err <= VERT_POS_TOL and
          max_th_err <= INWARD_TH_TOL)

    info = {
        "max_d_err": max_de, "mean_d_err": mean_de,
        "max_a_err": max_ae, "mean_a_err": mean_ae,
        "max_pos_err": max_pos_err,
        "max_th_err": max_th_err,
        "assignment": assignment.tolist()
    }
    return ok, info


# -----------------------------------------------------------------------------
# 1) INITIAL BASELINE

INITIAL_ROBOTS_POSES = np.vstack((
    BASELINE_CENTERS_X.reshape(1, N),
    BASELINE_CENTER_Y * np.ones((1, N)),
    BASELINE_THETA * np.ones((1, N)),
))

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
print("mrs.robots_poses init:\n", np.round(mrs.robots_poses, 3))


# -----------------------------------------------------------------------------
# 2) BUILD TARGET NONAGON (centers + inward thetas)

angles = POLY_ANGLE0 + 2.0 * math.pi * np.arange(N) / N
vertices_centers = np.vstack((
    POLY_CENTER[0] + POLY_RADIUS * np.cos(angles),
    POLY_CENTER[1] + POLY_RADIUS * np.sin(angles),
))
vertices_theta = np.arctan2(POLY_CENTER[1] - vertices_centers[1, :],
                            POLY_CENTER[0] - vertices_centers[0, :])
vertices_pose = np.vstack((vertices_centers, vertices_theta))

neighbor_distance = 2.0 * POLY_RADIUS * math.sin(math.pi / N)
print(f"\nExpected adjacent distance = {neighbor_distance:.6f}")


# -----------------------------------------------------------------------------
# 3) INITIAL ASSIGNMENT (only to seed waypoints)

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

print("\nInitial waypoint assignment (seed only):")
for i in range(N):
    print(f"  col{i:2d} (rid {ROBOT_IDS[i]:2d}) -> vertex {best_perm[i]}")


# -----------------------------------------------------------------------------
# 4) BUILD WAYPOINTS

waypoints = [[] for _ in range(N)]
wp_index = np.zeros(N, dtype=int)

for i in range(N):
    cur_pose = mrs.robots_poses[:, i].astype(float)
    tgt_pose = vertices_pose[:, best_perm[i]].astype(float)
    waypoints[i] = build_no_cross_waypoints(cur_pose, tgt_pose)


# -----------------------------------------------------------------------------
# 5) RUN SIM (with stronger stuck recovery + debug + strict exit)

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

        # reached waypoint -> advance
        if pose_reached(cur_pose, des_pose):
            wp_index[i] += 1
            if wp_index[i] >= len(waypoints[i]):
                continue
            des_pose = waypoints[i][wp_index[i]]

        # stuck detection
        dist_to_wp = float(np.linalg.norm(des_pose[:2] - cur_pose[:2]))
        if dist_to_wp > POS_TOL and step_move[i] < MIN_MOVE_PER_STEP:
            stuck_timer[i] += mrs.DT
        else:
            stuck_timer[i] = 0.0

        # stuck recovery: push outward AND nudge tangentially
        if stuck_timer[i] > STUCK_TIME:
            stuck_timer[i] = 0.0

            cur_xy = cur_pose[:2]
            phi_cur = angle_of(cur_xy)

            # desired direction: toward its seeded vertex angle
            vk = int(best_perm[i])
            phi_tar = angle_of(vertices_centers[:, vk])

            r_out = choose_outer_radius(cur_xy) + STUCK_R_OUT_BONUS

            escape1 = center_pose_from_polar(r_out, phi_cur, float(cur_pose[2]))
            dphi = wrap_to_pi(phi_tar - phi_cur)
            phi_n = wrap_to_pi(phi_cur + (ESCAPE_DPHI if dphi >= 0 else -ESCAPE_DPHI))
            escape2 = center_pose_from_polar(r_out, phi_n, float(cur_pose[2]))

            waypoints[i].insert(wp_index[i], escape1)
            waypoints[i].insert(wp_index[i] + 1, escape2)
            des_pose = waypoints[i][wp_index[i]]

        # control to waypoint
        err = des_pose - cur_pose
        err[2] = wrap_to_pi(float(err[2]))

        v_xy = clamp_norm(K_POS * err[:2], MAX_WP_SPEED)

        robots_speeds[0, i] = float(v_xy[0])
        robots_speeds[1, i] = float(v_xy[1])
        robots_speeds[2, i] = float(np.clip(
            K_THETA * err[2],
            -mrs.MAX_ANGULAR_SPEED,
            mrs.MAX_ANGULAR_SPEED
        ))

    # send commands
    mrs.set_robots_speeds_and_grippers_powers(
        robots_speeds,
        np.zeros((1, N)),
        local_frame=False
    )

    # debug progress every ~50 ticks
    if int(t / mrs.DT) % 50 == 0:
        done_count = int(np.sum(wp_index >= np.array([len(w) for w in waypoints])))
        print(f"t={t:6.2f}s | wp_done={done_count}/{N} | wp_index={wp_index.tolist()}")

    # strict exit check
    done, info = strict_exit_check(mrs, vertices_centers, POLY_CENTER, POLY_RADIUS, N)

    if int(t / mrs.DT) % 50 == 0:
        print(f"   errs: max_d={info['max_d_err']:.4f} max_a={info['max_a_err']:.4f} "
              f"max_pos={info['max_pos_err']:.4f} max_th={info['max_th_err']:.4f}")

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

        # hold still briefly
        for _ in range(int(2.0 / mrs.DT)):
            zeros = np.zeros((3, N))
            mrs.set_robots_speeds_and_grippers_powers(zeros, np.zeros((1, N)), local_frame=False)

        break

else:
    # If we finish T_TOTAL without forming: dump which robots are unfinished
    done_mask = (wp_index >= np.array([len(w) for w in waypoints]))
    print("\n=== TIMEOUT: formation not completed within T_TOTAL ===")
    print("wp_done:", int(np.sum(done_mask)), "/", N)
    print("unfinished sim-cols:", [i for i in range(N) if not done_mask[i]])
    print("wp_index:", wp_index.tolist())
    print("wp_lengths:", [len(w) for w in waypoints])