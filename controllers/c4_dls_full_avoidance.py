import numpy as np
from controllers.c3_dls_posture_ns import DLSPostureNullSpaceController


class DLSFullAvoidanceController(DLSPostureNullSpaceController):
    """
    Controller 4: Adaptive DLS + Null-Space Projection for multi-obstacle avoidance,
    joint-limit buffering, and Yoshikawa manipulability maximization. Upgrade from C3
    to add Maciejewski-Klein link repulsion.
    """

    name = "C4_DLS_Full_Avoidance"

    def __init__(self, model, rho_0=0.12, v_cap=0.75, d_full=0.02, **kwargs):
        super().__init__(
            model, **kwargs
        )  # inherits adaptive dls and posture gradients from controllers 2 and 3
        # rho_0: influence distance (m) - repulsion is exactly zero beyond this surface clearance
        # v_cap: max repulsive task-space speed (m/s) of the closest link point
        # d_full: clearance (m) at which repulsion reaches v_cap
        self.rho_0 = rho_0
        self.v_cap = v_cap
        self.d_full = d_full

    def _link_point_jacobian(self, jnt_angles, link_idx, alpha):
        # 3x7 jacobian for an arbitrary point along link segment (from link_idx -> link_idx + 1)
        # alpha in [0, 1] interpolates where along that link the closest point sits
        transforms = self.model._transforms(jnt_angles)
        p_a = transforms[link_idx][:3, 3]
        p_b = transforms[link_idx + 1][:3, 3]
        targ = p_a + alpha * (p_b - p_a)

        link_jacobian = np.zeros((3, self.model.num_joints))  # 3x7 jacobian empty
        max_joint = min(link_idx, self.model.num_joints)
        for j in range(max_joint):  # calculate t z and p for each joint for jacobian
            T_j = transforms[j + 1]
            z_j = T_j[:3, 2]
            p_j = T_j[:3, 3]
            link_jacobian[:, j] = np.cross(z_j, targ - p_j)
        return link_jacobian

    def _nullspace_obstacle_velocity(self, jnt_angles, null_space_projector, obstacles):
        # multi-obstacle mk null-space avoidance
        # finds the closest point on links 2->7 for every obstacle within r0 and adds a repulsion velocity
        # mentioned briefly in lessons learnt
        if not obstacles:  # exit early if no obstacles
            return np.zeros(self.model.num_joints), False, np.inf

        link_pts = self.model.get_link_positions(jnt_angles)
        dq_total = np.zeros(self.model.num_joints)
        actve = False
        min_d_seen = np.inf

        for obs_pos, obs_rad in obstacles:
            best_d = np.inf
            best_seg = 1
            best_alpha = 0.0
            mostest_closest = link_pts[1]

            # scan all link segments to find the closest surface distance to this obstacle
            for i in range(1, len(link_pts) - 1):
                a, b = link_pts[i], link_pts[i + 1]
                ab = b - a
                denom = np.dot(ab, ab)
                alpha = (
                    0.0
                    if denom < 1e-12
                    else float(np.clip(np.dot(obs_pos - a, ab) / denom, 0.0, 1.0))
                )
                closest_ob = a + alpha * ab
                d_surf = float(np.linalg.norm(obs_pos - closest_ob) - obs_rad)
                if d_surf < best_d:  # condition for replacing prev best distance
                    best_d = d_surf
                    best_seg = i
                    best_alpha = alpha
                    mostest_closest = closest_ob

            if best_d >= self.rho_0:  # continue if obstacle is outside r0 radius
                continue

            actve = True
            min_d_seen = min(min_d_seen, best_d)
            vec = mostest_closest - obs_pos
            centers_dist = np.linalg.norm(vec)
            n_rep = (
                np.array([0.0, 1.0, 0.0]) if centers_dist < 1e-8 else vec / centers_dist
            )

            # smooth bounded repulsion: exactly zero at rho_0, grows quadratically, saturates at v_cap
            eff = max(best_d, 0.0)
            ramp = np.clip((self.rho_0 - eff) / (self.rho_0 - self.d_full), 0.0, 1.0)
            magn = self.v_cap * ramp**2
            vel_vec_repulsive = magn * n_rep

            # projecting repulsive velocity
            link_jacobian = self._link_point_jacobian(jnt_angles, best_seg, best_alpha)
            null_projected_jacobian = link_jacobian @ null_space_projector
            null_pinv_jacobian = null_projected_jacobian.T @ np.linalg.inv(
                null_projected_jacobian @ null_projected_jacobian.T + 2e-3 * np.eye(3)
            )
            dq_obs_ns = null_space_projector @ (null_pinv_jacobian @ vel_vec_repulsive)

            if np.linalg.norm(dq_obs_ns) < 0.12 and best_d < 0.14:
                _, _, vt = np.linalg.svd(null_space_projector)
                null_dir = vt[0]
                eps = 1e-3
                d_plus = self.model.min_obstacle_clearance(
                    self.model.get_link_positions(jnt_angles + eps * null_dir),
                    obs_pos,
                    obs_rad,
                )
                d_minus = self.model.min_obstacle_clearance(
                    self.model.get_link_positions(jnt_angles - eps * null_dir),
                    obs_pos,
                    obs_rad,
                )
                sign = 1.0 if d_plus >= d_minus else -1.0
                dq_obs_ns = dq_obs_ns + sign * 0.45 * null_dir

            dq_total += dq_obs_ns

        return dq_total, actve, min_d_seen

    def compute_joint_velocity(
        self,
        jnt_angles,
        p_des,
        v_des,
        R_des,
        obstacles=None,
    ):
        primary_vel, null_space_projector, pos, base_jacobian = (
            self._primary_and_nullspace(
                jnt_angles, p_des, v_des, R_des, pinv_rcond=1e-6
            )
        )  # boilerplated and moved to a c2 method this inherits from

        # combine obstacle repulsion with posture gradients (joint-limit centering + manipulability)
        dq_obs_ns, active_obs, min_d_seen = self._nullspace_obstacle_velocity(
            jnt_angles, null_space_projector, obstacles
        )
        posture_grad = self._grad_joint_limits(jnt_angles) + self._grad_manipulability(
            jnt_angles
        )
        dq_posture = null_space_projector @ posture_grad

        # yield priority to obstacle repulsion when close to an obstacle
        if active_obs:
            posture_scale = 0.0 if min_d_seen < 0.12 else 0.35
            proj_dq0 = dq_obs_ns + posture_scale * dq_posture
        else:
            proj_dq0 = dq_posture

        # joint-limit guard: scale the WHOLE null-space vector (never zero single joints,
        # which would knock proj_dq0 out of the null space and corrupt EE tracking)
        q_min, q_max = self.model.q_min, self.model.q_max
        buffer = 0.18
        alpha = 1.0
        for i in range(self.model.num_joints):
            if proj_dq0[i] < 0.0:
                alpha = min(
                    alpha, np.clip((jnt_angles[i] - q_min[i]) / buffer, 0.0, 1.0)
                )
            elif proj_dq0[i] > 0.0:
                alpha = min(
                    alpha, np.clip((q_max[i] - jnt_angles[i]) / buffer, 0.0, 1.0)
                )
        proj_dq0 = alpha * proj_dq0

        # scale null space velocity norm so clipping never brea
        ns_norm = np.linalg.norm(proj_dq0)
        if ns_norm > 1.8:
            proj_dq0 = proj_dq0 * (1.8 / ns_norm)

        final_vel = primary_vel + proj_dq0
        final_vel = np.clip(final_vel, -self.dq_max, self.dq_max)
        return final_vel, pos, base_jacobian
