import numpy as np
import roboticstoolbox as rtb


class DLSController:
    """Controller 2: Adaptive Damped Least Squares + CLIK.
    Upgraded from C1 to include adaptive damping which stabilizes joint velocities near
    kinematic singularities.
    """

    name = "C2_DLS_Only"

    def __init__(
        self,
        model,
        # safety thresholds
        kp_pos=8.0,
        kp_rotation=5.0,
        lambda_max=0.12,  # damnmpening factor
        y_manip_thresh=0.04,
        velocity_max=2.5,
    ):
        self.model = model
        self.clik_matrix = np.diag(
            [
                kp_pos,
                kp_pos,
                kp_pos,
                kp_rotation,
                kp_rotation,
                kp_rotation,
            ]  # change to 3d
        )
        self.lambda_max = lambda_max
        self.y_manip_thresh = y_manip_thresh
        self.dq_max = velocity_max

    def _primary_and_nullspace(self, jnt_angles, p_des, v_des, R_des, pinv_rcond=1e-6):
        # shared logic for CLIK, DLS velocity, and null space projector
        # used in c3 and c4 since they inherit from this class
        # we do not use this here since this controller doesnt use null space projection
        p, r = self.model.fkine(jnt_angles)
        pos = p_des - p
        rot = self.model.orientation_error(R_des, r)
        err = np.concatenate([pos, rot])

        velocities = np.concatenate([v_des, np.zeros(3)]) + self.clik_matrix @ err
        base_jacobian = self.model.baseframe_jacobian(jnt_angles)
        w = self.model.yoshi_manipulability(jnt_angles)
        dampened_least_squares_jacobian = self._dls_pinv(base_jacobian, w)

        seven_joint_jacobian_piv = np.linalg.pinv(base_jacobian, rcond=pinv_rcond)
        null_space_projector = (
            np.eye(self.model.num_joints) - seven_joint_jacobian_piv @ base_jacobian
        )
        primary_vel = dampened_least_squares_jacobian @ velocities
        return primary_vel, null_space_projector, pos, base_jacobian

    def _dls_pinv(self, J, w):
        if w < self.y_manip_thresh:  # approaching singularity, increase damping
            lam2 = (self.lambda_max**2) * (1.0 - (w / self.y_manip_thresh) ** 2)
        else:  # normal operation, tiny threshold
            lam2 = 1e-6
        JJT = J @ J.T + lam2 * np.eye(6)
        return J.T @ np.linalg.inv(JJT)

    def compute_joint_velocity(
        self,
        jnt_angles,
        p_des,
        v_des,
        R_des,
        obstacles=None,
    ):
        p, r = self.model.fkine(jnt_angles)
        pos = p_des - p
        rot = self.model.orientation_error(R_des, r)
        err = np.concatenate([pos, rot])

        # calculate closed loop velocity & eval jacobian
        velocities = np.concatenate([v_des, np.zeros(3)]) + self.clik_matrix @ err
        base_jacobian = self.model.baseframe_jacobian(jnt_angles)
        w = self.model.yoshi_manipulability(
            jnt_angles
        )  # dampening factor based on manipulability
        dampened_least_squares_jacobian = self._dls_pinv(base_jacobian, w)

        final_vel = dampened_least_squares_jacobian @ velocities
        final_vel = np.clip(final_vel, -self.dq_max, self.dq_max)
        return final_vel, pos, base_jacobian
