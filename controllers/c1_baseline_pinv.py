import numpy as np


class BaselinePinvController:
    """Controller 1: Undamped Moore-Penrose Pseudoinverse + CLIK (closed loop inverse kinematics).
    Intentionally naive baseline controller; demonstrates the need for DLS and null-space
    posturing shown in C2, C3, and C4.
    """

    name = "C1_Baseline_Pinv"

    def __init__(self, model, kp_pos=8.0, kp_rotation=5.0):
        self.model = model
        self.clik_matrix = np.diag(
            [kp_pos, kp_pos, kp_pos, kp_rotation, kp_rotation, kp_rotation]
        )

    def compute_joint_velocity(
        self,
        jnt_angles,
        p_des,
        v_des,
        R_des,
        obstacles=None,
        # added to avoid branching logic in benchmark
    ):
        p, r = self.model.fkine(jnt_angles)
        pos = p_des - p
        rot = self.model.orientation_error(R_des, r)
        err = np.concatenate([pos, rot])

        # computing desired ee motion into joint velocities, position, and returns a base jacob
        velocities = np.concatenate([v_des, np.zeros(3)]) + self.clik_matrix @ err
        base_jacobian = self.model.baseframe_jacobian(jnt_angles)
        seven_joint_jacobian_pinv = np.linalg.pinv(
            base_jacobian, rcond=1e-12
        )  # cutoff threshold for SVD
        final_vel = seven_joint_jacobian_pinv @ velocities
        return final_vel, pos, base_jacobian
