import numpy as np
from controllers.c2_dls_only import DLSController


class DLSPostureNullSpaceController(DLSController):
    """
    Controller 3: Adaptive DLS & Null Space Projection for joint limit Buffering
    and Yoshikawa Manipulability Maximization, no obstacle avoidance. Upgrade from C2
    to include the null space projection
    """

    name = "C3_DLS_Posture_NS"

    def __init__(
        self,
        model,
        # posture optimization weights
        joint_gain=1.5,  # joint centering gain
        manipulabilitys=4.0,  # manipulability maximization gain
        **kwargs,
    ):
        super().__init__(
            model, **kwargs
        )  # inheritance appears! from C2 since we are using same adaptive dls
        self.k_jlim = joint_gain
        self.manipulabilitys = manipulabilitys
        self.angle_midpoints = 0.5 * (self.model.q_min + self.model.q_max)
        self.q_span = self.model.q_max - self.model.q_min

    def _grad_joint_limits(self, jnt_angles):
        # gradient of the quadratic centering potential going towads mid thresh range joint angles
        # how this works is it computes a penalty for how far each joint has drifted
        # and helps turn it into a restorative velocity to bring it back to calculated midpoint
        return -self.k_jlim * (jnt_angles - self.angle_midpoints) / (self.q_span**2)

    def _grad_manipulability(self, jnt_angles, eps=1e-5):
        # Yoshikawa manipulability gradient
        grad = np.zeros(self.model.num_joints)
        for i in range(self.model.num_joints):
            zeroes = np.zeros(self.model.num_joints)
            zeroes[i] = eps
            angle_minus = jnt_angles - zeroes
            angle_plus = jnt_angles + zeroes
            w_plus = self.model.yoshi_manipulability(angle_plus)
            w_minus = self.model.yoshi_manipulability(angle_minus)
            grad[i] = (w_plus - w_minus) / (2.0 * eps)
        return self.manipulabilitys * grad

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
        )
        # biolerplated and moved to a c2 method this inherits from

        # project joint-centering and manipulability gradients into the null space
        # return to midpoint (posturing) and maximizes yoshikawa manipulability
        posture_grad = self._grad_joint_limits(jnt_angles) + self._grad_manipulability(
            jnt_angles
        )
        final_vel = primary_vel + null_space_projector @ posture_grad
        final_vel = np.clip(final_vel, -self.dq_max, self.dq_max)
        return final_vel, pos, base_jacobian
