import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import roboticstoolbox as rtb
from spatialmath.base import tr2angvec


class PandaSimModel:
    """
    Python implementation of a 7DOF Franka Emika Panda kinematic model using
    exact Craig modified DH parameters
    """

    def __init__(self):
        self.num_joints = 7
        # Modified Craig DH parameters for each joint in the 7-DOF panda model
        # These were taken from Emika's official documentation
        divpy = np.pi / 2
        self.dh_params = np.array(
            [
                [0.0, 0.0, 0.333],  # J1
                [0.0, -divpy, 0.0],  # 2
                [0.0, divpy, 0.316],  # 3
                [0.0825, divpy, 0.0],  # 4
                [-0.0825, -divpy, 0.384],  # 5
                [0.0, divpy, 0.0],  # 6
                [0.088, divpy, 0.107],  # J7 plus flange
            ]
        )
        # Joint pos limits from Emika's documentation:
        self.q_min = np.array(
            [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
        )
        self.q_max = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])

        # qready is a good starting point from emika's default ready pose
        self.q_ready = np.array([0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.785])
        self.robot = (
            rtb.models.DH.Panda()
        )  # robotics toolbox panda function helpers - we wrap these for ease of use

    # The following are internal methods for computing kinematics, jacobians, and other
    # Properties of the panda robot
    # these are: _mdh_transform, _transforms, fkine, baseframe_jacobian
    # get_link_positions, ikine_start, yoshi_manipulability, joint_limit_margin, min_obstacle_clearance, min_multi_obstacle_clearance, orientation_error

    # The following 4 are methods that wrap the RTB panda model for ease of use in controllers
    def fkine(self, jnt_angles):
        T_ee = self.robot.fkine(jnt_angles)
        return T_ee.t.copy(), T_ee.R.copy()

    def baseframe_jacobian(self, jnt_angles):
        return self.robot.jacob0(jnt_angles)

    def get_link_positions(self, jnt_angles):
        frames = self.robot.fkine_all(jnt_angles)
        pos_s = []
        for frame in frames:
            pos_s.append(frame.t)
        return np.array(pos_s)

    def yoshi_manipulability(self, jnt_angles):
        return float(self.robot.manipulability(jnt_angles))

    # the below are self implementations that are useful for our controllers

    def _mdh_transform(self, a, alpha, d, theta):
        """Modified DH (mdh) homogeneous transform
        Helps us move from 1 coordinate joint to next along the arm
        """
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        cos_a = np.cos(alpha)
        sin_a = np.sin(alpha)
        return np.array(
            [
                [cos_t, -sin_t, 0.0, a],
                [sin_t * cos_a, cos_t * cos_a, -sin_a, -d * sin_a],
                [sin_t * sin_a, cos_t * sin_a, cos_a, d * cos_a],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    def _transforms(self, jnt_angles):
        """Return list of 4x4 homogeneous transforms [T_0_0->T_0_7]
        Cumulative among all joint frame transformation, frames 1->7 for a given vector of joint
        angles: q"""
        # T is the 4x4 transformation matrix
        # any suffixes like T_ee or T_i indicate transforms for joint i or the end effector pos
        T = np.eye(4)
        transforms = [T.copy()]
        for i in range(self.num_joints):
            a, alpha, d = self.dh_params[i]
            T = T @ self._mdh_transform(a, alpha, d, jnt_angles[i])
            transforms.append(T.copy())
        return transforms

    def ikine_start(self, P_0, R0):
        """Solve damped nonlinear least-squares IK for initial trajectory pose."""

        def residual(q_cand):
            p_c, R_c = self.fkine(q_cand)
            e_p = P_0 - p_c
            e_r = self.orientation_error(R0, R_c)
            return np.concatenate([e_p, e_r])

        res = least_squares(
            residual,
            self.q_ready,
            bounds=(self.q_min + 0.05, self.q_max - 0.05),
            ftol=1e-10,
            xtol=1e-10,
        )
        return res.x.copy()

    def joint_limit_margin(self, angles):

        # selfexplanatory - minimum distance to joint limits, normalized
        margins = np.minimum(angles - self.q_min, self.q_max - angles) / (
            self.q_max - self.q_min
        )
        return float(np.min(margins))

    def min_obstacle_clearance(self, link_points, obs_pos, obs_radius):
        """
        Minimum clearance across  links 2->7 to a single sphere/ovalish obstacle
        Negative values indicate collision! (flagged in controller/generated gif)
        """
        mininumdist = np.inf
        for i in range(1, len(link_points) - 1):
            a, b = link_points[i], link_points[i + 1]
            diff = b - a
            denom = np.dot(diff, diff)
            t = (
                0.0
                if denom < 1e-12
                else np.clip(np.dot(obs_pos - a, diff) / denom, 0.0, 1.0)
            )
            closest = a + t * diff
            dist = np.linalg.norm(obs_pos - closest) - obs_radius
            if dist < mininumdist:
                mininumdist = dist
        return float(mininumdist)

    def min_multi_obstacle_clearance(self, link_points, obstacles):
        """Minimum surface clearance (m) across all obstacles in the scene."""
        if not obstacles:
            return np.nan
        return float(
            min(
                self.min_obstacle_clearance(link_points, obs_pos, obs_rad)
                for obs_pos, obs_rad in obstacles
            )
        )

    def orientation_error(self, dest, curr):
        """Computes orientation error from ROT matrices"""
        error = dest @ curr.T
        angle, axis = tr2angvec(error)
        return angle * axis
