import numpy as np

NAME = "S6_oscillating_obstacle"

R_DOWN = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
)


def get_state(t: float, T_total: float):
    center = np.array([0.46, 0.0, 0.44])
    omega = 2.0 * np.pi / T_total

    p_des = center + np.array(
        [
            0.05 * np.sin(omega * t),
            0.12 * np.sin(2.0 * omega * t),
            0.04 * np.cos(omega * t),
        ]
    )
    v_des = np.array(
        [
            0.05 * omega * np.cos(omega * t),
            0.24 * omega * np.cos(2.0 * omega * t),
            -0.04 * omega * np.sin(omega * t),
        ]
    )
    obs_x = 0.36 - 0.10 * np.sin(2.0 * omega * t)
    obs_y = 0.06 + 0.03 * np.cos(omega * t)
    obstacles = [
        (np.array([obs_x, obs_y, 0.52]), 0.075),
    ]
    return p_des, v_des, R_DOWN.copy(), obstacles
