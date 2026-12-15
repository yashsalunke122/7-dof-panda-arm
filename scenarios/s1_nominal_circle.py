import numpy as np

NAME = "S1_nominal_circle"

R_DOWN = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
)


def get_state(t: float, T_total: float):
    center = np.array([0.45, 0.0, 0.45])
    radius = 0.12
    omega = 2.0 * np.pi / T_total

    p_des = center + np.array(
        [
            radius * np.cos(omega * t),
            radius * np.sin(omega * t),
            0.04 * np.sin(2.0 * omega * t),
        ]
    )
    v_des = np.array(
        [
            -radius * omega * np.sin(omega * t),
            radius * omega * np.cos(omega * t),
            0.08 * omega * np.cos(2.0 * omega * t),
        ]
    )
    return p_des, v_des, R_DOWN.copy(), []
