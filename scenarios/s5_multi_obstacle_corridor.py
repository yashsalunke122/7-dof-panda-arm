import numpy as np

NAME = "S5_multi_obstacle_corridor"

R_DOWN = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
)


def get_state(t: float, T_total: float):
    p_start = np.array([0.46, -0.22, 0.42])
    p_end = np.array([0.46, 0.22, 0.42])

    tau = np.clip(t / T_total, 0.0, 1.0)
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    ds = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / T_total

    p_des = p_start + s * (p_end - p_start)
    v_des = ds * (p_end - p_start)

    obstacles = [
        (np.array([0.27, -0.09, 0.56]), 0.065),
        (np.array([0.29, 0.09, 0.46]), 0.065),
    ]
    return p_des, v_des, R_DOWN.copy(), obstacles
