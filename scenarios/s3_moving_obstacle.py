import numpy as np

NAME = "S3_moving_obstacle"

R_DOWN = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
)


def get_state(t: float, T_total: float):
    p_start = np.array([0.46, -0.15, 0.44])
    p_end = np.array([0.46, 0.15, 0.44])

    tau = np.clip(t / T_total, 0.0, 1.0)
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    ds = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / T_total

    p_des = p_start + s * (p_end - p_start)
    v_des = ds * (p_end - p_start)

    obs_pos = np.array([0.27, -0.25 + 0.50 * tau, 0.52])
    obstacles = [
        (obs_pos, 0.08),
    ]
    return p_des, v_des, R_DOWN.copy(), obstacles
