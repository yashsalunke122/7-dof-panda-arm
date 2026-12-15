import numpy as np

NAME = "S7_coupled_obstacle_jlim"

R_DOWN = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
)


def get_state(t: float, T_total: float):
    p_des = np.array([0.42, 0.18, 0.39])
    v_des = np.zeros(3)

    tau = np.clip(t / T_total, 0.0, 1.0)
    obs_pos = np.array([0.25 + 0.03 * tau, -0.14 + 0.36 * tau, 0.50])
    obstacles = [
        (obs_pos, 0.08),
    ]
    return p_des, v_des, R_DOWN.copy(), obstacles
