from scenarios import (
    s1_nominal_circle,
    s2_static_obstacle,
    s3_moving_obstacle,
    s4_singularity_stress,
    s5_multi_obstacle_corridor,
    s6_oscillating_obstacle,
    s7_coupled_obstacle_jlim,
)

SCENARIO_MODULES = [
    s1_nominal_circle,
    s2_static_obstacle,
    s3_moving_obstacle,
    s4_singularity_stress,
    s5_multi_obstacle_corridor,
    s6_oscillating_obstacle,
    s7_coupled_obstacle_jlim,
]

SCENARIO_REGISTRY = {mod.NAME: mod.get_state for mod in SCENARIO_MODULES}
ALL_SCENARIOS = [mod.NAME for mod in SCENARIO_MODULES]


def generate_trajectory(scenario: str, t: float, T_total: float):
    """Dispatch scenario name to its modular state generator."""
    if scenario not in SCENARIO_REGISTRY:
        raise ValueError(f"Unknown scenario: {scenario}")
    return SCENARIO_REGISTRY[scenario](t, T_total)
