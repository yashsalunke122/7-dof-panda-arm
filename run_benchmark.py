#!/usr/bin/env python3
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from panda_model import PandaSimModel
from scenarios import ALL_SCENARIOS, generate_trajectory
from controllers import (
    BaselinePinvController,
    DLSController,
    DLSPostureNullSpaceController,
    DLSFullAvoidanceController,
)

BUILD_DIR = "build"
os.makedirs(BUILD_DIR, exist_ok=True)


def simulate_run(
    controller,
    model: PandaSimModel,
    scenario: str,
    dt: float = 0.01,
    T_total: float = 4.0,
):
    p0, _, R0, _ = generate_trajectory(scenario, 0.0, T_total)
    jnt_angles = model.ikine_start(p0, R0)

    times = np.arange(0.0, T_total, dt)
    logs = {
        "t": times,
        "q": [],
        "link_pts": [],
        "obstacles": [],
        "p_des": [],
        "p_curr": [],
        "dq_norm": [],
        "pos_err": [],
        "manip": [],
        "clearance": [],
        "jlim_margin": [],
    }

    for t in times:
        p_des, v_des, R_des, obstacles = generate_trajectory(scenario, t, T_total)
        dq, e_pos, J = controller.compute_joint_velocity(
            jnt_angles, p_des, v_des, R_des, obstacles
        )

        p_curr, _ = model.fkine(jnt_angles)
        w = model.yoshi_manipulability(jnt_angles)
        link_pts = model.get_link_positions(jnt_angles)
        clear = model.min_multi_obstacle_clearance(link_pts, obstacles)
        margin = model.joint_limit_margin(jnt_angles)

        logs["q"].append(jnt_angles.copy())
        logs["link_pts"].append(link_pts.copy())
        logs["obstacles"].append([(pos.copy(), rad) for pos, rad in obstacles])
        logs["p_des"].append(p_des.copy())
        logs["p_curr"].append(p_curr.copy())
        logs["dq_norm"].append(float(np.linalg.norm(dq)))
        logs["pos_err"].append(float(np.linalg.norm(e_pos)))
        logs["manip"].append(w)
        logs["clearance"].append(clear)
        logs["jlim_margin"].append(margin)

        jnt_angles = jnt_angles + dq * dt

    for k in [
        "q",
        "link_pts",
        "p_des",
        "p_curr",
        "dq_norm",
        "pos_err",
        "manip",
        "clearance",
        "jlim_margin",
    ]:
        logs[k] = np.array(logs[k])
    return logs

# Generated
def save_report_figures(results: dict, ctrl_names: list):
    colors = {
        "C1_Baseline_Pinv": "#d62728",
        "C2_DLS_Only": "#ff7f0e",
        "C3_DLS_Posture_NS": "#2ca02c",
        "C4_DLS_Full_Avoidance": "#1f77b4",
    }
    labels = {
        "C1_Baseline_Pinv": "C1: Baseline Pinv",
        "C2_DLS_Only": "C2: DLS Only",
        "C3_DLS_Posture_NS": "C3: DLS + Posture NS",
        "C4_DLS_Full_Avoidance": "C4: DLS + Full Avoidance (Proposed)",
    }

    # Fig 1: Static & Moving Obstacle Clearance (S2, S3, S5, S6)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    obs_scenarios = [
        ("S2_static_obstacle", "S2: Single Static Obstacle Clearance"),
        ("S3_moving_obstacle", "S3: Linear Moving Obstacle Clearance"),
        ("S5_multi_obstacle_corridor", "S5: Multi-Obstacle Corridor Clearance"),
        ("S6_oscillating_obstacle", "S6: Oscillating Dynamic Obstacle Clearance"),
    ]
    for idx, (sc, title) in enumerate(obs_scenarios):
        ax = axs[idx // 2, idx % 2]
        for cname in ctrl_names:
            d = results[(cname, sc)]
            ax.plot(
                d["t"],
                d["clearance"] * 100.0,
                label=labels[cname],
                color=colors[cname],
                linewidth=2.0,
            )
        ax.axhline(
            0.0,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="Collision Boundary (0 cm)",
        )
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Min Link Clearance (cm)")
        ax.grid(True, alpha=0.35)
        if idx == 1:
            ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(BUILD_DIR, "fig1_obstacle_clearance.png"), dpi=250)
    plt.close()

    # Fig 2: End-Effector Tracking Error across S1, S2, S3, S5
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    track_scenarios = [
        ("S1_nominal_circle", "S1: Nominal 3D Circle Tracking Error"),
        ("S2_static_obstacle", "S2: Static Obstacle Tracking Error"),
        ("S3_moving_obstacle", "S3: Moving Obstacle Tracking Error"),
        ("S5_multi_obstacle_corridor", "S5: Multi-Obstacle Corridor Tracking Error"),
    ]
    for idx, (sc, title) in enumerate(track_scenarios):
        ax = axs[idx // 2, idx % 2]
        for cname in ctrl_names:
            d = results[(cname, sc)]
            ax.plot(
                d["t"],
                d["pos_err"] * 1000.0,
                label=labels[cname],
                color=colors[cname],
                linewidth=1.8,
            )
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("End-Effector Error (mm)")
        ax.grid(True, alpha=0.35)
        if idx == 1:
            ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(BUILD_DIR, "fig2_tracking_error.png"), dpi=250)
    plt.close()

    # Fig 3: Scenario 4 Singularity & Joint-Limit Stress
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    sc = "S4_singularity_stress"
    for cname in ctrl_names:
        d = results[(cname, sc)]
        axs[0].plot(
            d["t"], d["manip"], label=labels[cname], color=colors[cname], linewidth=1.8
        )
        axs[1].plot(
            d["t"],
            d["jlim_margin"],
            label=labels[cname],
            color=colors[cname],
            linewidth=1.8,
        )
        axs[2].plot(
            d["t"],
            np.minimum(d["dq_norm"], 10.0),
            label=labels[cname],
            color=colors[cname],
            linewidth=1.8,
        )

    axs[0].set_title("S4: Yoshikawa Manipulability w(q)")
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("w(q)")
    axs[0].grid(True, alpha=0.35)

    axs[1].axhline(
        0.0, color="black", linestyle="--", linewidth=1.1, label="Joint Limit Stop"
    )
    axs[1].set_title("S4: Min Joint-Limit Margin")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("Normalized Margin")
    axs[1].set_ylim(-0.25, 0.35)
    axs[1].grid(True, alpha=0.35)

    axs[2].set_title("S4: Joint Velocity Norm ||dq||")
    axs[2].set_xlabel("Time (s)")
    axs[2].set_ylabel("||dq|| (rad/s, capped at 10)")
    axs[2].grid(True, alpha=0.35)
    axs[2].legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(BUILD_DIR, "fig3_singularity_stress.png"), dpi=250)
    plt.close()

    # Fig 4: Scenario 7 Coupled Obstacle + Joint-Limit Conflict
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    sc7 = "S7_coupled_obstacle_jlim"
    for cname in ctrl_names:
        d = results[(cname, sc7)]
        axs[0].plot(
            d["t"],
            d["clearance"] * 100.0,
            label=labels[cname],
            color=colors[cname],
            linewidth=2.0,
        )
        axs[1].plot(
            d["t"],
            d["jlim_margin"],
            label=labels[cname],
            color=colors[cname],
            linewidth=2.0,
        )
    axs[0].axhline(0.0, color="black", linestyle="--", linewidth=1.1)
    axs[0].set_title("S7: Obstacle Clearance Under Joint-Limit Stress")
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Min Link Clearance (cm)")
    axs[0].grid(True, alpha=0.35)

    axs[1].axhline(0.0, color="black", linestyle="--", linewidth=1.1)
    axs[1].set_title("S7: Normalized Joint-Limit Margin")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("Normalized Margin")
    axs[1].grid(True, alpha=0.35)
    axs[1].legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(BUILD_DIR, "fig4_coupled_jlim_stress.png"), dpi=250)
    plt.close()

    # Fig 5: 3D Posture Reconfiguration Snapshot (C1 vs C4 in S5 Multi-Obstacle Corridor)
    fig = plt.figure(figsize=(10, 4.6))
    d_c1 = results[("C1_Baseline_Pinv", "S5_multi_obstacle_corridor")]
    d_c4 = results[("C4_DLS_Full_Avoidance", "S5_multi_obstacle_corridor")]
    t_crit = int(np.argmin(d_c1["clearance"]))

    for idx, (d, title) in enumerate(
        [
            (
                d_c1,
                f"Baseline C1 at t={d_c1['t'][t_crit]:.2f}s (Clearance: {d_c1['clearance'][t_crit] * 100:.1f} cm)",
            ),
            (
                d_c4,
                f"Proposed C4 at t={d_c4['t'][t_crit]:.2f}s (Clearance: +{d_c4['clearance'][t_crit] * 100:.1f} cm)",
            ),
        ]
    ):
        ax = fig.add_subplot(1, 2, idx + 1, projection="3d")
        pts = d["link_pts"][t_crit]
        obs_list = d["obstacles"][t_crit]

        ax.plot(
            d["p_des"][:, 0],
            d["p_des"][:, 1],
            d["p_des"][:, 2],
            "k--",
            linewidth=1.2,
            label="Desired EE Path",
        )
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            "-o",
            color="#d62728" if idx == 0 else "#1f77b4",
            linewidth=3.5,
            markersize=5,
            label="Panda Links",
        )

        u, v = np.mgrid[0 : 2 * np.pi : 18j, 0 : np.pi : 10j]
        for obs_pos, rad in obs_list:
            xs = obs_pos[0] + rad * np.cos(u) * np.sin(v)
            ys = obs_pos[1] + rad * np.sin(u) * np.sin(v)
            zs = obs_pos[2] + rad * np.cos(v)
            ax.plot_wireframe(xs, ys, zs, color="orange", alpha=0.55)

        ax.set_xlim(0.0, 0.65)
        ax.set_ylim(-0.35, 0.35)
        ax.set_zlim(0.0, 0.85)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title(title, fontsize=9.5)
        ax.view_init(elev=22, azim=-55)
        ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(BUILD_DIR, "fig5_3d_corridor_avoidance.png"), dpi=250)
    plt.close()

# Generated
def save_four_controller_gif(
    results: dict, ctrl_names: list, scenario: str, filename: str
):
    """Render a 2x2 3D animation across all 4 controllers (C1-C4) as GIF in build/."""
    panel_titles = {
        "C1_Baseline_Pinv": "C1: Baseline Pinv",
        "C2_DLS_Only": "C2: DLS Only",
        "C3_DLS_Posture_NS": "C3: DLS + Posture NS",
        "C4_DLS_Full_Avoidance": "C4: DLS + Full Avoidance",
    }
    ref_d = results[(ctrl_names[0], scenario)]
    step = 4
    frames = range(0, len(ref_d["t"]), step)

    fig = plt.figure(figsize=(10.5, 8.8))
    axs = [fig.add_subplot(2, 2, i + 1, projection="3d") for i in range(4)]
    u, v = np.mgrid[0 : 2 * np.pi : 14j, 0 : np.pi : 8j]

    def update(frame_idx):
        for idx, cname in enumerate(ctrl_names):
            ax = axs[idx]
            d = results[(cname, scenario)]
            ax.cla()

            pts = d["link_pts"][frame_idx]
            obs_list = d["obstacles"][frame_idx]
            has_obs = len(obs_list) > 0
            clr_cm = d["clearance"][frame_idx] * 100.0 if has_obs else np.nan

            if not has_obs or np.isnan(clr_cm):
                status = "Free Space"
                arm_color = "#1f77b4" if cname == "C4_DLS_Full_Avoidance" else "#444444"
            elif clr_cm < 0:
                status = f"COLLISION ({clr_cm:.1f} cm)"
                arm_color = "#d62728"
            else:
                status = f"Clearance: +{clr_cm:.1f} cm"
                arm_color = "#1f77b4" if cname == "C4_DLS_Full_Avoidance" else "#2ca02c"

            ax.plot(
                d["p_des"][:, 0],
                d["p_des"][:, 1],
                d["p_des"][:, 2],
                "k--",
                linewidth=1.1,
            )
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                "-o",
                color=arm_color,
                linewidth=3.0,
                markersize=4.0,
            )

            for obs_pos, rad in obs_list:
                xs = obs_pos[0] + rad * np.cos(u) * np.sin(v)
                ys = obs_pos[1] + rad * np.sin(u) * np.sin(v)
                zs = obs_pos[2] + rad * np.cos(v)
                ax.plot_wireframe(xs, ys, zs, color="darkorange", alpha=0.6)

            ax.set_xlim(0.0, 0.65)
            ax.set_ylim(-0.35, 0.35)
            ax.set_zlim(0.0, 0.85)
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")
            ax.view_init(elev=22, azim=-55)
            ax.set_title(
                f"{panel_titles.get(cname, cname)} | t={d['t'][frame_idx]:.2f}s\n{status}",
                fontsize=9.5,
            )
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=40)
    anim.save(os.path.join(BUILD_DIR, filename), writer=PillowWriter(fps=25))
    plt.close()

# Generated
if __name__ == "__main__":
    model = PandaSimModel()
    controllers = [
        BaselinePinvController(model),
        DLSController(model),
        DLSPostureNullSpaceController(model),
        DLSFullAvoidanceController(model),
    ]

    results = {}
    rows = []
    print("=== Full 4-Controller x 7-Scenario Benchmark ===")
    for sc in ALL_SCENARIOS:
        print(f"\n--- Scenario: {sc} ---")
        for ctrl in controllers:
            res = simulate_run(ctrl, model, sc)
            results[(ctrl.name, sc)] = res

            rmse_mm = float(np.sqrt(np.mean(res["pos_err"] ** 2)) * 1000.0)
            min_clear_cm = (
                float(np.nanmin(res["clearance"]) * 100.0)
                if not np.all(np.isnan(res["clearance"]))
                else np.nan
            )
            mean_w = float(np.mean(res["manip"]))
            min_w = float(np.min(res["manip"]))
            min_margin = float(np.min(res["jlim_margin"]))
            peak_dq = float(np.max(res["dq_norm"]))

            print(
                f"{ctrl.name:22s} | RMSE: {rmse_mm:6.2f} mm | MinClear: {min_clear_cm:6.2f} cm | "
                f"MeanW: {mean_w:.4f} | MinW: {min_w:.4f} | MinJLim: {min_margin:+.3f} | Peak|dq|: {peak_dq:7.2f}"
            )
            rows.append(
                [
                    sc,
                    ctrl.name,
                    rmse_mm,
                    min_clear_cm,
                    mean_w,
                    min_w,
                    min_margin,
                    peak_dq,
                ]
            )

    csv_path = os.path.join(BUILD_DIR, "benchmark_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Scenario",
                "Controller",
                "RMSE_mm",
                "MinClear_cm",
                "MeanManip",
                "MinManip",
                "MinJLimMargin",
                "Peak_dq_rad_s",
            ]
        )
        writer.writerows(rows)
    print(f"\nSaved {csv_path}")

    ctrl_names = [c.name for c in controllers]
    save_report_figures(results, ctrl_names)
    print(f"Saved 5 report figures in {BUILD_DIR}/")

    print("Rendering 4-controller animations in build/ (this takes ~35-45 seconds)...")
    save_four_controller_gif(
        results, ctrl_names, "S2_static_obstacle", "demo_S2_static_obstacle.gif"
    )
    save_four_controller_gif(
        results, ctrl_names, "S3_moving_obstacle", "demo_S3_moving_obstacle.gif"
    )
    save_four_controller_gif(
        results,
        ctrl_names,
        "S5_multi_obstacle_corridor",
        "demo_S5_multi_obstacle_corridor.gif",
    )
    save_four_controller_gif(
        results,
        ctrl_names,
        "S6_oscillating_obstacle",
        "demo_S6_oscillating_obstacle.gif",
    )
    print(f"Saved 4 animations in {BUILD_DIR}/")
