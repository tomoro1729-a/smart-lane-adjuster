from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from model import (
    LaneParams,
    BallParams,
    ThrowParams,
    create_house_oil_pattern,
    simulate_single_throw,
)

FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_exp1_phases():
    """実験1: 1投目の軌道とすべり速度からスキッド・フック・ロールの3相を検証。"""
    lane = LaneParams()
    ball = BallParams()
    throw = ThrowParams()
    oil0 = create_house_oil_pattern(lane)

    res, _ = simulate_single_throw(oil0, lane, ball, throw, update_oil=False)
    x = res["states"][:, 0]
    y = res["states"][:, 1]
    slip = res["slip_speed"]
    B = res["states"][:, 6]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # 左図: オイル分布上のボール軌道
    ax = axes[0]
    im = ax.imshow(
        oil0.T,
        origin="lower",
        extent=[0, lane.width, 0, lane.length],
        aspect="auto",
        cmap="Blues",
        alpha=0.85,
    )
    ax.plot(x, y, color="crimson", linewidth=2.5, label="Ball Trajectory")
    ax.axvline(lane.width / 2.0, color="gray", linestyle="--", linewidth=1, label="Center (Head Pin)")
    ax.axhline(lane.oil_length, color="navy", linestyle=":", linewidth=1.2, label="Oil Pattern End (~40 ft)")
    ax.set_title("Exp 1: Single Throw Trajectory on Oil Pattern")
    ax.set_xlabel("Lane Width x [m] (Right = 1.05 m)")
    ax.set_ylabel("Lane Length y [m]")
    ax.legend(loc="lower left", fontsize=8)
    fig.colorbar(im, ax=ax, label="Oil Volume O(x, y)")

    # 右図: 距離に対するすべり速度とボール表面オイル量
    ax2 = axes[1]
    ax2.plot(y, slip, color="darkorange", linewidth=2.2, label="Slip Speed ||v_s|| [m/s]")
    ax2.axvline(lane.oil_length, color="navy", linestyle=":", linewidth=1.2)
    ax2.set_title("Exp 1: Skid -> Hook -> Roll Transition")
    ax2.set_xlabel("Lane Length y [m]")
    ax2.set_ylabel("Slip Speed [m/s]", color="darkorange")
    ax2.grid(True, alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(y, B, color="teal", linestyle="--", linewidth=1.8, label="Ball Surface Oil B(t)")
    ax2_r.set_ylabel("Ball Oil Level B(t)", color="teal")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    fig.tight_layout()
    out_path = FIG_DIR / "exp1_trajectory.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Exp 1] Saved {out_path} | x_pin = {res['x_pin']:.3f} m")


def run_exp2_breakdown(n_throws: int = 40):
    """実験2: 同一条件で連投したときの軌道崩壊（ポケットからのズレ）を検証。"""
    lane = LaneParams()
    ball = BallParams(alpha_abs=1.5, alpha_dep=0.15, oil_impact=0.18)  # リアクティブ想定
    throw = ThrowParams()
    oil = create_house_oil_pattern(lane)

    trajectories = {}
    x_pins = []

    for n in range(1, n_throws + 1):
        res, oil = simulate_single_throw(oil, lane, ball, throw, update_oil=True)
        x_pins.append(res["x_pin"])
        if n in (1, 10, 20, 40):
            trajectories[n] = (res["states"][:, 0], res["states"][:, 1])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    # 左図: 投球回数ごとの軌道変化
    ax = axes[0]
    colors = {1: "#1f77b4", 10: "#2ca02c", 20: "#ff7f0e", 40: "#d62728"}
    for n, (tx, ty) in trajectories.items():
        ax.plot(tx, ty, label=f"Throw #{n}", color=colors[n], linewidth=2.0)
    ax.axvspan(0.55, 0.62, color="gold", alpha=0.25, label="Pocket Zone (Righty)")
    ax.set_xlim(0.2, 0.9)
    ax.set_ylim(0, lane.length)
    ax.set_title("Exp 2: Trajectory Shift Over Repeated Throws")
    ax.set_xlabel("Lane Width x [m]")
    ax.set_ylabel("Lane Length y [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 右図: 投球回数に対するヘッドピン到達位置 x_pin
    ax2 = axes[1]
    throws_idx = np.arange(1, n_throws + 1)
    ax2.plot(throws_idx, x_pins, marker="o", markersize=4, color="crimson")
    ax2.axhspan(0.55, 0.62, color="gold", alpha=0.25, label="Pocket Zone")
    ax2.set_title("Exp 2: Pin Arrival Position x_pin vs. Throw Count")
    ax2.set_xlabel("Throw Number n")
    ax2.set_ylabel("Arrival Position x_pin [m]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path = FIG_DIR / "exp2_breakdown.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Exp 2] Saved {out_path} | x_pin(#1)={x_pins[0]:.3f} m -> x_pin(#{n_throws})={x_pins[-1]:.3f} m")


def run_exp3_coverstock_comparison(n_throws: int = 40):
    """実験3: リアクティブ樹脂(吸収型) vs ウレタン(運搬型) のオイル変化比較。"""
    lane = LaneParams()
    throw = ThrowParams()
    oil_init = create_house_oil_pattern(lane)

    reactive = BallParams(alpha_abs=1.6, alpha_dep=0.10, oil_impact=0.20)
    urethane = BallParams(alpha_abs=0.8, alpha_dep=1.80, oil_impact=0.25)

    oil_r = oil_init.copy()
    oil_u = oil_init.copy()
    x_pins_r, x_pins_u = [], []

    for _ in range(n_throws):
        res_r, oil_r = simulate_single_throw(oil_r, lane, reactive, throw, update_oil=True)
        res_u, oil_u = simulate_single_throw(oil_u, lane, urethane, throw, update_oil=True)
        x_pins_r.append(res_r["x_pin"])
        x_pins_u.append(res_u["x_pin"])

    diff_r = oil_r - oil_init
    diff_u = oil_u - oil_init
    vmax = max(np.max(np.abs(diff_r)), np.max(np.abs(diff_u)), 0.05)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))

    # 左: リアクティブのオイル差分
    im1 = axes[0].imshow(
        diff_r.T, origin="lower", extent=[0, lane.width, 0, lane.length],
        aspect="auto", cmap="RdBu", vmin=-vmax, vmax=vmax
    )
    axes[0].set_title(f"Reactive (Oil Diff after {n_throws} throws)")
    axes[0].set_xlabel("Lane Width x [m]")
    axes[0].set_ylabel("Lane Length y [m]")
    fig.colorbar(im1, ax=axes[0], label="Delta Oil (Blue=Carrydown, Red=Depleted)")

    # 中央: ウレタンのオイル差分
    im2 = axes[1].imshow(
        diff_u.T, origin="lower", extent=[0, lane.width, 0, lane.length],
        aspect="auto", cmap="RdBu", vmin=-vmax, vmax=vmax
    )
    axes[1].set_title(f"Urethane (Oil Diff after {n_throws} throws)")
    axes[1].set_xlabel("Lane Width x [m]")
    axes[1].set_ylabel("Lane Length y [m]")
    fig.colorbar(im2, ax=axes[1], label="Delta Oil")

    # 右: 到達位置の推移比較
    throws_idx = np.arange(1, n_throws + 1)
    axes[2].plot(throws_idx, x_pins_r, label="Reactive (Hooks Earlier -> Left)", color="crimson", linewidth=2)
    axes[2].plot(throws_idx, x_pins_u, label="Urethane (Carrydown -> Right)", color="royalblue", linewidth=2)
    axes[2].set_title("Arrival Position x_pin Comparison")
    axes[2].set_xlabel("Throw Number n")
    axes[2].set_ylabel("Arrival Position x_pin [m]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    out_path = FIG_DIR / "exp3_oil_comparison.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(
        f"[Exp 3] Saved {out_path} | "
        f"Reactive shift: {x_pins_r[-1] - x_pins_r[0]:+.3f} m, "
        f"Urethane shift: {x_pins_u[-1] - x_pins_u[0]:+.3f} m"
    )


if __name__ == "__main__":
    run_exp1_phases()
    run_exp2_breakdown(n_throws=40)
    run_exp3_coverstock_comparison(n_throws=40)