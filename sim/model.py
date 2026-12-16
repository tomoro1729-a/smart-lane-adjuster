from dataclasses import dataclass
import numpy as np


@dataclass
class LaneParams:
    width: float = 1.05        # レーン幅 [m] (板目39枚相当)
    length: float = 18.288     # ファウルライン〜ヘッドピン [m] (60 ft)
    nx: int = 39               # x方向格子数 (板目単位)
    ny: int = 60               # y方向格子数 (1 ft単位)
    oil_length: float = 12.2   # オイル塗布長 [m] (約40 ft)
    mu_oil: float = 0.04       # オイル上の動摩擦係数
    mu_dry: float = 0.22       # ドライゾーンの動摩擦係数
    g: float = 9.81            # 重力加速度 [m/s^2]


@dataclass
class BallParams:
    mass: float = 6.8          # ボール質量 [kg] (約15ポンド)
    radius: float = 0.108      # ボール半径 [m]
    alpha_abs: float = 1.2     # オイル吸収率 (削れやすさ) [1/s]
    alpha_dep: float = 0.25    # オイル再付着率 (キャリーダウンしやすさ) [1/s]
    oil_impact: float = 0.12   # 1投あたりのレーンオイル更新強度
    track_sigma: float = 0.045 # トラック幅の広がり (ガウス標準偏差) [m]

    @property
    def inertia(self) -> float:
        return 0.4 * self.mass * (self.radius ** 2)


@dataclass
class ThrowParams:
    x0: float = 0.72           # リリースx位置 [m] (右投げ: 右端1.05m、中央0.525m)
    v0: float = 7.8            # 初速 [m/s]
    angle_deg: float = 1.2     # リリース角 [deg] (+で右外向き)
    rev_rpm: float = 300.0     # 回転数 [rpm]
    axis_rot_deg: float = 45.0 # アクシスローテーション [deg]


def create_house_oil_pattern(lane: LaneParams) -> np.ndarray:
    """一般的なハウスショット風の初期2次元オイル分布 O_0(x, y) を生成する。"""
    xs = np.linspace(0.0, lane.width, lane.nx)
    ys = np.linspace(0.0, lane.length, lane.ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    # 中央が濃く、両端が薄い横方向プロファイル
    x_center = lane.width / 2.0
    lateral = 0.35 + 0.65 * np.exp(-((X - x_center) / 0.32) ** 2)

    # oil_length付近で滑らかにドライへ落ちる縦方向プロファイル
    longitudinal = 1.0 / (1.0 + np.exp((Y - lane.oil_length) / 0.45))

    oil_map = np.clip(lateral * longitudinal, 0.0, 1.0)
    return oil_map


def sample_oil(oil_map: np.ndarray, x: float, y: float, lane: LaneParams) -> float:
    """座標 (x, y) におけるオイル量をバイリニア補間で取得する。"""
    fx = np.clip(x / lane.width, 0.0, 1.0) * (lane.nx - 1)
    fy = np.clip(y / lane.length, 0.0, 1.0) * (lane.ny - 1)

    ix = min(int(fx), lane.nx - 2)
    iy = min(int(fy), lane.ny - 2)
    tx = fx - ix
    ty = fy - iy

    o00 = oil_map[ix, iy]
    o10 = oil_map[ix + 1, iy]
    o01 = oil_map[ix, iy + 1]
    o11 = oil_map[ix + 1, iy + 1]

    return float(
        (1 - tx) * (1 - ty) * o00
        + tx * (1 - ty) * o10
        + (1 - tx) * ty * o01
        + tx * ty * o11
    )


def derivatives(
    state: np.ndarray,
    oil_map: np.ndarray,
    lane: LaneParams,
    ball: BallParams,
    eps: float = 1e-3,
) -> np.ndarray:
    """
    状態ベクトル [x, y, vx, vy, wx, wy, B] の時間微分を計算する。
    """
    x, y, vx, vy, wx, wy, B = state

    oil_val = sample_oil(oil_map, x, y, lane)
    mu = lane.mu_dry - (lane.mu_dry - lane.mu_oil) * oil_val

    # 接地面のすべり速度
    vsx = vx - ball.radius * wy
    vsy = vy + ball.radius * wx
    vs_norm = np.sqrt(vsx ** 2 + vsy ** 2 + eps ** 2)

    # 動摩擦力
    f_mag = mu * ball.mass * lane.g
    fx = -f_mag * (vsx / vs_norm)
    fy = -f_mag * (vsy / vs_norm)

    # 並進・回転の運動方程式
    dvx = fx / ball.mass
    dvy = fy / ball.mass
    dwx = (ball.radius * fy) / ball.inertia
    dwy = -(ball.radius * fx) / ball.inertia

    # ボール表面のオイル吸収・再付着 (魔改造項)
    dB = (
        ball.alpha_abs * max(oil_val - B, 0.0)
        - ball.alpha_dep * max(B - oil_val, 0.0)
    )

    return np.array([vx, vy, dvx, dvy, dwx, dwy, dB], dtype=float)


def simulate_single_throw(
    oil_map: np.ndarray,
    lane: LaneParams,
    ball: BallParams,
    throw: ThrowParams,
    dt: float = 0.005,
    update_oil: bool = True,
):
    """
    1投分の軌道をRK4で数値積分し、必要に応じてオイルマップを更新して返す。
    """
    angle_rad = np.deg2rad(throw.angle_deg)
    vx0 = throw.v0 * np.sin(angle_rad)
    vy0 = throw.v0 * np.cos(angle_rad)

    omega_mag = throw.rev_rpm * 2.0 * np.pi / 60.0
    rot_rad = np.deg2rad(throw.axis_rot_deg)
    # 右投げフック: wx < 0 (前回転), wy < 0 (左曲がり成分)
    wx0 = -omega_mag * np.cos(rot_rad)
    wy0 = -omega_mag * np.sin(rot_rad)

    state = np.array([throw.x0, 0.0, vx0, vy0, wx0, wy0, 0.0], dtype=float)

    times = [0.0]
    states = [state.copy()]
    dB_history = [0.0]

    t = 0.0
    max_steps = 1200  # 最大6秒

    for _ in range(max_steps):
        k1 = derivatives(state, oil_map, lane, ball)
        k2 = derivatives(state + 0.5 * dt * k1, oil_map, lane, ball)
        k3 = derivatives(state + 0.5 * dt * k2, oil_map, lane, ball)
        k4 = derivatives(state + dt * k3, oil_map, lane, ball)

        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        state[6] = np.clip(state[6], 0.0, 1.0)
        t += dt

        times.append(t)
        states.append(state.copy())
        dB_history.append(k1[6])

        # ヘッドピン到達またはガターで終了
        if state[1] >= lane.length or state[0] <= 0.0 or state[0] >= lane.width:
            break

    times = np.array(times)
    states = np.array(states)
    dB_history = np.array(dB_history)

    # すべり速度ノルムを算出 (スキッド・フック・ロール判定用)
    vsx = states[:, 2] - ball.radius * states[:, 5]
    vsy = states[:, 3] + ball.radius * states[:, 4]
    slip_speed = np.sqrt(vsx ** 2 + vsy ** 2)

    next_oil = oil_map.copy()
    if update_oil:
        xs = np.linspace(0.0, lane.width, lane.nx)
        ys = np.linspace(0.0, lane.length, lane.ny)
        delta_oil = np.zeros_like(oil_map)

        for i in range(len(states)):
            bx, by = states[i, 0], states[i, 1]
            if not (0.0 <= bx <= lane.width and 0.0 <= by <= lane.length):
                continue
            # ボールが吸収した分(dB > 0)はレーンから減り、吐き出した分(dB < 0)はレーンへ増える
            wx_kernel = np.exp(-0.5 * ((xs - bx) / ball.track_sigma) ** 2)
            wy_kernel = np.exp(-0.5 * ((ys - by) / 0.25) ** 2)
            delta_oil += ball.oil_impact * dB_history[i] * dt * np.outer(wx_kernel, wy_kernel)

        next_oil = np.clip(oil_map - delta_oil, 0.0, 1.0)

    result = {
        "t": times,
        "states": states,
        "slip_speed": slip_speed,
        "x_pin": float(states[-1, 0]),
        "y_end": float(states[-1, 1]),
    }
    return result, next_oil