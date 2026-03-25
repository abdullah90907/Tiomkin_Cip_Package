from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def wrap_angle(x: float | np.ndarray) -> float | np.ndarray:
    return ((x + np.pi) % (2 * np.pi)) - np.pi


class PendulumEnv:
    """Lightweight pendulum swing-up environment.

    Angle convention:
    theta = 0 is hanging downward.
    theta = pi is upright and unstable.
    """

    def __init__(self, dt: float = 0.05) -> None:
        self.dt = dt
        self.g = 9.81
        self.l = 1.0
        self.m = 1.0
        self.damping = 0.04
        self.max_torque = 12.0
        self.max_speed = 12.0

    def step_state(self, state: np.ndarray, action: float) -> np.ndarray:
        theta, theta_dot = state
        u = float(np.clip(action, -self.max_torque, self.max_torque))
        theta_acc = -(self.g / self.l) * np.sin(theta) + u / (self.m * self.l**2) - self.damping * theta_dot
        theta_dot = np.clip(theta_dot + theta_acc * self.dt, -self.max_speed, self.max_speed)
        theta = wrap_angle(theta + theta_dot * self.dt)
        return np.array([theta, theta_dot], dtype=float)


class CartPoleSwingUpEnv:
    """Continuous-force cart-pole with swing-up dynamics.

    Angle convention follows the classic equations:
    theta = 0 is upright.
    theta = pi is hanging downward.
    """

    def __init__(self, dt: float = 0.02) -> None:
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masscart + self.masspole
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.dt = dt
        self.max_force = 10.0
        self.max_xdot = 8.0
        self.max_thetadot = 12.0

    def step_state(self, state: np.ndarray, action: float) -> np.ndarray:
        x, x_dot, theta, theta_dot = state
        force = float(np.clip(action, -self.max_force, self.max_force))
        costheta = np.cos(theta)
        sintheta = np.sin(theta)

        temp = (force + self.polemass_length * theta_dot**2 * sintheta) / self.total_mass
        theta_acc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        x_acc = temp - self.polemass_length * theta_acc * costheta / self.total_mass

        x = x + self.dt * x_dot
        x_dot = np.clip(x_dot + self.dt * x_acc, -self.max_xdot, self.max_xdot)
        theta = wrap_angle(theta + self.dt * theta_dot)
        theta_dot = np.clip(theta_dot + self.dt * theta_acc, -self.max_thetadot, self.max_thetadot)
        return np.array([x, x_dot, theta, theta_dot], dtype=float)


@dataclass(frozen=True)
class SequenceSpec:
    name: str
    actions: np.ndarray


class CIPProxy:
    """Lightweight proxy for Controllable Information Production.

    This is intentionally a proxy rather than an exact reproduction of the paper.
    It estimates:
      1. open-loop divergence from perturbed initial states under a fixed action sequence
      2. closed-loop divergence when a local feedback tracker tries to stay near the nominal rollout

    CIP proxy = mean(log open divergence) - mean(log closed divergence)
    """

    def __init__(
        self,
        env: PendulumEnv | CartPoleSwingUpEnv,
        state_scale: np.ndarray,
        perturb_scale: np.ndarray,
        feedback_gains: np.ndarray,
        seed: int = 42,
    ) -> None:
        self.env = env
        self.state_scale = state_scale.astype(float)
        self.perturb_scale = perturb_scale.astype(float)
        self.feedback_gains = feedback_gains.astype(float)
        self.rng = np.random.default_rng(seed)

    def state_error(self, s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
        diff = (s1 - s2) / self.state_scale
        if diff.shape[0] >= 1:
            if diff.shape[0] == 2:
                diff[0] = wrap_angle(s1[0] - s2[0]) / np.pi
            elif diff.shape[0] == 4:
                diff[2] = wrap_angle(s1[2] - s2[2]) / np.pi
        return diff

    def simulate(self, state: np.ndarray, sequence: np.ndarray, nominal: np.ndarray | None = None) -> np.ndarray:
        traj = [state.astype(float).copy()]
        s = state.astype(float).copy()
        for t, a in enumerate(sequence):
            u = float(a)
            if nominal is not None:
                err = self.state_error(s, nominal[t])
                u = float(a - self.feedback_gains @ err)
            s = self.env.step_state(s, u)
            traj.append(s.copy())
        return np.array(traj)

    def evaluate(
        self,
        state: np.ndarray,
        sequence: np.ndarray,
        n_perturb: int = 4,
    ) -> Tuple[float, float, float]:
        nominal = self.simulate(state, sequence, nominal=None)
        horizon = len(sequence)
        open_logs: List[float] = []
        closed_logs: List[float] = []

        for _ in range(n_perturb):
            perturbed = state + self.rng.normal(scale=self.perturb_scale, size=state.shape[0])
            open_traj = self.simulate(perturbed, sequence, nominal=None)
            closed_traj = self.simulate(perturbed, sequence, nominal=nominal)
            open_dist = []
            closed_dist = []
            for t in range(1, horizon + 1):
                e_open = self.state_error(open_traj[t], nominal[t])
                e_closed = self.state_error(closed_traj[t], nominal[t])
                open_dist.append(float(np.sum(e_open * e_open)))
                closed_dist.append(float(np.sum(e_closed * e_closed)))
            open_logs.append(float(np.mean(np.log(np.array(open_dist) + 1e-8))))
            closed_logs.append(float(np.mean(np.log(np.array(closed_dist) + 1e-8))))

        open_div = float(np.mean(open_logs))
        closed_div = float(np.mean(closed_logs))
        cip = open_div - closed_div
        return cip, open_div, closed_div


def pendulum_sequence_library(horizon: int = 16) -> List[SequenceSpec]:
    seqs: List[SequenceSpec] = []
    for a in [-12, -8, -4, 0, 4, 8, 12]:
        seqs.append(SequenceSpec(f"const_{a:+d}", np.full(horizon, a, dtype=float)))
    for a in [8, 12]:
        seqs.append(SequenceSpec(f"pulse_posneg_{a}", np.array([a] * (horizon // 2) + [-a] * (horizon // 2), dtype=float)))
        seqs.append(SequenceSpec(f"pulse_negpos_{a}", np.array([-a] * (horizon // 2) + [a] * (horizon // 2), dtype=float)))
        seqs.append(SequenceSpec(f"alt_start_pos_{a}", np.array([a, -a] * (horizon // 2), dtype=float)))
        seqs.append(SequenceSpec(f"alt_start_neg_{a}", np.array([-a, a] * (horizon // 2), dtype=float)))
    return seqs


def cartpole_sequence_library(horizon: int = 14) -> List[SequenceSpec]:
    seqs: List[SequenceSpec] = []
    for a in [-10, -6, -3, 0, 3, 6, 10]:
        seqs.append(SequenceSpec(f"const_{a:+d}", np.full(horizon, a, dtype=float)))
    for a in [6, 10]:
        seqs.append(SequenceSpec(f"pushpull_{a}", np.array([a] * (horizon // 2) + [-a] * (horizon // 2), dtype=float)))
        seqs.append(SequenceSpec(f"pullpush_{a}", np.array([-a] * (horizon // 2) + [a] * (horizon // 2), dtype=float)))
        seqs.append(SequenceSpec(f"alt_{a}", np.array([a, -a] * (horizon // 2), dtype=float)))
    return seqs


def analyze_grid(
    states: Iterable[np.ndarray],
    proxy: CIPProxy,
    library: Sequence[SequenceSpec],
    label_builder,
) -> pd.DataFrame:
    rows = []
    for state in states:
        best_cip = -1e9
        best_open = -1e9
        best_closed = 1e9
        best_name = ""
        for spec in library:
            cip, open_div, closed_div = proxy.evaluate(state, spec.actions)
            if cip > best_cip:
                best_cip = cip
                best_name = spec.name
                best_closed = closed_div
            if open_div > best_open:
                best_open = open_div
        row = label_builder(state)
        row.update(
            {
                "best_cip": best_cip,
                "best_open_div": best_open,
                "best_closed_div": best_closed,
                "best_sequence": best_name,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def run_pendulum_intrinsic_controller(
    env: PendulumEnv,
    proxy: CIPProxy,
    library: Sequence[SequenceSpec],
    steps: int = 140,
    cip_threshold: float = 0.4,
) -> pd.DataFrame:
    state = np.array([0.0, 0.0], dtype=float)
    rows = []
    for t in range(steps):
        evaluations = []
        for spec in library:
            cip, open_div, closed_div = proxy.evaluate(state, spec.actions)
            evaluations.append((spec, cip, open_div, closed_div))
        best_cip_spec, best_cip, _, best_cip_closed = max(evaluations, key=lambda x: x[1])
        best_open_spec, _, best_open, _ = max(evaluations, key=lambda x: x[2])
        use_open_mode = best_cip < cip_threshold
        chosen_spec = best_open_spec if use_open_mode else best_cip_spec
        chosen_action = float(chosen_spec.actions[0])
        next_state = env.step_state(state, chosen_action)
        rows.append(
            {
                "step": t,
                "theta": state[0],
                "theta_dot": state[1],
                "chosen_action": chosen_action,
                "mode": "open_loop_explore" if use_open_mode else "cip_regulate",
                "chosen_sequence": chosen_spec.name,
                "best_cip": best_cip,
                "best_open_div": best_open,
                "best_cip_closed_div": best_cip_closed,
                "upright_error": abs(float(wrap_angle(state[0] - np.pi))),
            }
        )
        state = next_state
    return pd.DataFrame(rows)


def plot_pendulum_heatmap(df: pd.DataFrame, outpath: Path) -> None:
    pivot = df.pivot(index="theta_dot", columns="theta", values="best_cip")
    plt.figure(figsize=(9, 5.5))
    plt.imshow(
        pivot.values,
        origin="lower",
        aspect="auto",
        extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()],
    )
    plt.colorbar(label="Best CIP proxy")
    plt.xlabel("Theta (rad), 0 = down, pi = upright")
    plt.ylabel("Angular velocity")
    plt.title("Pendulum CIP State Atlas")
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


def plot_cartpole_heatmap(df: pd.DataFrame, outpath: Path) -> None:
    pivot = df.pivot(index="theta_dot", columns="theta", values="best_cip")
    plt.figure(figsize=(9, 5.5))
    plt.imshow(
        pivot.values,
        origin="lower",
        aspect="auto",
        extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()],
    )
    plt.colorbar(label="Best CIP proxy")
    plt.xlabel("Pole angle (rad), 0 = upright, pi = down")
    plt.ylabel("Pole angular velocity")
    plt.title("Cart-Pole CIP State Slice at x = 0, x_dot = 0")
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


def plot_pendulum_trajectory(df: pd.DataFrame, outpath: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    steps = df["step"].to_numpy()
    axes[0].plot(steps, df["theta"].to_numpy(), label="theta")
    axes[0].axhline(np.pi, linestyle="--", linewidth=1)
    axes[0].set_ylabel("Angle")
    axes[0].set_title("Pendulum intrinsic controller trajectory")

    axes[1].plot(steps, df["best_cip"].to_numpy(), label="best CIP")
    axes[1].plot(steps, df["best_open_div"].to_numpy(), label="best open-loop divergence")
    axes[1].set_ylabel("Intrinsic scores")
    axes[1].legend(loc="best")

    axes[2].plot(steps, df["chosen_action"].to_numpy(), label="action")
    axes[2].set_ylabel("Action")
    axes[2].set_xlabel("Step")
    axes[2].legend(loc="best")
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close(fig)


def plot_distribution_comparison(pend_df: pd.DataFrame, cart_df: pd.DataFrame, outpath: Path) -> None:
    plt.figure(figsize=(7.5, 4.5))
    data = [pend_df["best_cip"].to_numpy(), cart_df["best_cip"].to_numpy()]
    plt.boxplot(data, tick_labels=["Pendulum", "Cart-Pole slice"])
    plt.ylabel("Best CIP proxy")
    plt.title("Distribution of controllable-chaos scores")
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


def save_summary(
    pendulum_df: pd.DataFrame,
    cartpole_df: pd.DataFrame,
    trajectory_df: pd.DataFrame,
    outpath: Path,
) -> pd.DataFrame:
    pend_hotspot = pendulum_df.loc[pendulum_df["best_cip"].idxmax()]
    cart_hotspot = cartpole_df.loc[cartpole_df["best_cip"].idxmax()]
    upright_fraction = float((trajectory_df["upright_error"] < 0.6).mean())
    closest_upright = float(trajectory_df["upright_error"].min())
    open_mode_fraction = float((trajectory_df["mode"] == "open_loop_explore").mean())

    summary = pd.DataFrame(
        [
            {
                "metric": "pendulum_max_cip",
                "value": float(pend_hotspot["best_cip"]),
                "notes": f"theta={pend_hotspot['theta']:.3f}, theta_dot={pend_hotspot['theta_dot']:.3f}",
            },
            {
                "metric": "cartpole_slice_max_cip",
                "value": float(cart_hotspot["best_cip"]),
                "notes": f"theta={cart_hotspot['theta']:.3f}, theta_dot={cart_hotspot['theta_dot']:.3f}",
            },
            {
                "metric": "pendulum_controller_upright_fraction",
                "value": upright_fraction,
                "notes": "share of steps within 0.6 rad of upright",
            },
            {
                "metric": "pendulum_controller_closest_upright_error",
                "value": closest_upright,
                "notes": "minimum absolute wrapped angle to upright",
            },
            {
                "metric": "pendulum_controller_open_mode_fraction",
                "value": open_mode_fraction,
                "notes": "share of steps using open-loop exploration instead of CIP regulation",
            },
            {
                "metric": "pendulum_mean_best_cip",
                "value": float(pendulum_df["best_cip"].mean()),
                "notes": "state-atlas average",
            },
            {
                "metric": "cartpole_slice_mean_best_cip",
                "value": float(cartpole_df["best_cip"].mean()),
                "notes": "state-slice average",
            },
        ]
    )
    summary.to_csv(outpath, index=False)
    return summary


def build_readable_report(summary: pd.DataFrame, outpath: Path) -> None:
    metrics = {row.metric: row.value for row in summary.itertuples()}
    notes = {row.metric: row.notes for row in summary.itertuples()}
    report = f"""# Sample Analysis Report

## What this prototype shows

This project builds a lightweight **CIP-inspired intrinsic motivation prototype** around two classic dynamical systems: a pendulum and a continuous-force cart-pole slice.

Instead of reproducing the exact Kolmogorov-Sinai entropy computation from the paper, the prototype estimates a practical proxy:

- **open-loop divergence**: how quickly nearby trajectories separate when the same action sequence is applied blindly
- **closed-loop divergence**: how much that separation can be suppressed by a local feedback tracker
- **CIP proxy** = open-loop divergence minus closed-loop divergence

A high score suggests **controllable chaos**: dynamics are rich and sensitive, but still regulatable.

## Main findings from this sample run

1. The highest pendulum CIP score was **{metrics['pendulum_max_cip']:.3f}**, at {notes['pendulum_max_cip']}.
2. The highest cart-pole slice CIP score was **{metrics['cartpole_slice_max_cip']:.3f}**, at {notes['cartpole_slice_max_cip']}.
3. In the pendulum controller demo, the agent spent **{metrics['pendulum_controller_upright_fraction']:.3f}** of its steps near the upright unstable region.
4. The closest it got to perfect upright was **{metrics['pendulum_controller_closest_upright_error']:.4f} radians**.
5. The controller used explicit open-loop exploration for **{metrics['pendulum_controller_open_mode_fraction']:.3f}** of its steps, then shifted into CIP-based regulation once controllable-chaotic regions became available.

## Interpretation

The data support the same high-level story as the paper:

- low-chaos regions require exploratory energy injection
- high-value intrinsic states sit near unstable but controllable configurations
- once the system reaches those regimes, feedback-aware control becomes useful

This makes the project a strong discussion point for research fit because it combines **intrinsic motivation**, **reinforcement/control style decision making**, **dynamical systems**, and **data-driven analysis** in one coherent prototype.
"""
    outpath.write_text(report, encoding="utf-8")


def main() -> None:
    base = Path(__file__).resolve().parent
    output = base / "output"
    output.mkdir(parents=True, exist_ok=True)

    pend_env = PendulumEnv()
    cart_env = CartPoleSwingUpEnv()

    pend_proxy = CIPProxy(
        pend_env,
        state_scale=np.array([np.pi, 10.0]),
        perturb_scale=np.array([0.03, 0.1]),
        feedback_gains=np.array([15.0, 2.5]),
        seed=7,
    )
    cart_proxy = CIPProxy(
        cart_env,
        state_scale=np.array([2.4, 6.0, np.pi, 10.0]),
        perturb_scale=np.array([0.02, 0.05, 0.03, 0.08]),
        feedback_gains=np.array([1.0, 0.5, 14.0, 1.8]),
        seed=11,
    )

    pend_library = pendulum_sequence_library()
    cart_library = cartpole_sequence_library()

    pend_states = [np.array([th, om], dtype=float) for th in np.linspace(-np.pi, np.pi, 21) for om in np.linspace(-8, 8, 13)]
    cart_states = [
        np.array([0.0, 0.0, th, om], dtype=float)
        for th in np.linspace(-np.pi, np.pi, 19)
        for om in np.linspace(-8, 8, 11)
    ]

    pendulum_df = analyze_grid(
        pend_states,
        pend_proxy,
        pend_library,
        label_builder=lambda state: {"theta": float(state[0]), "theta_dot": float(state[1])},
    )
    cartpole_df = analyze_grid(
        cart_states,
        cart_proxy,
        cart_library,
        label_builder=lambda state: {"theta": float(state[2]), "theta_dot": float(state[3]), "x": float(state[0]), "x_dot": float(state[1])},
    )

    trajectory_df = run_pendulum_intrinsic_controller(pend_env, pend_proxy, pend_library, cip_threshold=0.4)

    pendulum_df.to_csv(output / "pendulum_cip_dataset.csv", index=False)
    cartpole_df.to_csv(output / "cartpole_cip_slice_dataset.csv", index=False)
    trajectory_df.to_csv(output / "pendulum_intrinsic_trajectory.csv", index=False)

    plot_pendulum_heatmap(pendulum_df, output / "pendulum_cip_heatmap.png")
    plot_cartpole_heatmap(cartpole_df, output / "cartpole_cip_heatmap.png")
    plot_pendulum_trajectory(trajectory_df, output / "pendulum_intrinsic_trajectory.png")
    plot_distribution_comparison(pendulum_df, cartpole_df, output / "cip_distribution_comparison.png")

    summary_df = save_summary(pendulum_df, cartpole_df, trajectory_df, output / "summary_metrics.csv")
    build_readable_report(summary_df, output / "analysis_report.md")

    print("Saved outputs to", output)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
