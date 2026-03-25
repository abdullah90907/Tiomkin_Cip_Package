# ChaosMap CIP

A lightweight research-aligned prototype inspired by **Controllable Information Production** and Professor **Stas Tiomkin's** work on intrinsic motivation, reinforcement learning, and control in dynamical systems.

## Quick visual snapshot

![Pendulum CIP atlas](output/pendulum_cip_heatmap.png)

This project studies where dynamics are both chaotic and controllable, then uses that structure as an intrinsic objective.

## Core idea

The paper frames intrinsic motivation as **controllable chaos**. An agent should prefer regions where the dynamics are:

- rich and sensitive under blind action injection
- still regulatable once feedback is available

This prototype builds a practical approximation of that idea for small continuous control systems.

## What this project does

The project studies two benchmark dynamical systems:

1. **Pendulum**
2. **Continuous-force Cart-Pole slice**

For each system, it generates simulation data and estimates a **CIP-inspired proxy**:

- **open-loop divergence**: nearby trajectories separate when the same action sequence is applied blindly
- **closed-loop divergence**: the same perturbations are tracked with a local feedback controller
- **CIP proxy** = open-loop divergence - closed-loop divergence

Large values suggest **controllable information production**: the system is producing complexity, but that complexity is still sensitive to control.

## Project analysis (current run)

Key metrics extracted from `output/summary_metrics.csv`:

| Metric | Value | Notes |
|---|---:|---|
| Pendulum max CIP | 1.150 | theta = 1.571, theta_dot = 8.000 |
| Cart-pole slice max CIP | 0.240 | theta = -2.443, theta_dot = 0.000 |
| Pendulum mean best CIP | 0.703 | Across pendulum atlas states |
| Cart-pole slice mean best CIP | 0.066 | Across cart-pole slice states |
| Upright-region fraction | 0.414 | Share of controller steps within 0.6 rad of upright |
| Closest upright error | 0.1369 rad | Minimum wrapped error to upright |
| Open-loop exploration fraction | 0.214 | Steps using exploration mode |

Interpretation:

- The pendulum landscape has stronger controllable-chaotic structure than the cart-pole slice in this setup.
- The intrinsic controller spends meaningful time near unstable upright behavior while still switching modes adaptively.
- The proxy captures an "explore first, regulate later" pattern consistent with the project hypothesis.

## Visualizations

### 1) Pendulum CIP state atlas

![Pendulum CIP state atlas](output/pendulum_cip_heatmap.png)

This heatmap shows where the pendulum offers the highest intrinsic value under the CIP proxy.

### 2) Cart-pole CIP state slice

![Cart-pole CIP state slice](output/cartpole_cip_heatmap.png)

This slice (fixed cart position/velocity) reveals a narrower high-value region than the pendulum case.

### 3) Intrinsic controller trajectory

![Pendulum intrinsic trajectory](output/pendulum_intrinsic_trajectory.png)

The trajectory plot shows angle evolution, intrinsic scores, and selected actions over time.

### 4) Cross-environment score distribution

![CIP distribution comparison](output/cip_distribution_comparison.png)

The boxplot compares the best-CIP distributions across the two environments.

## Method in plain words

The script samples short action sequences, rolls them out from a nominal state, then perturbs the starting state several times.

For each candidate sequence it measures:

1. how much the perturbed trajectories spread without correction
2. how much of that spread can be reduced by local feedback

The best sequence for a state is the one with the highest controllable-chaos score.

For the pendulum, the project also runs a small intrinsic controller that repeatedly selects the next action from the sequence library using this score.

## Why this is a good fit for Tiomkin

This is not a generic RL app. It sits directly at the intersection of:

- intrinsic motivation
- reinforcement and control
- information processing in dynamical systems
- behavior near the edge of chaos
- interpretable trajectory analysis

It also stays realistic for a student project because it avoids heavy MuJoCo dependencies and uses only NumPy, pandas, and matplotlib.

## Files

- `chaosmap_cip.py`  
  Main experiment script. Generates datasets, figures, trajectory logs, and summary metrics.

- `project_summary.md`  
  Short project explanation in professor-facing technical language.

- `methodology.md`  
  Explanation of how the CIP proxy is constructed and where it differs from the exact paper.

- `requirements.txt`  
  Minimal dependencies.

- `output/`  
  Generated CSV files, plots, and a run summary.

## Main outputs

After running the script, the `output` folder contains:

- `pendulum_cip_dataset.csv`
- `cartpole_cip_slice_dataset.csv`
- `pendulum_intrinsic_trajectory.csv`
- `pendulum_cip_heatmap.png`
- `cartpole_cip_heatmap.png`
- `pendulum_intrinsic_trajectory.png`
- `cip_distribution_comparison.png`
- `summary_metrics.csv`
- `analysis_report.md`

## Important positioning

This is a **CIP-inspired prototype**, not a claim that the full ICML paper was reproduced.

The exact paper derives CIP from optimal control and Kolmogorov-Sinai entropy, then applies a simple MPC-style controller on benchmark environments. This prototype keeps the same conceptual structure but replaces heavy theoretical machinery with a practical divergence-based approximation suitable for a compact student implementation.

## How to run

```bash
python chaosmap_cip.py
```

## Suggested next extensions

1. replace the fixed local feedback tracker with a learned stabilizer
2. extend the prototype to a full cart-pole swing-up controller
3. learn a state-value model that predicts CIP proxy from raw trajectories
4. compare this proxy against curiosity or empowerment-style intrinsic rewards
5. move from a grid atlas to online receding-horizon planning
