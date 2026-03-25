# Sample Analysis Report

## What this prototype shows

This project builds a lightweight **CIP-inspired intrinsic motivation prototype** around two classic dynamical systems: a pendulum and a continuous-force cart-pole slice.

Instead of reproducing the exact Kolmogorov-Sinai entropy computation from the paper, the prototype estimates a practical proxy:

- **open-loop divergence**: how quickly nearby trajectories separate when the same action sequence is applied blindly
- **closed-loop divergence**: how much that separation can be suppressed by a local feedback tracker
- **CIP proxy** = open-loop divergence minus closed-loop divergence

A high score suggests **controllable chaos**: dynamics are rich and sensitive, but still regulatable.

## Main findings from this sample run

1. The highest pendulum CIP score was **1.150**, at theta=1.571, theta_dot=8.000.
2. The highest cart-pole slice CIP score was **0.240**, at theta=-2.443, theta_dot=0.000.
3. In the pendulum controller demo, the agent spent **0.414** of its steps near the upright unstable region.
4. The closest it got to perfect upright was **0.1369 radians**.
5. The controller used explicit open-loop exploration for **0.214** of its steps, then shifted into CIP-based regulation once controllable-chaotic regions became available.

## Interpretation

The data support the same high-level story as the paper:

- low-chaos regions require exploratory energy injection
- high-value intrinsic states sit near unstable but controllable configurations
- once the system reaches those regimes, feedback-aware control becomes useful

This makes the project a strong discussion point for research fit because it combines **intrinsic motivation**, **reinforcement/control style decision making**, **dynamical systems**, and **data-driven analysis** in one coherent prototype.
