# Methodology

## 1. Environment choice

The paper demonstrates CIP on classical continuous-control benchmarks, including pendulum and cart-pole style systems. To stay close to that spirit without depending on MuJoCo, this prototype uses two lightweight NumPy environments:

- a pendulum swing-up system
- a continuous-force cart-pole slice

## 2. Candidate action sequences

At each evaluated state, the project does not optimize actions with a large neural policy. Instead, it searches over a compact library of short control sequences such as:

- constant pushes
- pulse sequences
- alternating sign patterns

This keeps the method simple and interpretable.

## 3. Nominal rollout

For a chosen state and action sequence, the environment is rolled out once to produce a nominal trajectory.

## 4. Open-loop divergence

The initial state is then perturbed several times with small Gaussian noise. Each perturbed copy uses the **same blind action sequence**.

The average log divergence from the nominal trajectory estimates how strongly the system amplifies uncertainty without feedback.

This acts as the proxy for **open-loop information production**.

## 5. Closed-loop divergence

The same perturbations are repeated, but now each perturbed trajectory gets a small feedback correction that tries to stay close to the nominal rollout.

The average log divergence after this regulation estimates how much uncertainty remains when feedback is allowed.

This acts as the proxy for **closed-loop information production**.

## 6. CIP proxy

The controllable-chaos score is defined as:

```text
CIP proxy = open-loop divergence - closed-loop divergence
```

Interpretation:

- high open-loop divergence means the local dynamics are rich and sensitive
- low closed-loop divergence means that sensitivity is still manageable
- a large gap means the state is both interesting and controllable

## 7. State atlas generation

A grid of states is evaluated, and for each state the project stores the best score found across the candidate sequence library.

This produces a data-driven atlas of intrinsic value across the state space.

## 8. Intrinsic controller demo

For the pendulum, the project uses the sequence library online:

- evaluate candidate sequences from the current state
- choose the highest-value sequence by the CIP proxy
- execute only the first action
- repeat from the next state

This forms a small receding-horizon intrinsic controller.

## 9. What is faithful to the paper

The prototype preserves the main conceptual structure of the paper:

- intrinsic reward from controllable dynamics rather than external utilities
- separation of open-loop and closed-loop behavior
- continuous control setting
- preference for edge-of-chaos regimes

## 10. What is simplified

This is **not** the exact paper implementation. The main simplifications are:

- no exact Kolmogorov-Sinai entropy computation
- no Riccati-based derivation of entropy terms
- no MuJoCo benchmark environments
- no iCEM MPC optimization over a large continuous search space

Instead, the project uses a compact divergence-based approximation that is easy to inspect, run, and explain.

## 11. Why this simplification is still useful

Even with the simplification, the project still demonstrates the core research intuition:

> intrinsically valuable states are not just chaotic, they are **chaotic in ways that feedback can exploit and regulate**.

That makes the prototype a strong stepping stone toward more advanced intrinsic-control work.
