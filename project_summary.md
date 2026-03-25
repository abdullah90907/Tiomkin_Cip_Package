# ChaosMap CIP, CIP-Inspired Intrinsic Motivation for Dynamical Systems

## Project concept

This project is a lightweight intrinsic motivation prototype inspired by the paper **Controllable Information Production**. The goal is to study how an agent can prefer states that are both **dynamically rich** and **controllable**, instead of relying on external rewards.

## Technical framing

The paper argues that intelligent intrinsic behavior should emerge in regions where:

- open-loop dynamics produce substantial uncertainty or chaos
- closed-loop feedback can still suppress that uncertainty

This prototype approximates that idea by computing a practical **CIP proxy** from trajectory divergence.

## Prototype components

### 1. Pendulum state atlas
A grid over pendulum angle and angular velocity is evaluated with a library of short action sequences. For each state, the project stores:

- best CIP proxy
- best open-loop divergence
- best closed-loop divergence
- best sequence identity

This produces a map of where controllable-chaotic behavior is strongest.

### 2. Cart-pole state slice analysis
A similar procedure is applied to a continuous-force cart-pole slice with fixed cart position and velocity. This gives a second benchmark with indirect actuation and more complex dynamics.

### 3. Intrinsic pendulum controller
A compact controller repeatedly evaluates candidate action sequences using the CIP proxy and executes the first action from the best sequence. This creates a simple behavior loop that moves the pendulum toward high-value intrinsic regions.

## Why this is research aligned

This project fits Professor Tiomkin’s work because it directly connects:

- intrinsic motivation
- reinforcement and control
- information processing in nonlinear systems
- state-sensitive behavior near the edge of chaos

It is especially useful as a discussion artifact because it turns a theoretical paper into:

- generated datasets
- plots and state atlases
- a working behavior demo
- interpretable control metrics

## Main claim you can honestly make

You are **not** claiming to reproduce the paper exactly.

You are claiming that you built a **CIP-inspired analysis and control prototype** that studies controllable chaos in classical dynamical systems, using a lightweight divergence-based approximation of open-loop versus feedback-regulated information production.
