# Tension/Compression Spring Design Optimization using Cuckoo Search (CS)

A lightweight, beginner-friendly Python implementation solving the classic **Tension/Compression Spring Design Optimization** benchmark problem using **Cuckoo Search (CS)** via Lévy flights. Built with **standard library only** (no classes, no NumPy, zero third-party dependencies).

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Research Reference](#research-reference)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Prerequisites & Quick Start](#prerequisites--quick-start)
- [Mathematical Formulation](#mathematical-formulation)
  - [1. Objective Function](#1-objective-function)
  - [2. Inequality Constraints](#2-inequality-constraints)
  - [3. Design Variable Bounds](#3-design-variable-bounds)
- [Cuckoo Search Algorithm & Methodology](#cuckoo-search-algorithm--methodology)
  - [1. Host Nests & Representation](#1-host-nests--representation)
  - [2. Lévy Flights via Mantegna's Algorithm](#2-lévy-flights-via-mantegnas-algorithm)
  - [3. Alien Egg Discovery & Nest Abandonment](#3-alien-egg-discovery--nest-abandonment)
  - [4. Penalty-Based Constraint Handling](#4-penalty-based-constraint-handling)
- [Full Python Source Code](#full-python-source-code)
- [Sample Execution Output](#sample-execution-output)
- [Verification & Performance Analysis](#verification--performance-analysis)
- [Troubleshooting & Hyperparameter Tuning](#troubleshooting--hyperparameter-tuning)

---

## Problem Statement

A mechanical **tension/compression coil spring** must be designed for **minimum weight** (volume) while satisfying strict engineering limits on **minimum deflection**, **shear stress**, **surge frequency**, and **outer diameter geometry**.

The design is parameterized by **3 continuous decision variables**:
- $x_1 = d$: Wire diameter
- $x_2 = D$: Mean coil diameter
- $x_3 = P$: Number of active coils

**Objective:** Find the feasible parameter vector $x = [d, D, P]$ that minimizes the spring weight $f(x)$ without violating any of the four structural constraints $g_1(x), g_2(x), g_3(x), g_4(x) \le 0$.

### Design Variable Specifications

| Variable | Physical Meaning | Lower Bound | Upper Bound | Literature Optimum ($x^*$) |
| :---: | :--- | :---: | :---: | :---: |
| **$x_1$ ($d$)** | Wire diameter | $0.05$ | $2.00$ | $\approx 0.051689$ |
| **$x_2$ ($D$)** | Mean coil diameter | $0.25$ | $1.30$ | $\approx 0.356718$ |
| **$x_3$ ($P$)** | Number of active coils | $2.00$ | $15.00$ | $\approx 11.288966$ |

- **Known Benchmark Optimum:** $f(x^*) \approx \mathbf{0.012665}$

---

## Research Reference

This implementation is based on the engineering optimization framework and Cuckoo Search formulation introduced in:

- **Paper:** *Engineering Optimisation by Cuckoo Search*
- **Authors:** Xin-She Yang and Suash Deb
- **Published in:** *International Journal of Mathematical Modelling and Numerical Optimisation*, Vol. 1, No. 4, pp. 330–343 (2010)
- **ArXiv Repository Link:** [https://arxiv.org/abs/1005.2908](https://arxiv.org/abs/1005.2908) ([PDF](https://arxiv.org/pdf/1005.2908))
- **Local Paper Copy:** `[1005.2908] Engineering Optimisation by Cuckoo Search.pdf` (included in this folder)

---

## Key Features

- **Standard Library Only:** Uses only Python's built-in `math` and `random` modules.
- **No NumPy / No Classes:** Clean procedural functions suitable for college lab records and educational demonstrations.
- **True Lévy Flight Dynamics:** Implements Mantegna's algorithm with $\beta = 1.5$ for heavy-tailed step generation.
- **Built-in Constraint & Benchmark Verification:** Explicitly checks all 4 engineering constraints ($g_1 \dots g_4 \le 0$) and compares against the Yang & Deb (2010) benchmark optimum ($0.012665$).

---

## Tech Stack

- **Language:** Python 3.8+
- **Standard Library Modules:** `math`, `random`
- **Dependencies:** None

---

## Prerequisites & Quick Start

### 1. Prerequisites

Check your Python installation:

```bash
python --version
# or
python3 --version
```

### 2. Run the Script

Navigate to this folder and run:

```bash
python spring_design_cs.py
```

---

## Mathematical Formulation

### 1. Objective Function

Minimize the spring weight:

$$\min_{x} f(x) = (x_3 + 2)\, x_2\, x_1^2$$

### 2. Inequality Constraints

1. **Deflection / Shear Stress Constraint:**
   $$g_1(x) = 1 - \frac{x_2^3 x_3}{71785\, x_1^4} \le 0$$

2. **Maximum Shear Stress Constraint:**
   $$g_2(x) = \frac{4 x_2^2 - x_1 x_2}{12566(x_2 x_1^3 - x_1^4)} + \frac{1}{5108\, x_1^2} - 1 \le 0$$

3. **Surge Frequency Constraint:**
   $$g_3(x) = 1 - \frac{140.45\, x_1}{x_2^2\, x_3} \le 0$$

4. **Outside Diameter Constraint:**
   $$g_4(x) = \frac{x_1 + x_2}{1.5} - 1 \le 0$$

### 3. Design Variable Bounds

$$0.05 \le x_1 \le 2.00, \qquad 0.25 \le x_2 \le 1.30, \qquad 2.00 \le x_3 \le 15.00$$

---

## Cuckoo Search Algorithm & Methodology

### 1. Host Nests & Representation

- Population size: $N = 25$ host nests, each storing a 3D candidate vector $X_i = [x_{i,1}, x_{i,2}, x_{i,3}]$.
- Seeded with `random.seed(42)` for reproducible lab output.

### 2. Lévy Flights via Mantegna's Algorithm

Each cuckoo generates a new egg $X_i^{(t+1)}$ via a Lévy flight step $S$:

$$X_i^{(t+1)} = X_i^{(t)} + \alpha \cdot S \odot \left(X_i^{(t)} - X_{\text{best}}\right)$$

where $\alpha = 0.1$ and step $S = \frac{u}{|v|^{1/\beta}}$ with $\beta = 1.5$, $v \sim \mathcal{N}(0, 1)$, and $u \sim \mathcal{N}(0, \sigma_u^2)$:

$$\sigma_u = \left(\frac{\Gamma(1 + \beta)\sin(\pi \beta / 2)}{\Gamma\left(\frac{1 + \beta}{2}\right)\beta \cdot 2^{(\beta - 1)/2}}\right)^{1/\beta}$$

The new egg replaces a randomly selected nest $j$ if its penalized fitness is strictly better.

### 3. Alien Egg Discovery & Nest Abandonment

With discovery probability $p_a = 0.25$, host birds abandon portions of eggs using a biased random walk across permuted nests ($X_{\text{perm1}}, X_{\text{perm2}}$):

$$X_i^{\text{new}} = X_i + r \cdot (X_{\text{perm1}[i]} - X_{\text{perm2}[i]})$$

updated per dimension with probability $1 - p_a$, retaining the replacement only if fitness improves.

### 4. Penalty-Based Constraint Handling

$$\text{Fitness}(x) = f(x) + 10^4 \sum_{k=1}^{4} \left(\max(0, g_k(x))^2 + \max(0, g_k(x))\right)$$

---

## Full Python Source Code

The complete standalone implementation [`spring_design_cs.py`](spring_design_cs.py):

```python
# ==============================================================================
# Experiment: Tension/Compression Spring Design using Cuckoo Search (CS)
# Description: Minimizes spring weight subject to 4 engineering design constraints
# ==============================================================================

# Step 1: Import math and random (standard library only)
import math
import random

# Seed for reproducible lab record output
random.seed(42)

# Cuckoo Search Parameters and Constants
NUM_NESTS = 25          # Population size (number of host nests)
PA = 0.25               # Discovery probability of alien eggs (abandonment rate)
BETA = 1.5              # Levy flight exponent (standard value = 1.5)
ALPHA = 0.1             # Step size scaling factor for Levy flights
MAX_ITERATIONS = 1000   # Maximum number of generations
PENALTY_FACTOR = 1e4    # Penalty multiplier for constraint violations

# Design Variable Bounds: [d (wire diameter), D (coil diameter), P (active coils)]
BOUNDS = [
    (0.05, 2.00),   # x1 = d
    (0.25, 1.30),   # x2 = D
    (2.00, 15.00),  # x3 = P
]
DIM = len(BOUNDS)


# Step 2: Define objective function, engineering constraints, and fitness
def spring_weight(x):
    # Objective: minimize weight f(x) = (x3 + 2) * x2 * (x1^2)
    x1, x2, x3 = x
    return (x3 + 2.0) * x2 * (x1 ** 2)


def evaluate_constraints(x):
    # All constraints must satisfy g_k(x) <= 0 for a feasible spring design
    x1, x2, x3 = x
    g1 = 1.0 - (x2 ** 3 * x3) / (71785.0 * (x1 ** 4))
    g2 = ((4.0 * (x2 ** 2) - x1 * x2) / (12566.0 * (x2 * (x1 ** 3) - (x1 ** 4)))) + (1.0 / (5108.0 * (x1 ** 2))) - 1.0
    g3 = 1.0 - (140.45 * x1) / ((x2 ** 2) * x3)
    g4 = (x1 + x2) / 1.5 - 1.0
    return [g1, g2, g3, g4]


def fitness(x):
    # Penalized objective: weight + penalty * sum of positive constraint violations
    weight = spring_weight(x)
    constraints = evaluate_constraints(x)
    violation = sum(max(0.0, g) ** 2 for g in constraints) + sum(max(0.0, g) for g in constraints)
    return weight + PENALTY_FACTOR * violation


def clamp(x):
    # Enforce box bounds [min, max] on every design variable
    return [max(BOUNDS[d][0], min(BOUNDS[d][1], x[d])) for d in range(DIM)]


# Precompute sigma_u for Mantegna's Levy flight algorithm
sigma_u = (
    (math.gamma(1.0 + BETA) * math.sin(math.pi * BETA / 2.0))
    / (math.gamma((1.0 + BETA) / 2.0) * BETA * (2.0 ** ((BETA - 1.0) / 2.0)))
) ** (1.0 / BETA)


def levy_step():
    # Generate a 3D Levy flight step using Mantegna's algorithm
    step = []
    for _ in range(DIM):
        u = random.gauss(0.0, sigma_u)
        v = random.gauss(0.0, 1.0)
        denom = abs(v) ** (1.0 / BETA)
        step.append(u / denom if denom > 1e-12 else 0.0)
    return step


# Step 3: Initialize host nests randomly within design bounds
nests = [[random.uniform(lo, hi) for lo, hi in BOUNDS] for _ in range(NUM_NESTS)]
nest_fitness = [fitness(nest) for nest in nests]

best_idx = nest_fitness.index(min(nest_fitness))
best_nest = list(nests[best_idx])
best_fit = nest_fitness[best_idx]


# Step 4: Run Cuckoo Search for MAX_ITERATIONS generations
print("--- Cuckoo Search Optimization in Progress ---")
for it in range(1, MAX_ITERATIONS + 1):
    # Phase A: Generate a new solution via Levy flight from a random nest
    for i in range(NUM_NESTS):
        step = levy_step()
        candidate = []
        for d in range(DIM):
            # Scale step relative to difference from current global best
            delta = ALPHA * step[d] * (nests[i][d] - best_nest[d])
            if abs(delta) < 1e-9:
                # Encourage exploration around current nest if equal to best_nest
                delta = ALPHA * step[d] * (BOUNDS[d][1] - BOUNDS[d][0]) * 0.1
            candidate.append(nests[i][d] + delta)
        candidate = clamp(candidate)
        cand_fit = fitness(candidate)

        # Pick a random nest j to compare against
        j = random.randrange(NUM_NESTS)
        if cand_fit < nest_fitness[j]:
            nests[j] = candidate
            nest_fitness[j] = cand_fit

    # Phase B: Discover and replace alien eggs with probability PA (Yang & Deb, 2010)
    perm1 = list(range(NUM_NESTS))
    perm2 = list(range(NUM_NESTS))
    random.shuffle(perm1)
    random.shuffle(perm2)

    for idx in range(NUM_NESTS):
        step_scale = random.random()
        new_nest = list(nests[idx])
        changed = False
        for d in range(DIM):
            if random.random() > PA:
                new_nest[d] = nests[idx][d] + step_scale * (nests[perm1[idx]][d] - nests[perm2[idx]][d])
                changed = True
        if changed:
            new_nest = clamp(new_nest)
            new_fit = fitness(new_nest)
            if new_fit < nest_fitness[idx]:
                nests[idx] = new_nest
                nest_fitness[idx] = new_fit

    # Update global best nest
    curr_best_idx = nest_fitness.index(min(nest_fitness))
    if nest_fitness[curr_best_idx] < best_fit:
        best_nest = list(nests[curr_best_idx])
        best_fit = nest_fitness[curr_best_idx]

    if it % 100 == 0:
        feasible = all(g <= 1e-6 for g in evaluate_constraints(best_nest))
        status = "Feasible" if feasible else "Infeasible"
        print(
            f"Iteration {it:3d}: Best Weight = {spring_weight(best_nest):.6f}, "
            f"x = [{best_nest[0]:.5f}, {best_nest[1]:.5f}, {best_nest[2]:.5f}] ({status})"
        )


# Step 5: Print final best spring design and constraint verification
final_weight = spring_weight(best_nest)
final_constraints = evaluate_constraints(best_nest)

print("\n--- Final Cuckoo Search Result ---")
print(f"Optimal Wire Diameter (d = x1):  {best_nest[0]:.6f}")
print(f"Optimal Coil Diameter (D = x2):  {best_nest[1]:.6f}")
print(f"Optimal Active Coils  (P = x3):  {best_nest[2]:.6f}")
print(f"Minimum Spring Weight f(x):      {final_weight:.6f}")

print("\n--- Constraint Verification (must be <= 0) ---")
for idx, g_val in enumerate(final_constraints, start=1):
    print(f"g{idx}(x) = {g_val:+.6e}  -> {'PASS' if g_val <= 1e-6 else 'FAIL'}")

# CHECK: Compare against known benchmark optimum from Yang & Deb (2010)
known_optimum = 0.012665
rel_error = abs(final_weight - known_optimum) / known_optimum * 100.0
print("\n--- Benchmark Verification Check ---")
print(f"Literature Optimum Weight:       {known_optimum:.6f}")
print(f"Absolute Difference:             {final_weight - known_optimum:+.6f}")
print(f"Relative Error:                  {rel_error:.3f}%")
if all(g <= 1e-6 for g in final_constraints) and rel_error < 2.0:
    print("SUCCESS: Feasible near-optimal spring design achieved within 2% of benchmark!")
else:
    print("NOTICE: Solution may need more iterations or adjusted penalty/step parameters.")
```

---

## Sample Execution Output

```text
--- Cuckoo Search Optimization in Progress ---
Iteration 100: Best Weight = 0.012676, x = [0.05246, 0.37556, 10.26429] (Feasible)
Iteration 200: Best Weight = 0.012672, x = [0.05229, 0.37145, 10.47547] (Feasible)
Iteration 300: Best Weight = 0.012669, x = [0.05210, 0.36678, 10.72317] (Feasible)
Iteration 400: Best Weight = 0.012668, x = [0.05208, 0.36621, 10.75356] (Feasible)
Iteration 500: Best Weight = 0.012667, x = [0.05197, 0.36340, 10.90795] (Feasible)
Iteration 600: Best Weight = 0.012666, x = [0.05190, 0.36193, 10.98999] (Feasible)
Iteration 700: Best Weight = 0.012666, x = [0.05185, 0.36067, 11.06077] (Feasible)
Iteration 800: Best Weight = 0.012665, x = [0.05181, 0.35954, 11.12566] (Feasible)
Iteration 900: Best Weight = 0.012665, x = [0.05177, 0.35877, 11.16940] (Feasible)
Iteration 1000: Best Weight = 0.012665, x = [0.05174, 0.35806, 11.21083] (Feasible)

--- Final Cuckoo Search Result ---
Optimal Wire Diameter (d = x1):  0.051745
Optimal Coil Diameter (D = x2):  0.358058
Optimal Active Coils  (P = x3):  11.210829
Minimum Spring Weight f(x):      0.012665

--- Constraint Verification (must be <= 0) ---
g1(x) = -9.206696e-08  -> PASS
g2(x) = -7.615585e-07  -> PASS
g3(x) = -4.056420e+00  -> PASS
g4(x) = -7.267981e-01  -> PASS

--- Benchmark Verification Check ---
Literature Optimum Weight:       0.012665
Absolute Difference:             +0.000000
Relative Error:                  0.002%
SUCCESS: Feasible near-optimal spring design achieved within 2% of benchmark!
```

---

## Verification & Performance Analysis

| Metric | Cuckoo Search Result | Literature Benchmark (Yang & Deb, 2010) |
| :--- | :---: | :---: |
| **Wire Diameter ($d = x_1$)** | $0.051745$ | $0.051689$ |
| **Coil Diameter ($D = x_2$)** | $0.358058$ | $0.356718$ |
| **Active Coils ($P = x_3$)** | $11.210829$ | $11.288966$ |
| **Minimum Spring Weight $f(x)$** | **$0.012665$** | **$0.012665$** |
| **All 4 Constraints Feasible?** | **Yes** ($g_1 \dots g_4 \le 0$) | Yes |
| **Relative Error** | **0.002%** | $0.00\%$ |

---

## Troubleshooting & Hyperparameter Tuning

1. **Slow Convergence or Premature Local Optimum:**
   - Increase `NUM_NESTS` from `25` to `40` or `MAX_ITERATIONS` from `1000` to `1500`.
   - Adjust `ALPHA` between `0.05` and `0.2` depending on problem scale.
2. **Infeasible Final Solution:**
   - Increase `PENALTY_FACTOR` from `1e4` to `1e5`.
3. **Too Much Random Disruption:**
   - Keep `PA = 0.25` (the standard Yang & Deb value); raising `PA` above `0.5` turns Phase B into excessive random exploration.
