# Welded Beam Design Optimization using Grey Wolf Optimizer (GWO)

A lightweight, beginner-friendly Python implementation solving the classic **Welded Beam Design Optimization** engineering benchmark using the **Grey Wolf Optimizer (GWO)**. Built with **standard library only** (no classes, no NumPy, zero third-party dependencies).

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Research Reference](#research-reference)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Prerequisites & Quick Start](#prerequisites--quick-start)
- [Mathematical Formulation](#mathematical-formulation)
  - [1. Objective Function](#1-objective-function)
  - [2. Engineering & Structural Constraints](#2-engineering--structural-constraints)
  - [3. Physical Constants](#3-physical-constants)
- [GWO Algorithm & Methodology](#gwo-algorithm--methodology)
  - [1. Social Hierarchy ($\alpha, \beta, \delta, \omega$)](#1-social-hierarchy-alpha-beta-delta-omega)
  - [2. Encircling Prey](#2-encircling-prey)
  - [3. Hunting & Position Update Mechanics](#3-hunting--position-update-mechanics)
  - [4. Exploration vs. Exploitation ($a$)](#4-exploration-vs-exploitation-a)
- [Full Python Source Code](#full-python-source-code)
- [Sample Execution Output](#sample-execution-output)
- [Verification & Performance Analysis](#verification--performance-analysis)
- [Troubleshooting & Hyperparameter Tuning](#troubleshooting--hyperparameter-tuning)

---

## Problem Statement

A structural steel beam is welded to a rigid support and carries a vertical end load $P = 6000\text{ lb}$ at an overhang length $L = 14\text{ in}$. The objective is to minimize the **total fabrication cost** (weld material + bar setup/labor + beam material) while satisfying **7 non-linear structural and geometric constraints**.

The beam geometry is defined by **4 continuous decision variables**:
- $x_1 = h$: Thickness of the weld (in)
- $x_2 = l$: Length of the clamped bar (in)
- $x_3 = t$: Height of the bar (in)
- $x_4 = b$: Thickness of the bar (in)

### Design Variable Specifications

| Variable | Physical Meaning | Lower Bound | Upper Bound | Literature Optimum ($x^*$) |
| :---: | :--- | :---: | :---: | :---: |
| **$x_1$ ($h$)** | Weld thickness | $0.10\text{ in}$ | $2.00\text{ in}$ | $\approx 0.20573\text{ in}$ |
| **$x_2$ ($l$)** | Clamped bar length | $0.10\text{ in}$ | $10.00\text{ in}$ | $\approx 3.47049\text{ in}$ |
| **$x_3$ ($t$)** | Bar height | $0.10\text{ in}$ | $10.00\text{ in}$ | $\approx 9.03662\text{ in}$ |
| **$x_4$ ($b$)** | Bar thickness | $0.10\text{ in}$ | $2.00\text{ in}$ | $\approx 0.20573\text{ in}$ |

- **Known Benchmark Optimum (Mirjalili et al., 2014):** $f(x^*) \approx \mathbf{\$1.724852}$

---

## Research Reference

This implementation is based on the Grey Wolf Optimizer algorithm and its welded beam benchmark formulation:

- **Foundational Paper:** *Grey Wolf Optimizer*
  - **Authors:** Seyedali Mirjalili, Seyed Mohammad Mirjalili, Andrew Lewis
  - **Published in:** *Advances in Engineering Software*, Vol. 69, pp. 46–61 (2014)
  - **DOI Link:** [https://doi.org/10.1016/j.advengsoft.2013.12.007](https://doi.org/10.1016/j.advengsoft.2013.12.007)
  - **Open-Access Repository / Preprint Links:** [ResearchGate](https://www.researchgate.net/publication/260410149_Grey_Wolf_Optimizer) | [Griffith Research Online](https://research-repository.griffith.edu.au/server/api/core/bitstreams/de8a7c54-6907-47ea-9da9-47811ef46687/content) *(download manually if desired, as publisher/institutional gateways block automated downloads)*
- **Included ArXiv Paper (Local Copy):** *A theoretical framework and some promising findings of grey wolf optimizer, part I: analytical model of sampling distribution and stability analysis*
  - **ArXiv Link:** [https://arxiv.org/abs/2203.07636](https://arxiv.org/abs/2203.07636) ([PDF](https://arxiv.org/pdf/2203.07636))
  - **Local File:** `[2203.07636] A Theoretical Framework and Some Promising Findings of Grey Wolf Optimizer.pdf`

---

## Key Features

- **Standard Library Only:** Uses only Python's built-in `math` and `random` modules.
- **No NumPy / No Classes:** Straightforward procedural implementation ideal for college lab records.
- **Full 7-Constraint Structural Model:** Accurately evaluates primary/secondary shear stress, bending stress, end deflection, buckling load, and weld geometry limits.
- **Built-in Benchmark Verification:** Verifies all 7 constraints ($g_1 \dots g_7 \le 0$) and checks relative error against Mirjalili et al. (2014).

---

## Tech Stack

- **Language:** Python 3.8+
- **Standard Library Modules:** `math`, `random`
- **Dependencies:** None

---

## Prerequisites & Quick Start

### 1. Prerequisites

Check your Python version:

```bash
python --version
# or
python3 --version
```

### 2. Run the Script

Run the standalone script from this directory:

```bash
python welded_beam_gwo.py
```

---

## Mathematical Formulation

### 1. Objective Function

Minimize fabrication cost:

$$\min_{x} f(x) = 1.10471\, x_1^2 x_2 + 0.04811\, x_3 x_4 (14.0 + x_2)$$

### 2. Engineering & Structural Constraints

1. **Shear stress:** $g_1(x) = \tau(x) - \tau_{\max} \le 0$
2. **Bending stress:** $g_2(x) = \sigma(x) - \sigma_{\max} \le 0$
3. **Weld vs. bar thickness:** $g_3(x) = x_1 - x_4 \le 0$
4. **Cost/geometry limit:** $g_4(x) = 0.10471\, x_1^2 + 0.04811\, x_3 x_4 (14.0 + x_2) - 5.0 \le 0$
5. **Minimum weld thickness:** $g_5(x) = 0.125 - x_1 \le 0$
6. **Beam end deflection:** $g_6(x) = \delta(x) - \delta_{\max} \le 0$
7. **Buckling load:** $g_7(x) = P - P_c(x) \le 0$

where:
$$\tau' = \frac{P}{\sqrt{2}\, x_1 x_2}, \quad \tau'' = \frac{M R}{J}, \quad M = P\left(L + \frac{x_2}{2}\right), \quad R = \sqrt{\frac{x_2^2}{4} + \left(\frac{x_1 + x_3}{2}\right)^2}$$
$$J = 2\sqrt{2}\, x_1 x_2 \left[\frac{x_2^2}{12} + \left(\frac{x_1 + x_3}{2}\right)^2\right], \quad \tau = \sqrt{(\tau')^2 + 2\tau'\tau''\frac{x_2}{2R} + (\tau'')^2}$$
$$\sigma = \frac{6 P L}{x_4 x_3^2}, \quad \delta = \frac{4 P L^3}{E x_3^3 x_4}, \quad P_c = \frac{4.013 E \sqrt{\frac{x_3^2 x_4^6}{36}}}{L^2}\left(1 - \frac{x_3}{2L}\sqrt{\frac{E}{4G}}\right)$$

### 3. Physical Constants

- $P = 6000\text{ lb}$, $L = 14\text{ in}$, $E = 30 \times 10^6\text{ psi}$, $G = 12 \times 10^6\text{ psi}$
- $\tau_{\max} = 13600\text{ psi}$, $\sigma_{\max} = 30000\text{ psi}$, $\delta_{\max} = 0.25\text{ in}$

---

## GWO Algorithm & Methodology

### 1. Social Hierarchy ($\alpha, \beta, \delta, \omega$)

The wolf pack ($N = 30$) is ranked by penalized fitness at every iteration:
- **Alpha ($\alpha$):** Best solution found so far.
- **Beta ($\beta$):** Second-best solution.
- **Delta ($\delta$):** Third-best solution.
- **Omega ($\omega$):** All remaining search agents, which follow $\alpha, \beta, \delta$.

### 2. Encircling Prey

$$\vec{D} = |\vec{C} \cdot \vec{X}_p(t) - \vec{X}(t)|, \qquad \vec{X}(t+1) = \vec{X}_p(t) - \vec{A} \cdot \vec{D}$$

with coefficient vectors $\vec{A} = 2\vec{a}\cdot\vec{r}_1 - \vec{a}$ and $\vec{C} = 2\vec{r}_2$, where $r_1, r_2 \sim U(0, 1)$.

### 3. Hunting & Position Update Mechanics

Because the true global optimum is unknown, each wolf updates its position by averaging guidance from the top three leaders:

$$\vec{X}_1 = \vec{X}_\alpha - \vec{A}_1 \cdot |\vec{C}_1 \cdot \vec{X}_\alpha - \vec{X}|, \quad \vec{X}_2 = \vec{X}_\beta - \vec{A}_2 \cdot |\vec{C}_2 \cdot \vec{X}_\beta - \vec{X}|, \quad \vec{X}_3 = \vec{X}_\delta - \vec{A}_3 \cdot |\vec{C}_3 \cdot \vec{X}_\delta - \vec{X}|$$

$$\vec{X}(t+1) = \frac{\vec{X}_1 + \vec{X}_2 + \vec{X}_3}{3}$$

### 4. Exploration vs. Exploitation ($a$)

Parameter $a$ decays linearly from $2$ to $0$ over $T = 300$ iterations:
$$a = 2 - 2\left(\frac{t}{T}\right)$$
When $|A| > 1$, wolves diverge to explore; when $|A| < 1$, wolves converge to exploit the region around the prey.

---

## Full Python Source Code

The complete standalone implementation [`welded_beam_gwo.py`](welded_beam_gwo.py):

```python
# ==============================================================================
# Experiment: Welded Beam Design Optimization using Grey Wolf Optimizer (GWO)
# Description: Minimizes welded beam fabrication cost subject to 7 constraints
# ==============================================================================

# Step 1: Import math and random (standard library only)
import math
import random

# Seed for reproducible lab record output
random.seed(17)

# GWO Parameters and Constants
NUM_WOLVES = 30         # Pack size (number of search agents)
MAX_ITERATIONS = 300    # Maximum number of hunting iterations
PENALTY_FACTOR = 1e5    # Penalty multiplier for constraint violations

# Design Variable Bounds: [h (x1), l (x2), t (x3), b (x4)]
BOUNDS = [
    (0.10, 2.00),   # x1 = h (thickness of weld)
    (0.10, 10.0),   # x2 = l (length of clamped bar)
    (0.10, 10.0),   # x3 = t (height of bar)
    (0.10, 2.00),   # x4 = b (thickness of bar)
]
DIM = len(BOUNDS)

# Engineering Constants (from Mirjalili et al., 2014 / Coello, 2000)
P_LOAD = 6000.0     # Applied load (lb)
L_BEAM = 14.0       # Beam overhang length (in)
E_MOD = 30e6        # Young's modulus (psi)
G_MOD = 12e6        # Shear modulus (psi)
TAU_MAX = 13600.0   # Maximum shear stress (psi)
SIGMA_MAX = 30000.0 # Maximum bending stress (psi)
DELTA_MAX = 0.25    # Maximum end deflection (in)


# Step 2: Define objective function, structural constraints, and fitness
def welded_beam_cost(x):
    # Objective: total fabrication cost f(x)
    x1, x2, x3, x4 = x
    return 1.10471 * (x1 ** 2) * x2 + 0.04811 * x3 * x4 * (14.0 + x2)


def evaluate_constraints(x):
    # Evaluates the 7 inequality constraints g_1(x) .. g_7(x) <= 0
    x1, x2, x3, x4 = x

    # Primary and secondary shear stresses
    tau_prime = P_LOAD / (math.sqrt(2.0) * x1 * x2)
    M = P_LOAD * (L_BEAM + x2 / 2.0)
    R = math.sqrt((x2 ** 2) / 4.0 + ((x1 + x3) / 2.0) ** 2)
    J = 2.0 * (math.sqrt(2.0) * x1 * x2 * ((x2 ** 2) / 12.0 + ((x1 + x3) / 2.0) ** 2))
    tau_double_prime = (M * R) / J
    tau = math.sqrt(tau_prime ** 2 + 2.0 * tau_prime * tau_double_prime * (x2 / (2.0 * R)) + tau_double_prime ** 2)

    # Bending stress, end deflection, and buckling load
    sigma = (6.0 * P_LOAD * L_BEAM) / (x4 * (x3 ** 2))
    delta = (4.0 * P_LOAD * (L_BEAM ** 3)) / (E_MOD * (x3 ** 3) * x4)
    pc = ((4.013 * E_MOD * math.sqrt(((x3 ** 2) * (x4 ** 6)) / 36.0)) / (L_BEAM ** 2)) * (
        1.0 - (x3 / (2.0 * L_BEAM)) * math.sqrt(E_MOD / (4.0 * G_MOD))
    )

    g1 = tau - TAU_MAX
    g2 = sigma - SIGMA_MAX
    g3 = x1 - x4
    g4 = 0.10471 * (x1 ** 2) + 0.04811 * x3 * x4 * (14.0 + x2) - 5.0
    g5 = 0.125 - x1
    g6 = delta - DELTA_MAX
    g7 = P_LOAD - pc
    return [g1, g2, g3, g4, g5, g6, g7]


def fitness(x):
    # Penalized objective function for constrained minimization
    cost = welded_beam_cost(x)
    constraints = evaluate_constraints(x)
    violation = sum(max(0.0, g) ** 2 + max(0.0, g) for g in constraints)
    return cost + PENALTY_FACTOR * violation


def clamp(x):
    # Clamp variables to valid engineering bounds
    return [max(BOUNDS[d][0], min(BOUNDS[d][1], x[d])) for d in range(DIM)]


# Step 3: Initialize the wolf pack and track Alpha, Beta, and Delta leaders
pack = [[random.uniform(lo, hi) for lo, hi in BOUNDS] for _ in range(NUM_WOLVES)]
alpha_pos, alpha_score = None, float("inf")
beta_pos, beta_score = None, float("inf")
delta_pos, delta_score = None, float("inf")


def update_hierarchy():
    # Rank wolves to identify Alpha (best), Beta (2nd), and Delta (3rd)
    global alpha_pos, alpha_score, beta_pos, beta_score, delta_pos, delta_score
    for wolf in pack:
        score = fitness(wolf)
        if score < alpha_score:
            delta_score, delta_pos = beta_score, beta_pos
            beta_score, beta_pos = alpha_score, alpha_pos
            alpha_score, alpha_pos = score, list(wolf)
        elif score < beta_score:
            delta_score, delta_pos = beta_score, beta_pos
            beta_score, beta_pos = score, list(wolf)
        elif score < delta_score:
            delta_score, delta_pos = score, list(wolf)


update_hierarchy()


# Step 4: Run Grey Wolf Optimizer for MAX_ITERATIONS iterations
print("--- Grey Wolf Optimizer in Progress ---")
for it in range(1, MAX_ITERATIONS + 1):
    # Parameter 'a' decreases linearly from 2 to 0 (controls exploration -> exploitation)
    a = 2.0 - 2.0 * (it / MAX_ITERATIONS)

    for i in range(NUM_WOLVES):
        new_pos = [0.0] * DIM
        for d in range(DIM):
            # Influence from Alpha wolf
            r1, r2 = random.random(), random.random()
            A1 = 2.0 * a * r1 - a
            C1 = 2.0 * r2
            D_alpha = abs(C1 * alpha_pos[d] - pack[i][d])
            X1 = alpha_pos[d] - A1 * D_alpha

            # Influence from Beta wolf
            r1, r2 = random.random(), random.random()
            A2 = 2.0 * a * r1 - a
            C2 = 2.0 * r2
            D_beta = abs(C2 * beta_pos[d] - pack[i][d])
            X2 = beta_pos[d] - A2 * D_beta

            # Influence from Delta wolf
            r1, r2 = random.random(), random.random()
            A3 = 2.0 * a * r1 - a
            C3 = 2.0 * r2
            D_delta = abs(C3 * delta_pos[d] - pack[i][d])
            X3 = delta_pos[d] - A3 * D_delta

            # Average position guided by top 3 wolves
            new_pos[d] = (X1 + X2 + X3) / 3.0

        pack[i] = clamp(new_pos)

    # Re-evaluate pack hierarchy after movement
    update_hierarchy()

    if it % 30 == 0:
        feasible = all(g <= 1e-6 for g in evaluate_constraints(alpha_pos))
        status = "Feasible" if feasible else "Infeasible"
        print(
            f"Iteration {it:3d}: Alpha Cost = {welded_beam_cost(alpha_pos):.5f}, "
            f"x = [{alpha_pos[0]:.4f}, {alpha_pos[1]:.4f}, {alpha_pos[2]:.4f}, {alpha_pos[3]:.4f}] ({status})"
        )


# Step 5: Print final Alpha wolf design and constraint verification
final_cost = welded_beam_cost(alpha_pos)
final_constraints = evaluate_constraints(alpha_pos)

print("\n--- Final Grey Wolf Optimizer Result ---")
print(f"Weld Thickness   (h = x1): {alpha_pos[0]:.6f} in")
print(f"Clamped Length   (l = x2): {alpha_pos[1]:.6f} in")
print(f"Bar Height       (t = x3): {alpha_pos[2]:.6f} in")
print(f"Bar Thickness    (b = x4): {alpha_pos[3]:.6f} in")
print(f"Minimum Fabrication Cost:  ${final_cost:.6f}")

print("\n--- Constraint Verification (must be <= 0) ---")
for idx, g_val in enumerate(final_constraints, start=1):
    print(f"g{idx}(x) = {g_val:+.6e}  -> {'PASS' if g_val <= 1e-6 else 'FAIL'}")

# CHECK: Compare against known benchmark optimum from Mirjalili et al. (2014)
known_optimum = 1.724852
rel_error = abs(final_cost - known_optimum) / known_optimum * 100.0
print("\n--- Benchmark Verification Check ---")
print(f"Literature Optimum Cost:   ${known_optimum:.6f}")
print(f"Absolute Difference:       ${final_cost - known_optimum:+.6f}")
print(f"Relative Error:            {rel_error:.3f}%")
if all(g <= 1e-6 for g in final_constraints) and rel_error < 2.0:
    print("SUCCESS: Feasible near-optimal welded beam design achieved within 2% of benchmark!")
else:
    print("NOTICE: Solution may need more iterations or higher wolf pack size.")
```

---

## Sample Execution Output

```text
--- Grey Wolf Optimizer in Progress ---
Iteration  30: Alpha Cost = 2.26292, x = [0.2313, 3.4383, 10.0000, 0.2455] (Feasible)
Iteration  60: Alpha Cost = 1.94944, x = [0.2057, 3.8084, 8.4647, 0.2443] (Feasible)
Iteration  90: Alpha Cost = 1.91581, x = [0.1786, 4.1451, 10.0000, 0.2027] (Feasible)
Iteration 120: Alpha Cost = 1.87720, x = [0.1849, 4.2084, 8.6349, 0.2272] (Feasible)
Iteration 150: Alpha Cost = 1.87720, x = [0.1849, 4.2084, 8.6349, 0.2272] (Feasible)
Iteration 180: Alpha Cost = 1.83851, x = [0.2075, 3.8715, 9.1800, 0.2096] (Feasible)
Iteration 210: Alpha Cost = 1.80809, x = [0.2109, 3.6586, 9.0377, 0.2121] (Feasible)
Iteration 240: Alpha Cost = 1.78646, x = [0.2095, 3.5277, 8.8058, 0.2175] (Feasible)
Iteration 270: Alpha Cost = 1.74185, x = [0.2050, 3.5107, 9.0609, 0.2068] (Feasible)
Iteration 300: Alpha Cost = 1.73065, x = [0.2055, 3.4944, 9.0294, 0.2063] (Feasible)

--- Final Grey Wolf Optimizer Result ---
Weld Thickness   (h = x1): 0.205546 in
Clamped Length   (l = x2): 3.494449 in
Bar Height       (t = x3): 9.029357 in
Bar Thickness    (b = x4): 0.206267 in
Minimum Fabrication Cost:  $1.730647

--- Constraint Verification (must be <= 0) ---
g1(x) = -5.339309e+01  -> PASS
g2(x) = -2.993102e+01  -> PASS
g3(x) = -7.208366e-04  -> PASS
g4(x) = -3.428025e+00  -> PASS
g5(x) = -8.054589e-02  -> PASS
g6(x) = -2.355431e-01  -> PASS
g7(x) = -4.391608e+01  -> PASS

--- Benchmark Verification Check ---
Literature Optimum Cost:   $1.724852
Absolute Difference:       $+0.005795
Relative Error:            0.336%
SUCCESS: Feasible near-optimal welded beam design achieved within 2% of benchmark!
```

---

## Verification & Performance Analysis

| Metric | GWO Result | Literature Optimum (Mirjalili et al., 2014) |
| :--- | :---: | :---: |
| **Weld Thickness ($h = x_1$)** | $0.205546\text{ in}$ | $0.205730\text{ in}$ |
| **Clamped Length ($l = x_2$)** | $3.494449\text{ in}$ | $3.470490\text{ in}$ |
| **Bar Height ($t = x_3$)** | $9.029357\text{ in}$ | $9.036620\text{ in}$ |
| **Bar Thickness ($b = x_4$)** | $0.206267\text{ in}$ | $0.205730\text{ in}$ |
| **Fabrication Cost $f(x)$** | **$\$1.730647$** | **$\$1.724852$** |
| **All 7 Constraints Feasible?** | **Yes** ($g_1 \dots g_7 \le 0$) | Yes |
| **Relative Error** | **0.336%** | $0.00\%$ |

---

## Troubleshooting & Hyperparameter Tuning

1. **Premature Convergence Above $\$1.75$:**
   - Increase `NUM_WOLVES` from `30` to `50`.
   - Increase `MAX_ITERATIONS` from `300` to `500` so $a$ decays more gradually.
2. **Infeasible Solutions under Custom Seeds:**
   - Ensure `PENALTY_FACTOR` remains large (`1e5` or `1e6`) relative to the cost scale ($\approx 1.7$).
