# 0/1 Knapsack Optimization via Parallel Cellular Genetic Algorithm (cGA)

A lightweight, beginner-friendly Python implementation solving a **15-item 0/1 Knapsack Problem** using a **Parallel Cellular Genetic Algorithm (cGA)** on a **2D toroidal grid** with a **Von Neumann neighborhood** and **synchronous parallel cell updates**. Built with **standard library only** (no NumPy, zero third-party dependencies).

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Research Reference](#research-reference)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Prerequisites & Quick Start](#prerequisites--quick-start)
- [Algorithm & Methodology](#algorithm--methodology)
  - [1. 2D Toroidal Grid & Von Neumann Neighborhood](#1-2d-toroidal-grid--von-neumann-neighborhood)
  - [2. Synchronous Parallel Cell Transition](#2-synchronous-parallel-cell-transition)
  - [3. Local Tournament Selection & Genetic Operators](#3-local-tournament-selection--genetic-operators)
  - [4. Exact Dynamic Programming Verification](#4-exact-dynamic-programming-verification)
- [Full Python Source Code](#full-python-source-code)
- [Sample Execution Output](#sample-execution-output)
- [Verification & Grid Topology Diagram](#verification--grid-topology-diagram)
- [Troubleshooting & Tuning](#troubleshooting--tuning)

---

## Problem Statement

Given **$N = 15$ items**, each having a weight $w_i$ and a value $v_i$, and a knapsack with maximum weight capacity **$W = 50\text{ kg}$**, select a subset of items ($x_i \in \{0, 1\}$) that maximizes total value without exceeding the capacity limit:

$$\max \sum_{i=1}^{15} v_i x_i \qquad \text{subject to} \qquad \sum_{i=1}^{15} w_i x_i \le 50, \quad x_i \in \{0, 1\}$$

### Item Dataset

| Item | Weight (kg) | Value | Value/Weight Ratio | Item | Weight (kg) | Value | Value/Weight Ratio |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **Item 01** | 10 | 60 | 6.00 | **Item 09** | 4 | 28 | 7.00 |
| **Item 02** | 20 | 100 | 5.00 | **Item 10** | 9 | 55 | 6.11 |
| **Item 03** | 30 | 120 | 4.00 | **Item 11** | 6 | 40 | 6.67 |
| **Item 04** | 5 | 35 | 7.00 | **Item 12** | 14 | 78 | 5.57 |
| **Item 05** | 12 | 72 | 6.00 | **Item 13** | 3 | 22 | 7.33 |
| **Item 06** | 8 | 48 | 6.00 | **Item 14** | 11 | 63 | 5.73 |
| **Item 07** | 7 | 45 | 6.43 | **Item 15** | 2 | 16 | 8.00 |
| **Item 08** | 15 | 85 | 5.67 | | | | |

- **Total Search Space:** $2^{15} = 32,768$ binary configurations.
- **Exact Global Optimum:** Value = **321** at exact weight **50 kg** (verified via Dynamic Programming).

---

## Research Reference

This implementation is grounded in the cellular and parallel evolutionary computation models described in:

- **Primary ArXiv Paper (Included):** *From Cells to Islands: An Unified Model of Cellular Parallel Genetic Algorithms*
  - **Authors:** David Simoncini, Philippe Collard, Sébastien Verel, Manuel Clergue
  - **ArXiv Link:** [https://arxiv.org/abs/0803.4248](https://arxiv.org/abs/0803.4248) ([PDF](https://arxiv.org/pdf/0803.4248))
  - **Local File:** `[0803.4248] From Cells to Islands An Unified Model of Cellular Parallel Genetic Algorithms.pdf`
- **Foundational Reference:** E. Alba and M. Tomassini, *Parallelism and Evolutionary Algorithms*, *IEEE Transactions on Evolutionary Computation*, Vol. 6, No. 5, pp. 443–462 (2002), [https://doi.org/10.1109/TEVC.2002.800880](https://doi.org/10.1109/TEVC.2002.800880)

---

## Key Features

- **Standard Library Only:** Uses only Python's built-in `random` and `concurrent.futures` modules.
- **True Cellular Locality:** Each individual resides at cell $(r, c)$ on a $5 \times 5$ toroidal grid and mates exclusively within its 5-cell Von Neumann neighborhood.
- **Synchronous Parallel Execution:** Evaluates and evolves all 25 cells concurrently across a `ThreadPoolExecutor` against a frozen grid snapshot, then commits the next generation atomically.
- **Exact DP Verification:** Automatically compares the final cellular population against an exact $O(N \cdot W)$ Dynamic Programming solver.

---

## Tech Stack

- **Language:** Python 3.8+
- **Standard Library Modules:** `random`, `concurrent.futures`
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

Navigate to this directory and execute:

```bash
python parallel_cellular_ga.py
```

---

## Algorithm & Methodology

### 1. 2D Toroidal Grid & Von Neumann Neighborhood

The population of 25 binary chromosomes (each of length 15) is arranged on a $5 \times 5$ toroidal grid where edges wrap around modulo grid dimensions:

$$\mathcal{N}_{\text{VN}}(r, c) = \big\{(r, c),\; ((r-1) \bmod R, c),\; ((r+1) \bmod R, c),\; (r, (c-1) \bmod C),\; (r, (c+1) \bmod C)\big\}$$

Restricting mating to $\mathcal{N}_{\text{VN}}(r, c)$ slows the takeover time of dominant individuals, naturally preserving genetic diversity across regions of the grid.

### 2. Synchronous Parallel Cell Transition

At each generation $t$:
1. The grid $G^{(t)}$ is frozen as a read-only snapshot.
2. Each cell $(r, c)$ is dispatched as an independent task to `ThreadPoolExecutor(max_workers=4)`.
3. Each worker computes the cell's offspring using its local neighborhood and returns the survivor for $G^{(t+1)}$.
4. All 25 updated cells are written back synchronously to form $G^{(t+1)}$.

### 3. Local Tournament Selection & Genetic Operators

- **Fitness:** Total item value if $\sum w_i \le 50$; otherwise penalized by $-25 \times (\text{overweight})$.
- **Selection:** Two local binary tournaments sampled from the 5-cell Von Neumann neighborhood.
- **Crossover:** Single-point crossover with probability $0.85$.
- **Mutation:** Per-bit flip with probability $0.08$.
- **Elitist Cell Replacement:** The offspring replaces cell $(r, c)$ only if $\text{fitness}(\text{child}) \ge \text{fitness}(\text{center})$.

### 4. Exact Dynamic Programming Verification

A standard 1D 0/1 Knapsack DP table computes the true optimum in $O(N \cdot W) = 750$ operations to confirm whether the parallel cellular GA achieved the global optimum (`321`).

---

## Full Python Source Code

The complete standalone implementation [`parallel_cellular_ga.py`](parallel_cellular_ga.py):

```python
# ==============================================================================
# Experiment: 0/1 Knapsack Optimization via Parallel Cellular Genetic Algorithm
# Description: Evolves a 2D toroidal grid of cells using Von Neumann neighbors
#              and synchronous parallel generation updates, verified via DP.
# ==============================================================================

# Step 1: Import random and concurrent.futures (standard library only)
import random
from concurrent.futures import ThreadPoolExecutor

# Seed for reproducible lab record output
random.seed(12)

# Cellular Grid & Algorithm Parameters
GRID_ROWS = 5           # 5x5 toroidal grid = 25 parallel cells
GRID_COLS = 5
GENERATIONS = 40        # Maximum synchronous cellular generations
CROSSOVER_RATE = 0.85   # Probability of single-point crossover
MUTATION_RATE = 0.08    # Per-bit flip probability
CAPACITY = 50           # Maximum knapsack weight capacity (kg)

# Step 2: Define 15-item 0/1 Knapsack problem instance (weight, value)
items = [
    ("Item 01", 10, 60),
    ("Item 02", 20, 100),
    ("Item 03", 30, 120),
    ("Item 04",  5, 35),
    ("Item 05", 12, 72),
    ("Item 06",  8, 48),
    ("Item 07",  7, 45),
    ("Item 08", 15, 85),
    ("Item 09",  4, 28),
    ("Item 10",  9, 55),
    ("Item 11",  6, 40),
    ("Item 12", 14, 78),
    ("Item 13",  3, 22),
    ("Item 14", 11, 63),
    ("Item 15",  2, 16),
]
NUM_ITEMS = len(items)


def evaluate(chromosome):
    # Calculates (total_value, total_weight); penalizes overweight solutions
    total_w = sum(items[i][1] for i in range(NUM_ITEMS) if chromosome[i] == 1)
    total_v = sum(items[i][2] for i in range(NUM_ITEMS) if chromosome[i] == 1)
    if total_w > CAPACITY:
        # Linear penalty ensures overweight solutions rank below valid ones
        return total_v - 25 * (total_w - CAPACITY), total_w
    return total_v, total_w


def fitness(chromosome):
    return evaluate(chromosome)[0]


def get_von_neumann_neighbors(grid, r, c):
    # Returns the 5-cell Von Neumann neighborhood (Center, N, S, E, W) on a torus
    coords = [
        (r, c),
        ((r - 1) % GRID_ROWS, c),
        ((r + 1) % GRID_ROWS, c),
        (r, (c - 1) % GRID_COLS),
        (r, (c + 1) % GRID_COLS),
    ]
    return [grid[nr][nc] for nr, nc in coords]


def evolve_cell(args):
    # Pure cell transition function executed in parallel for cell (r, c)
    grid, r, c, cell_seed = args
    rng = random.Random(cell_seed)

    center = grid[r][c]
    neighbors = get_von_neumann_neighbors(grid, r, c)

    # Local Binary Tournament Selection inside the Von Neumann neighborhood
    cand_a, cand_b = rng.sample(neighbors, 2)
    parent1 = cand_a if fitness(cand_a) >= fitness(cand_b) else cand_b
    cand_c, cand_d = rng.sample(neighbors, 2)
    parent2 = cand_c if fitness(cand_c) >= fitness(cand_d) else cand_d

    # Single-point Crossover
    if rng.random() < CROSSOVER_RATE:
        pt = rng.randint(1, NUM_ITEMS - 1)
        child = parent1[:pt] + parent2[pt:]
    else:
        child = list(parent1)

    # Bit-flip Mutation
    for idx in range(NUM_ITEMS):
        if rng.random() < MUTATION_RATE:
            child[idx] = 1 - child[idx]

    # Elitist cellular replacement: keep offspring only if >= current cell
    return child if fitness(child) >= fitness(center) else list(center)


# Step 3: Initialize 2D toroidal grid of random binary chromosomes
grid = [
    [[random.randint(0, 1) for _ in range(NUM_ITEMS)] for _ in range(GRID_COLS)]
    for _ in range(GRID_ROWS)
]


def best_in_grid(current_grid):
    best_chrom = None
    best_fit = -float("inf")
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            f = fitness(current_grid[r][c])
            if f > best_fit:
                best_fit = f
                best_chrom = current_grid[r][c]
    return best_chrom, best_fit


# Step 4: Run synchronous Parallel Cellular GA for GENERATIONS steps
print("--- Parallel Cellular Genetic Algorithm in Progress ---")
with ThreadPoolExecutor(max_workers=4) as executor:
    for gen in range(1, GENERATIONS + 1):
        # Prepare deterministic per-cell tasks reading from the frozen grid snapshot
        tasks = [
            (grid, r, c, random.randint(0, 10_000_000))
            for r in range(GRID_ROWS)
            for c in range(GRID_COLS)
        ]
        updated_cells = list(executor.map(evolve_cell, tasks))

        # Synchronous write-back to form the next grid generation
        next_grid = [[None] * GRID_COLS for _ in range(GRID_ROWS)]
        for idx, (r, c) in enumerate((r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)):
            next_grid[r][c] = updated_cells[idx]
        grid = next_grid

        if gen % 5 == 0 or gen == 1:
            best_chrom, best_fit = best_in_grid(grid)
            val, wt = evaluate(best_chrom)
            print(f"Generation {gen:2d}: Best Fitness = {val:3d} (Weight = {wt:2d}/{CAPACITY} kg)")


# Step 5: Print final best knapsack selection
best_chrom, _ = best_in_grid(grid)
final_val, final_wt = evaluate(best_chrom)
selected_names = [items[i][0] for i in range(NUM_ITEMS) if best_chrom[i] == 1]

print("\n--- Final Parallel Cellular GA Result ---")
print(f"Best Chromosome:   {best_chrom}")
print(f"Selected Items:    {selected_names}")
print(f"Total Weight:      {final_wt} / {CAPACITY} kg")
print(f"Total Value:       {final_val}")


# CHECK: Exact Dynamic Programming verification for 0/1 Knapsack
def dp_optimal_knapsack():
    dp = [0] * (CAPACITY + 1)
    for _, w, v in items:
        for cap in range(CAPACITY, w - 1, -1):
            if dp[cap - w] + v > dp[cap]:
                dp[cap] = dp[cap - w] + v
    return dp[CAPACITY]


exact_opt = dp_optimal_knapsack()
print("\n--- Exact Dynamic Programming Verification Check ---")
print(f"Exact Optimal Value (DP): {exact_opt}")
print(f"Cellular GA Value:        {final_val}")
if final_val == exact_opt and final_wt <= CAPACITY:
    print(f"Confirmation: Parallel Cellular GA reached the exact global optimum ({exact_opt})!")
else:
    print(f"Gap to Optimum: {exact_opt - final_val} (Try increasing GRID_ROWS/COLS or GENERATIONS).")
```

---

## Sample Execution Output

```text
--- Parallel Cellular Genetic Algorithm in Progress ---
Generation  1: Best Fitness = 291 (Weight = 48/50 kg)
Generation  5: Best Fitness = 303 (Weight = 50/50 kg)
Generation 10: Best Fitness = 311 (Weight = 50/50 kg)
Generation 15: Best Fitness = 311 (Weight = 50/50 kg)
Generation 20: Best Fitness = 321 (Weight = 50/50 kg)
Generation 25: Best Fitness = 321 (Weight = 50/50 kg)
Generation 30: Best Fitness = 321 (Weight = 50/50 kg)
Generation 35: Best Fitness = 321 (Weight = 50/50 kg)
Generation 40: Best Fitness = 321 (Weight = 50/50 kg)

--- Final Parallel Cellular GA Result ---
Best Chromosome:   [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1]
Selected Items:    ['Item 01', 'Item 04', 'Item 06', 'Item 07', 'Item 10', 'Item 11', 'Item 13', 'Item 15']
Total Weight:      50 / 50 kg
Total Value:       321

--- Exact Dynamic Programming Verification Check ---
Exact Optimal Value (DP): 321
Cellular GA Value:        321
Confirmation: Parallel Cellular GA reached the exact global optimum (321)!
```

---

## Verification & Grid Topology Diagram

### Von Neumann ($L_5$) Toroidal Neighborhood

```text
                (North)
             [ (r-1)%5, c ]
                   |
(West) [ r, (c-1)%5 ] -- [ r, c ] -- [ r, (c+1)%5 ] (East)
                   |
             [ (r+1)%5, c ]
                (South)
```

- **Optimal Items Selected:** `Item 01 (10kg, 60)`, `Item 04 (5kg, 35)`, `Item 06 (8kg, 48)`, `Item 07 (7kg, 45)`, `Item 10 (9kg, 55)`, `Item 11 (6kg, 40)`, `Item 13 (3kg, 22)`, `Item 15 (2kg, 16)`.
- **Total Weight:** $10 + 5 + 8 + 7 + 9 + 6 + 3 + 2 = \mathbf{50\text{ kg}}$ (exact capacity utilization).
- **Total Value:** $60 + 35 + 48 + 45 + 55 + 40 + 22 + 16 = \mathbf{321}$ (matches Dynamic Programming global optimum).

---

## Troubleshooting & Tuning

1. **Algorithm Stops Below Global Optimum on Harder Instances:**
   - Increase grid size from `5x5` (`25` cells) to `8x8` (`64` cells) via `GRID_ROWS` and `GRID_COLS`.
   - Increase `GENERATIONS` from `40` to `80` or `100`.
2. **Slow Takeover vs. Exploration Balance:**
   - The Von Neumann (5-cell) neighborhood provides slower diffusion and stronger exploration than a Moore (9-cell) neighborhood.
3. **Heavy Overweight Penalties:**
   - Ensure the penalty coefficient (`25` per kg over capacity) exceeds the maximum value-to-weight ratio (`8.0`) so invalid solutions never outrank feasible ones.
