# Symbolic Regression via Gene Expression Programming (GEP)

A lightweight, beginner-friendly Python implementation solving **Symbolic Regression** using **Gene Expression Programming (GEP)** with fixed-length linear head–tail chromosomes and Karva Expression Trees, following Cândida Ferreira (2001). Built with **standard library only** (no NumPy, zero third-party dependencies).

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Research Reference](#research-reference)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Prerequisites & Quick Start](#prerequisites--quick-start)
- [GEP Algorithm & Methodology](#gep-algorithm--methodology)
  - [1. Head–Tail Linear Chromosome Architecture](#1-headtail-linear-chromosome-architecture)
  - [2. Karva Notation (K-Expression) to Expression Tree Decoding](#2-karva-notation-k-expression-to-expression-tree-decoding)
  - [3. Fitness Function](#3-fitness-function)
  - [4. Genetic Operators (Mutation, IS Transposition, Recombination)](#4-genetic-operators-mutation-is-transposition-recombination)
- [Full Python Source Code](#full-python-source-code)
- [Sample Execution Output](#sample-execution-output)
- [Decoded Expression Tree & Verification](#decoded-expression-tree--verification)
- [Troubleshooting & Hyperparameter Tuning](#troubleshooting--hyperparameter-tuning)

---

## Problem Statement

Given 10 observed input–output data pairs $(x_i, y_i)$ sampled at $x \in \{1, 2, \dots, 10\}$ from an unknown mathematical process:

| $x$ | $1$ | $2$ | $3$ | $4$ | $5$ | $6$ | $7$ | $8$ | $9$ | $10$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$y = f(x)$** | $3$ | $14$ | $39$ | $84$ | $155$ | $258$ | $399$ | $584$ | $819$ | $1110$ |

**Objective:** Automatically evolve a symbolic mathematical expression $E(x)$ from the function set $F = \{+, -, *, /\}$ and terminal set $T = \{x, 1\}$ that exactly recovers the true underlying polynomial:

$$f(x) = x^3 + x^2 + x$$

---

## Research Reference

This implementation faithfully reproduces the core Gene Expression Programming encoding, Karva decoding, and evolutionary operators introduced in:

- **Paper:** *Gene Expression Programming: A New Adaptive Algorithm for Solving Problems*
- **Author:** Cândida Ferreira
- **Published in:** *Complex Systems*, Vol. 13, No. 2, pp. 87–129 (2001)
- **ArXiv Repository Link:** [https://arxiv.org/abs/cs/0102027](https://arxiv.org/abs/cs/0102027) ([PDF](https://arxiv.org/pdf/cs/0102027))
- **Local Paper Copy:** `[cs-0102027] Gene Expression Programming A New Adaptive Algorithm for Solving Problems.pdf` (included in this folder)

---

## Key Features

- **Standard Library Only:** Uses only Python's built-in `math` and `random` modules.
- **100% Syntactically Valid Chromosomes:** Enforces Ferreira's head–tail length rule $t = h(n_{\max} - 1) + 1$ so every genetic operation produces a valid Expression Tree with zero repair needed.
- **Karva (K-Expression) Decoding & Non-Coding Regions:** Demonstrates GEP's hallmark separation of genotype (fixed-length 15-gene string) and phenotype (variable-size Expression Tree with trailing non-coding "junk DNA").
- **Exact Symbolic Discovery:** Recovers an algebraic match to $x^3 + x^2 + x$ with **0.000000 MAE** in just **7 generations**.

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

Navigate to this directory and run:

```bash
python gene_expression_opt.py
```

---

## GEP Algorithm & Methodology

### 1. Head–Tail Linear Chromosome Architecture

Each chromosome is a fixed-length string of **15 symbols** partitioned into two regions:
- **Head ($h = 7$):** May contain both functions ($+, -, *, /$) and terminals ($x, 1$).
- **Tail ($t = h \cdot (n_{\max} - 1) + 1 = 7 \cdot (2 - 1) + 1 = 8$):** Contains **terminals only** ($x, 1$), guaranteeing enough arguments to terminate every operator tree.

### 2. Karva Notation (K-Expression) to Expression Tree Decoding

A linear chromosome is read **breadth-first (level-order)** from index $0$:
- Root node is placed at index $0$.
- Each operator of arity $2$ consumes the next two symbols as its left and right children.
- Reading stops automatically as soon as all open branches are terminated by leaf nodes (`needed == 0`).
- Any remaining symbols at the end form the **non-coding tail** (neutral mutations can accumulate here without breaking the phenotype).

### 3. Fitness Function

Following Ferreira (2001), fitness over $C_t = 10$ fitness cases with precision ceiling $M = 100$ is:

$$f_i = \sum_{j=1}^{10} \max\left(0,\; M - |E_i(x_j) - y_j|\right)$$

Maximum achievable fitness is $10 \times 100 = \mathbf{1000.0}$.

### 4. Genetic Operators (Mutation, IS Transposition, Recombination)

- **Selection:** Elitism (top 2 individuals preserved) + 3-way Tournament Selection.
- **One-Point Recombination ($0.70$):** Swaps tails between two parent chromosomes at a random cut point.
- **Point Mutation ($0.08$):** Respects domain constraints (head mutates into $F \cup T$; tail mutates only into $T$).
- **IS Transposition ($0.15$):** Copies a short Insertion Sequence (length 1–3) into the head (preserving root index 0).

---

## Full Python Source Code

The complete standalone implementation [`gene_expression_opt.py`](gene_expression_opt.py):

```python
# ==============================================================================
# Experiment: Symbolic Regression via Gene Expression Programming (GEP)
# Description: Discovers the underlying mathematical expression from data points
#              using fixed-length linear head-tail chromosomes (Ferreira, 2001).
# ==============================================================================

# Step 1: Import math and random (standard library only)
import math
import random

# Seed for reproducible lab record output
random.seed(7)

# GEP Parameters and Constants
POP_SIZE = 60           # Number of chromosomes in the population
GENERATIONS = 150       # Maximum number of generations
HEAD_LENGTH = 7         # Number of symbols in the chromosome head
MAX_ARITY = 2           # Maximum operator arity (+, -, *, / are binary)
TAIL_LENGTH = HEAD_LENGTH * (MAX_ARITY - 1) + 1  # Guarantees valid syntax
CHROM_LENGTH = HEAD_LENGTH + TAIL_LENGTH         # Total fixed chromosome length = 15

MUTATION_RATE = 0.08            # Per-locus point mutation probability
IS_TRANSPOSITION_RATE = 0.15    # Insertion sequence transposition probability
RECOMBINATION_RATE = 0.70       # One-point recombination probability
FITNESS_M = 100.0               # Precision ceiling per fitness case (Ferreira, 2001)

# Function set (arity 2) and Terminal set (arity 0)
FUNCTIONS = ["+", "-", "*", "/"]
TERMINALS = ["x", "1"]

# Step 2: Define target problem data (Symbolic Regression on f(x) = x^3 + x^2 + x)
# 10 fitness cases sampled across x in [1, 10]
SAMPLE_X = [float(x) for x in range(1, 11)]
TARGET_Y = [x ** 3 + x ** 2 + x for x in SAMPLE_X]


def safe_div(a, b):
    # Protected division prevents ZeroDivisionError during evolution
    return a / b if abs(b) > 1e-6 else 1.0


def decode_and_eval(chrom, x_val):
    # Decodes a Karva expression (breadth-first) into an Expression Tree and evaluates it.
    # Unused trailing genes act as non-coding regions ("junk DNA"), per Ferreira (2001).
    arity = {op: 2 for op in FUNCTIONS}
    arity.update({term: 0 for term in TERMINALS})

    # Determine the exact coding length (K-expression extent) via level-order queue
    needed = 1
    nodes = []
    for sym in chrom:
        nodes.append(sym)
        needed += arity[sym] - 1
        if needed == 0:
            break

    # Evaluate the expression tree bottom-up using child indices from breadth-first layout
    values = [0.0] * len(nodes)
    # Assign child pointers left-to-right
    children = [[] for _ in range(len(nodes))]
    next_child = 1
    for i, sym in enumerate(nodes):
        for _ in range(arity[sym]):
            children[i].append(next_child)
            next_child += 1

    for i in range(len(nodes) - 1, -1, -1):
        sym = nodes[i]
        if sym == "x":
            values[i] = x_val
        elif sym == "1":
            values[i] = 1.0
        else:
            left = values[children[i][0]]
            right = values[children[i][1]]
            if sym == "+":
                values[i] = left + right
            elif sym == "-":
                values[i] = left - right
            elif sym == "*":
                values[i] = left * right
            elif sym == "/":
                values[i] = safe_div(left, right)
    return values[0]


def to_math_expression(chrom):
    # Converts the coding region of a chromosome into a readable algebraic string
    arity = {op: 2 for op in FUNCTIONS}
    arity.update({term: 0 for term in TERMINALS})

    needed = 1
    nodes = []
    for sym in chrom:
        nodes.append(sym)
        needed += arity[sym] - 1
        if needed == 0:
            break

    children = [[] for _ in range(len(nodes))]
    next_child = 1
    for i, sym in enumerate(nodes):
        for _ in range(arity[sym]):
            children[i].append(next_child)
            next_child += 1

    exprs = [""] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        sym = nodes[i]
        if arity[sym] == 0:
            exprs[i] = sym
        else:
            exprs[i] = f"({exprs[children[i][0]]} {sym} {exprs[children[i][1]]})"
    return exprs[0], len(nodes)


def fitness(chrom):
    # Ferreira's absolute error fitness: higher is better, max = 10 * 100 = 1000.0
    total_fit = 0.0
    for x_val, target in zip(SAMPLE_X, TARGET_Y):
        pred = decode_and_eval(chrom, x_val)
        err = abs(pred - target)
        if not math.isfinite(err) or err > 1e9:
            return 0.0
        total_fit += max(0.0, FITNESS_M - err)
    return total_fit


def mean_absolute_error(chrom):
    errors = [abs(decode_and_eval(chrom, x) - y) for x, y in zip(SAMPLE_X, TARGET_Y)]
    return sum(errors) / len(errors)


def random_chromosome():
    # Head can use functions or terminals; Tail can ONLY use terminals
    head = [random.choice(FUNCTIONS + TERMINALS) for _ in range(HEAD_LENGTH)]
    tail = [random.choice(TERMINALS) for _ in range(TAIL_LENGTH)]
    return head + tail


def mutate(chrom):
    # Mutate symbols while strictly preserving the head-tail structural constraint
    res = list(chrom)
    for i in range(CHROM_LENGTH):
        if random.random() < MUTATION_RATE:
            if i < HEAD_LENGTH:
                res[i] = random.choice(FUNCTIONS + TERMINALS)
            else:
                res[i] = random.choice(TERMINALS)
    return res


def is_transpose(chrom):
    # Insertion Sequence (IS) transposition copies a short fragment into the head
    if random.random() >= IS_TRANSPOSITION_RATE:
        return chrom
    res = list(chrom)
    seg_len = random.randint(1, 3)
    src = random.randint(0, CHROM_LENGTH - seg_len)
    dst = random.randint(1, HEAD_LENGTH - 1)  # Root (index 0) stays intact
    segment = res[src : src + seg_len]
    # Shift head symbols right within head and insert segment
    new_head = res[:dst] + segment + res[dst:HEAD_LENGTH]
    res[:HEAD_LENGTH] = new_head[:HEAD_LENGTH]
    return res


def recombine(p1, p2):
    # One-point recombination
    if random.random() >= RECOMBINATION_RATE:
        return list(p1), list(p2)
    pt = random.randint(1, CHROM_LENGTH - 1)
    return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]


# Step 3: Initialize random population of GEP chromosomes
population = [random_chromosome() for _ in range(POP_SIZE)]
MAX_FITNESS = FITNESS_M * len(SAMPLE_X)


# Step 4: Run Gene Expression Programming for MAX GENERATIONS
print("--- Gene Expression Programming in Progress ---")
best_chrom = None
best_fit = -1.0

for gen in range(1, GENERATIONS + 1):
    scored = sorted(((fitness(c), c) for c in population), key=lambda pair: pair[0], reverse=True)
    if scored[0][0] > best_fit:
        best_fit = scored[0][0]
        best_chrom = list(scored[0][1])

    if gen % 15 == 0 or gen == 1 or abs(best_fit - MAX_FITNESS) < 1e-6:
        expr, coding_len = to_math_expression(best_chrom)
        mae = mean_absolute_error(best_chrom)
        print(f"Generation {gen:3d}: Fitness = {best_fit:7.2f}/{MAX_FITNESS:.0f}, MAE = {mae:.4f}, Expr = {expr}")
        if abs(best_fit - MAX_FITNESS) < 1e-6:
            break

    # Elitism: preserve the top 2 individuals
    next_pop = [list(scored[0][1]), list(scored[1][1])]

    # Roulette-wheel / tournament selection + genetic operators
    while len(next_pop) < POP_SIZE:
        p1 = max(random.sample(scored, 3), key=lambda pair: pair[0])[1]
        p2 = max(random.sample(scored, 3), key=lambda pair: pair[0])[1]
        c1, c2 = recombine(p1, p2)
        c1 = is_transpose(mutate(c1))
        c2 = is_transpose(mutate(c2))
        next_pop.append(c1)
        if len(next_pop) < POP_SIZE:
            next_pop.append(c2)

    population = next_pop


# Step 5: Print discovered Karva chromosome, expression tree, and verification table
expr_str, coding_len = to_math_expression(best_chrom)
final_mae = mean_absolute_error(best_chrom)

print("\n--- Final Gene Expression Programming Result ---")
print(f"Target Formula:        f(x) = x^3 + x^2 + x")
print(f"Best Karva Chromosome: {''.join(best_chrom)}")
print(f"Coding Region (K-expr):{''.join(best_chrom[:coding_len])} (length {coding_len}/{CHROM_LENGTH})")
print(f"Non-coding Tail:       {''.join(best_chrom[coding_len:])}")
print(f"Decoded Expression:    {expr_str}")
print(f"Final Fitness:         {best_fit:.4f} / {MAX_FITNESS:.1f}")
print(f"Mean Absolute Error:   {final_mae:.6f}")

print("\n--- Pointwise Prediction Verification ---")
print(f"{'x':>4} | {'True f(x)':>10} | {'GEP Output':>10} | {'Abs Error':>10}")
print("-" * 44)
for x_val, y_true in zip(SAMPLE_X, TARGET_Y):
    y_pred = decode_and_eval(best_chrom, x_val)
    print(f"{x_val:4.0f} | {y_true:10.2f} | {y_pred:10.2f} | {abs(y_true - y_pred):10.6f}")

if final_mae < 1e-4:
    print("\nConfirmation: GEP discovered an exact symbolic match for f(x) = x^3 + x^2 + x!")
else:
    print("\nNotice: GEP reached an approximate fit; try increasing POP_SIZE or GENERATIONS.")
```

---

## Sample Execution Output

```text
--- Gene Expression Programming in Progress ---
Generation   1: Fitness =  431.00/1000, MAE = 183.9000, Expr = ((x + (x / 1)) * (x + (1 + x)))
Generation   7: Fitness = 1000.00/1000, MAE = 0.0000, Expr = ((x * (1 * 1)) + ((x * x) * (1 + x)))

--- Final Gene Expression Programming Result ---
Target Formula:        f(x) = x^3 + x^2 + x
Best Karva Chromosome: +**x**+11xx1x11
Coding Region (K-expr):+**x**+11xx1x (length 13/15)
Non-coding Tail:       11
Decoded Expression:    ((x * (1 * 1)) + ((x * x) * (1 + x)))
Final Fitness:         1000.0000 / 1000.0
Mean Absolute Error:   0.000000

--- Pointwise Prediction Verification ---
   x |  True f(x) | GEP Output |  Abs Error
--------------------------------------------
   1 |       3.00 |       3.00 |   0.000000
   2 |      14.00 |      14.00 |   0.000000
   3 |      39.00 |      39.00 |   0.000000
   4 |      84.00 |      84.00 |   0.000000
   5 |     155.00 |     155.00 |   0.000000
   6 |     258.00 |     258.00 |   0.000000
   7 |     399.00 |     399.00 |   0.000000
   8 |     584.00 |     584.00 |   0.000000
   9 |     819.00 |     819.00 |   0.000000
  10 |    1110.00 |    1110.00 |   0.000000

Confirmation: GEP discovered an exact symbolic match for f(x) = x^3 + x^2 + x!
```

---

## Decoded Expression Tree & Verification

For the evolved Karva chromosome `+**x**+11xx1x` (plus non-coding tail `11`):

```text
          (+)
         /   \
       (*)   (*)
      /  \   /  \
     x   (*) (*) (+)
        / \  / \ / \
        1 1  x x 1  x
```

Simplifying algebraically:
$$E(x) = \big(x \cdot (1 \cdot 1)\big) + \big((x \cdot x) \cdot (1 + x)\big) = x + x^2 + x^3 \equiv x^3 + x^2 + x$$

---

## Troubleshooting & Hyperparameter Tuning

1. **Discovering Higher-Degree Polynomials (e.g., $x^4 + x^3 + x^2 + x$):**
   - Increase `HEAD_LENGTH` from `7` to `10` or `12` (`TAIL_LENGTH` automatically updates to `HEAD_LENGTH + 1`).
   - Increase `POP_SIZE` from `60` to `120` and `GENERATIONS` to `300`.
2. **Stagnation in Local Optima:**
   - Enable a slightly higher `MUTATION_RATE` (`0.10`) or `IS_TRANSPOSITION_RATE` (`0.25`) to introduce structural diversity in the head.
