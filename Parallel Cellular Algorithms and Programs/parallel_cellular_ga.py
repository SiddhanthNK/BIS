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
