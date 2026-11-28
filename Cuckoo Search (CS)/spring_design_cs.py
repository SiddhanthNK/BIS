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
