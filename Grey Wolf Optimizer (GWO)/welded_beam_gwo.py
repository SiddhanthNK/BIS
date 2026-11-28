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
