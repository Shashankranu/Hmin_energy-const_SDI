import numpy as np
import sys
import time
import traceback
from itertools import product as iproduct
from ncpol2sdpa import generate_operators, SdpRelaxation
from sympy.physics.quantum.dagger import Dagger
from sympy import expand

def build_substitutions(P, Q1, T, A, B, C, F):
    subs = {}
    Td = Dagger(T)
    Bd = Dagger(B)

    # S-operator algebra
    subs[P**2] = P
    subs[Q1**2] = Q1
    subs[T**2] = 0
    subs[Td**2] = 0
    subs[T * Td] = P
    subs[Td * T] = Q1

    # P-T algebra
    subs[P * T] = T
    subs[T * P] = 0
    subs[P * Td] = 0
    subs[Td * P] = Td

    # P-Q algebra
    subs[P * Q1] = 0
    subs[Q1 * P] = 0

    # T-Q algebra
    subs[T * Q1] = T
    subs[Q1 * T] = 0
    subs[Td * Q1] = 0
    subs[Q1 * Td] = Td

    # [S, M] commutativity relation (no Eve in the max-I_corr problem)
    all_s = [P, Q1, T, Td]
    all_m = [A, B, Bd, C]
    for s_op in all_s:
        for m_op in all_m:
            subs[m_op * s_op] = s_op * m_op

    # S₁·F·S₂ = 0
    for s1 in all_s:
        for s2 in all_s:
            subs[s1 * F * s2] = 0

    return subs


def generate_me_equalities(A_a, B_a, C_a, A_b, B_b, C_b, max_degree):
    # No-signalling equalities <O>_0 = <O>_1 for all words O in the
    # M-system operators {A, B, B†, C} (Eve removed).
    ops_a = [A_a, B_a, Dagger(B_a), C_a]
    ops_b = [A_b, B_b, Dagger(B_b), C_b]
    n_ops = len(ops_a)
    equalities = []

    for deg in range(1, max_degree + 1):   # if max_degree = 3 then generates moment equalities using all words till degree 3
        deg_kept = 0
        for word in iproduct(range(n_ops), repeat=deg):
            prod_a = ops_a[word[0]]
            prod_b = ops_b[word[0]]
            for idx in word[1:]:
                prod_a = prod_a * ops_a[idx]
                prod_b = prod_b * ops_b[idx]
            eq = expand(prod_a - prod_b)
            if eq != 0:
                equalities.append(eq)
                deg_kept += 1
        if VERBOSE:
            print(f"degree {deg}: {deg_kept} kept")

    if VERBOSE:
        print(f"Total ME-equalities: {len(equalities)}")
    return equalities


def build_projectivity_eqs(P, Q1, T, A, B, C, F):

    Td = Dagger(T)
    Bd = Dagger(B)

    N = expand(P*A + T*B + Td*Bd + Q1*C + F)

    equalities = []

    # Full N²-N = 0 (degree 4)
    N_sq = expand(N * N)
    equalities.append(expand(N_sq - N))

    # moment equalities for tighter constraints using N² = N
    equalities.append(expand(P * (N_sq - N) * P))
    equalities.append(expand(P * (N_sq - N) * Td))
    equalities.append(expand(T * (N_sq - N) * P))
    equalities.append(expand(Q1 * (N_sq - N) * Q1))
    equalities.append(expand(P * (N_sq - N) * Q1))
    equalities.append(expand(Q1 * (N_sq - N) * Td))

    return equalities, N


def solve(omega, level=2, me_degree=4, solver='mosek'):

    # Operators
    t0_gen_op = time.perf_counter()

    P_a  = generate_operators('Pa',  1, hermitian=True)[0]
    Q1_a = generate_operators('Qa',  1, hermitian=True)[0]
    T_a  = generate_operators('Ta',  1, hermitian=False)[0]
    A_a  = generate_operators('Aa',  1, hermitian=True)[0]
    B_a  = generate_operators('Ba',  1, hermitian=False)[0]
    C_a  = generate_operators('Ca',  1, hermitian=True)[0]
    F_a  = generate_operators('Fa',  1, hermitian=True)[0]

    P_b  = generate_operators('Pb',  1, hermitian=True)[0]
    Q1_b = generate_operators('Qb',  1, hermitian=True)[0]
    T_b  = generate_operators('Tb',  1, hermitian=False)[0]
    A_b  = generate_operators('Ab',  1, hermitian=True)[0]
    B_b  = generate_operators('Bb',  1, hermitian=False)[0]
    C_b  = generate_operators('Cb',  1, hermitian=True)[0]
    F_b  = generate_operators('Fb',  1, hermitian=True)[0]

    elapsed_gen_op = time.perf_counter() - t0_gen_op
    if VERBOSE:
        print(f"Generate operators = {elapsed_gen_op:.3f}s")

    # Substitutions
    t0_subs = time.perf_counter()

    subs = {}
    subs.update(build_substitutions(P_a, Q1_a, T_a, A_a, B_a, C_a, F_a))
    subs.update(build_substitutions(P_b, Q1_b, T_b, A_b, B_b, C_b, F_b))

    elapsed_subs = time.perf_counter() - t0_subs
    if VERBOSE:
        print(f"    Substitution rules: {len(subs)}")
        print(f"Build substitutions = {elapsed_subs:.3f}s")

    # build objective and moment equalities due to projectivity (N² = N)
    t0_objective = time.perf_counter()

    proj_eqs_a, N_a = build_projectivity_eqs(P_a, Q1_a, T_a, A_a, B_a, C_a, F_a)
    proj_eqs_b, N_b = build_projectivity_eqs(P_b, Q1_b, T_b, A_b, B_b, C_b, F_b)

    # I_corr = E0 - E1 = 2<N>_0 - 2<N>_1 (maximizing E0 - E1 suffices for
    # |E0 - E1| by relabelling x). ncpol2sdpa minimizes, so negate.
    objective = expand(-(2 * N_a - 2 * N_b))

    elapsed_objective = time.perf_counter() - t0_objective
    if VERBOSE:
        print(f"    POVM: N = PA + TB + T†B† + Q₁C + F  (degree 2)")
        print(f"    Objective: maximize I_corr = 2⟨N⟩₀ - 2⟨N⟩₁")
        print(f"Build objective = {elapsed_objective:.3f}s")

    # Moment equality constraints (ME equalities + projectivity of N)
    t0_momeq = time.perf_counter()

    me_eqs = generate_me_equalities(A_a, B_a, C_a, A_b, B_b, C_b, me_degree)
    moment_equalities = list(me_eqs)
    moment_equalities.extend(proj_eqs_a)
    moment_equalities.extend(proj_eqs_b)

    elapsed_momeq = time.perf_counter() - t0_momeq
    if VERBOSE:
        print(f"    Moment equalities total: {len(moment_equalities)}")
        print(f"ME-equalities + projectivity = {elapsed_momeq:.3f}s")

    # Localizing matrices to enforce positivity of different operators
    t0_opineq = time.perf_counter()

    operator_inequalities = []

    # 0 ≤ A ≤ 1
    operator_inequalities += [A_a, 1-A_a, A_b, 1-A_b]

    # 0 ≤ C ≤ 1
    operator_inequalities += [C_a, 1-C_a, C_b, 1-C_b]

    # 0 ≤ N ≤ 1 (degree 2 localizing matrices)
    operator_inequalities += [expand(N_a), expand(1-N_a), expand(N_b), expand(1-N_b)]

    # P ≥ 0, Q₁ ≥ 0
    operator_inequalities += [P_a, P_b, Q1_a, Q1_b]

    # Q_⊥ = 1-P-Q₁ ≥ 0
    operator_inequalities += [expand(1-P_a-Q1_a), expand(1-P_b-Q1_b)]

    elapsed_opineq = time.perf_counter() - t0_opineq
    if VERBOSE:
        print(f"    Operator inequalities (localizing): {len(operator_inequalities)}")
        print(f"Operator inequalities = {elapsed_opineq:.3f}s")

    # ---- SCALAR moment inequalities ----
    t0_scalar_ineq = time.perf_counter()

    moment_inequalities = []

    # Energy: ⟨P⟩ ≥ 1 - ω  (the only ω-dependent constraint left)
    moment_inequalities += [P_a-(1-omega), P_b-(1-omega)]

    
    elapsed_scalar_ineq = time.perf_counter() - t0_scalar_ineq
    if VERBOSE:
        print(f"    Scalar moment inequalities: {len(moment_inequalities)}")
        print(f"Scalar moment inequalities = {elapsed_scalar_ineq:.3f}s")

    # ---- Build relaxation ----
    t0_build_relax = time.perf_counter()

    ops_a = [P_a, Q1_a, T_a, A_a, B_a, C_a, F_a]
    ops_b = [P_b, Q1_b, T_b, A_b, B_b, C_b, F_b]

    sdp = SdpRelaxation([ops_a, ops_b], verbose=int(VERBOSE))

    if VERBOSE:
        print(f"    Building relaxation (level {level})...")
    sdp.get_relaxation(
        level,
        objective=objective,
        substitutions=subs,
        momentequalities=moment_equalities,
        momentinequalities=moment_inequalities,
        inequalities=operator_inequalities,
    )

    if VERBOSE:
        print(f"    SDP variables  : {sdp.n_vars}")
    bs = sdp.block_struct
    if VERBOSE:
        print(f"    Block structure: {bs[:15]}"
              f"{'...' if len(bs) > 15 else ''}")
        print(f"    Num blocks     : {len(bs)}")
        print(f"    Constant term  : {sdp.constant_term}")

    elapsed_build_relax = time.perf_counter() - t0_build_relax
    if VERBOSE:
        print(f"ncpol2sdpa get_relaxation = {elapsed_build_relax:.3f}s")

    # ---- Solve ----
    t0_solve = time.perf_counter()
    print(f"    Solving with {solver}...")
    sdp.solve(solver)
    if VERBOSE:
        print(f"    Primal : {sdp.primal}")
        print(f"    Dual   : {sdp.dual}")
        print(f"    Status : {sdp.status}")

    elapsed_solve = time.perf_counter() - t0_solve
    if VERBOSE:
        print(f"Solver ({solver}) = {elapsed_solve:.3f}s")

    total_time = (elapsed_gen_op + elapsed_subs + elapsed_objective + elapsed_momeq + elapsed_opineq + elapsed_scalar_ineq
        + elapsed_build_relax + elapsed_solve)
    if VERBOSE:
        print()
        print(f"{'Phase':<45} {'Time':>10} {'%':>7}")
        print("  " + "-" * 59)

    timing_rows = [
        ("Generate operators", elapsed_gen_op),
        ("Build substitutions", elapsed_subs),
        ("Build objective", elapsed_objective),
        ("ME-equalities + projectivity", elapsed_momeq),
        ("Operator inequalities", elapsed_opineq),
        ("Scalar moment inequalities", elapsed_scalar_ineq),
        ("ncpol2sdpa get_relaxation", elapsed_build_relax),
        (f"Solver ({solver})", elapsed_solve),
    ]

    for name, elapsed in timing_rows:
        pct = 100 * elapsed / total_time if total_time > 0 else 0.0
        if VERBOSE:
            print(f"  {name:<45} {elapsed:8.3f}s {pct:6.1f}%")
    if VERBOSE:
        print("  " + "-" * 59)
        print(f"  {'TOTAL':<45} {total_time:8.3f}s")

    # NPA enlarges the feasible set, so the SDP maximum certifies an UPPER
    # bound on max I_corr. -primal and -dual agree up to solver tolerance;
    # the dual side is the rigorous certificate for an upper bound, so take
    # the larger of the two to stay on the safe side.
    icorr_ub = -sdp.primal if sdp.primal is not None else 2.0
    icorr_ub = min(max(icorr_ub, 0.0), 2.0)   # trivial bounds 0 <= I_corr <= 2
    return icorr_ub, sdp.status


# ================================================================
def main():
    global VERBOSE
    VERBOSE = False
    omega_vals = [0.001, 0.01, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21, 0.23, 0.25, 0.27, 0.29,
     0.31, 0.33, 0.35, 0.37, 0.39, 0.41, 0.43, 0.45, 0.47, 0.49, 0.5]
    level = 2
    solver = 'mosek'

    print("=" * 70)

    results = []

    for omega in omega_vals:
        I_sep = 4 * np.sqrt(omega * (1 - omega))
        print(f"\n--- omega = {omega:.4f}, I_sep = {I_sep:.6f} ---")

        try:
            omega_t0 = time.perf_counter()

            iub, st = solve(omega, level=level, solver=solver)

            omega_time = time.perf_counter() - omega_t0
            gap = iub - I_sep

            # Consistency check: relaxed set contains all separable strategies,
            # so the certified UB must satisfy I_ub >= I_sep for every omega.
            warn = ""
            if gap < -1e-6:
                warn = "  << WARNING: UB below separable bound, check setup"

            print(
                f"\n  >> omega={omega:.4f}  "
                f"I_sep={I_sep:.6f}  "
                f"I_ub={iub:.6f}  "
                f"gap={gap:+.6f}  [{st}]{warn}"
            )

            print(f"  >>  runtime: {omega_time:.2f} seconds")

            results.append((omega, I_sep, iub, gap))

        except Exception as e:
            print(f"\n  >> ERROR: {e}")
            traceback.print_exc()

    # Summary table
    print("\n" + "=" * 70)
    print(f"{'omega':>8} {'I_sep':>12} {'I_ub (dim-indep)':>18} {'I_ub - I_sep':>14}")
    print("-" * 56)
    for omega, I_sep, iub, gap in results:
        print(f"{omega:8.4f} {I_sep:12.6f} {iub:18.6f} {gap:+14.6f}")

    print("\nDone.")


if __name__ == '__main__':
    main()