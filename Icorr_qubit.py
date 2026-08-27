import numpy as np
from itertools import product as iproduct
from ncpol2sdpa import generate_operators, SdpRelaxation
from sympy.physics.quantum.dagger import Dagger
from sympy import expand
import traceback


def build_substitutions(P, T, A, B, C):
    subs = {}

    # Projectors
    subs[P**2] = P        # ground state projector

    # S subsytem algebra
    subs[T**2]          = 0      # T = |0><1|
    subs[Dagger(T)**2]  = 0
    subs[T * Dagger(T)] = P
    subs[Dagger(T) * T] = 1 - P
    subs[P * T]          = T
    subs[T * P]          = 0
    subs[P * Dagger(T)]  = 0
    subs[Dagger(T) * P]  = Dagger(T)

    # POVM projectivity on SM subsytem 
    subs[A**2]          = A - B * Dagger(B)
    subs[C**2]          = C - Dagger(B) * B
    subs[A * B]         = B - B * C
    subs[Dagger(B) * A] = Dagger(B) - C * Dagger(B)

    # S commutes with operators on M 
    for s_op in [P, T, Dagger(T)]:
        for m_op in [A, B, Dagger(B), C]:
            subs[m_op * s_op] = s_op * m_op

    return subs


def generate_me_equalities(me_ops_0, me_ops_1, max_degree):

    # tr_S[rho^0] = tr_S[rho^1] at different degrees.

    equalities = []
    n = len(me_ops_0)

    for deg in range(1, max_degree + 1):
        for indices in iproduct(range(n), repeat=deg):
            m0 = me_ops_0[indices[0]]
            m1 = me_ops_1[indices[0]]
            for idx in indices[1:]:
                m0 = m0 * me_ops_0[idx]
                m1 = m1 * me_ops_1[idx]
            eq = expand(m0 - m1)
            if eq != 0:
                equalities.append(eq)

    return equalities


def ent(omega, level=2, verbose=False):

    # Generate operators for x = 0 and x = 1

    P0 = generate_operators('P0', 1, hermitian=True)[0]       #|0><0|
    T0 = generate_operators('T0', 1, hermitian=False)[0]      #|0><1|
    A0 = generate_operators('A0', 1, hermitian=True)[0]       #\Pi_M[0,0]
    B0 = generate_operators('B0', 1, hermitian=False)[0]      #\Pi_M[0,1]
    C0 = generate_operators('C0', 1, hermitian=True)[0]       #\Pi_M[1,1]

    P1 = generate_operators('P1', 1, hermitian=True)[0]
    T1 = generate_operators('T1', 1, hermitian=False)[0]
    A1 = generate_operators('A1', 1, hermitian=True)[0]
    B1 = generate_operators('B1', 1, hermitian=False)[0]
    C1 = generate_operators('C1', 1, hermitian=True)[0]

    # Substitutions

    subs = {}
    subs.update(build_substitutions(P0, T0, A0, B0, C0))
    subs.update(build_substitutions(P1, T1, A1, B1, C1))

    # Constructing N = \Pi^0_SM
    N0 = expand(P0*A0 + T0*B0 + Dagger(T0)*Dagger(B0) + C0 - P0*C0)
    N1 = expand(P1*A1 + T1*B1 + Dagger(T1)*Dagger(B1) + C1 - P1*C1)

    # Objective: max I_corr = E0 - E1 = 2<N>_0 - 2<N>_1
    # (maximizing E0 - E1 suffices for |E0 - E1| by relabelling x).
    # ncpol2sdpa minimizes, so we minimize the negative.

    objective = expand(-(2*N0 - 2*N1))

    # Constraints

    moment_equalities = []
    moment_inequalities = []

    # ME-equality: tr_S[rho^0] = tr_S[rho^1] 

    me_ops_0 = [A0, B0, Dagger(B0), C0]
    me_ops_1 = [A1, B1, Dagger(B1), C1]
    me_equalities = generate_me_equalities(me_ops_0, me_ops_1, 2 * level)
    moment_equalities.extend(me_equalities)

    # Energy constraint
    moment_inequalities.append(P0 - (1 - omega))
    moment_inequalities.append(P1 - (1 - omega))

    # Projector (subsystem S) bounds
    moment_inequalities.append(P0)
    moment_inequalities.append(1 - P0)
    moment_inequalities.append(P1)
    moment_inequalities.append(1 - P1)

    # \Pi_M[s1,s2] bounds
    for op in [A0, C0, A1, C1]:
        moment_inequalities.append(op)
        moment_inequalities.append(1 - op)

    # \Pi^0_SM bounds
    for Nx in [N0, N1]:
        moment_inequalities.append(expand(Nx))
        moment_inequalities.append(expand(1 - Nx))

    extras = None
    if level == 1:
        extras_block0 = [
            P0*A0, P0*B0, P0*Dagger(B0), P0*C0,   # <0| sector
            T0*A0, T0*B0, T0*Dagger(B0), T0*C0,   # <1| sector
        ]
        extras_block1 = [
            P1*A1, P1*B1, P1*Dagger(B1), P1*C1,   # <0| sector
            T1*A1, T1*B1, T1*Dagger(B1), T1*C1,   # <1| sector
        ]
        extras = [extras_block0, extras_block1]

    # Building SDP and solving

    ops_block0 = [P0, T0, A0, B0, C0]
    ops_block1 = [P1, T1, A1, B1, C1]

    sdp = SdpRelaxation(
        [ops_block0, ops_block1],
        verbose=2 if verbose else 0
    )

    kwargs = dict(
        objective=objective,
        substitutions=subs,
        momentequalities=moment_equalities,
        momentinequalities=moment_inequalities,
    )
    if extras:
        kwargs['extramonomials'] = extras

    sdp.get_relaxation(level, **kwargs)

    if verbose:
        print(f"SDP variables  : {sdp.n_vars}")
        print(f"Block structure: {sdp.block_struct}")
        print(f"Constant term  : {sdp.constant_term}")

    sdp.solve('mosek')

    if verbose:
        print(f"Primal : {sdp.primal}")
        print(f"Dual   : {sdp.dual}")
        print(f"Status : {sdp.status}")

    icorr_ub = -sdp.primal if sdp.primal is not None else 2.0
    icorr_ub = min(max(icorr_ub, 0.0), 2.0)   # trivial bounds 0 <= I_corr <= 2
    return icorr_ub, sdp.status


## main function

omega_vals = [0.001, 0.01, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21, 0.23, 0.25, 0.27, 0.29,
     0.31, 0.33, 0.35, 0.37, 0.39, 0.41, 0.43, 0.45, 0.47, 0.49, 0.5]
level = 2

print(f"  NPA level = {level}   (qubit source: dim(H_S) = 2, dim(H_M) unbounded)")
print(f"{'omega':>8s}  {'I_sep':>10s}  {'I_ub (d=2)':>12s}  {'I_ub - I_sep':>14s}   {'status':>10s}")
print("-" * 70)

results = []
for omega in omega_vals:
    I_sep = 4 * np.sqrt(omega * (1 - omega))  # bound without shared entanglement

    try:
        iub, st = ent(omega, level, verbose=False)
        gap = iub - I_sep

        # Consistency check: relaxed set contains all separable strategies,
        # so the certified UB must satisfy I_ub >= I_sep for every omega.
        warn = ""
        if gap < -1e-6:
            warn = "  << WARNING: UB below separable bound, check setup"

        print(f"{omega:8.4f}  {I_sep:10.6f}  {iub:12.6f}  {gap:+14.6f}    {st}{warn}")
        results.append((omega, I_sep, iub, gap))

    except Exception as e:
        print(f"{omega:8.4f}  ERROR: {e}")
        traceback.print_exc()