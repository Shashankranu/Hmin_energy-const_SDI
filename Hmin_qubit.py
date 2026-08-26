import numpy as np
from itertools import product as iproduct
from ncpol2sdpa import generate_operators, SdpRelaxation
from sympy.physics.quantum.dagger import Dagger
from sympy import expand
import traceback


def build_substitutions(P, T, A, B, C, Z):
    subs = {}

    # Projectors
    subs[P**2] = P        # ground state projector
    subs[Z**2] = Z        # Eve's projector 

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

    # S commutes with operators on M, E
    for s_op in [P, T, Dagger(T)]:
        for me_op in [A, B, Dagger(B), C, Z]:
            subs[me_op * s_op] = s_op * me_op

    # Eve's operators commute with operators on subsystem M
    for m_op in [A, B, Dagger(B), C]:
        subs[Z * m_op] = m_op * Z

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


def ent(omega, I_exp, level=2, verbose=False):
    
    # Generate operatos for x = 0 and x=1
    
    P0 = generate_operators('P0', 1, hermitian=True)[0]       #|0><0|
    T0 = generate_operators('T0', 1, hermitian=False)[0]      #|0>|<1|
    A0 = generate_operators('A0', 1, hermitian=True)[0]       #\Pi_M[0,0]
    B0 = generate_operators('B0', 1, hermitian=False)[0]      #\Pi_M[0,1]
    C0 = generate_operators('C0', 1, hermitian=True)[0]       #\Pi_M[1,1]
    Z0 = generate_operators('Z0', 1, hermitian=True)[0]       #Eve's operator


    P1 = generate_operators('P1', 1, hermitian=True)[0]
    T1 = generate_operators('T1', 1, hermitian=False)[0]
    A1 = generate_operators('A1', 1, hermitian=True)[0]
    B1 = generate_operators('B1', 1, hermitian=False)[0]
    C1 = generate_operators('C1', 1, hermitian=True)[0]
    Z1 = generate_operators('Z1', 1, hermitian=True)[0]

    # Substitutions
    
    subs = {}
    subs.update(build_substitutions(P0, T0, A0, B0, C0, Z0))
    subs.update(build_substitutions(P1, T1, A1, B1, C1, Z1))

    # Constructing N = \Pi^0_SM 
    N0 = expand(P0*A0 + T0*B0 + Dagger(T0)*Dagger(B0) + C0 - P0*C0)
    N1 = expand(P1*A1 + T1*B1 + Dagger(T1)*Dagger(B1) + C1 - P1*C1)

    #Objective: min -P_guess
    
    objective = expand(-(1 - N0 - Z0 + 2*N0*Z0))

    # Constraints
    
    moment_equalities = []
    moment_inequalities = []

    # ME-equality: tr_S[rho^0] = tr_S[rho^1]
    
    me_ops_0 = [A0, B0, Dagger(B0), C0, Z0]
    me_ops_1 = [A1, B1, Dagger(B1), C1, Z1]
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

    # Eve's projectors bounds
    moment_inequalities.append(Z0)
    moment_inequalities.append(1 - Z0)
    moment_inequalities.append(Z1)
    moment_inequalities.append(1 - Z1)

    # \Pi_M[s1,s2] bounds
    for op in [A0, C0, A1, C1]:
        moment_inequalities.append(op)
        moment_inequalities.append(1 - op)

    # \Pi^0_SM bounds
    for Nx in [N0, N1]:
        moment_inequalities.append(expand(Nx))
        moment_inequalities.append(expand(1 - Nx))

    # Correlator constraint
    moment_inequalities.append(expand(2*N0 - 2*N1 - I_exp))

    # Extra monomials for level 1 (not needed for level 2)
    extras = None
    if level == 1:
        extras_block0 = [
            P0*A0, P0*B0, P0*Dagger(B0), P0*C0, P0*Z0,   # ⟨0| sector
            T0*A0, T0*B0, T0*Dagger(B0), T0*C0, T0*Z0,   # ⟨1| sector
            A0*Z0, B0*Z0, Dagger(B0)*Z0, C0*Z0,           # M-E cross
        ]
        extras_block1 = [
            P1*A1, P1*B1, P1*Dagger(B1), P1*C1, P1*Z1,   # ⟨0| sector
            T1*A1, T1*B1, T1*Dagger(B1), T1*C1, T1*Z1,   # ⟨1| sector
            A1*Z1, B1*Z1, Dagger(B1)*Z1, C1*Z1,           # M-E cross
        ]
        extras = [extras_block0, extras_block1]

    # Building SDP and solving

    ops_block0 = [P0, T0, A0, B0, C0, Z0]
    ops_block1 = [P1, T1, A1, B1, C1, Z1]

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

    p_guess = -sdp.primal
    p_guess = min(max(p_guess, 0.5), 1.0)
    h_min   = -np.log2(p_guess) if p_guess > 0 else float('inf')

    return p_guess, h_min, sdp.status

## main function 

omega_vals = [0.001, 0.010, 0.020, 0.030, 0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100, 0.110, 0.120, 0.130, 0.140, 
              0.150, 0.160, 0.170, 0.180, 0.190, 0.200, 0.210, 0.220, 0.230, 0.240, 0.250, 0.260, 0.270]
level = 2

print(f"  NPA level = {level}")
print(f"{'omega':>8s}  {'I_exp':>8s}  {'P_guess':>10s}  {'H_min':>10s}   {'status':>10s}")
print("-" * 65)

results = []
for omega in omega_vals:
    I_exp = 4 * np.sqrt(omega * (1 - omega))  # upper bound for classically correlated boxes
    pg, hm, st = ent(omega, I_exp, level, verbose=False)
    print(f"{omega:8.4f}  {I_exp:8.4f}  {pg:10.6f}  {hm:10.6f}    {st}")
