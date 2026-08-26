import numpy as np
import sys
import time
import traceback
from itertools import product as iproduct
from ncpol2sdpa import generate_operators, SdpRelaxation
from sympy.physics.quantum.dagger import Dagger
from sympy import expand


def build_substitutions_dim3(P0, P1, T01, T02, T12, A00, A11, A22, B01, B02, B12, Z):
    subs = {}

    #Projectors
    subs[P0**2] = P0     # ground state projector |0><0|
    subs[P1**2] = P1     # excited state projector |0><0|
    subs[P0 * P1] = 0
    subs[P1 * P0] = 0    
    subs[Z**2]  = Z       # Eve's projector

    # S subsytem algebra
    for Top in [T01, T02, T12]:
        subs[Top**2] = 0
        subs[Dagger(Top)**2] = 0

    subs[T01 * Dagger(T01)] = P0
    subs[Dagger(T01) * T01] = P1
    subs[T02 * Dagger(T02)] = P0
    subs[Dagger(T02) * T02] = 1 - P0 - P1
    subs[T12 * Dagger(T12)] = P1
    subs[Dagger(T12) * T12] = 1 - P0 - P1

    subs[T01 * T12]                     = T02
    subs[Dagger(T12) * Dagger(T01)]     = Dagger(T02)
    subs[Dagger(T01) * T02]             = T12
    subs[Dagger(T02) * T01]             = Dagger(T12)
    subs[T02 * Dagger(T12)]             = T01
    subs[T12 * Dagger(T02)]             = Dagger(T01)

    for op1, op2 in [
        (T01, T02), (T02, T01), (T12, T01),
        (T02, T12), (T12, T02),
        (T01, Dagger(T02)), (T01, Dagger(T12)),
        (T02, Dagger(T01)), (T12, Dagger(T01)),
        (Dagger(T01), T12), (Dagger(T02), T12),
        (Dagger(T12), T01), (Dagger(T12), T02),
        (Dagger(T01), Dagger(T02)), (Dagger(T02), Dagger(T01)),
        (Dagger(T01), Dagger(T12)), (Dagger(T12), Dagger(T02)),
        (Dagger(T02), Dagger(T12)),
    ]:
        subs[op1 * op2] = 0

    subs[P0 * T01] = T01;             subs[T01 * P0] = 0
    subs[P0 * Dagger(T01)] = 0;       subs[Dagger(T01) * P0] = Dagger(T01)
    subs[P0 * T02] = T02;             subs[T02 * P0] = 0
    subs[P0 * Dagger(T02)] = 0;       subs[Dagger(T02) * P0] = Dagger(T02)
    subs[P0 * T12] = 0;               subs[T12 * P0] = 0
    subs[P0 * Dagger(T12)] = 0;       subs[Dagger(T12) * P0] = 0
    subs[P1 * T01] = 0;               subs[T01 * P1] = T01
    subs[P1 * Dagger(T01)] = Dagger(T01);  subs[Dagger(T01) * P1] = 0
    subs[P1 * T02] = 0;               subs[T02 * P1] = 0
    subs[P1 * Dagger(T02)] = 0;       subs[Dagger(T02) * P1] = 0
    subs[P1 * T12] = T12;             subs[T12 * P1] = 0
    subs[P1 * Dagger(T12)] = 0;       subs[Dagger(T12) * P1] = Dagger(T12)

    # POVM projectivity on SM subsytem
    subs[A00**2] = A00 - B01 * Dagger(B01) - B02 * Dagger(B02)
    subs[A11**2] = A11 - Dagger(B01) * B01 - B12 * Dagger(B12)
    subs[A22**2] = A22 - Dagger(B02) * B02 - Dagger(B12) * B12

    subs[A00 * B01] = B01 - B01 * A11 - B02 * Dagger(B12)
    subs[Dagger(B01) * A00] = Dagger(B01) - A11 * Dagger(B01) - B12 * Dagger(B02)
    subs[A00 * B02] = B02 - B01 * B12 - B02 * A22
    subs[Dagger(B02) * A00] = Dagger(B02) - Dagger(B12) * Dagger(B01) - A22 * Dagger(B02)
    subs[A11 * B12] = B12 - Dagger(B01) * B02 - B12 * A22
    subs[Dagger(B12) * A11] = Dagger(B12) - Dagger(B02) * B01 - A22 * Dagger(B12)

    # S commutes with operators on M, E
    all_s = [P0, P1, T01, Dagger(T01), T02, Dagger(T02), T12, Dagger(T12)]
    all_me = [A00, A11, A22, B01, Dagger(B01), B02, Dagger(B02),
              B12, Dagger(B12), Z]
    for s_op in all_s:
        for me_op in all_me:
            subs[me_op * s_op] = s_op * me_op

    # Eve's operators commute with operators on subsystem M
    all_m = [A00, A11, A22, B01, Dagger(B01), B02, Dagger(B02),
             B12, Dagger(B12)]
    for m_op in all_m:
        subs[Z * m_op] = m_op * Z

    return subs


# Adjoint of operator word: reverse order, adjoint each index.
def _adjoint_word(word, adj_map):
    return tuple(adj_map[i] for i in reversed(word))


def _has_reducible_pair(word, reducible_pairs):
    # True if any consecutive index-pair matches a substitution rule.
    for k in range(len(word) - 1):
        if (word[k], word[k + 1]) in reducible_pairs:
            return True
    return False


# Multiply indexed operators into a sympy expression.
def _make_product(word, ops):
    result = ops[word[0]]
    for idx in word[1:]:
        result = result * ops[idx]
    return result


def generate_efficient_me_equalities(m_ops_0, m_ops_1, Z0, Z1, max_degree, reducible_pairs, adj_map, verbose=True):
    """
    Generate non-redundant ME-equalities 
    Canonical form: every ME-monomial is  (M-word) · Z^ε,  ε ∈ {0,1}.
    For each canonical word w, imposes ⟨w⟩_a = ⟨w⟩_b, skipping:
      - words with a reducible adjacent M-pair 
      - words whose adjoint w† is lexicographically earlier (redundant via moment-matrix Hermiticity)
    """
    equalities = []
    n_m = len(m_ops_0)
    n_me = n_m + 1

    naive = 0
    kept_zcanon = 0
    kept_reducible = 0
    kept_conjugate = 0
    kept_final = 0

    for deg in range(1, max_degree + 1):
        naive_deg = n_me ** deg
        naive += naive_deg
        deg_kept = 0

        # Family A: pure M-words of length deg
        for word in iproduct(range(n_m), repeat=deg):
            kept_zcanon += 1

            if _has_reducible_pair(word, reducible_pairs):
                continue
            kept_reducible += 1

            adj = _adjoint_word(word, adj_map)
            if word > adj:
                continue
            kept_conjugate += 1

            m0 = _make_product(word, m_ops_0)
            m1 = _make_product(word, m_ops_1)
            eq = expand(m0 - m1)
            if eq != 0:
                equalities.append(eq)
                kept_final += 1
                deg_kept += 1

        # Family B: M-words of length (deg-1) · Z 
        if deg == 1:
            kept_zcanon += 1
            kept_reducible += 1
            kept_conjugate += 1
            eq = expand(Z0 - Z1)
            if eq != 0:
                equalities.append(eq)
                kept_final += 1
                deg_kept += 1
        else:
            for word in iproduct(range(n_m), repeat=deg - 1):
                kept_zcanon += 1

                if _has_reducible_pair(word, reducible_pairs):
                    continue
                kept_reducible += 1

                adj = _adjoint_word(word, adj_map)
                if word > adj:
                    continue
                kept_conjugate += 1

                m0 = _make_product(word, m_ops_0) * Z0
                m1 = _make_product(word, m_ops_1) * Z1
                eq = expand(m0 - m1)
                if eq != 0:
                    equalities.append(eq)
                    kept_final += 1
                    deg_kept += 1

    return equalities


# ================================================================
# Main solver
# ================================================================
def ent(omega, I_exp, level=2, me_degree=None):
    if me_degree is None:
        #me_degree = min(2 * level, 3)   # cap at 3 to lower compute time
        me_degree = 2 * level

    # Generate operatos for x = 0 and x=1
    P0_a  = generate_operators('P0a',  1, hermitian=True)[0]
    P1_a  = generate_operators('P1a',  1, hermitian=True)[0]
    T01_a = generate_operators('T01a', 1, hermitian=False)[0]
    T02_a = generate_operators('T02a', 1, hermitian=False)[0]
    T12_a = generate_operators('T12a', 1, hermitian=False)[0]
    A00_a = generate_operators('A00a', 1, hermitian=True)[0]
    A11_a = generate_operators('A11a', 1, hermitian=True)[0]
    A22_a = generate_operators('A22a', 1, hermitian=True)[0]
    B01_a = generate_operators('B01a', 1, hermitian=False)[0]
    B02_a = generate_operators('B02a', 1, hermitian=False)[0]
    B12_a = generate_operators('B12a', 1, hermitian=False)[0]
    Z_a   = generate_operators('Za',   1, hermitian=True)[0]

    P0_b  = generate_operators('P0b',  1, hermitian=True)[0]
    P1_b  = generate_operators('P1b',  1, hermitian=True)[0]
    T01_b = generate_operators('T01b', 1, hermitian=False)[0]
    T02_b = generate_operators('T02b', 1, hermitian=False)[0]
    T12_b = generate_operators('T12b', 1, hermitian=False)[0]
    A00_b = generate_operators('A00b', 1, hermitian=True)[0]
    A11_b = generate_operators('A11b', 1, hermitian=True)[0]
    A22_b = generate_operators('A22b', 1, hermitian=True)[0]
    B01_b = generate_operators('B01b', 1, hermitian=False)[0]
    B02_b = generate_operators('B02b', 1, hermitian=False)[0]
    B12_b = generate_operators('B12b', 1, hermitian=False)[0]
    Z_b   = generate_operators('Zb',   1, hermitian=True)[0]

    # Substitutions 
    subs = {}
    subs.update(build_substitutions_dim3(P0_a, P1_a, T01_a, T02_a, T12_a, A00_a, A11_a, A22_a, B01_a, B02_a, B12_a, Z_a))
    subs.update(build_substitutions_dim3(P0_b, P1_b, T01_b, T02_b, T12_b, A00_b, A11_b, A22_b, B01_b, B02_b, B12_b, Z_b))

    # Objective: min -P_guess
    N_a = expand(P0_a * A00_a + T01_a * B01_a + T02_a * B02_a + Dagger(T01_a) * Dagger(B01_a) + P1_a * A11_a + T12_a * B12_a
        + Dagger(T02_a) * Dagger(B02_a) + Dagger(T12_a) * Dagger(B12_a) + A22_a - P0_a * A22_a - P1_a * A22_a)
    N_b = expand(P0_b * A00_b + T01_b * B01_b + T02_b * B02_b + Dagger(T01_b) * Dagger(B01_b) + P1_b * A11_b + T12_b * B12_b
        + Dagger(T02_b) * Dagger(B02_b) + Dagger(T12_b) * Dagger(B12_b) + A22_b - P0_b * A22_b - P1_b * A22_b)
    objective = expand(-(1 - N_a - Z_a + 2 * N_a * Z_a))

    # ME-equalities (optimized) 
    # M-operators (no Z), indexed 0..8:
    #   0=A00, 1=A11, 2=A22, 3=B01, 4=B01†, 5=B02, 6=B02†, 7=B12, 8=B12†
    m_ops_a = [A00_a, A11_a, A22_a,
               B01_a, Dagger(B01_a), B02_a, Dagger(B02_a),
               B12_a, Dagger(B12_a)]
    m_ops_b = [A00_b, A11_b, A22_b,
               B01_b, Dagger(B01_b), B02_b, Dagger(B02_b),
               B12_b, Dagger(B12_b)]

    # Adjoint map: Aii†=Aii, Bij†=Bij†, (Bij†)†=Bij
    adj_map = {
        0: 0,    # A00† = A00
        1: 1,    # A11† = A11
        2: 2,    # A22† = A22
        3: 4,    # B01† = B01†
        4: 3,    # (B01†)† = B01
        5: 6,    # B02† = B02†
        6: 5,    # (B02†)† = B02
        7: 8,    # B12† = B12†
        8: 7,    # (B12†)† = B12
    }

    # Reducible adjacent pairs from POVM-projectivity substitutions:
    #   A00·A00, A11·A11, A22·A22    (diagonal squared)
    #   A00·B01, B01†·A00            (A00 row/col)
    #   A00·B02, B02†·A00            (A00 row/col)
    #   A11·B12, B12†·A11            (A11 row/col)
    reducible_pairs = {
        (0, 0), (1, 1), (2, 2),      # Aii² rules
        (0, 3), (4, 0),              # A00·B01, B01†·A00
        (0, 5), (6, 0),              # A00·B02, B02†·A00
        (1, 7), (8, 1),              # A11·B12, B12†·A11
    }

    me_equalities = generate_efficient_me_equalities(m_ops_a, m_ops_b, Z_a, Z_b, me_degree, reducible_pairs, adj_map, verbose=True)
    moment_equalities = list(me_equalities)
    

    # Moment inequalities 
    moment_inequalities = []

    # Energy constraint
    moment_inequalities.append(P0_a - (1 - omega))
    moment_inequalities.append(P0_b - (1 - omega))

    # Projector (subsystem S) bounds  (P0 >= 0 is implied by the energy constraint, so not repeated here)
    moment_inequalities.append(P1_a)
    moment_inequalities.append(1 - P0_a - P1_a)      # P2 = 1-P0-P1 ≥ 0
    moment_inequalities.append(P1_b)
    moment_inequalities.append(1 - P0_b - P1_b)

    # Eve's projectors bounds
    moment_inequalities.append(Z_a)
    moment_inequalities.append(1 - Z_a)
    moment_inequalities.append(Z_b)
    moment_inequalities.append(1 - Z_b)

    # \Pi_M[s1,s2] bounds
    for op in [A00_a, A11_a, A22_a, A00_b, A11_b, A22_b]:
        moment_inequalities.append(op)
        moment_inequalities.append(1 - op)

    # N bounds
    for Nx in [N_a, N_b]:
        moment_inequalities.append(expand(Nx))
        moment_inequalities.append(expand(1 - Nx))

    # \Pi^0_SM bounds
    moment_inequalities.append(expand(2 * N_a - 2 * N_b - I_exp))

    # Building SDP and solving
    ops_a = [P0_a, P1_a, T01_a, T02_a, T12_a,
             A00_a, A11_a, A22_a, B01_a, B02_a, B12_a, Z_a]
    ops_b = [P0_b, P1_b, T01_b, T02_b, T12_b,
             A00_b, A11_b, A22_b, B01_b, B02_b, B12_b, Z_b]

    sdp = SdpRelaxation([ops_a, ops_b], verbose=0)

    kwargs = dict(
        objective=objective,
        substitutions=subs,
        momentequalities=moment_equalities,
        momentinequalities=moment_inequalities,
    )
    
    sdp.get_relaxation(level, **kwargs)
    sdp.solve(solver="mosek")
    
    p_guess = -float(sdp.primal)
    p_guess = np.clip(p_guess, 0.5, 1.0)
    h_min = -np.log2(p_guess)
    
    return p_guess, h_min, sdp.status



# Main

omega_vals = [0.001, 0.01, 0.02, 0.03, 0.04, 0.06,0.07,0.08,0.09,0.11,0.12,0.13,0.14,0.16,0.17,0.18,0.19,0.21,0.22,0.23,0.24,0.26,0.27]
#omega_vals = [0.05, 0.1]
level = 2             # change to 2 for full level-2
me_degree = None      # None = auto (min(2*level, 3))

print("=" * 70)
print()

print(f"{'omega':>8s}  {'I_exp':>8s}  {'P_guess':>10s}  "
      f"{'H_min':>10s}  {'status':>10s}")
print("-" * 60)

for omega in omega_vals:
    I_exp = 4 * np.sqrt(omega * (1 - omega))
    pg, hm, st = ent(omega, I_exp, level=level, me_degree=me_degree)
    print(f"\n  >> omega={omega:.4f} {I_exp:8.4f} P_guess={pg:.6f}  H_min={hm:.6f}  [{st}]")