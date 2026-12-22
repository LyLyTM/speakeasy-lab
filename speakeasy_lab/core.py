"""Exact small-system simulation of Speakeasy-style auditing in peer prediction.

Reconstruction (only the abstract of arXiv:2612.31719 was readable; the
full-text link on the abstract page was misdirected): a binary (or ternary)
state theta, an agent's private signal X with accuracy a, a peer signal Y,
a cheap signal C with accuracy b (e.g. an LLM output) that the agent may
copy for free, and the principal's own audit sample C' of the cheap signal.
The base peer-prediction rule pays 1 when the agent's report matches the
peer's report.  The audit subtracts lambda * 1[report == C'] (or a general
penalty matrix w[report][sample]).  Everything is exact Fraction arithmetic.
"""

from fractions import Fraction
from itertools import combinations, product
from math import comb

F = Fraction


# --------------------------------------------------------------------------
# Binary model, closed forms
# --------------------------------------------------------------------------

def agree(p, q):
    """P(U == V) for conditionally independent binary signals of accuracies
    p, q about a uniform state."""
    return p * q + (1 - p) * (1 - q)


def base_margin(a, b):
    """Ex-ante payoff(truth) - payoff(copy cheap) under the base rule,
    peer truthful.  Equals (2a-1)(a-b)."""
    return agree(a, a) - agree(b, a)


def audit_margin(a, b, lam, b_audit=None, rho=F(0)):
    """Ex-ante truth-minus-copy margin with audit penalty lam*1[report==C'].

    b_audit: accuracy of the principal's sample (default: same b).
    rho: probability the principal's sample is the *same realization* C
    (deterministic LLM, same prompt); otherwise independent given theta.
    """
    if b_audit is None:
        b_audit = b
    pen_copy = rho + (1 - rho) * agree(b, b_audit)
    pen_truth = rho * (1 - (a * (1 - b) + (1 - a) * b)) + (1 - rho) * agree(a, b_audit)
    return base_margin(a, b) + lam * (pen_copy - pen_truth)


def lambda_star(a, b, b_audit=None, rho=F(0)):
    """Audit strength where the ex-ante margin crosses zero (None if the
    margin does not depend on lambda)."""
    m0 = audit_margin(a, b, F(0), b_audit, rho)
    m1 = audit_margin(a, b, F(1), b_audit, rho)
    if m1 == m0:
        return None
    return -m0 / (m1 - m0)


def payment_truth(a, b, lam, b_audit=None):
    """Expected payment to a truthful agent (peer truthful)."""
    if b_audit is None:
        b_audit = b
    return agree(a, a) - lam * agree(a, b_audit)


def payment_copy(a, b, lam, b_audit=None):
    if b_audit is None:
        b_audit = b
    return agree(b, a) - lam * agree(b, b_audit)


# --------------------------------------------------------------------------
# General joint distribution and interim (per-cell) analysis
# --------------------------------------------------------------------------

def joint_binary(a, b, b_audit=None, prior=F(1, 2), rho=F(0)):
    """Joint distribution over (theta, x, y, c, c') as dict -> Fraction."""
    if b_audit is None:
        b_audit = b
    dist = {}
    for theta in (0, 1):
        pt = prior if theta == 1 else 1 - prior
        for x, y, c in product((0, 1), repeat=3):
            p = pt
            p *= a if x == theta else 1 - a
            p *= a if y == theta else 1 - a
            p *= b if c == theta else 1 - b
            if p == 0:
                continue
            for cp in (0, 1):
                q = rho * (F(1) if cp == c else F(0)) + (1 - rho) * (
                    b_audit if cp == theta else 1 - b_audit)
                if q:
                    dist[(theta, x, y, c, cp)] = dist.get((theta, x, y, c, cp), F(0)) + p * q
    return dist


def cell_margins(dist, penalty):
    """Interim margins: for each information cell (x, c) with positive
    probability and each deviation report r != x, return
    E[payoff(report x) - payoff(report r) | x, c] where payoff is
    1[report == y] - penalty[report][c'] and the peer reports y truthfully.
    Returns dict (x, c, r) -> Fraction."""
    cells = {}
    for (theta, x, y, c, cp), p in dist.items():
        cells.setdefault((x, c), []).append((y, cp, p))
    out = {}
    for (x, c), rows in cells.items():
        total = sum(p for _, _, p in rows)
        if total == 0:
            continue
        for r in (0, 1):
            if r == x:
                continue
            val = F(0)
            for y, cp, p in rows:
                val += p * ((F(1) if y == x else F(0)) - penalty[x][cp]
                            - (F(1) if y == r else F(0)) + penalty[r][cp])
            out[(x, c, r)] = val / total
    return out


def match_penalty(lam):
    return [[lam, F(0)], [F(0), lam]]


def min_cell_margin(dist, penalty):
    return min(cell_margins(dist, penalty).values())


def strategy_payoff(dist, strategy, penalty):
    """Ex-ante payoff of a deterministic strategy (x, c) -> report,
    peer truthful."""
    total = F(0)
    for (theta, x, y, c, cp), p in dist.items():
        r = strategy[(x, c)]
        total += p * ((F(1) if r == y else F(0)) - penalty[r][cp])
    return total


def best_response_payoff(dist, penalty):
    """Payoff of the cell-wise best deterministic deviation (peer truthful),
    and the set of optimal reports per cell."""
    cells = {}
    for (theta, x, y, c, cp), p in dist.items():
        cells.setdefault((x, c), []).append((y, cp, p))
    total = F(0)
    optimal = {}
    for (x, c), rows in cells.items():
        vals = {}
        for r in (0, 1):
            vals[r] = sum(p * ((F(1) if r == y else F(0)) - penalty[r][cp])
                          for y, cp, p in rows)
        best = max(vals.values())
        total += best
        optimal[(x, c)] = tuple(r for r in (0, 1) if vals[r] == best)
    return total, optimal


# --------------------------------------------------------------------------
# Exact LP by vertex enumeration (small dimension)
# --------------------------------------------------------------------------

def solve_linear(rows, rhs):
    """Solve a square Fraction system; return None if singular."""
    n = len(rhs)
    aug = [list(rows[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [v - factor * w for v, w in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def lp_min(c, constraints):
    """Minimise c.x subject to constraints [(coeffs, rhs)] meaning
    coeffs.x >= rhs, by enumerating vertices.  Exact.  Returns
    (value, x) or (None, None) if infeasible.  Assumes bounded."""
    n = len(c)
    best = None
    for active in combinations(range(len(constraints)), n):
        rows = [constraints[i][0] for i in active]
        rhs = [constraints[i][1] for i in active]
        x = solve_linear(rows, rhs)
        if x is None:
            continue
        if all(sum(co * xi for co, xi in zip(coeffs, x)) >= r
               for coeffs, r in constraints):
            val = sum(ci * xi for ci, xi in zip(c, x))
            if best is None or val < best[0]:
                best = (val, x)
    return best if best is not None else (None, None)


def audit_lp(a, b, delta, prior=F(1, 2), b_audit=None):
    """Optimal audit penalty matrix w[report][sample] in [0,1]^4 minimising
    the expected penalty paid by a truthful agent, subject to every interim
    cell margin being >= delta.  Returns (expected_penalty, w) exact."""
    dist = joint_binary(a, b, b_audit=b_audit, prior=prior)
    # variables w00, w01, w10, w11 ; margin(x,c,r) linear in w
    cells = {}
    for (theta, x, y, c, cp), p in dist.items():
        cells.setdefault((x, c), []).append((y, cp, p))
    constraints = []
    for (x, c), rows in cells.items():
        total = sum(p for _, _, p in rows)
        if total == 0:
            continue
        for r in (0, 1):
            if r == x:
                continue
            coeffs = [F(0)] * 4
            const = F(0)
            for y, cp, p in rows:
                const += p * ((F(1) if y == x else F(0)) - (F(1) if y == r else F(0)))
                coeffs[2 * x + cp] -= p
                coeffs[2 * r + cp] += p
            # (const + coeffs.w) / total >= delta
            constraints.append(([co / total for co in coeffs],
                                delta - const / total))
    for i in range(4):
        lo = [F(0)] * 4
        lo[i] = F(1)
        constraints.append((lo, F(0)))          # w_i >= 0
        hi = [F(0)] * 4
        hi[i] = F(-1)
        constraints.append((hi, F(-1)))         # w_i <= 1
    # objective: expected penalty under truth
    obj = [F(0)] * 4
    for (theta, x, y, c, cp), p in dist.items():
        obj[2 * x + cp] += p
    val, x = lp_min(obj, constraints)
    if val is None:
        return None, None
    return val, [[x[0], x[1]], [x[2], x[3]]]


# --------------------------------------------------------------------------
# Two-agent game: strategies {truth, copy}, equilibrium analysis
# --------------------------------------------------------------------------

def payoff_matrix(a, b, lam, same_cheap=False):
    """2x2 payoff (row agent) for strategies [truth, copy].
    same_cheap: both agents copying use the identical realization C
    (same LLM, same prompt), so copy-vs-copy agrees with probability 1."""
    tt = agree(a, a) - lam * agree(a, b)
    tc = agree(a, b) - lam * agree(a, b)          # row truth, peer copies
    ct = agree(b, a) - lam * agree(b, b)          # row copies, peer truth
    cc_agree = F(1) if same_cheap else agree(b, b)
    cc = cc_agree - lam * agree(b, b)
    return [[tt, tc], [ct, cc]]


def pure_equilibria(matrix):
    eq = []
    for i in range(2):
        for j in range(2):
            if matrix[i][j] >= matrix[1 - i][j] and matrix[j][i] >= matrix[1 - j][i]:
                eq.append((i, j))
    return eq


def mixed_equilibrium(matrix):
    """Symmetric mixed equilibrium: population share q playing truth where
    truth and copy pay equally against the mix.  None if outside [0,1]."""
    # u_T(q) - u_C(q) = q*(tt-ct) + (1-q)*(tc-cc)
    d1 = matrix[0][0] - matrix[1][0]
    d0 = matrix[0][1] - matrix[1][1]
    if d1 == d0:
        return None
    q = -d0 / (d1 - d0)
    return q if 0 <= q <= 1 else None


# --------------------------------------------------------------------------
# Multiple cheap signals
# --------------------------------------------------------------------------

def multi_cheap_margins(a, bs, lams):
    """Agent observes X and cheap signals C_1..C_k (accuracies bs), peer
    truthful, principal samples each C_i' and penalises
    sum_i lams[i] * 1[report == C_i'].  Returns dict with:
    - ex-ante margin of truth vs copying signal i (each i)
    - ex-ante margin of truth vs the cell-wise best deviation
    - minimum interim cell margin of truth vs best deviation report
    All exact, by enumerating the joint distribution."""
    k = len(bs)
    # enumerate theta, x, y, cs, cps
    cells = {}
    truth_pay = F(0)
    copy_pay = [F(0)] * k
    for theta in (0, 1):
        for x, y in product((0, 1), repeat=2):
            px = F(1, 2) * (a if x == theta else 1 - a) * (a if y == theta else 1 - a)
            for cs in product((0, 1), repeat=k):
                pc = px
                for ci, bi in zip(cs, bs):
                    pc *= bi if ci == theta else 1 - bi
                for cps in product((0, 1), repeat=k):
                    p = pc
                    for cpi, bi in zip(cps, bs):
                        p *= bi if cpi == theta else 1 - bi
                    if p == 0:
                        continue
                    pen = [sum(lams[i] for i in range(k) if cps[i] == r) for r in (0, 1)]
                    pay = [(F(1) if r == y else F(0)) - pen[r] for r in (0, 1)]
                    truth_pay += p * pay[x]
                    for i in range(k):
                        copy_pay[i] += p * pay[cs[i]]
                    key = (x, cs)
                    if key not in cells:
                        cells[key] = [F(0), F(0), F(0)]  # prob, pay0, pay1 (unnorm)
                    cells[key][0] += p
                    cells[key][1] += p * pay[0]
                    cells[key][2] += p * pay[1]
    best_dev = sum(max(v[1], v[2]) for v in cells.values())
    min_margin = None
    for (x, cs), (prob, p0, p1) in cells.items():
        if prob == 0:
            continue
        margin = ((p0 if x == 0 else p1) - (p1 if x == 0 else p0)) / prob
        if min_margin is None or margin < min_margin:
            min_margin = margin
    return {
        "truth": truth_pay,
        "copy_margins": [truth_pay - cp for cp in copy_pay],
        "best_deviation_margin": truth_pay - best_dev,
        "min_cell_margin": min_margin,
    }


# --------------------------------------------------------------------------
# Ternary signals
# --------------------------------------------------------------------------

def joint_ternary(conf_x, conf_c, prior=(F(1, 3),) * 3):
    """conf[theta][signal] rows.  Returns dist over (theta,x,y,c,c') with
    y, c' conditionally independent copies of x's / c's channel."""
    dist = {}
    for theta in range(3):
        for x, y, c, cp in product(range(3), repeat=4):
            p = (prior[theta] * conf_x[theta][x] * conf_x[theta][y]
                 * conf_c[theta][c] * conf_c[theta][cp])
            if p:
                dist[(theta, x, y, c, cp)] = p
    return dist


def ternary_margins(dist, lam):
    """Ex-ante truth vs copy margin and min interim cell margin (peer
    truthful, penalty lam*1[report==c'])."""
    truth = copy = F(0)
    cells = {}
    for (theta, x, y, c, cp), p in dist.items():
        pay = [(F(1) if r == y else F(0)) - (lam if r == cp else F(0))
               for r in range(3)]
        truth += p * pay[x]
        copy += p * pay[c]
        key = (x, c)
        if key not in cells:
            cells[key] = [F(0), F(0), F(0), F(0)]
        cells[key][0] += p
        for r in range(3):
            cells[key][1 + r] += p * pay[r]
    min_margin = None
    for (x, c), v in cells.items():
        if v[0] == 0:
            continue
        best_other = max(v[1 + r] for r in range(3) if r != x)
        margin = (v[1 + x] - best_other) / v[0]
        if min_margin is None or margin < min_margin:
            min_margin = margin
    return truth - copy, min_margin


def symmetric_confusion(acc):
    off = (1 - acc) / 2
    return [[acc if i == j else off for j in range(3)] for i in range(3)]


# --------------------------------------------------------------------------
# Finite audit samples and effort cost
# --------------------------------------------------------------------------

def finite_sample_penalty_gap(a, b, m):
    """Principal draws m audit samples, penalty lam * (fraction matching).
    Distribution of (penalty rate of copy) - (penalty rate of truth) is not
    independent of the reports; instead return exact probabilities that a
    truthful report matches at least half the samples vs a copied report,
    marginalising theta and signals: P(Binomial(m, q) >= ceil(m/2)) with
    q = P(report == C')."""
    def tail(q):
        return sum(F(comb(m, j)) * q ** j * (1 - q) ** (m - j)
                   for j in range((m + 1) // 2, m + 1))
    return tail(agree(a, b)), tail(agree(b, b))


def effort_lambda_star(a, b, effort):
    """Audit strength needed when truthful reporting costs `effort` and
    copying is free: margin(lam) = effort."""
    m0 = audit_margin(a, b, F(0))
    slope = audit_margin(a, b, F(1)) - m0
    if slope == 0:
        return None
    return (effort - m0) / slope


# --------------------------------------------------------------------------
# Flip deviation, lambda window under correlated audit sample, LP max-margin
# --------------------------------------------------------------------------

def flip_margin(a, b, lam):
    """Ex-ante truth minus always-flip-own-signal margin (peer truthful).
    Equals (2a-1)[(2a-1) - lam(2b-1)]: it crosses zero at the same
    lambda* as the copy margin, with the opposite sign pattern."""
    return (2 * a - 1) * ((2 * a - 1) - lam * (2 * b - 1))


def lambda_window(a, b, rho):
    """Interval (lo, hi) of audit strengths making truth the strict interim
    best response in every cell (x, c), when the principal's sample equals
    the agent's cheap realization with probability rho.  At rho = 0 the
    interval collapses to the single point lambda* (no strict window)."""
    dist0 = joint_binary(a, b, rho=rho)
    m0 = cell_margins(dist0, match_penalty(F(0)))
    m1 = cell_margins(dist0, match_penalty(F(1)))
    lo, hi = F(0), None
    for k in m0:
        slope = m1[k] - m0[k]
        if slope > 0:
            lo = max(lo, -m0[k] / slope)
        elif slope < 0:
            bound = -m0[k] / slope
            hi = bound if hi is None else min(hi, bound)
    return lo, hi


def maximin_lambda(a, b, rho):
    """Lambda maximising the minimum interim cell margin, and that margin.
    The optimum equalises the agree-cell and disagree-cell margins."""
    dist = joint_binary(a, b, rho=rho)
    m0 = cell_margins(dist, match_penalty(F(0)))
    m1 = cell_margins(dist, match_penalty(F(1)))
    # agree cell (0,0,1) decreasing, disagree cell (0,1,1) increasing
    ka, kd = (0, 0, 1), (0, 1, 1)
    sa, sd = m1[ka] - m0[ka], m1[kd] - m0[kd]
    lam = (m0[kd] - m0[ka]) / (sa - sd)
    margin = m0[ka] + sa * lam
    return lam, margin


def audit_lp_max_margin(a, b, prior=F(1, 2), b_audit=None):
    """Maximise the minimum interim cell margin delta over penalty matrices
    w in [0,1]^4 (exact LP, variables w00,w01,w10,w11,delta).
    Returns (delta, w)."""
    dist = joint_binary(a, b, b_audit=b_audit, prior=prior)
    cells = {}
    for (theta, x, y, c, cp), p in dist.items():
        cells.setdefault((x, c), []).append((y, cp, p))
    constraints = []
    for (x, c), rows in cells.items():
        total = sum(p for _, _, p in rows)
        if total == 0:
            continue
        for r in (0, 1):
            if r == x:
                continue
            coeffs = [F(0)] * 5
            const = F(0)
            for y, cp, p in rows:
                const += p * ((F(1) if y == x else F(0)) - (F(1) if y == r else F(0)))
                coeffs[2 * x + cp] -= p
                coeffs[2 * r + cp] += p
            coeffs = [co / total for co in coeffs]
            coeffs[4] = F(-1)  # margin - delta >= 0
            constraints.append((coeffs, -const / total))
    for i in range(4):
        lo = [F(0)] * 5
        lo[i] = F(1)
        constraints.append((lo, F(0)))
        hi = [F(0)] * 5
        hi[i] = F(-1)
        constraints.append((hi, F(-1)))
    # minimise -delta
    val, x = lp_min([F(0)] * 4 + [F(-1)], constraints)
    if val is None:
        return None, None
    return x[4], [[x[0], x[1]], [x[2], x[3]]]


def audit_escape(a, b, m):
    """With m independent audit samples and penalty proportional to the
    matching fraction, probability a report matches *no* sample:
    (truthful, copying).  Expectation is unchanged in m; only the
    distribution of the realised penalty concentrates."""
    return (1 - agree(a, b)) ** m, (1 - agree(b, b)) ** m


def penalty_rate_variance(a, b, m):
    """Variance of the matching fraction for (truthful, copying) reports."""
    qt, qc = agree(a, b), agree(b, b)
    return qt * (1 - qt) / m, qc * (1 - qc) / m
