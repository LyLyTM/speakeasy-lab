"""Benchmark / census tables for speakeasy-lab.  Run: python3 benchmarks/benchmark.py"""
import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from speakeasy_lab.core import (
    audit_escape, audit_lp, audit_lp_max_margin, audit_margin, base_margin,
    best_response_payoff, cell_margins, effort_lambda_star, flip_margin,
    joint_binary, joint_ternary, lambda_star, lambda_window, match_penalty,
    maximin_lambda, mixed_equilibrium, multi_cheap_margins, payment_truth,
    payoff_matrix, pure_equilibria, symmetric_confusion, ternary_margins,
)

A, B = F(4, 5), F(9, 10)


def show(title, rows):
    print(f"\n== {title} ==")
    for row in rows:
        print("  " + " | ".join(str(v) for v in row))


# 1. Base failure census
grid = [F(i, 20) for i in range(11, 20)]
fail = sum(1 for a in grid for b in grid if base_margin(a, b) < 0)
show("1. Base rule census a,b in {11/20..19/20}",
     [("pairs", len(grid) ** 2), ("copy beats truth", fail),
      ("example a=4/5 b=9/10 margin", base_margin(A, B))])

# 2. Lambda sweep: copy margin vs flip margin vs cell margins
rows = []
for lam in (F(0), F(1, 2), F(3, 4), F(4, 5), F(1), F(3, 2)):
    cm = cell_margins(joint_binary(A, B), match_penalty(lam))
    rows.append((f"lam={lam}", f"copy-margin={audit_margin(A, B, lam)}",
                 f"flip-margin={flip_margin(A, B, lam)}",
                 f"agree-cell={cm[(0, 0, 1)]}", f"disagree-cell={cm[(0, 1, 1)]}",
                 f"pay-truth={payment_truth(A, B, lam)}"))
show("2. Audit strength sweep (a=4/5, b=9/10, lambda*=3/4)", rows)

# 3. Lambda* table
rows = []
for a in (F(3, 5), F(7, 10), F(4, 5), F(9, 10)):
    rows.append([f"a={a}"] + [f"b={b}:{lambda_star(a, b)}"
                               for b in (F(7, 10), F(4, 5), F(9, 10), F(19, 20))])
show("3. lambda* = (2a-1)/(2b-1)", rows)

# 4. Harmful audit / equal accuracy
show("4. Edge cases",
     [("b<a: a=9/10 b=4/5 lambda*", lambda_star(F(9, 10), F(4, 5)),
       "margin at lam=2", audit_margin(F(9, 10), F(4, 5), F(2))),
      ("a=b margins lam=0,1,5",
       [audit_margin(A, A, lam) for lam in (F(0), F(1), F(5))])])

# 5. Mismatched audit sample
rows = [(f"b'={bp}", f"lambda*={lambda_star(A, B, b_audit=bp)}")
        for bp in (F(2, 5), F(1, 2), F(3, 5), F(4, 5), F(9, 10), F(19, 20))]
show("5. Audit sample accuracy b' (agent cheap b=9/10)", rows)

# 6. Correlated audit sample: window and maximin
rows = []
for rho in (F(0), F(1, 10), F(1, 4), F(1, 2), F(1)):
    lo, hi = lambda_window(A, B, rho)
    lam, margin = maximin_lambda(A, B, rho)
    rows.append((f"rho={rho}", f"window=({lo}, {hi})",
                 f"maximin lam={lam}", f"margin={margin}"))
show("6. Same-realisation correlation rho opens a strict window", rows)

# 7. LP optimal audit
val, w = audit_lp(A, B, F(0))
rows = [("min E[penalty] s.t. cell margins >= 0", val, w),
        ("delta=1/50 feasible?", audit_lp(A, B, F(1, 50))[0] is not None)]
for prior in (F(1, 2), F(7, 10), F(9, 10)):
    rows.append((f"max min cell margin, prior={prior}",
                 audit_lp_max_margin(A, B, prior=prior)[0]))
show("7. Exact LP audit design (penalty matrix in [0,1]^4)", rows)

# 8. Two-agent equilibria
rows = []
for lam in (F(0), F(4, 5), F(1), F(6, 5)):
    m = payoff_matrix(A, B, lam)
    rows.append((f"lam={lam}", f"equilibria={pure_equilibria(m)}",
                 f"mixed q(truth)={mixed_equilibrium(m)}"))
for lam in (F(4, 5), F(3), F(4)):
    m = payoff_matrix(A, B, lam, same_cheap=True)
    rows.append((f"same-cheap lam={lam}", f"equilibria={pure_equilibria(m)}",
                 f"mixed q(truth)={mixed_equilibrium(m)}"))
show("8. Truth/copy game equilibria (0=truth, 1=copy)", rows)

# 9. Best response above threshold
dist = joint_binary(A, B)
rows = []
for lam in (F(1, 2), F(3, 4), F(4, 5), F(1)):
    br, opt = best_response_payoff(dist, match_penalty(lam))
    rows.append((f"lam={lam}", f"best-deviation payoff={br}",
                 f"truth payoff={payment_truth(A, B, lam)}", f"opt={opt}"))
show("9. Cell-wise best deviation vs truth", rows)

# 10. Multiple cheap signals
rows = []
for k in (1, 2, 3, 4):
    bs = [F(17, 20)] * k
    lam_each = lambda_star(A, F(17, 20)) / k
    res = multi_cheap_margins(A, bs, [lam_each] * k)
    rows.append((f"k={k} b=17/20 lam_each={lam_each}",
                 f"min-cell={res['min_cell_margin']}",
                 f"best-dev-margin={res['best_deviation_margin']}"))
res = multi_cheap_margins(A, [F(9, 10), F(17, 20)], [F(4, 5), F(0)])
rows.append(("audit only strong signal lam=4/5",
             f"copy-margins={res['copy_margins']}",
             f"best-dev-margin={res['best_deviation_margin']}"))
res = multi_cheap_margins(A, [F(9, 10), F(17, 20)], [F(0), F(6, 7)])
rows.append(("audit only weak signal lam=6/7",
             f"min-cell={res['min_cell_margin']}",
             f"best-dev-margin={res['best_deviation_margin']}"))
show("10. Multiple cheap signals: sum lam_i(2b_i-1) = 2a-1 indifference", rows)

# 11. Ternary signals
rows = []
for acc_c in (F(7, 10), F(4, 5), F(9, 10)):
    d = joint_ternary(symmetric_confusion(F(3, 5)), symmetric_confusion(acc_c))
    best = max((ternary_margins(d, F(i, 20))[1], F(i, 20)) for i in range(41))
    rows.append((f"cheap acc={acc_c}",
                 f"ex-ante margin lam=0: {ternary_margins(d, F(0))[0]}",
                 f"lam=1: {ternary_margins(d, F(1))[0]}",
                 f"best min-cell={best[0]} at lam={best[1]}"))
show("11. Ternary signals (private acc 3/5)", rows)

# 12. Finite audit samples + effort
rows = [(f"m={m}", f"P(no match) truth/copy={audit_escape(A, B, m)}")
        for m in (1, 3, 5, 10)]
rows += [(f"effort={e}", f"lambda needed={effort_lambda_star(A, B, e)}")
         for e in (F(0), F(1, 50), F(1, 20), F(1, 10))]
show("12. Finite audit samples and effort cost", rows)
