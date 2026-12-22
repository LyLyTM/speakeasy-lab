import unittest
from fractions import Fraction as F

from speakeasy_lab.core import (
    agree, audit_escape, audit_lp, audit_lp_max_margin, audit_margin,
    base_margin, best_response_payoff, cell_margins, effort_lambda_star,
    finite_sample_penalty_gap, flip_margin, joint_binary, joint_ternary,
    lambda_star, lambda_window, match_penalty, maximin_lambda,
    min_cell_margin, mixed_equilibrium, multi_cheap_margins,
    payment_copy, payment_truth, payoff_matrix, penalty_rate_variance,
    pure_equilibria, strategy_payoff, symmetric_confusion, ternary_margins,
)

A, B = F(4, 5), F(9, 10)


class TestClosedForms(unittest.TestCase):
    def test_agree(self):
        self.assertEqual(agree(A, A), F(17, 25))
        self.assertEqual(agree(B, A), F(37, 50))
        self.assertEqual(agree(B, B), F(41, 50))

    def test_base_margin_factorisation(self):
        for a in (F(3, 5), F(7, 10), F(4, 5), F(9, 10)):
            for b in (F(11, 20), F(3, 4), F(19, 20)):
                self.assertEqual(base_margin(a, b), (2 * a - 1) * (a - b))

    def test_lambda_star(self):
        self.assertEqual(lambda_star(A, B), F(3, 4))
        self.assertEqual(audit_margin(A, B, F(3, 4)), F(0))
        self.assertGreater(audit_margin(A, B, F(4, 5)), 0)
        self.assertLess(audit_margin(A, B, F(1, 2)), 0)

    def test_audit_harmful_when_cheap_worse(self):
        a, b = F(9, 10), F(4, 5)
        self.assertEqual(lambda_star(a, b), F(4, 3))
        self.assertGreater(audit_margin(a, b, F(1)), 0)
        self.assertLess(audit_margin(a, b, F(2)), 0)

    def test_equal_accuracy_never_strict(self):
        for lam in (F(0), F(1), F(5)):
            self.assertEqual(audit_margin(A, A, lam), F(0))
        self.assertIsNone(lambda_star(A, A))

    def test_mismatched_audit_sample(self):
        # lambda* depends on the audit sample accuracy b', not on b
        self.assertEqual(lambda_star(A, B, b_audit=F(3, 5)), F(3))
        self.assertEqual(lambda_star(A, B, b_audit=F(19, 20)), F(2, 3))
        self.assertIsNone(lambda_star(A, B, b_audit=F(1, 2)))
        self.assertLess(lambda_star(A, B, b_audit=F(2, 5)), 0)

    def test_correlated_sample_lowers_threshold(self):
        self.assertEqual(lambda_star(A, B, rho=F(1)), F(3, 13))
        self.assertEqual(lambda_star(A, B, rho=F(1, 2)), F(6, 17))
        self.assertLess(lambda_star(A, B, rho=F(1, 2)), lambda_star(A, B))

    def test_payments_at_threshold(self):
        self.assertEqual(payment_truth(A, B, F(3, 4)), F(1, 8))
        self.assertEqual(payment_copy(A, B, F(3, 4)), F(1, 8))
        self.assertEqual(payment_truth(A, B, F(1)), F(-3, 50))

    def test_flip_margin_same_threshold(self):
        self.assertEqual(flip_margin(A, B, F(3, 4)), F(0))
        self.assertGreater(flip_margin(A, B, F(1, 2)), 0)
        self.assertLess(flip_margin(A, B, F(1)), 0)
        self.assertEqual(flip_margin(A, B, F(1)), F(-3, 25))


class TestInterim(unittest.TestCase):
    def test_all_cells_indifferent_at_lambda_star(self):
        dist = joint_binary(A, B)
        margins = cell_margins(dist, match_penalty(F(3, 4)))
        self.assertTrue(all(v == 0 for v in margins.values()))

    def test_best_response_flips_above_threshold(self):
        dist = joint_binary(A, B)
        _, opt = best_response_payoff(dist, match_penalty(F(4, 5)))
        # anti-MAP: flip when x == c, truth when x != c
        self.assertEqual(opt[(0, 0)], (1,))
        self.assertEqual(opt[(0, 1)], (0,))
        self.assertEqual(opt[(1, 1)], (0,))

    def test_best_response_copies_below_threshold(self):
        dist = joint_binary(A, B)
        _, opt = best_response_payoff(dist, match_penalty(F(1, 2)))
        self.assertEqual(opt[(0, 1)], (1,))  # copy cheap when disagreeing
        self.assertEqual(opt[(0, 0)], (0,))

    def test_no_strict_window_at_rho_zero(self):
        lo, hi = lambda_window(A, B, F(0))
        self.assertEqual((lo, hi), (F(3, 4), F(3, 4)))

    def test_window_opens_with_correlation(self):
        lo, hi = lambda_window(A, B, F(1))
        self.assertEqual((lo, hi), (F(3, 13), F(21, 37)))
        lam, margin = maximin_lambda(A, B, F(1))
        self.assertEqual(margin, F(81, 481))
        dist = joint_binary(A, B, rho=F(1))
        self.assertEqual(min_cell_margin(dist, match_penalty(lam)), margin)

    def test_strategy_payoffs(self):
        dist = joint_binary(A, B)
        truth = {(x, c): x for x in (0, 1) for c in (0, 1)}
        copy = {(x, c): c for x in (0, 1) for c in (0, 1)}
        self.assertEqual(strategy_payoff(dist, truth, match_penalty(F(0))),
                         F(17, 25))
        self.assertEqual(strategy_payoff(dist, copy, match_penalty(F(0))),
                         F(37, 50))


class TestAuditLP(unittest.TestCase):
    def test_optimal_audit_at_zero_margin(self):
        val, w = audit_lp(A, B, F(0))
        self.assertEqual(val, F(111, 200))
        self.assertEqual(w, [[F(3, 4), F(0)], [F(0), F(3, 4)]])

    def test_positive_interim_margin_infeasible(self):
        val, _ = audit_lp(A, B, F(1, 50))
        self.assertIsNone(val)

    def test_max_margin_is_zero_any_prior(self):
        for prior in (F(1, 2), F(7, 10), F(9, 10)):
            delta, _ = audit_lp_max_margin(A, B, prior=prior)
            self.assertEqual(delta, F(0))


class TestEquilibria(unittest.TestCase):
    def test_base_game_copy_dominant(self):
        m = payoff_matrix(A, B, F(0))
        self.assertEqual(pure_equilibria(m), [(1, 1)])
        self.assertIsNone(mixed_equilibrium(m))

    def test_audit_creates_truth_equilibrium_but_copy_survives(self):
        m = payoff_matrix(A, B, F(4, 5))
        self.assertEqual(pure_equilibria(m), [(0, 0), (1, 1)])
        self.assertEqual(mixed_equilibrium(m), F(4, 5))

    def test_dominance_needs_lambda_above_one(self):
        self.assertEqual(pure_equilibria(payoff_matrix(A, B, F(6, 5))),
                         [(0, 0)])

    def test_same_cheap_realisation_copy_equilibrium_robust(self):
        m = payoff_matrix(A, B, F(4, 5), same_cheap=True)
        self.assertEqual(pure_equilibria(m), [(0, 0), (1, 1)])
        self.assertEqual(mixed_equilibrium(m), F(49, 50))
        m3 = payoff_matrix(A, B, F(3), same_cheap=True)
        self.assertIn((1, 1), pure_equilibria(m3))
        m4 = payoff_matrix(A, B, F(4), same_cheap=True)
        self.assertEqual(pure_equilibria(m4), [(0, 0)])


class TestMultiCheap(unittest.TestCase):
    def test_equal_split_identity(self):
        for k in (1, 2, 3, 4):
            bs = [F(17, 20)] * k
            lam_each = lambda_star(A, F(17, 20)) / k
            res = multi_cheap_margins(A, bs, [lam_each] * k)
            self.assertEqual(res["min_cell_margin"], F(0))
            self.assertEqual(res["best_deviation_margin"], F(0))
            self.assertTrue(all(v == 0 for v in res["copy_margins"]))

    def test_auditing_only_weaker_signal(self):
        # sum_i lam_i (2 b_i - 1) = 2a - 1 is the indifference condition
        res = multi_cheap_margins(A, [F(9, 10), F(17, 20)], [F(0), F(6, 7)])
        self.assertEqual(res["min_cell_margin"], F(0))

    def test_unaudited_second_signal_breaks_margin(self):
        res = multi_cheap_margins(A, [F(9, 10), F(17, 20)], [F(4, 5), F(0)])
        self.assertLess(res["best_deviation_margin"], 0)


class TestTernaryAndFinite(unittest.TestCase):
    def test_ternary_min_cell_always_negative(self):
        dist = joint_ternary(symmetric_confusion(F(3, 5)),
                              symmetric_confusion(F(4, 5)))
        best = max(ternary_margins(dist, F(i, 20))[1] for i in range(41))
        self.assertEqual(best, F(-1, 160))

    def test_ternary_ex_ante_margin_crosses(self):
        dist = joint_ternary(symmetric_confusion(F(3, 5)),
                              symmetric_confusion(F(4, 5)))
        self.assertLess(ternary_margins(dist, F(0))[0], 0)
        self.assertGreater(ternary_margins(dist, F(1))[0], 0)

    def test_finite_sample_escape(self):
        self.assertEqual(audit_escape(A, B, 1), (F(13, 50), F(9, 50)))
        t, c = audit_escape(A, B, 5)
        self.assertGreater(t, c)

    def test_penalty_variance_shrinks(self):
        v1 = penalty_rate_variance(A, B, 1)
        v25 = penalty_rate_variance(A, B, 25)
        self.assertEqual(v25[0] * 25, v1[0])

    def test_finite_sample_majority_penalty(self):
        t, c = finite_sample_penalty_gap(A, B, 5)
        self.assertLess(t, c)

    def test_effort_raises_threshold(self):
        self.assertEqual(effort_lambda_star(A, B, F(0)), F(3, 4))
        self.assertEqual(effort_lambda_star(A, B, F(1, 50)), F(1))
        self.assertEqual(effort_lambda_star(A, B, F(1, 10)), F(2))


if __name__ == "__main__":
    unittest.main()
