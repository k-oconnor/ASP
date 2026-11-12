import unittest
from asp.runtime import State, attention_weights, policy_step, invalidate
from explore import fixture, report


class RuntimeTests(unittest.TestCase):
    def test_zero_score_is_not_exclusion(self):
        self.assertEqual(attention_weights((0., 0.), (True, True)), (.5, .5))

    def test_hard_mask_excludes_even_dominant_score(self):
        self.assertEqual(attention_weights((1000., -1000.), (False, True)), (0., 1.))

    def test_all_masked_rejected(self):
        with self.assertRaises(ValueError):
            attention_weights((0.,), (False,))

    def test_indirect_path_leaks(self):
        self.assertNotEqual(fixture(-10.)[-1][2].value, fixture(10.)[-1][2].value)
        self.assertIn("secret", fixture(10.)[-1][2].dependencies)

    def test_policy_removes_secret_dependence(self):
        for secret in (-1000., -10., 0., 10., 1000.):
            self.assertEqual(fixture(secret, protected=True)[-1][2].value, 3.5)
            self.assertNotIn("secret", fixture(secret, protected=True)[-1][2].dependencies)

    def test_public_signal_survives(self):
        self.assertEqual(report()["protected_public_input_sensitivity"], [1.75, 3.5, 5.25])

    def test_late_policy_rejects_tainted_residual(self):
        states=fixture(10.)[1]
        with self.assertRaisesRegex(ValueError, "already tainted"):
            policy_step(states, ((0.,)*3,)*3, ((True,)*3,)*3,
                        (frozenset({"secret","public"}), frozenset({"public"}), frozenset({"public"})))

    def test_revocation_includes_descendants(self):
        self.assertEqual(invalidate(fixture(10.)[-1], {"secret"}), (0,1,2))

    def test_bad_shapes_rejected(self):
        with self.assertRaises(ValueError):
            attention_weights((0.,), (True, False))


if __name__ == "__main__":
    unittest.main()
