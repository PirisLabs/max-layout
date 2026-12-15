from __future__ import annotations

import unittest

from max_layout.utils import parse_sequence


class ParseSequenceRangeTests(unittest.TestCase):
    def assert_range(self, text: str, count: int, first: float, last: float) -> list[float]:
        values = parse_sequence(text, count)
        self.assertEqual(len(values), count)
        self.assertAlmostEqual(values[0], first, places=9)
        self.assertAlmostEqual(values[-1], last, places=9)
        return values

    def test_fine_step_colon_range_keeps_stop(self) -> None:
        self.assert_range("0:0.01:100", 10001, 0.0, 100.0)
        self.assert_range("1:0.1:1000", 9991, 1.0, 1000.0)

    def test_fine_step_parenthesized_range_keeps_stop(self) -> None:
        self.assert_range("(0, 0.003, 30)", 10001, 0.0, 30.0)

    def test_descending_range_keeps_stop(self) -> None:
        values = self.assert_range("100:-0.01:0", 10001, 100.0, 0.0)
        self.assertEqual(values, sorted(values, reverse=True))
        for value, wanted in zip(parse_sequence("1:-0.3:0", 4), [1.0, 0.7, 0.4, 0.1]):
            self.assertAlmostEqual(value, wanted, places=9)

    def test_non_exact_stop_never_overshoots(self) -> None:
        for text in ("0:0.3:1.0", "(0, 0.3, 1.0)"):
            values = parse_sequence(text, 4)
            self.assertEqual(len(values), 4)
            self.assertAlmostEqual(values[-1], 0.9, places=9)
            self.assertLessEqual(max(values), 1.0)

    def test_range_values_are_not_accumulated(self) -> None:
        values = parse_sequence("0:0.1:1", 11)
        self.assertEqual(values[3], 0.0 + 3 * 0.1)
        self.assertEqual(values[-1], 1.0)

    def test_tiny_step_range(self) -> None:
        self.assertEqual(len(parse_sequence("0:1e-10:5e-10", 6)), 6)

    def test_single_point_range(self) -> None:
        self.assertEqual(parse_sequence("5:1:5", 1), [5.0])
        self.assertEqual(parse_sequence("(5, 1, 5)", 3), [5.0, 5.0, 5.0])

    def test_range_errors(self) -> None:
        for text in ("0:0:5", "(0, 0, 5)"):
            with self.assertRaisesRegex(ValueError, "step cannot be zero"):
                parse_sequence(text, 2)
        for text in ("0:-1:5", "(5, 1, 0)"):
            with self.assertRaisesRegex(ValueError, "points away"):
                parse_sequence(text, 2)
        for text in ("0:1:100000", "(0, 1, 100000)"):
            with self.assertRaisesRegex(ValueError, "more than 100,000"):
                parse_sequence(text, 2)

    def test_range_at_limit_is_allowed(self) -> None:
        self.assertEqual(len(parse_sequence("0:1:99999", 100000)), 100000)

    def test_count_mismatch_still_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected 3 values, but received 4"):
            parse_sequence("0:1:3", 3)


if __name__ == "__main__":
    unittest.main()
