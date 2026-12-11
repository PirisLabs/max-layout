from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from max_layout.utils import inclusive_sweep


class InclusiveSweepTests(unittest.TestCase):
    def assert_sweep(self, args: tuple[float, float, float], expected: list[float]) -> None:
        values = inclusive_sweep(*args)
        self.assertEqual(len(values), len(expected), values)
        for value, wanted in zip(values, expected):
            self.assertAlmostEqual(value, wanted, places=9)

    def test_uneven_step_never_passes_stop(self) -> None:
        self.assert_sweep((0.47, 0.65, 0.05), [0.47, 0.52, 0.57, 0.62, 0.65])
        self.assert_sweep((25.0, 33.0, 3.0), [25.0, 28.0, 31.0, 33.0])
        self.assert_sweep((0.0, 1.0, 0.6), [0.0, 0.6, 1.0])

    def test_even_step_keeps_stop_once_despite_float_error(self) -> None:
        self.assert_sweep((0.47, 0.67, 0.05), [0.47, 0.52, 0.57, 0.62, 0.67])
        self.assert_sweep((0.0, 0.3, 0.1), [0.0, 0.1, 0.2, 0.3])


if __name__ == "__main__":
    unittest.main()
