"""Run with: python -m unittest discover -s tests"""
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ga_optimization import GeneticAlgorithmOptimizer  # noqa: E402


class TestOptimizer(unittest.TestCase):
    def test_timings_stay_within_the_limits(self):
        random.seed(1)
        optimizer = GeneticAlgorithmOptimizer(min_time=10, max_time=60)
        best = optimizer.optimize(lambda i: optimizer.hybrid_fitness(i, 20), generations=10, verbose=False)
        self.assertEqual(len(best), 4)
        self.assertTrue(all(10 <= seconds <= 60 for seconds in best))

    def test_the_prediction_scales_the_score_but_not_the_order(self):
        """The limitation that the README describes."""
        score = GeneticAlgorithmOptimizer().hybrid_fitness
        short, long = [10, 10, 10, 10], [20, 10, 30, 10]
        for traffic in (5, 20, 80):
            self.assertLess(score(short, traffic)[0], score(long, traffic)[0])


class TestPipeline(unittest.TestCase):
    def test_it_gives_the_result_in_the_readme(self):
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        with tempfile.TemporaryDirectory() as elsewhere:
            for script in ("dataset/data_generator.py", "src/main.py"):
                done = subprocess.run([sys.executable, str(ROOT / script)], cwd=elsewhere, env=env,
                                      capture_output=True, encoding="utf-8")
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for line in ("Mean Predicted Traffic: 18.78 vehicles", "Best Signal Timing: [10, 10, 10, 10]",
                     "Best Fitness Score: 22.4325"):
            self.assertIn(line, done.stdout)
            self.assertIn(line, readme)


if __name__ == "__main__":
    unittest.main()
