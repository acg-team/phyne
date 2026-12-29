"""Run with python3 -m unittest discover -s src/asr/esm3."""
import unittest

from score import AA, profiles


class WorkerTests(unittest.TestCase):
    def test_gap_mapping_and_duplicate_weights(self):
        seen = []

        def predict(seq):
            seen.append(seq)
            for a in seq:
                yield [float(a == x) for x in AA]

        rows = ["A-R-", "--A-", "----", "A-R-"]
        full = list(profiles(rows, predict, False))
        self.assertEqual(seen, ["AR", "A", "AR"])
        self.assertEqual([p.index(1) for p in full], [0, 1, 0, 0, 1])
        seen.clear()
        mean = list(profiles(rows, predict, True))
        self.assertEqual(seen, ["AR", "A"])
        self.assertEqual([p[:2] for p in mean], [[1, 0], [1 / 3, 2 / 3]])

    def test_extra_predictions(self):
        with self.assertRaises(ValueError):
            list(profiles(["A"], lambda seq: [[0.05] * 20] * 2, False))

    def test_cache_validation(self):
        import json
        import tempfile
        from pathlib import Path
        from score import cached_predictor

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.json"
            data = {"model": "esm3-open", "alphabet": AA,
                    "predictions": {"A": [[0.05] * 20], "C": [[0.0] * 20], "D": []}}
            path.write_text(json.dumps(data))
            predict = cached_predictor(path)
            self.assertEqual(predict("A"), [[0.05] * 20])
            with self.assertRaises(KeyError):
                predict("W")
            for seq in ("C", "D"):
                with self.assertRaises(ValueError):
                    predict(seq)
            data["alphabet"] = AA[::-1]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                cached_predictor(path)
