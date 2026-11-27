"""Offline validation of the archived signed-update protocol (no network)."""
import copy
import json
import unittest
from pathlib import Path

from termite_edge.model_updates import read_object, validate_params


class UpdateValidationTests(unittest.TestCase):
    def test_duplicate_json_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_object(b'{"version": "one", "version": "two"}')

    def test_complete_parameters_accept_archived_defaults(self):
        path = Path(__file__).resolve().parents[1] / "deployment/termite-inference.example.json"
        validate_params(json.loads(path.read_text(encoding="utf-8")))

    def test_invalid_confidence_and_window_are_rejected(self):
        path = Path(__file__).resolve().parents[1] / "deployment/termite-inference.example.json"
        baseline = json.loads(path.read_text(encoding="utf-8"))
        for confidence in (0, True, float("nan"), float("inf")):
            config = copy.deepcopy(baseline)
            config["model"]["confidence"] = confidence
            with self.assertRaises(ValueError):
                validate_params(config)
        config = copy.deepcopy(baseline)
        config["confirmation"]["hits"] = config["confirmation"]["window"] + 1
        with self.assertRaises(ValueError):
            validate_params(config)


if __name__ == "__main__":
    unittest.main()
