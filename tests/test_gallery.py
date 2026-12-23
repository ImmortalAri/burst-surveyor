"""Check that the bundled simulations reproduce the gallery's scientific examples."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from burstsurveyor import fit, verify
from burstsurveyor._storage import read
from examples.make_bursts import CASES, simulate


EVENTS = Path(__file__).resolve().parents[1] / "examples" / "events"


class GalleryTests(unittest.TestCase):
    def test_inputs_reproduce_the_injections(self):
        for name, case in CASES.items():
            with self.subTest(name=name), np.load(EVENTS / f"{name}.npz") as saved:
                raw, metadata, _ = simulate(**case)
                self.assertEqual(json.loads(saved["metadata"].item()), metadata)
                self.assertEqual(set(saved.files), {"metadata", "data_full"})
                np.testing.assert_allclose(saved["data_full"], raw, rtol=1e-6, atol=1e-6)

    def test_default_fits_and_the_unresolved_pair(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            fit(EVENTS, run, workers=1)
            events = {Path(e["input_name"]).stem: e for e in verify(run)["events"]}
            self.assertEqual(events.keys(), CASES.keys())
            for name, case in CASES.items():
                with self.subTest(name=name):
                    event = events[name]
                    self.assertEqual(event["status"], "provisional")
                    self.assertEqual(event["scatter"], bool(case["tau"]))
                    params = read(run / event["native_receipt"])["fitburst_parameters"]
                    centers = np.sort(params["arrival_time"]) * 1000
                    truth = [pulse[0] for pulse in case["pulses"]]
                    if name == "crowded":
                        # One broad term straddles the two early arrivals.
                        self.assertLess(truth[0], centers[0])
                        self.assertLess(centers[0], truth[1])
                        self.assertGreater(event["residual_peak"], 6)
                        truth, centers = truth[2:], centers[1:]
                    np.testing.assert_allclose(centers, truth, atol=.15)
                    self.assertAlmostEqual(params["dm"][0], case["dm"], delta=.02)
                    self.assertAlmostEqual(params["scattering_timescale"][0] * 1000,
                                           case["tau"], delta=.1)
