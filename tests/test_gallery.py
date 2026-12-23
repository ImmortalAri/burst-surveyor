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

    def test_only_the_shoulder_changes(self):
        bright, _, signal = simulate(**CASES["knife-edge"])
        faint, _, weaker = simulate(**CASES["knife-edge-faint"])
        case = CASES["knife-edge"]
        _, _, shoulder = simulate(**{**case, "pulses": case["pulses"][1:2]})
        np.testing.assert_allclose(signal - weaker, shoulder / 61, atol=1e-12)
        np.testing.assert_allclose(bright - faint, shoulder / 61, atol=1e-6)

    def test_default_fits_and_unresolved_pulses(self):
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
                    if name == "knife-edge-faint":
                        # The broad term moves earlier and the 15.5 ms pulse is lost.
                        self.assertEqual(len(centers), 4)
                        self.assertGreater(np.min(abs(centers - truth[1])), 3)
                        self.assertGreater(event["residual_peak"], 6)
                        np.testing.assert_allclose(centers, [8.84, 19.11, 29.34, 39.06], atol=.15)
                        continue
                    if name == "knife-edge":
                        self.assertLess(event["residual_peak"], 3)
                        trials = read(run / event["primary_receipt"])["trials"]
                        three = max((t for t in trials if t["n"] == 3), key=lambda t: t["gain"])
                        four = max((t for t in trials if t["n"] == 4), key=lambda t: t["gain"])
                        self.assertLess(three["gain"], four["gain"])
                        self.assertLess(four["gain"], event["gain"])
                        np.testing.assert_allclose(np.sort(params["burst_width"]) * 1000,
                                                   [.32, .62, .66, 1.43, 2.62], atol=.08)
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
