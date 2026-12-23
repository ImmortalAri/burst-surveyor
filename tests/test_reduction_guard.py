"""Native reconstruction checks on weaker and spectrally structured pulses."""

import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from burstsurveyor.science.engine import Event
from burstsurveyor.science.fit import export_event, fit_event, load_config, load_event
from burstsurveyor.science.model import pulse
from burstsurveyor.science.native import finalize, reduction_guard
from burstsurveyor.science.objective import ReconstructionData, score
from burstsurveyor.science.scintillation import MODEL
from burstsurveyor.science.temporal_selection import reduce_pulses


GRID = dict(res_time=.001, res_freq=6.25, freqs_bin0=400., times_bin0=0., is_dedispersed=True)


def scored(data, n, x, **extra):
    row = dict(n=n, scatter=False, x=x.tolist(), **extra)
    row["gain"], row["rms_gain"], row["energy"] = score(data, row)
    return row


class ReductionGuardTests(unittest.TestCase):
    def test_snr_ten_noise_split_survives_native_check_as_one_pulse(self):
        # Regression from the original validation set, low_snr-704.
        inject = run_path(str(Path(__file__).resolve().parents[1] / "validation/injections.py"))["inject"]
        raw, _, truth = inject("low_snr", 4704)
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "weak.npz", Path(tmp) / "fit.npz"
            np.savez(source, data_full=raw.astype("float32"), metadata=json.dumps(GRID))
            fit = fit_event(source, tmp)
            parent = fit["bounded_review"]["temporal_selection"]["parent"]
            self.assertEqual(parent["n"], 2)
            native = export_event(source, fit, output, tmp)
            self.assertEqual(native["status"], "provisional")
            self.assertEqual(native["selected"]["n"], 1)
            self.assertAlmostEqual(native["selected"]["x"][1], truth["times"][0], delta=2.)
            self.assertTrue(native["temporal_guard"]["passed"])
            stored = native["selected_score"]
            self.assertLess(stored["stored_gain"], .9 * parent["gain"])

            # A worse exported score under either weighting must still veto.
            data, _ = load_event(source, tmp)
            with np.load(output) as z:
                pixels = z["prediction"]
            for key in ("gain", "rms_gain"):
                lower = parent[key] - native["temporal_guard"]["gain_allowance"][key] - 1.
                changed = dict(stored, **{"stored_" + key: lower})
                guard = reduction_guard(data, parent, native["selected"], pixels=pixels, score=changed)
                self.assertFalse(guard["gains_pass"])
                self.assertFalse(guard["passed"])

    def test_bright_primary_cannot_hide_a_real_weaker_peak(self):
        raw = np.random.default_rng(10).normal(size=(64, 144))
        event = Event(raw, GRID, load_config())
        x = np.array([np.log(45.), 45., np.log(2.), 0., 0.,
                      np.log(8.), 95., np.log(2.), 0., 0., 0.])
        raw += pulse(x, 2, False, event.coords, np.arange(64), np.arange(144))[0]
        data = ReconstructionData(event)
        parent = scored(data, 2, x)
        reduced = scored(data, 1, np.r_[x[:5], x[-1]])
        guard = reduction_guard(data, parent, reduced)
        self.assertTrue(guard["gains_pass"])
        self.assertFalse(guard["coverage"]["passed"])
        self.assertFalse(guard["residual"]["passed"])
        self.assertFalse(guard["passed"])

    def test_veto_at_one_pulse_does_not_skip_two(self):
        # An exactly redundant parent makes both smaller counts competitive.
        raw = np.random.default_rng(10).normal(size=(64, 144))
        event = Event(raw, GRID, load_config())
        x = np.r_[np.tile([np.log(15.), 45., np.log(2.), 0., 0.], 3), 0.]
        raw += pulse(x, 3, False, event.coords, np.arange(64), np.arange(144))[0]
        data = ReconstructionData(event)
        parent = scored(data, 3, x, name="original")

        def veto_single(data, parent, candidate):
            guard = reduction_guard(data, parent, candidate)
            if candidate["n"] == 1:
                guard.update(passed=False, gains_pass=False)
            return guard

        with patch("burstsurveyor.science.temporal_selection.reduction_guard", veto_single):
            selected, review = reduce_pulses(data, [], parent)
        self.assertEqual(selected["n"], 2)
        self.assertIn((1, "native_guard"), [(r["n"], r["reason"]) for r in review["trials"]])
        self.assertEqual(review["trials"][-1]["reason"], "selected")

    def test_piecewise_band_fluences_roundtrip_in_usable_channel_order(self):
        raw = np.random.default_rng(33).normal(size=(64, 144))
        event = Event(raw, GRID, load_config())
        x = np.array([0., 42., np.log(2.), 0., 0., 0., 48., np.log(2.), 0., 0., 1.2])
        amplitudes = np.repeat([[17., 5.], [3., 16.], [4., 0.], [0., 18.]], 16, axis=0)
        signal = np.zeros_like(raw)
        for i in range(2):
            part = np.r_[x[i*5:i*5+5], x[-1]]
            shape = pulse(part, 1, False, event.coords, np.arange(64), np.arange(144))[0]
            signal += amplitudes[:, i, None] * shape
        raw += signal
        raw[[1, 12, 17]] = 0.
        data = ReconstructionData(event)
        ii = data.indices
        row = scored(data, 2, x, model=MODEL, amplitude_channels=ii.tolist(),
                     channel_amplitudes=amplitudes[ii].tolist())
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "pooled.npz"
            result = finalize(data, row, output, pulse_fn=pulse, source_sha256="0"*64,
                              export_backend="internal")
            self.assertEqual(result["status"], "provisional", result["reasons"])
            with np.load(output) as z:
                np.testing.assert_array_equal(z["channel_amplitudes"], amplitudes[ii])
                np.testing.assert_allclose(z["prediction"][ii], signal[ii], rtol=1.e-6, atol=1.e-8)
