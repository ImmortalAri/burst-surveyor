"""Exercise the installed CLI, synthetic example and output schemas."""

import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PublicContractTests(unittest.TestCase):
    def test_example_roundtrip_with_unicode_and_legacy_console(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = Path(tmp) / "observation-α.npz"
            env = dict(os.environ, PYTHONIOENCODING="cp1252")
            argv = [sys.executable, "-m", "burstsurveyor"]
            created = subprocess.run(
                argv + ["example", str(name)], capture_output=True, check=True, env=env
            )
            self.assertEqual(
                Path(json.loads(created.stdout)["synthetic_input"]), name.resolve()
            )
            info = subprocess.run(
                argv + ["inspect", str(name)], capture_output=True, check=True, env=env
            )
            self.assertEqual(json.loads(info.stdout)["shape"], [64, 144])
            refused = subprocess.run(
                argv + ["example", str(name)], capture_output=True, env=env
            )
            self.assertNotEqual(refused.returncode, 0)

    def test_cli_identity_and_help(self):
        command = [sys.executable, "-m", "burstsurveyor"]
        help_text = subprocess.check_output(command + ["--help"], text=True)
        self.assertNotIn("--version", help_text)
        self.assertIn("Automated fitting", help_text)
        for subcommand in ("fit", "verify", "inspect", "review", "plot", "diagnose", "doctor"):
            self.assertRegex(help_text, rf"(?m)^\s+{subcommand}\s+\S")
        doctor = json.loads(subprocess.check_output(command + ["doctor"]))
        self.assertEqual(doctor["product"], "burst surveyor")
        self.assertNotIn("version", doctor)

    @unittest.skipUnless(find_spec("fitburst"), "folded profiles use the optional FitBurst exporter")
    def test_folded_profile_uses_pulsar_selection_on_fit_and_resume(self):
        import numpy as np

        from burstsurveyor.cli import _parser, _run
        from burstsurveyor import verify
        from test_circular import fixture

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "folded.npz"
            fit = Path(tmp) / "fit"
            event, _ = fixture()
            np.savez(source, data_full=event.raw, metadata=json.dumps(event.grid))
            args = ["fit", str(source), str(fit), "--mode", "pulsar", "--workers", "1"]
            _run(_parser().parse_args(args))
            result = verify(fit)
            self.assertEqual(result["exported"], 1)
            self.assertEqual(result["exporter"], "fitburst")
            record = json.loads((fit / result["events"][0]["primary_receipt"]).read_text())
            self.assertEqual(record["mode"], "pulsar")
            self.assertEqual(record["pulsar_review"]["selected_n"], result["events"][0]["components"])

            _run(_parser().parse_args([*args, "--resume"]))
            self.assertEqual(verify(fit), result)

    def test_results_schema(self):
        out = subprocess.check_output([sys.executable, "-m", "burstsurveyor", "schema", "results"])
        schema = json.loads(out)
        self.assertEqual(schema["properties"]["schema_version"]["const"], 1)

    def test_supplied_example_is_bound_to_expected_result(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        expected = json.loads((root / "expected.json").read_text())
        digest = hashlib.sha256((root / expected["input"]).read_bytes()).hexdigest()
        self.assertEqual(digest, expected["source_sha256"])
