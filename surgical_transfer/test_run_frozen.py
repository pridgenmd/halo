"""CPU-only routing checks. The external evaluator is replaced in every test."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_frozen as runner


class TestFrozenEntry(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.out = self.base / "new"
        self.enterContext(
            patch.dict(
                runner.os.environ,
                {
                    "HALO_JUDGE_BOOTSTRAPPED": "1",
                    "TRAINED_WEIGHTS": d.name,
                    "BASE_WEIGHTS": d.name,
                    "HF_TOKEN": "",
                    "SURROL_SOURCE": "",
                },
                clear=True,
            )
        )
        self.enterContext(patch.object(runner, "prepare_source", return_value=self.base))
        self.enterContext(patch.object(runner, "provision", return_value=None))
        self.verify = self.enterContext(patch.object(runner.judge, "verified_checkpoint"))
        self.d1 = self.enterContext(
            patch.object(
                runner.subprocess,
                "check_output",
                return_value=json.dumps(
                    {
                        "reserved_attempts": 0,
                        "scope_png_bytes": 11046,
                        "development_layout": "32736be7bf958d6ab144223894ac6c46e3823273c09ef352b82289091750b766",
                    }
                ),
            )
        )
        self.execute = self.enterContext(patch.object(runner.subprocess, "run"))

    def call(self, *args):
        with patch.object(runner.sys, "argv", ["run_frozen.py", *args, "--output", str(self.out)]):
            runner.main()

    def test_failed_preflight_stops_before_weights(self):
        self.d1.return_value = '{"reserved_attempts":1}'
        with self.assertRaises(ValueError):
            self.call("score", "--model", "trained", "--development")
        self.verify.assert_not_called()
        self.execute.assert_not_called()

    def test_no_implicit_evaluation(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.call("score", "--model", "base")
        self.d1.assert_not_called()
        self.execute.assert_not_called()

    def test_existing_receipt_is_preserved(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            self.call("pair")
        self.execute.assert_not_called()

    def test_overlay_only_in_offline_children(self):
        runner.os.environ["PYTHONPATH"] = "/original"
        runner.provision.return_value = self.base
        self.call("score", "--model", "trained", "--development")
        for child in (self.d1, self.execute):
            env = child.call_args.kwargs["env"]
            self.assertEqual(env["PYTHONPATH"], str(self.base) + ":/original")
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(runner.os.environ["PYTHONPATH"], "/original")

    def test_changed_image_stops_before_weights(self):
        self.d1.return_value = self.d1.return_value.replace("11046", "11047")
        with self.assertRaises(ValueError):
            self.call("score", "--model", "trained", "--development")
        self.verify.assert_not_called()
        self.execute.assert_not_called()

    def test_prepare_verifies_both_without_scoring(self):
        with (
            patch.object(runner.sys, "argv", ["run_frozen.py", "prepare"]),
            patch("sys.stdout.write") as report,
        ):
            runner.main()
        frozen = runner.judge.read(runner.HERE / "freeze.json")
        self.assertEqual([call.args[1] for call in self.verify.call_args_list], [frozen["base"], frozen["trained"]])
        result = json.loads(report.call_args.args[0])
        self.assertFalse(result["inference"])
        self.assertEqual(result["reserved_attempts"], 0)
        self.execute.assert_not_called()

    def test_prepare_never_takes_a_seed(self):
        with (
            patch("sys.stderr"),
            patch.object(runner.sys, "argv", ["run_frozen.py", "prepare", "--seed", "1"]),
            self.assertRaises(SystemExit),
        ):
            runner.main()
        self.d1.assert_not_called()
        self.execute.assert_not_called()

    def test_cached_model_is_checked_once_in_the_wrapper(self):
        del runner.os.environ["TRAINED_WEIGHTS"]
        candidate = self.base / "candidate"
        candidate.mkdir()
        with patch.object(runner, "cache_root", return_value=self.base):
            self.call("score", "--model", "trained", "--development")
        self.verify.assert_called_once_with(str(candidate), runner.judge.read(runner.HERE / "freeze.json")["trained"])
        self.execute.assert_called_once()

    def test_cache_mismatch_stops_before_scoring(self):
        del runner.os.environ["TRAINED_WEIGHTS"]
        (self.base / "candidate").mkdir()
        self.verify.side_effect = ValueError("wrong weights")
        with patch.object(runner, "cache_root", return_value=self.base), self.assertRaises(ValueError):
            self.call("score", "--model", "trained", "--development")
        self.execute.assert_not_called()

    def test_pair_uses_explicit_freeze(self):
        self.call("pair")
        self.execute.assert_called_once()
        command = self.execute.call_args.args[0]
        self.assertEqual(command[-2:], ["--freeze", runner.HERE / "freeze.json"])
        self.assertIn("--base", command)
        self.assertIn("--trained", command)

    def test_development_only(self):
        self.call("score", "--model", "trained", "--development")
        self.verify.assert_called_once_with(
            str(self.base.resolve()), runner.judge.read(runner.HERE / "freeze.json")["trained"]
        )
        command = self.execute.call_args.args[0]
        self.assertEqual(command[-1], "--development")
        self.assertNotIn("pair", command)

    def test_tampered_adapter_is_rejected(self):
        folder = self.base / "sft"
        folder.mkdir()
        (folder / "adapter_config.json").write_text("{}")
        with self.assertRaises(ValueError):
            runner.verify_adapters(self.base, runner.judge.read(runner.HERE / "freeze.json"))
        self.execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
