import contextlib
import io
import json
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import campaign
import capi_compare
import oracle_blocks
from macos import start


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "report.json"
        self.state = {
            "expires_at_unix": time.time() + 60,
            "config": {"seed": 11, "batch_size": 2, "min_cases": 3,
                       "cases_per_form": 4, "hours": 1},
            "forms": {name: {"status": "pending", "tested": 0} for name in ("add", "mul")},
            "next_form": 0,
        }
        self.enter = contextlib.ExitStack()
        self.addCleanup(self.enter.close)
        self.enter.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.enter.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def schedule(self, run, state=None):
        with patch.object(campaign, "run_batch", side_effect=run):
            return campaign.schedule(["worker"], self.path, state or self.state, 10)

    def test_selected_forms_are_validated_and_bound_to_the_checkpoint(self):
        selected = self.path.with_name("forms.txt")
        argv = ["campaign.py", "--worker", sys.executable, "--output", str(self.path.parent),
                "--forms-file", str(selected)]
        with (patch.object(sys, "argv", argv),
              patch.object(campaign, "signature", return_value={
                  "worker_sha256": "test", "profile_environment": {campaign.AMX_GENERATION: "2"}}),
              patch.object(campaign, "list_forms", return_value=["add", "mul", "sub"]),
              patch.object(campaign, "schedule", return_value=0)):
            for invalid in ("", "sub\nsub\n", "unknown\n"):
                selected.write_text(invalid, encoding="utf-8")
                with self.assertRaises(SystemExit):
                    campaign.main()
                self.assertFalse(self.path.exists())
            selected.write_text("sub\nadd\n", encoding="utf-8")
            self.assertEqual(campaign.main(), 0)
            self.assertEqual(list(json.loads(self.path.read_text())["forms"]), ["sub", "add"])
            self.assertEqual(campaign.main(), 0)
            selected.write_text("mul\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "campaign settings changed"):
                campaign.main()

    def test_round_robin_and_resume_without_repeating_completed_batches(self):
        calls = []

        def run(command, name, seed, count, timeout, probe):
            if len(calls) == 3:
                raise KeyboardInterrupt
            calls.append((name, seed, count))
            return {"status": "pass", "tested": count}

        with self.assertRaises(KeyboardInterrupt):
            self.schedule(run)
        self.assertEqual(calls, [("add", 11, 1), ("mul", 11, 1), ("add", 12, 2)])
        restored = json.loads(self.path.read_text())
        calls.clear()
        self.assertEqual(self.schedule(run, restored), 0)
        self.assertEqual(calls, [("mul", 12, 2), ("add", 14, 1), ("mul", 14, 1)])
        self.assertEqual(restored["status"], "passed")

    def test_mismatch_and_exact_seed_replay(self):
        def run(command, name, seed, count, timeout, probe):
            if name == "mul" and not probe:
                return {"status": "mismatch", "tested": 1, "seed": seed + 1}
            return {"status": "pass", "tested": count}

        self.assertEqual(self.schedule(run), 1)
        self.assertEqual(self.state["forms"]["add"]["tested"], 4)
        with patch.object(campaign, "run_batch", return_value={"status": "mismatch", "tested": 0}) as replay:
            self.assertEqual(campaign.replay(["worker"], self.state, "mul", 3), 1)
            replay.assert_called_once_with(["worker"], "mul", 13, 1, 3, False)

    def test_unsupported_is_visible_and_incomplete(self):
        def run(command, name, seed, count, timeout, probe):
            return {"status": "unsupported", "tested": 0, "reason": "unavailable"}
        self.assertEqual(self.schedule(run), 2)
        self.assertEqual(self.state["forms"]["mul"]["batch"]["count"], 1)

    def test_deadline_kills_unfinished_batch_without_charging_failure(self):
        self.state["expires_at_unix"] = time.time() + 1
        self.assertEqual(self.schedule(subprocess.TimeoutExpired("worker", 1)), 2)
        self.assertEqual(self.state["forms"]["add"], {"status": "pending", "tested": 0})

    def test_sigill_only_counts_as_unsupported_on_probe(self):
        exited = subprocess.CompletedProcess("worker", -signal.SIGILL, "", "")
        with patch.object(campaign, "invoke", return_value=exited):
            self.assertEqual(campaign.run_batch([], "form", 0, 1, 10, True)["status"], "unsupported")
            self.assertEqual(campaign.run_batch([], "form", 0, 1, 10, False)["status"], "error")

    def test_protocol_rejects_partial_success_and_changed_support(self):
        for result in ({"status": "pass", "tested": 1}, {"status": "unsupported", "tested": 0},
                       {"status": "mismatch", "tested": 0, "seed": 777}):
            with self.subTest(result=result), patch.object(campaign, "invoke", return_value=
                    subprocess.CompletedProcess("worker", 0, json.dumps(result), "")):
                self.assertEqual(campaign.run_batch([], "form", 0, 2, 10, False)["status"], "error")

    def test_real_worker_subprocess(self):
        worker = self.path.with_name("worker.py")
        worker.write_text("import json, sys\n"
                          "if sys.argv[1] == 'list': print('add')\n"
                          "else: print(json.dumps({'status':'pass','tested':int(sys.argv[4])}))\n")
        command = [sys.executable, str(worker)]
        self.assertEqual(campaign.list_forms(command, 10), ["add"])
        self.assertEqual(campaign.run_batch(command, "add", 0, 99, 10, False),
                         {"status": "pass", "tested": 99})

    def test_profile_changes_invalidate_resume_and_replay_warns(self):
        worker = self.path.with_name("worker")
        worker.write_bytes(b"fixture")
        args = ["campaign.py", "--worker", str(worker), "--output", self.directory.name]
        with patch.object(campaign, "list_forms", return_value=["add"]), \
                patch.object(campaign, "run_batch", return_value={"status": "unsupported", "tested": 0}):
            with patch.dict(campaign.os.environ, {"ARM64_HW_PRSV": "0"}), patch.object(sys, "argv", args):
                self.assertEqual(campaign.main(), 2)
            with patch.dict(campaign.os.environ, {"ARM64_HW_PRSV": "1"}):
                with patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "changed"):
                    campaign.main()
                warning = io.StringIO()
                with patch.object(sys, "argv", args + ["--replay", "add"]), contextlib.redirect_stderr(warning):
                    self.assertEqual(campaign.main(), 2)
                self.assertIn("profile_environment", warning.getvalue())

    def test_amx_brand_selection_override_and_legacy_resume(self):
        key = campaign.AMX_GENERATION
        out = self.path.parent
        with patch.dict(campaign.os.environ):
            campaign.os.environ.pop(key, None)
            for n, suffix in enumerate(("", " Pro", " Max", " Ultra", " Pro"), start=1):
                result = subprocess.CompletedProcess("sysctl", 0, f"Apple M{n}{suffix}\n", "")
                with patch.object(campaign, "invoke", return_value=result):
                    self.assertEqual(campaign.macos_amx_generation(out), str(n))
            with patch.object(campaign, "invoke", return_value=subprocess.CompletedProcess("sysctl", 0, "Apple M12", "")):
                with self.assertRaisesRegex(ValueError, "unrecognized"):
                    campaign.macos_amx_generation(out)
                with campaign.amx_profile("4"):
                    self.assertEqual(campaign.macos_amx_generation(out), "4")
            for bad in ("", "0", "6", "M5"):
                with patch.dict(campaign.os.environ, {key: bad}), self.assertRaisesRegex(ValueError, key):
                    campaign.macos_amx_generation(out)
            worker = out / "fixture"
            worker.touch()
            identity = campaign.signature(worker)
            del identity["profile_environment"][key]
            campaign.save(out / "fcsel-seed-0.json", {"identity": identity, "forms": {}})
            self.assertEqual(campaign.macos_amx_generation(out), "2")
            with patch.object(campaign, "run_batch", side_effect=AssertionError):
                start.record_fcsel(out, worker)

    def test_amx_failure_replay_uses_checkpoint_generation(self):
        key = campaign.AMX_GENERATION
        worker = self.path.with_name("worker")
        worker.touch()
        args = ["campaign.py", "--worker", str(worker), "--output", self.directory.name]
        with patch.dict(campaign.os.environ), patch.object(campaign, "list_forms", return_value=["amx_probe"]), \
                patch.object(campaign, "run_batch", return_value={"status": "unsupported", "tested": 0}):
            campaign.os.environ[key] = "5"
            with patch.object(sys, "argv", args):
                self.assertEqual(campaign.main(), 2)
            del campaign.os.environ[key]
            with patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "changed"):
                campaign.main()
            observed = []
            with patch.object(sys, "argv", args + ["--replay", "amx_probe"]), \
                    patch.object(campaign, "replay", side_effect=lambda *unused: observed.append(campaign.os.environ[key])):
                campaign.main()
                self.assertNotIn(key, campaign.os.environ)
                with campaign.amx_profile("4"):
                    campaign.main()
            self.assertEqual(observed, ["5", "4"])

    def test_launcher_sets_generation_before_any_worker_or_day_process(self):
        key = campaign.AMX_GENERATION
        seen = []
        def capture_stage(*args, **kwargs):
            seen.append(campaign.os.environ[key])
            return {"status": "pass"}
        with patch.dict(campaign.os.environ), patch.object(sys, "argv", ["start.py", "--output", self.directory.name]), \
                patch.object(start.platform, "system", return_value="Darwin"), \
                patch.object(start.platform, "machine", return_value="arm64"), \
                patch.object(campaign, "invoke", return_value=subprocess.CompletedProcess("sysctl", 0, "Apple M5 Pro", "")), \
                patch.object(campaign, "run_batch", side_effect=capture_stage), \
                patch.object(start, "record_fcsel", side_effect=capture_stage), \
                patch.object(start.subprocess, "call", side_effect=lambda *unused: seen.append(campaign.os.environ[key]) or 0):
            campaign.os.environ.pop(key, None)
            self.assertEqual(start.main(), 0)
            self.assertEqual(seen, ["5", "5", "5"])
            self.assertNotIn(key, campaign.os.environ)

    def test_block_oracle_replay_restores_saved_and_historical_amx_generation(self):
        key = campaign.AMX_GENERATION
        entry = {"name": "amx_test", "word": "00000001", "blocks": [["a"*64, "b"*64]],
                 "witness": oracle_blocks.base64.b64encode(oracle_blocks.RECORD.pack(1, *([0]*18))).decode()}
        oracle = {"format": oracle_blocks.FORMAT, "first": 0, "block_size": 1, "block_count": 1,
                  "profile": "m5-pro", "environment": {"ARM64_HW_FP_PROFILE": "m5-pro",
                  "ARM64_HW_PRSV": None, "ARM64_HW_APFLG": None}, "forms": [entry],
                  "catalog_sha256": "0"*64, "source": {}}
        path = self.path.with_suffix(".gz")
        with patch.dict(campaign.os.environ, {key: "1"}), \
                patch.object(oracle_blocks, "observe", return_value=entry) as observed:
            for gen in (None, "5"):
                if gen:
                    oracle["environment"][key] = gen
                oracle_blocks.write_document(path, oracle)
                args = oracle_blocks.argparse.Namespace(oracle=path, worker=Path(sys.executable), jobs=1,
                                                         output=self.path.with_name("replay.gz"))
                self.assertEqual(oracle_blocks.replay(args), 0)
                self.assertEqual(observed.call_args.args[-1][key], gen or "2")
            oracle["environment"][key] = "6"
            oracle_blocks.write_document(path, oracle)
            with self.assertRaisesRegex(ValueError, key):
                oracle_blocks.load_oracle(path)

    def test_capi_catalog_excludes_composite_amx_sequences(self):
        self.assertIn("add_x", capi_compare.catalog())
        self.assertFalse(any(name.startswith("amx_") for name in capi_compare.catalog()))

    def test_parallel_resume_refills_slots_and_preserves_legacy_checkpoint(self):
        worker = self.path.with_name("worker")
        worker.write_bytes(b"fixture")
        config = self.state["config"]
        config["cases_per_form"] = 8
        previous_finding = {"status": "unsupported", "tested": 0,
                            "batch": {"seed": 11, "count": 1, "probe": True},
                            "result": {"status": "unsupported", "tested": 0, "reason": "SIGILL"}}
        self.state.update(version=1, identity=campaign.signature(worker), status="running",
                          started_at_unix=self.state["expires_at_unix"] - 3600)
        self.state["forms"] = {"add": {"status": "pass", "tested": 2},
                               "mul": {"status": "pass", "tested": 1},
                               "unavailable": previous_finding}
        campaign.save(self.path, self.state)
        calls = {"add": [], "mul": []}
        active = set()
        lock = threading.Lock()
        add_started = threading.Event()
        mul_refilled = threading.Event()

        def run(command, name, seed, count, timeout, probe):
            with lock:
                self.assertNotIn(name, active)
                self.assertFalse(probe)
                active.add(name)
                calls[name].append((seed, count))
            try:
                if name == "add":
                    add_started.set()
                    self.assertTrue(mul_refilled.wait(timeout=5), "slow batch blocked other forms")
                    return {"status": "mismatch", "tested": 1, "seed": seed + 1}
                if seed == 12:
                    self.assertTrue(add_started.wait(timeout=5), "batches never overlapped")
                if seed == 15:
                    mul_refilled.set()
                return {"status": "pass", "tested": count}
            finally:
                with lock:
                    active.remove(name)

        args = ["campaign.py", "--worker", str(worker), "--output", self.directory.name,
                "--seed", "11", "--hours", "1", "--min-cases", "3", "--cases-per-form", "8",
                "--jobs", "3", "--batch-size", "3"]
        with patch.object(sys, "argv", args), patch.object(campaign, "run_batch", side_effect=run):
            self.assertEqual(campaign.main(), 1)
        final = json.loads(self.path.read_text())
        self.assertEqual(calls, {"add": [(13, 3)], "mul": [(12, 3), (15, 3), (18, 1)]})
        for key in ("started_at_unix", "expires_at_unix", "identity", "config"):
            self.assertEqual(final[key], self.state[key])
        self.assertEqual(final["execution"], {"jobs": 3, "batch_size": 3})
        self.assertEqual(final["forms"]["unavailable"], previous_finding)
        self.assertEqual(final["forms"]["mul"]["tested"], 8)
        self.assertEqual(final["forms"]["add"]["tested"], 3)
        self.assertEqual(final["summary"]["passing_comparisons"], 11)
        with patch.object(campaign, "run_batch", return_value={"status": "mismatch", "tested": 0}) as replay:
            self.assertEqual(campaign.replay(["worker"], final, "add", 3), 1)
            replay.assert_called_once_with(["worker"], "add", 14, 1, 3, False)

    def test_parallel_deadline_keeps_finished_batch_and_leaves_timed_out_probe_pending(self):
        worker = self.path.with_name("worker")
        worker.write_bytes(b"fixture")
        args = ["campaign.py", "--worker", str(worker), "--output", self.directory.name,
                "--hours", "0.0003", "--cases-per-form", "1", "--jobs", "2"]

        def run(command, name, seed, count, timeout, probe):
            if name == "mul":
                time.sleep(timeout)
                raise subprocess.TimeoutExpired("worker", timeout)
            return {"status": "pass", "tested": count}

        with patch.object(sys, "argv", args), patch.object(campaign, "list_forms", return_value=["mul", "add"]), \
                patch.object(campaign, "run_batch", side_effect=run):
            self.assertEqual(campaign.main(), 2)
        final = json.loads(self.path.read_text())
        self.assertEqual(final["stop_reason"], "deadline")
        self.assertEqual(final["forms"]["add"], {"status": "pass", "tested": 1})
        self.assertEqual(final["forms"]["mul"], {"status": "pending", "tested": 0})

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux resource controls")
    def test_worker_has_no_core_dump_allowance(self):
        command = [sys.executable, "-c", "import resource; print(resource.getrlimit(resource.RLIMIT_CORE))"]
        self.assertEqual(campaign.invoke(command, 10).stdout.strip(), "(0, 0)")


if __name__ == "__main__":
    unittest.main()
