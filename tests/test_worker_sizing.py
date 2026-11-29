"""CPU/memory admission and child-process runtime settings."""

from pathlib import Path
import os
import tempfile
import sys
import unittest
from unittest.mock import Mock, patch

from burstsurveyor import _cgroups, _dispatch
from burstsurveyor.cli import _parser


MIB = _dispatch.MIB


def events(count):
    return [{"input_bytes": 1024, "expanded_bytes": 1024} for _ in range(count)]


def child_settings(_):
    import numpy as np
    from threadpoolctl import threadpool_info

    np.dot([1.0], [2.0])
    return {
        "pid": os.getpid(),
        "backend": os.environ["MPLBACKEND"],
        "threads": [os.environ[name] for name in _dispatch._THREAD_ENV],
        "blas": [lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"],
    }


class WorkerSizingTests(unittest.TestCase):
    def test_automatic_count_respects_cpu_memory_and_roster(self):
        with patch.object(_dispatch, "cpu_capacity", return_value=8):
            self.assertEqual(_dispatch.worker_count(events(20), "auto", 16_000 * MIB), 8)
            self.assertEqual(_dispatch.worker_count(events(20), "auto", 1_280 * MIB), 2)
            self.assertEqual(_dispatch.worker_count(events(1), "auto", 16_000 * MIB), 1)
            self.assertEqual(_dispatch.worker_count(events(3), "auto", 16_000 * MIB), 3)
            self.assertEqual(_dispatch.worker_count(events(10), "auto", 512 * MIB), 1)
            self.assertEqual(_dispatch.worker_count(events(20), 10, 16_000 * MIB), 10)
            self.assertEqual(_dispatch.worker_count(events(20), 10, 1_280 * MIB), 2)
        self.assertEqual(_dispatch.reserve_bytes(10_000 * MIB), 1_000 * MIB)

    def test_heterogeneous_estimates_do_not_block_smaller_jobs(self):
        candidates = events(3)
        candidates[0]["expanded_bytes"] = 4096 * MIB
        with patch.object(_dispatch, "cpu_capacity", return_value=20):
            self.assertEqual(_dispatch.worker_count(candidates, "auto", 1_280 * MIB), 2)

    def test_affinity_and_process_cpu_count_fallback(self):
        with patch.object(_cgroups, "cpu_limit", side_effect=lambda n: n):
            with patch.object(os, "sched_getaffinity", create=True, return_value={1, 3, 5}):
                self.assertEqual(_dispatch.cpu_capacity(), 3)
            with (patch.object(os, "sched_getaffinity", create=True, side_effect=OSError),
                  patch.object(os, "process_cpu_count", create=True, return_value=2)):
                self.assertEqual(_dispatch.cpu_capacity(), 2)
            with (patch.object(os, "sched_getaffinity", create=True, side_effect=OSError),
                  patch.object(os, "process_cpu_count", create=True, return_value=None),
                  patch.object(os, "cpu_count", return_value=4)):
                self.assertEqual(_dispatch.cpu_capacity(), 4)

    def test_numeric_override_and_defaults(self):
        parser = _parser()
        for command in ("fit", "prepare"):
            self.assertEqual(parser.parse_args([command, "a", "b"]).workers, "auto")
            self.assertEqual(parser.parse_args([command, "a", "b", "--workers", "auto"]).workers, "auto")
            self.assertEqual(parser.parse_args([command, "a", "b", "--workers", "12"]).workers, 12)
        for value in (False, 0, -1, "invalid", 2.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _dispatch.worker_setting(value)

    def test_single_worker_runs_in_the_coordinator(self):
        for count, setting in [(1, "auto"), (3, 1)]:
            with (self.subTest(count=count, setting=setting),
                  patch.object(_dispatch, "ProcessPoolExecutor", side_effect=AssertionError),
                  patch.object(_dispatch, "ThreadPoolExecutor", side_effect=AssertionError),
                  patch.object(_dispatch, "available_bytes", return_value=8_000*MIB)):
                pids = []
                stats = _dispatch.dispatch(events(count), setting, lambda entry: entry, lambda _: os.getpid(),
                                           lambda event, task, pid: pids.append(pid))
                self.assertEqual(pids, [os.getpid()] * count)
                self.assertEqual(stats["worker_limit"], 1)

    def test_multiple_workers_use_one_blas_thread_and_agg(self):
        results = []
        with patch.object(_dispatch, "available_bytes", return_value=8192 * MIB):
            stats = _dispatch.dispatch(events(2), 2, lambda event: event, child_settings,
                                       lambda _, task, result: results.append(result))
        self.assertEqual(stats["peak_active"], 2)
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertNotEqual(result["pid"], os.getpid())
            self.assertEqual(result["backend"], "Agg")
            self.assertEqual(set(result["threads"]), {"1"})
            self.assertTrue(all(n == 1 for n in result["blas"]))

    def test_worker_exit_waits_outside_spawn_lock_and_reaps_inside(self):
        process = Mock()
        process.join.side_effect = lambda: self.assertTrue(_dispatch._SPAWN_LOCK.locked())
        process.close.side_effect = lambda: self.assertTrue(_dispatch._SPAWN_LOCK.locked())

        def ready(handles, timeout):
            self.assertEqual(handles, [process.sentinel])
            self.assertFalse(_dispatch._SPAWN_LOCK.locked())
            return handles

        with patch.object(_dispatch, "wait_for_sentinel", side_effect=ready):
            _dispatch._close_worker(process)
        process.join.assert_called_once()
        process.close.assert_called_once()
        process.terminate.assert_not_called()

    def test_spawn_environment_restores_parent(self):
        with patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "6", "MPLBACKEND": "test-parent"}):
            before = dict(os.environ)
            with self.assertRaises(ValueError), _dispatch._spawn_environment():
                for key in _dispatch._THREAD_ENV:
                    self.assertEqual(os.environ[key], "1")
                self.assertEqual(os.environ["MPLBACKEND"], "Agg")
                raise ValueError("simulate spawn failure")
            self.assertEqual(dict(os.environ), before)


class CgroupTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "Linux mount paths require POSIX syntax")
    def test_v1_and_v2_mounts_map_to_the_current_job_and_ancestors(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "platform", "linux"):
            proc = Path(tmp)
            (proc / "cgroup").write_text("0::/jobs/me/job\n2:cpu,cpuacct:/team/me\n3:memory:/private\n")
            (proc / "mountinfo").write_text(
                "10 2 0:25 /jobs /mnt/unified rw - cgroup2 cgroup rw\n"
                "20 2 0:21 /team /mnt/cpu rw - cgroup cgroup rw,cpu,cpuacct\n"
                "30 2 0:23 / /mnt/memory rw - cgroup cgroup rw,memory\n"
            )
            self.assertEqual(list(_cgroups._directories("cpu", proc)), [
                ("cgroup2", Path("/mnt/unified/me/job")),
                ("cgroup2", Path("/mnt/unified/me")),
                ("cgroup2", Path("/mnt/unified")),
                ("cgroup", Path("/mnt/cpu/me")),
                ("cgroup", Path("/mnt/cpu")),
            ])
            self.assertIn(("cgroup", Path("/mnt/memory/private")), list(_cgroups._directories("memory", proc)))

    def test_nested_v1_and_v2_limits_and_host_available_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind, limit, usage in [("cgroup", "memory.limit_in_bytes", "memory.usage_in_bytes"),
                                       ("cgroup2", "memory.max", "memory.current")]:
                with self.subTest(kind=kind):
                    parent = root / kind
                    child = parent / "job"
                    child.mkdir(parents=True)
                    (parent / limit).write_text(str(2_000*MIB))
                    (parent / usage).write_text(str(1_200*MIB))
                    (child / limit).write_text(str(1_500*MIB))
                    (child / usage).write_text(str(100*MIB))
                    with patch.object(_cgroups, "_directories", return_value=[(kind, child), (kind, parent)]):
                        pairs = _cgroups.memory_files()
                    with patch.object(_dispatch.psutil, "virtual_memory") as memory:
                        memory.return_value.available = 4_000*MIB
                        self.assertEqual(_dispatch.available_bytes(pairs), 800*MIB)
                        memory.return_value.available = 500*MIB
                        self.assertEqual(_dispatch.available_bytes(pairs), 500*MIB)
                    (child / limit).write_text("max")
                    (parent / usage).write_text(str(2_100*MIB))
                    self.assertEqual(_cgroups.available_memory(4_000*MIB, pairs), 0)

    def test_cpu_quota_counts_partial_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = Path(tmp)
            with patch.object(_cgroups, "_directories", return_value=[("cgroup2", group)]):
                (group / "cpu.max").write_text("150000 100000")
                self.assertEqual(_cgroups.cpu_limit(8), 2)
                (group / "cpu.max").write_text("max 100000")
                self.assertEqual(_cgroups.cpu_limit(8), 8)
            with patch.object(_cgroups, "_directories", return_value=[("cgroup", group)]):
                (group / "cpu.cfs_quota_us").write_text("200000")
                (group / "cpu.cfs_period_us").write_text("100000")
                self.assertEqual(_cgroups.cpu_limit(8), 2)
