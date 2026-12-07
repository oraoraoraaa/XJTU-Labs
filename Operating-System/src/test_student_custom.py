"""学生本人补充测试。每模块至少一项反例/边界测试，不能只复制公开样例。"""

import struct
import unittest

from students.memory import parse_proc_faults, analyze_memory_patterns
from students.filesystem import parse_inotify_buffer
from students.process import parse_cpu
from students.algorithms import disk_allocate, scheduler


class MyExperiments(unittest.TestCase):
    def test_memory_case(self):
        # Temporal reuse (interval=2.0) with zero spatial adjacency (ratio=0.0)
        res = analyze_memory_patterns([10, 50, 10, 50])
        self.assertEqual(res["data"]["mean_reuse_interval"], 2.0)
        self.assertEqual(res["data"]["adjacent_page_ratio"], 0.0)

        # /proc/PID/stat with nested parentheses and spaces in comm
        faults = parse_proc_faults(
            "4242 (my (weird) app 2) S 1000 4242 1000 0 -1 4194304 1280 55 14 2 10 3"
        )
        self.assertEqual(faults, {"minor_faults": 1280, "major_faults": 14})

    def test_filesystem_case(self):
        # External fragmentation counterexample on 24 blocks with default DISK_OPS:
        # contiguous fails create D 7 with rollback (free_blocks=10, largest_free_run=5 -> 0.5)
        contig = disk_allocate("contiguous", 24)
        self.assertFalse(contig["log"][-1]["success"])
        self.assertEqual(contig["log"][-2]["map"], contig["log"][-1]["map"])
        self.assertAlmostEqual(contig["log"][-1]["free_run_fragmentation"], 0.5)

        # indexed fits D exactly (1 index block + 7 data blocks = 8 free blocks -> 0 left)
        indexed = disk_allocate("indexed", 24)
        self.assertTrue(indexed["log"][-1]["success"])
        self.assertEqual(indexed["log"][-1]["free_blocks"], 0)
        self.assertEqual(indexed["log"][-1]["index_block"], 9)

        # Multi-event binary inotify buffer decoding
        buf1 = struct.pack("iIII", 1, 0x20, 0, 12) + b"notes.txt\x00\x00\x00"
        buf2 = struct.pack("iIII", 1, 0x02 | 0x08, 0, 12) + b"sample.csv\x00\x00"
        events, overflow = parse_inotify_buffer(buf1 + buf2)
        self.assertFalse(overflow)
        self.assertEqual(
            events,
            [
                {"name": "notes.txt", "events": ["OPEN"]},
                {"name": "sample.csv", "events": ["MODIFY", "CLOSE"]},
            ],
        )

    def test_process_case(self):
        # Simultaneous arrival + alternating CPU/IO bursts under RR(quantum=1)
        res = scheduler(
            [
                {"id": "A", "arrival": 0, "bursts": [2, 2, 1]},
                {"id": "B", "arrival": 0, "burst": 2},
            ],
            algorithm="RR",
            quantum=1,
        )
        by_id = {j["id"]: j for j in res["jobs"]}
        self.assertEqual(by_id["A"]["io_time"], 2)
        self.assertEqual(by_id["A"]["waiting"], 1)
        self.assertEqual(by_id["A"]["max_ready_wait"], 1)
        self.assertEqual(by_id["A"]["turnaround"], 6)
        self.assertEqual(by_id["B"]["turnaround"], 4)
        self.assertIn({"id": "IDLE", "start": 4, "end": 5}, res["timeline"])

        # Incomplete /proc/stat cpu line must raise ValueError
        with self.assertRaises(ValueError):
            parse_cpu("cpu 100 20 30")


if __name__ == "__main__":
    unittest.main()
