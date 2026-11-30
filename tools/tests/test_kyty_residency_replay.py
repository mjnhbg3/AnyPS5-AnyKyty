import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kyty_residency_replay as residency


def decision(**updates):
    return {"type": "decision", "version": 1, "mirror": 1, "decision": 1, "t_ns": 100,
            "over": 8192, "slots": 2, "block_bytes": 4096,
            "candidates": [[4, 0, 40, False, False], [7, 1, 10, False, False], [8, 1, 20, False, False]],
            "chunks": [[1, True], [2, True]], "chosen": [4], **updates}


def capture(*records):
    return io.StringIO("unrelated log line\n" + "".join(
        f"184: {residency.PREFIX}{json.dumps(record)}\n" for record in records))


def bind(t_ns, block_count, duration_ns, **details):
    return {"type": "bind", "version": 1, "mirror": 1, "t_ns": t_ns, "block_count": block_count,
            "duration_ns": duration_ns, **details}


def unbind(t_ns, block_count, **details):
    return {"type": "unbind", "version": 1, "mirror": 1, "t_ns": t_ns, "block_count": block_count,
            "local_freed_bytes": 0, "host_freed_bytes": 0, **details}


class ResidencyReplayTests(unittest.TestCase):
    def test_recency_ranks_whole_chunks_under_the_same_budget(self):
        row = residency.replay(capture(decision()))["snapshots"][0]
        self.assertEqual(row["current"], {"blocks": [4], "selected_block_bytes": 4096,
                                         "whole_local_chunk_bytes": 8192, "whole_host_chunk_bytes": 0})
        self.assertEqual(row["recency_first"], {"blocks": [7, 8], "selected_block_bytes": 8192,
                                               "whole_local_chunk_bytes": 8192, "whole_host_chunk_bytes": 0})
        self.assertEqual(row["adaptive"], row["current"])

    def test_device_address_priority_is_retained(self):
        row = residency.replay(capture(decision(candidates=[
            [4, 0, 40, False, False], [7, 1, 10, True, False], [8, 1, 20, False, False],
        ])))["snapshots"][0]
        self.assertEqual(row["recency_first"], row["current"])

    def test_host_only_reclaim_keeps_device_address_chunks_and_partial_chunks(self):
        row = residency.replay(capture(decision(over=0, chunks=[[1, False], [1, False], [2, False], [1, True]],
            candidates=[[0, 0, 3, False, True], [1, 1, 1, True, True], [2, 2, 1, False, True],
                        [3, 3, 0, False, False]], chosen=[0])))["snapshots"][0]
        self.assertEqual(row["current"], {"blocks": [0], "selected_block_bytes": 4096,
                                         "whole_local_chunk_bytes": 0, "whole_host_chunk_bytes": 8192})
        self.assertEqual(row["recency_first"], row["current"])

    def test_spare_slots_and_unlocated_blocks_do_not_claim_physical_bytes(self):
        record = decision(over=8192, chunks=[[2, True], [1, True]],
                          candidates=[[0, 0, 8, False, False], [5, residency.NO_CHUNK, 1, False, False]], chosen=[0])
        limited = residency.replay(capture(record))["snapshots"][0]["current"]
        record = {**record, "over": 12288, "chosen": [0, 5]}
        greater = residency.replay(capture(record))["snapshots"][0]["current"]
        self.assertEqual(limited["selected_block_bytes"], 4096)
        self.assertEqual(greater["selected_block_bytes"], 8192)
        self.assertEqual(greater["whole_local_chunk_bytes"], 0)

    def test_empty_candidate_snapshot_needs_no_victims_under_pressure(self):
        row = residency.replay(capture(decision(candidates=[], chunks=[], chosen=[])))["snapshots"][0]
        self.assertEqual(row["current"], {"blocks": [], "selected_block_bytes": 0,
                                         "whole_local_chunk_bytes": 0, "whole_host_chunk_bytes": 0})
        self.assertEqual(row["recency_first"], row["current"])

    def test_pressure_context_is_optional_and_requires_all_three_counters(self):
        context = {"frame": 17, "heap_usage": 19340, "heap_target": 16000}
        result = residency.replay(capture(decision(**context), decision(mirror=2)))["snapshots"]
        self.assertEqual({field: result[0][field] for field in context}, context)
        self.assertTrue(context.keys().isdisjoint(result[1]))
        for field in context:
            partial = {key: value for key, value in context.items() if key != field}
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, "pressure context requires"):
                residency.replay(capture(decision(**partial)))
            invalid = {**context, field: -1}
            with self.subTest(invalid=field), self.assertRaisesRegex(ValueError, f"invalid {field}"):
                residency.replay(capture(decision(**invalid)))

    def test_reclaim_and_local_selection_are_independently_capped(self):
        candidates = [[block, block // 2, block // 2 + 1, False, block >= 6] for block in range(12)]
        row = residency.replay(capture(decision(over=1 << 34, block_bytes=128 << 20,
            chunks=[[2, True]] * 3 + [[2, False]] * 3, candidates=candidates,
            chosen=[0, 1, 2, 3, 6, 7, 8, 9])))["snapshots"][0]
        self.assertEqual(row["current"]["whole_local_chunk_bytes"], residency.MAX_BYTES)
        self.assertEqual(row["current"]["whole_host_chunk_bytes"], residency.MAX_BYTES)
        self.assertEqual(row["recency_first"], row["current"])

    def test_observed_events_and_capture_limits_stay_separate_from_estimates(self):
        bind = {"version": 1, "type": "bind", "mirror": 2, "t_ns": 80, "block_count": 8, "duration_ns": 73}
        unbind = {"version": 1, "type": "unbind", "mirror": 1, "t_ns": 101, "block_count": 2,
                  "local_freed_bytes": 0, "host_freed_bytes": 32}
        limit = {"version": 1, "type": "limit", "mirror": 1, "reason": "bytes"}
        result = residency.replay(capture(bind, decision(), decision(mirror=2), unbind, limit))
        self.assertEqual(result["observed_events"], [{k: v for k, v in event.items() if k != "version"}
                                                      for event in (bind, unbind)])
        self.assertEqual(result["limits"], [{"mirror": 1, "reason": "bytes"}])
        self.assertEqual([(row["mirror"], row["decision"]) for row in result["snapshots"]], [(1, 1), (2, 1)])

    def test_adaptive_ranking_uses_only_earlier_completions_and_apportions_batch_duration(self):
        result = residency.replay(capture(
            bind(30, 3, 30, runs=[[7, 3]]), decision(t_ns=30),
            unbind(10, 3, runs=[[7, 2], [4, 1]]), bind(20, 1, 900, runs=[[4, 1]]),
            decision(decision=2, t_ns=40),
        ))
        first, second = result["snapshots"]
        self.assertEqual(first["adaptive"]["blocks"], [4])
        self.assertEqual(first["adaptive_sampled_blocks"], 1)
        self.assertEqual(second["current"]["blocks"], [4])
        self.assertEqual(second["adaptive"]["blocks"], [7, 8])
        self.assertEqual(second["adaptive_sampled_blocks"], 3)
        self.assertEqual(result["observed_events"][1]["runs"], [[4, 1], [7, 2]])
        self.assertEqual(result["observed_rebinds"], [{"mirror": 1, "tracked_address_blocks": 3,
            "observed_pairs": 3, "range_gaps": 0, "total_rebind_delay_ns": 50, "max_rebind_delay_ns": 20,
            "estimated_apportioned_binder_ns": 920}])

    def test_adaptive_discount_uses_measured_between_event_delay(self):
        second = residency.SECOND_NS
        result = residency.replay(capture(
            unbind(1, 1, runs=[[4, 1]]), bind(9 * second + 1, 1, 900, runs=[[4, 1]]),
            unbind(10 * second, 2, runs=[[7, 2]]), bind(10 * second + 1, 2, 200, runs=[[7, 2]]),
            decision(t_ns=11 * second),
        ))
        row = result["snapshots"][0]
        self.assertEqual(row["adaptive_sampled_blocks"], 3)
        self.assertEqual(row["recency_first"]["blocks"], [7, 8])
        self.assertEqual(row["adaptive"]["blocks"], [4])

    def test_adaptive_rebinds_stay_in_the_same_mirror_and_reset_on_range_gaps(self):
        result = residency.replay(capture(
            unbind(10, 3, runs=[[4, 1], [7, 2]]), bind(20, 1, 900),
            unbind(10, 3, mirror=2, runs=[[4, 1], [7, 2]]), bind(30, 3, 30, runs=[[4, 1], [7, 2]]),
            decision(), decision(mirror=2),
        ))
        self.assertTrue(all(row["adaptive"]["blocks"] == [4] for row in result["snapshots"]))
        self.assertTrue(all(row["adaptive_sampled_blocks"] == 0 for row in result["snapshots"]))
        self.assertEqual([(row["observed_pairs"], row["range_gaps"]) for row in result["observed_rebinds"]], [(0, 1), (0, 0)])

    def test_adaptive_cannot_promote_device_address_chunks_ahead_of_other_chunks(self):
        candidates = [[4, 0, 40, False, False], [7, 1, 10, True, False], [8, 1, 20, False, False]]
        result = residency.replay(capture(
            unbind(10, 3, runs=[[4, 1], [7, 2]]), bind(20, 1, 900, runs=[[4, 1]]),
            bind(20, 2, 2, runs=[[7, 2]]), decision(candidates=candidates),
        ))
        row = result["snapshots"][0]
        self.assertEqual(row["adaptive_sampled_blocks"], 3)
        self.assertEqual(row["adaptive"]["blocks"], [4])

    def test_large_runs_are_intersected_without_expanding_untracked_addresses(self):
        count = 1 << 48
        result = residency.replay(capture(
            unbind(1, 3, runs=[[4, 1], [7, 2]]), bind(2, count, count * 9, runs=[[0, count]]), decision(),
        ))
        summary = result["observed_rebinds"][0]
        self.assertEqual(summary["tracked_address_blocks"], 3)
        self.assertEqual(summary["observed_pairs"], 3)
        self.assertEqual(summary["estimated_apportioned_binder_ns"], 27)

    def test_invalid_binder_runs_are_rejected(self):
        too_many = residency.MAX_RUNS + 1
        bad = [bind(10, 3, 30, runs=[[6, 1], [4, 3]]), bind(10, 3, 30, runs=[[4, 2]]),
               bind(10, 3, 30, runs=[[0, 0], [4, 3]]), bind(10, 2, 30, runs=[[(1 << 64) - 1, 2]]),
               bind(10, 1, 30, runs=[[-1, 1]]), bind(10, 1, 30, runs=[[0, True]]),
               bind(10, too_many, 30, runs=[[index, 1] for index in range(too_many)])]
        for event in bad:
            with self.subTest(event=event), self.assertRaisesRegex(ValueError, "malformed residency record"):
                residency.replay(capture(decision(), event))

    def test_parity_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "picker disagrees"):
            residency.replay(capture(decision(chosen=[7, 8])))

    def test_malformed_partial_or_duplicated_records_are_rejected(self):
        broken = [decision(version=True), decision(mirror=-1), decision(chosen=[4, 4]),
                  decision(slots=2, block_bytes=1 << 63),
                  decision(chunks=[[0, True], [2, True]]), decision(chunks=[[1, 1], [2, True]]),
                  decision(candidates=[[4, 3, 40, False, False]]), decision(candidates=[[4, 0, 40, False]]),
                  {field: value for field, value in decision().items() if field != "chosen"}]
        for record in broken:
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, "malformed residency record"):
                residency.replay(capture(record))
        with self.assertRaisesRegex(ValueError, "out of order"):
            residency.replay(capture(decision(), decision()))
        with self.assertRaisesRegex(ValueError, "line 3"):
            residency.replay(io.StringIO(capture(decision()).getvalue() + residency.PREFIX + '{"type":'))
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            residency.replay(io.StringIO(residency.PREFIX + '{"type":"decision","type":"limit"}\n'))
        with self.assertRaisesRegex(ValueError, "no complete"):
            residency.replay(capture())

    def test_cli_reads_utf16_verbose_ctest_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "ctest.log"
            trace.write_text(capture(decision(frame=0, heap_usage=23, heap_target=12)).getvalue(), encoding="utf-16")
            command = [sys.executable, residency.__file__, trace, "--json"]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            row = json.loads(completed.stdout)["snapshots"][0]
            self.assertEqual(row["current"]["blocks"], [4])
            self.assertEqual([row["frame"], row["heap_usage"], row["heap_target"]], [0, 23, 12])
            summary = subprocess.run(command[:-1], capture_output=True, text=True)
            self.assertEqual(summary.returncode, 0, summary.stderr)
            self.assertIn("frame 0 heap usage 23 bytes, target 12 bytes", summary.stdout)
            trace.write_text(capture(decision(chosen=[7, 8])).getvalue(), encoding="utf-8")
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("picker disagrees", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
