import io
import os
import queue
import struct
import threading
import unittest

from serve import pcb, server


@unittest.skipIf(os.name == "nt", "Unix socketpair")
class Transport(unittest.TestCase):
    def test_policy_flags_only_reach_batch_engines(self):
        cfg = dict(args=[], parallel=1, exact_batch_parity=True, df2_max_batch=3, pcb=True,
                   max_num_batched_tokens=64)
        args = server.engine_args(cfg, announce=False)
        self.assertTrue(set(args).isdisjoint(("--pcb", "--exact-batch-parity", "--df2-max-batch",
                                              "--max-num-batched-tokens")))
        cfg["args"] = ["--batch", "3"]
        args = server.engine_args(cfg, announce=False)
        self.assertIn("--pcb", args)
        self.assertIn("--exact-batch-parity", args)
        self.assertEqual(args[args.index("--df2-max-batch") + 1], "3")
        self.assertEqual(args[args.index("--max-num-batched-tokens") + 1], "64")

    def test_generation_and_credit(self):
        sent = []
        q = pcb.SlotQueue(0, sent.append)
        old = q.begin()
        gen = q.begin()
        left, right = pcb.socket_pair()
        with left, right:
            payload = b"".join(struct.pack("<IIi", 0, g, i) for i, g in enumerate([old] + [gen] * 8))
            left.sendall(struct.pack("<I", len(payload)) + payload)
            pcb.dispatch(right, [q])
            self.assertEqual([q.get_nowait() for _ in range(8)], list(range(1, 9)))
            self.assertTrue(q.empty())
            self.assertEqual(sent, ["PCA 0 2 8"])
            left.sendall(struct.pack("<I", 12) + b"x")
            left.shutdown(1)
            with self.assertRaises(EOFError):
                pcb.dispatch(right, [q])

    def test_output_capacity_and_control_records(self):
        sent = []
        q = pcb.SlotQueue(0, sent.append)
        q.begin()
        for i in range(64):
            q.put_nowait(i)
        q.put_nowait("BDONE 0 64 length 100.0")
        q.put_nowait(None)
        with self.assertRaises(queue.Full):
            q.put_nowait(65)
        self.assertEqual([q.get_nowait() for _ in range(64)], list(range(64)))
        self.assertEqual(sent, ["PCA 0 1 8"] * 8)
        self.assertTrue(q.get_nowait().startswith("BDONE "))
        self.assertIsNone(q.get_nowait())

    def test_pump_demultiplexes_a_full_queue_before_completion_and_eof(self):
        engine = object.__new__(server.StrataEngine)
        engine.lines = queue.Queue()
        engine.slot_busy = [True] * 16
        sent = []
        engine.slot_q = [pcb.SlotQueue(i, sent.append) for i in range(16)]
        for slot in engine.slot_q:
            slot.begin()
        engine.slot_q[15].begin()
        for i in range(63):
            engine.slot_q[0].put_nowait(i)
        left, right = pcb.socket_pair()
        with left, right:
            engine.pcb_sock = left
            payload = b"".join(struct.pack("<IIi", *event) for event in
                               [(0, 1, 63), (15, 1, 500), (15, 2, 501), (15, 2, 502)])
            right.sendall(struct.pack("<I", len(payload)) + payload)
            lines = "PBT\nBDONE 15 2 stop 0.1\nBDONE 0 64 length 0.2\n"
            engine.proc = type("Process", (), {"stdout": io.StringIO(lines)})()
            engine._pump()
        for index, data in [(15, [501, 502]), (0, list(range(64)))]:
            slot = engine.slot_q[index]
            self.assertEqual([slot.get_nowait() for _ in data], data)
            self.assertTrue(slot.get_nowait().startswith(f"BDONE {index} "))
            self.assertIsNone(slot.get_nowait())
        self.assertIsNone(engine.lines.get_nowait())
        self.assertEqual(sent, ["PCA 0 1 8"] * 8)

    def test_slot_planning_and_aging(self):
        from serve.server_parts.engines import parallel_plan
        from unittest.mock import patch
        with patch("serve.kqp_default.capped_batch", return_value=(False, 0, "")):
            self.assertEqual(parallel_plan({"pcb": True}, [], 16, platform_name="linux")[:2], (16, 16))
            self.assertEqual(parallel_plan({"pcb": True}, [], 32, platform_name="linux")[:2], (32, 32))
        engine = object.__new__(server.StrataEngine)
        older = [32768, 0.0, True]
        newer = [64, 99.0, True]
        engine.wait_lens = [newer, older]
        with patch.object(server, "ADMIT_SHORT_FIRST", 512), patch.object(server, "ADMIT_MAX_WAIT_S", 10), \
                patch("time.monotonic", return_value=100):
            self.assertIs(engine._admit_next(), older)

    def test_cancel_before_and_during_admission(self):
        for early in (False, True):
            token = pcb.CancelSignal()
            seen = []
            if early:
                token.set()
            token.bind(lambda: seen.append(token.is_set()))
            token.set()
            token.set()
            self.assertEqual(seen, [True])
            self.assertIsNotNone(token.ack_ms)
        token = pcb.CancelSignal()
        token.bind(lambda: self.fail("retired slot notified"))
        token.bind(None)
        token.set()
        self.assertTrue(token.is_set())

    def test_prompt(self):
        tokens = list(range(32768))
        raw = pcb.prompt_frame(3, tokens)
        self.assertEqual(struct.unpack_from("<II", raw), (131076, 3))
        self.assertEqual(list(struct.unpack_from("<32768i", raw, 8)), tokens)
        for bad in ([-1], [1 << 31], range(1 << 30)):
            with self.assertRaises(ValueError):
                pcb.prompt_frame(1, bad)

    def test_context_refusal_precedes_control_and_slot_claim(self):
        engine = object.__new__(server.StrataEngine)
        engine.alive = lambda: True
        engine.max_context = 8
        engine.pcb_sock = object()
        engine.slot_q = [pcb.SlotQueue(0, self.fail)]
        engine._send = self.fail
        with self.assertRaisesRegex(ValueError, "exceeds the context"):
            list(engine.generate_batched(range(9), 1, {}, threading.Event()))
        with self.assertRaisesRegex(ValueError, "exceeds the context"):
            engine._prompt("BGEN 0 1", range(9), 0)
        self.assertEqual(engine.slot_q[0].generation, 0)

    def test_legacy_and_binary(self):
        engine = object.__new__(server.StrataEngine)
        engine.wlock = threading.Lock()
        engine.proc = type("Process", (), {"stdin": io.StringIO()})()
        engine._prompt("BGEN 0 2", [1, 2], 0)
        self.assertEqual(engine.proc.stdin.getvalue(), "BGEN 0 2 1,2\n")
        left, right = pcb.socket_pair()
        with left, right:
            engine.pcb_sock = left
            engine.slot_q = [pcb.SlotQueue(0, engine._send)]
            engine._prompt("BGEN 0 2", [1, 2], 0)
            self.assertEqual(pcb._read(right, 16), pcb.prompt_frame(1, [1, 2]))
            engine._send("BSTOP 0", preserve_slot=True)
            self.assertTrue(engine.proc.stdin.getvalue().endswith("BSTOP 0\n"))
            engine._send("BSTOP 0")
            self.assertTrue(engine.proc.stdin.getvalue().endswith("BGEN 0 2 @pcb\nBSTOP 0\nPCA 0 1 0\n"))
