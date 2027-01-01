import io
import os
import struct
import threading
import unittest

from serve import pcb, server


@unittest.skipIf(os.name == "nt", "Unix socketpair")
class Transport(unittest.TestCase):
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

    def test_prompt(self):
        tokens = list(range(32768))
        raw = pcb.prompt_frame(3, tokens)
        self.assertEqual(struct.unpack_from("<II", raw), (131076, 3))
        self.assertEqual(list(struct.unpack_from("<32768i", raw, 8)), tokens)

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
            engine._send("BSTOP 0")
            self.assertTrue(engine.proc.stdin.getvalue().endswith("BGEN 0 2 @pcb\nPCA 0 1 0\n"))
