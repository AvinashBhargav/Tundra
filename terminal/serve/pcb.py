"""Local binary payloads ordered by the engine's control stream."""
import array
import queue
import socket
import struct
import sys
import threading
import time

_EVENT = struct.Struct("<IIi")
_CAPACITY = 64
_MAX_FRAME_TOKENS = 16 << 20  # same independent limit as pcb::prompt


def socket_pair():
    if sys.platform == "win32" or sys.byteorder != "little" or array.array("i").itemsize != 4:
        raise ValueError("--pcb needs a little-endian Unix host with 32-bit int")
    return socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)


def prompt_frame(generation, tokens):
    if not 0 < generation <= 0xffffffff or not 0 < len(tokens) <= _MAX_FRAME_TOKENS:
        raise ValueError("invalid prompt length or generation")
    try:
        ids = array.array("i", tokens)
    except OverflowError as exc:
        raise ValueError("token ID outside int32 range") from exc
    if min(ids) < 0:
        raise ValueError("negative token ID")
    return struct.pack("<II", 4 + 4 * len(ids), generation) + ids.tobytes()


def _read(sock, n):
    data = bytearray(n)
    view = memoryview(data)
    while view:
        count = sock.recv_into(view)
        if not count:
            raise EOFError("PCB payload truncated")
        view = view[count:]
    return data


def dispatch(sock, slots):
    size, = struct.unpack("<I", _read(sock, 4))
    if not 0 < size <= 128 * _EVENT.size or size % _EVENT.size:
        raise ValueError("invalid token event frame")
    for b, gen, token in _EVENT.iter_unpack(_read(sock, size)):
        if b >= len(slots):
            raise ValueError("invalid token slot")
        q = slots[b]
        if q.generation == gen:
            q.put_nowait(token)


class SlotQueue(queue.Queue):
    """At most 64 token events plus a completion and process EOF."""

    def __init__(self, slot, send):
        super().__init__(_CAPACITY + 2)
        self.slot = slot
        self.send = send
        self.generation = 0
        self.consumed = 0

    def begin(self):
        self.generation = (self.generation + 1) & 0xffffffff or 1
        self.consumed = 0
        return self.generation

    def get(self, *args, **kwargs):
        item = super().get(*args, **kwargs)
        if isinstance(item, int):
            self.consumed += 1
            if self.consumed >= 8:
                self.send(f"PCA {self.slot} {self.generation} {self.consumed}")
                self.consumed = 0
        return item

class CancelSignal(threading.Event):
    """Publish cancellation to the writer before notifying the active slot."""

    def __init__(self):
        super().__init__()
        self.guard = threading.Lock()
        self.callback = None
        self.ack_ms = None

    def bind(self, callback):
        with self.guard:
            if not self.is_set():
                self.callback = callback
                return
        if callback:
            callback()

    def set(self):
        start = time.monotonic_ns()
        with self.guard:
            if self.is_set():
                return
            super().set()
            notify, self.callback = self.callback, None
            self.ack_ms = (time.monotonic_ns() - start) / 1e6
        if notify:
            notify()
