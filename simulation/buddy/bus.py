"""Tiny UDP bus for buddy messages (the "swarm bus" between IRO, perception and the arm).

Stdlib only, works across Python environments and machines (set the address/port).
"""

from __future__ import annotations

import socket

from .messages import CommandMsg, EventMsg, PerceptionMsg, decode, encode

DEFAULT_ADDR = ("127.0.0.1", 5005)


class Sender:
    def __init__(self, addr: tuple[str, int] = DEFAULT_ADDR):
        self.addr = addr
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, msg: PerceptionMsg | CommandMsg | EventMsg) -> None:
        self.sock.sendto(encode(msg), self.addr)


class Receiver:
    """Non-blocking receiver; ``poll()`` returns all messages queued since the last call."""

    def __init__(self, addr: tuple[str, int] = DEFAULT_ADDR):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(addr)
        self.sock.setblocking(False)

    def poll(self) -> list[PerceptionMsg | CommandMsg | EventMsg]:
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
            except (BlockingIOError, ConnectionResetError):
                break
            msg = decode(data)
            if msg is not None:
                out.append(msg)
        return out
