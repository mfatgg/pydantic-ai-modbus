"""A simulated Modbus TCP device driven by the same register map as the agent.

For tests and examples. It serves reads only and answers every write or
unknown function with exception 1 (illegal function).
"""

from __future__ import annotations

import asyncio
import struct
from contextlib import asynccontextmanager
from typing import AsyncIterator

from .modbus_tcp import READ_FUNCTIONS, Target
from .registers import RegisterMap, Value, encode


class SimulatedDevice:
    """Holds the values of the points; set them by name with `set`."""

    def __init__(self, register_map: RegisterMap, unit_id: int = 1) -> None:
        self.register_map = register_map
        self.unit_id = unit_id
        self._words: dict[tuple[str, int], int] = {}
        for point in register_map.points:
            self.set(point.name, "" if point.type == "string" else 0)

    def set(self, name: str, value: Value) -> None:
        point = self.register_map.get(name)
        if point is None:
            raise KeyError(name)
        for offset, word in enumerate(encode(point, value)):
            self._words[(point.table, point.address + offset)] = word

    def answer(self, request: bytes) -> bytes:
        """Pure: one request frame in, one answer frame out."""
        transaction, _, _, unit_id, function = struct.unpack(">HHHBB", request[:8])
        tables = {code: table for table, code in READ_FUNCTIONS.items()}

        def frame(pdu: bytes) -> bytes:
            return struct.pack(">HHHB", transaction, 0, len(pdu) + 1, unit_id) + pdu

        if function not in tables:
            return frame(bytes([function | 0x80, 1]))
        address, count = struct.unpack(">HH", request[8:12])
        keys = [(tables[function], address + i) for i in range(count)]
        if not 1 <= count <= 125 or any(key not in self._words for key in keys):
            return frame(bytes([function | 0x80, 2]))
        words = [self._words[key] for key in keys]
        return frame(struct.pack(f">BB{count}H", function, 2 * count, *words))

    async def _serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                header = await reader.readexactly(6)
                (length,) = struct.unpack(">H", header[4:6])
                body = await reader.readexactly(length)
                writer.write(self.answer(header + body))
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    @asynccontextmanager
    async def running(self, host: str = "127.0.0.1") -> AsyncIterator[Target]:
        """Serve on a free local port; yields the target to connect to."""
        server = await asyncio.start_server(self._serve, host, 0)
        port = server.sockets[0].getsockname()[1]
        try:
            yield Target(host=host, port=port, unit_id=self.unit_id)
        finally:
            server.close()
            await server.wait_closed()
