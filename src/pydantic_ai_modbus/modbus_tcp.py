"""Modbus TCP, read functions only (0x03 holding registers, 0x04 input registers).

Frame building and parsing are pure functions; `read_words` does the I/O.
"""

from __future__ import annotations

import asyncio
import struct
from dataclasses import dataclass

READ_FUNCTIONS: dict[str, int] = {"holding": 0x03, "input": 0x04}

_EXCEPTIONS: dict[int, str] = {
    1: "illegal function",
    2: "illegal data address",
    3: "illegal data value",
    4: "server device failure",
    6: "server device busy",
    10: "gateway path unavailable",
    11: "gateway target device failed to respond",
}


class ModbusError(Exception):
    """The device answered with an error, answered wrongly, or not at all."""


@dataclass(frozen=True)
class Target:
    host: str
    port: int = 502
    unit_id: int = 1
    timeout: float = 3.0


def build_read_request(
    transaction: int, unit_id: int, function: int, address: int, count: int
) -> bytes:
    if not 1 <= count <= 125:
        raise ValueError("count must be 1 to 125")
    pdu = struct.pack(">BHH", function, address, count)
    return struct.pack(">HHHB", transaction, 0, len(pdu) + 1, unit_id) + pdu


def parse_read_response(
    frame: bytes, transaction: int, unit_id: int, function: int, count: int
) -> list[int]:
    if len(frame) < 9:
        raise ModbusError("answer too short")
    got_tx, protocol, length, got_unit, got_function = struct.unpack(
        ">HHHBB", frame[:8]
    )
    if protocol != 0 or got_tx != transaction or got_unit != unit_id:
        raise ModbusError("answer does not belong to the request")
    if length != len(frame) - 6:
        raise ModbusError("answer length field does not match the frame")
    if got_function == function | 0x80:
        code = frame[8]
        raise ModbusError(
            f"device exception {code}: {_EXCEPTIONS.get(code, 'unknown')}"
        )
    if got_function != function:
        raise ModbusError("answer carries another function code")
    byte_count = frame[8]
    payload = frame[9:]
    if byte_count != 2 * count or len(payload) != byte_count:
        raise ModbusError("answer carries the wrong number of registers")
    return list(struct.unpack(f">{count}H", payload))


async def read_words(target: Target, table: str, address: int, count: int) -> list[int]:
    """Read `count` registers. One connection per call: simple and stateless."""
    function = READ_FUNCTIONS[table]
    transaction = 1
    request = build_read_request(transaction, target.unit_id, function, address, count)
    try:
        async with asyncio.timeout(target.timeout):
            reader, writer = await asyncio.open_connection(target.host, target.port)
            try:
                writer.write(request)
                await writer.drain()
                header = await reader.readexactly(6)
                (length,) = struct.unpack(">H", header[4:6])
                if not 3 <= length <= 254:
                    raise ModbusError("answer length field out of bounds")
                body = await reader.readexactly(length)
            finally:
                writer.close()
    except TimeoutError as error:
        raise ModbusError(f"no answer within {target.timeout} s") from error
    except (OSError, asyncio.IncompleteReadError) as error:
        raise ModbusError(f"connection failed: {error}") from error
    return parse_read_response(
        header + body, transaction, target.unit_id, function, count
    )
