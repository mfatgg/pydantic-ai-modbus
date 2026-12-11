"""Interoperability: our client against pymodbus' server, an independent implementation.

The other tests talk to our own simulated device, so client and server could
share a misunderstanding of the protocol. This one cannot.
"""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path

import pytest

pymodbus_server = pytest.importorskip("pymodbus.server")
pymodbus_datastore = pytest.importorskip("pymodbus.datastore")

from pydantic_ai_modbus import (  # noqa: E402
    ModbusError,
    Target,
    encode,
    load_map,
    read_point,
    read_words,
)

EXAMPLE = Path(__file__).parent.parent / "examples" / "battery.toml"
VALUES = {
    "battery_voltage": 13.28,
    "battery_current": -42.5,
    "state_of_charge": 87.3,
    "energy_charged": 70123.456,
}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def block(register_map, table: str):
    """Fill a pymodbus data block with the example values of one table."""
    values: dict[int, int] = {}
    for point in register_map.points:
        if point.table == table:
            for offset, word in enumerate(encode(point, VALUES[point.name])):
                # Checked against pymodbus 3.16: sparse block keys are wire addresses.
                values[point.address + offset] = word
    return pymodbus_datastore.ModbusSparseDataBlock(values)


def test_reads_match_against_pymodbus_server():
    async def run() -> None:
        register_map = load_map(EXAMPLE)
        device = pymodbus_datastore.ModbusDeviceContext(
            hr=block(register_map, "holding"), ir=block(register_map, "input")
        )
        context = pymodbus_datastore.ModbusServerContext(devices=device, single=True)
        port = free_port()
        server = pymodbus_server.ModbusTcpServer(context, address=("127.0.0.1", port))
        serving = asyncio.create_task(server.serve_forever())
        try:
            target = Target("127.0.0.1", port=port, unit_id=1, timeout=3.0)
            for _ in range(50):  # wait until the server listens
                try:
                    await read_words(target, "holding", 100, 1)
                    break
                except ModbusError:
                    await asyncio.sleep(0.05)
            for point in register_map.points:
                reading = await read_point(target, point)
                assert reading.value == pytest.approx(VALUES[point.name]), point.name
                assert reading.status == "ok", point.name
            with pytest.raises(ModbusError, match="device exception"):
                await read_words(target, "holding", 5000, 1)
        finally:
            await server.shutdown()
            serving.cancel()

    asyncio.run(run())


def test_text_flags_and_8_bit_values_against_pymodbus_server():
    """The words are written here by hand, not with the package's `encode`."""
    from pydantic_ai_modbus import Point  # noqa: PLC0415  (kept next to its only use)

    points = {
        Point(name="serial", address=14, type="string", length=4): "AB12",
        Point(name="padded", address=20, type="string", length=3): "XY",
        Point(name="enabled", address=2, type="bool"): True,
        Point(name="phases", address=3, type="uint8"): 3,
        Point(name="scale_factor", address=4, type="int8"): -2,
    }
    words = {
        14: 0x4142, 15: 0x3132, 16: 0x0000, 17: 0x0000,
        20: 0x5859, 21: 0x2020, 22: 0x2020,
        2: 0x0001, 3: 0x0003, 4: 0x00FE,
    }

    async def run() -> None:
        device = pymodbus_datastore.ModbusDeviceContext(
            hr=pymodbus_datastore.ModbusSparseDataBlock(words)
        )
        context = pymodbus_datastore.ModbusServerContext(devices=device, single=True)
        port = free_port()
        server = pymodbus_server.ModbusTcpServer(context, address=("127.0.0.1", port))
        serving = asyncio.create_task(server.serve_forever())
        try:
            target = Target("127.0.0.1", port=port, unit_id=1, timeout=3.0)
            for _ in range(50):  # wait until the server listens
                try:
                    await read_words(target, "holding", 2, 1)
                    break
                except ModbusError:
                    await asyncio.sleep(0.05)
            for point, want in points.items():
                reading = await read_point(target, point)
                assert reading.value == want, point.name
                assert type(reading.value) is type(want) or point.type.endswith("int8")
        finally:
            await server.shutdown()
            serving.cancel()

    asyncio.run(run())
