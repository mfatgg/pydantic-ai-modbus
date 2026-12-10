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
