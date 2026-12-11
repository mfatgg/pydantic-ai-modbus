"""Tests: codec, frames, simulated device, and an agent run without any API key."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from pydantic_ai_modbus import (
    ModbusDevice,
    ModbusError,
    Point,
    RegisterMap,
    SimulatedDevice,
    Target,
    decode,
    encode,
    judge,
    load_map,
    read_point,
    read_words,
)
from pydantic_ai_modbus.modbus_tcp import build_read_request, parse_read_response

EXAMPLE = Path(__file__).parent.parent / "examples" / "battery.toml"


@pytest.fixture
def battery() -> RegisterMap:
    return load_map(EXAMPLE)


# --- register map and codec (pure) -----------------------------------------


@pytest.mark.parametrize(
    ("data_type", "scale", "value"),
    [
        ("uint16", 0.01, 13.28),
        ("int16", 0.1, -42.5),
        ("uint32", 0.001, 70000.123),
        ("int32", 1.0, -100000.0),
        ("float32", 1.0, 3.5),
    ],
)
@pytest.mark.parametrize("word_order", ["big", "little"])
def test_encode_decode_round_trip(data_type, scale, value, word_order):
    point = Point(
        name="p", address=0, type=data_type, scale=scale, word_order=word_order
    )
    assert decode(point, encode(point, value)) == pytest.approx(value)


def test_decode_known_words():
    assert decode(Point(name="v", address=0, scale=0.01), [1328]) == pytest.approx(13.28)
    assert decode(Point(name="i", address=0, type="int16"), [0xFFFF]) == -1
    high_first = Point(name="e", address=0, type="uint32")
    low_first = Point(name="e", address=0, type="uint32", word_order="little")
    assert decode(high_first, [0x0001, 0x0002]) == 0x00010002
    assert decode(low_first, [0x0002, 0x0001]) == 0x00010002


def test_decode_rejects_wrong_word_count():
    with pytest.raises(ValueError):
        decode(Point(name="e", address=0, type="uint32"), [1])


def test_judge_flags_values_outside_the_range(battery):
    voltage = battery.get("battery_voltage")
    assert judge(voltage, 13.2).status == "ok"
    suspect = judge(voltage, 655.35)
    assert suspect.status == "out_of_range"
    assert "8.0 to 16.0 V" in suspect.note
    assert judge(Point(name="x", address=0), 1e9).status == "ok"  # no range declared
    assert judge(voltage, float("nan")).status == "out_of_range"


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "Bad Name", "address": 1},
        {"name": "p", "address": 70000},
        {"name": "p", "address": 65535, "type": "uint32"},
        {"name": "p", "address": 1, "scale": 0},
        {"name": "p", "address": 1, "valid_min": 5, "valid_max": 1},
        {"name": "p", "address": 1, "writable": True},
    ],
)
def test_point_validation(bad):
    with pytest.raises(ValidationError):
        Point(**bad)


def test_map_rejects_duplicate_names_and_empty_maps():
    point = {"name": "p", "address": 1}
    with pytest.raises(ValidationError):
        RegisterMap(points=[point, point])
    with pytest.raises(ValidationError):
        RegisterMap(points=[])


# --- frames (pure) ----------------------------------------------------------


def test_request_frame_bytes():
    frame = build_read_request(1, 1, 0x03, 100, 2)
    assert frame == bytes.fromhex("0001 0000 0006 01 03 0064 0002")


def test_parse_response_and_errors():
    good = bytes.fromhex("0001 0000 0007 01 03 04 0530 FFFF")
    assert parse_read_response(good, 1, 1, 0x03, 2) == [0x0530, 0xFFFF]
    exception = bytes.fromhex("0001 0000 0003 01 83 02")
    with pytest.raises(ModbusError, match="illegal data address"):
        parse_read_response(exception, 1, 1, 0x03, 2)
    with pytest.raises(ModbusError, match="does not belong"):
        parse_read_response(good, 2, 1, 0x03, 2)
    with pytest.raises(ModbusError, match="wrong number"):
        parse_read_response(good, 1, 1, 0x03, 3)


# --- simulated device over real TCP -----------------------------------------


def test_read_from_simulated_device(battery):
    async def run() -> None:
        device = SimulatedDevice(battery)
        device.set("battery_voltage", 13.28)
        device.set("battery_current", -42.5)
        device.set("energy_charged", 1234.567)
        async with device.running() as target:
            voltage = await read_point(target, battery.get("battery_voltage"))
            current = await read_point(target, battery.get("battery_current"))
            energy = await read_point(target, battery.get("energy_charged"))
            assert (voltage.value, voltage.unit, voltage.status) == (
                pytest.approx(13.28),
                "V",
                "ok",
            )
            assert current.value == pytest.approx(-42.5)
            assert energy.value == pytest.approx(1234.567)
            with pytest.raises(ModbusError, match="illegal data address"):
                await read_words(target, "holding", 999, 1)

    asyncio.run(run())


def test_simulator_refuses_writes(battery):
    device = SimulatedDevice(battery)
    write_single_register = bytes.fromhex("0001 0000 0006 01 06 0064 0001")
    assert device.answer(write_single_register)[7:] == bytes([0x86, 1])


def test_no_device_gives_a_modbus_error():
    async def run() -> None:
        closed = Target("127.0.0.1", port=1, timeout=1.0)
        with pytest.raises(ModbusError):
            await read_words(closed, "holding", 0, 1)

    asyncio.run(run())


# --- the capability inside an agent (scripted model, no API key) -------------


def scripted(calls: list[list[str]]) -> FunctionModel:
    """A model that asks for the given points, one call per turn, then stops."""
    pending = list(calls)
    seen: dict[str, object] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen["tools"] = [tool.name for tool in info.function_tools]
        seen["instructions"] = info.instructions
        if pending:
            names = pending.pop(0)
            return ModelResponse(
                parts=[ToolCallPart("read_points", {"names": names})]
            )
        return ModelResponse(parts=[TextPart("done")])

    model = FunctionModel(respond)
    model.seen = seen  # type: ignore[attr-defined]
    return model


def parts_of(result, kind):
    return [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, kind)
    ]


def test_agent_reads_points_and_sees_a_flagged_value(battery):
    async def run() -> None:
        device = SimulatedDevice(battery)
        device.set("battery_voltage", 13.28)
        device.set("state_of_charge", 6553.5)  # what 0xFFFF looks like
        async with device.running() as target:
            capability = ModbusDevice(battery, host=target.host, port=target.port)
            model = scripted([["battery_voltage", "state_of_charge"]])
            agent = Agent(model, capabilities=[capability])
            result = await agent.run("How is the battery?")

        assert model.seen["tools"] == ["read_points"]
        assert "battery_voltage [V]: Battery terminal voltage" in model.seen["instructions"]
        (tool_return,) = parts_of(result, ToolReturnPart)
        voltage, charge = tool_return.content
        assert voltage == {
            "name": "battery_voltage",
            "value": pytest.approx(13.28),
            "unit": "V",
            "status": "ok",
        }
        assert charge["status"] == "out_of_range"
        assert "not as a measurement" in charge["note"]

    asyncio.run(run())


def test_unknown_point_name_comes_back_as_a_retry_with_the_valid_names(battery):
    async def run() -> None:
        device = SimulatedDevice(battery)
        async with device.running() as target:
            capability = ModbusDevice(battery, host=target.host, port=target.port)
            model = scripted([["voltage"], ["battery_voltage"]])
            result = await Agent(model, capabilities=[capability]).run("Voltage?")
        retry, answer = parts_of(result, ToolReturnPart)
        assert retry.outcome == "retried"
        assert "Unknown point(s): voltage" in retry.content
        assert "battery_voltage" in retry.content
        assert answer.outcome == "success"

    asyncio.run(run())


def test_unreachable_device_is_reported_to_the_model_not_raised(battery):
    async def run() -> None:
        capability = ModbusDevice(battery, host="127.0.0.1", port=1, timeout=1.0)
        model = scripted([["battery_voltage"]])
        result = await Agent(model, capabilities=[capability]).run("Voltage?")
        (tool_return,) = parts_of(result, ToolReturnPart)
        assert tool_return.content[0]["status"] == "read_failed"

    asyncio.run(run())


def test_from_spec_loads_the_map_from_a_file():
    capability = ModbusDevice.from_spec(
        register_map=str(EXAMPLE), host="192.0.2.1", unit_id=3
    )
    assert capability.register_map.names[0] == "battery_voltage"
    assert capability.unit_id == 3
    assert ModbusDevice.get_serialization_name() == "ModbusDevice"
    json.dumps(capability.register_map.model_dump())  # the map is plain data


# --- strings, flags and 8-bit values ----------------------------------------


def test_string_round_trip_and_padding():
    point = Point(name="serial", address=14, type="string", length=8)
    assert point.word_count == 8
    words = encode(point, "ABC123")
    assert words[:3] == [0x4142, 0x4331, 0x3233] and words[3:] == [0] * 5
    assert decode(point, words) == "ABC123"
    # devices also pad with spaces, and may leave rubbish after the first NUL
    assert decode(point, [0x4142, 0x2020, 0x0000, 0x5858] + [0] * 4) == "AB"
    with pytest.raises(ValueError, match="longer than"):
        encode(point, "x" * 17)


def test_bool_and_8_bit_values():
    flag = Point(name="enabled", address=2, type="bool")
    assert decode(flag, [0]) is False and decode(flag, [1]) is True
    assert decode(flag, [0xFF00]) is True
    assert encode(flag, True) == [1]
    unsigned = Point(name="phases", address=3, type="uint8")
    signed = Point(name="scale_factor", address=4, type="int8")
    assert decode(unsigned, [0x00FE]) == 254
    assert decode(signed, [0x00FE]) == -2
    assert decode(signed, [0xAB7F]) == 127  # the high byte is ignored
    assert encode(signed, -2) == [0x00FE]
    with pytest.raises(ValueError, match="does not fit"):
        encode(unsigned, 256)
    with pytest.raises(ValueError, match="does not fit"):
        encode(signed, -129)


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "a", "address": 0, "type": "string"},  # no length
        {"name": "a", "address": 0, "type": "uint16", "length": 2},
        {"name": "a", "address": 0, "type": "string", "length": 2, "scale": 0.1},
        {"name": "a", "address": 0, "type": "bool", "valid_max": 1.0},
        {"name": "a", "address": 65530, "type": "string", "length": 8},
    ],
)
def test_string_and_bool_point_validation(bad):
    with pytest.raises(ValidationError):
        Point(**bad)


def test_text_and_flags_from_simulated_device():
    register_map = RegisterMap(
        device="t",
        points=(
            Point(name="serial", address=14, type="string", length=8),
            Point(name="enabled", address=2, type="bool"),
            Point(name="sf", address=3, type="int8"),
        ),
    )

    async def run() -> None:
        device = SimulatedDevice(register_map)
        device.set("serial", "SN-0042")
        device.set("enabled", True)
        device.set("sf", -3)
        async with device.running() as target:
            serial = await read_point(target, register_map.get("serial"))
            enabled = await read_point(target, register_map.get("enabled"))
            factor = await read_point(target, register_map.get("sf"))
            assert (serial.value, serial.status) == ("SN-0042", "ok")
            assert enabled.value is True
            assert factor.value == -3

    asyncio.run(run())


def test_agent_tool_result_carries_text_and_flags():
    register_map = RegisterMap(
        device="t",
        points=(
            Point(name="serial", address=14, type="string", length=8),
            Point(name="enabled", address=2, type="bool"),
        ),
    )

    async def run() -> list[dict]:
        device = SimulatedDevice(register_map)
        device.set("serial", "SN-0042")
        device.set("enabled", False)
        async with device.running() as target:
            capability = ModbusDevice(register_map, host=target.host, port=target.port)
            tool = capability.get_toolset().tools["read_points"].function
            return await tool(["serial", "enabled"])

    results = asyncio.run(run())
    assert json.loads(json.dumps(results)) == [
        {"name": "serial", "value": "SN-0042", "unit": "", "status": "ok"},
        {"name": "enabled", "value": False, "unit": "", "status": "ok"},
    ]
