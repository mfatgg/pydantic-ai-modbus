# pydantic-ai-modbus

Read-only, typed and range-checked Modbus TCP access for [Pydantic AI](https://github.com/pydantic/pydantic-ai) agents, with a simulated device for tests.

**Status: 0.2.0, still small.** Tested against the built-in simulated device and against the server of pymodbus 3.16, an independent implementation. Not yet tried on real hardware or with a real model.

Used in [An agent read 616 Modbus registers from PDFs](https://asknau.com/en/tech-blog/2026/12/12/modbus-register-documents/) to read an extracted register list back from a simulated device.

## Install

```bash
pip install pydantic-ai-modbus
```

Python 3.11 or newer. The only dependency is `pydantic-ai-slim`; pick your model provider's extra yourself.

## What it does

You describe a device once, as a register map. The agent then reads values by name. It never sees register addresses, and it cannot write: this package sends Modbus read requests (function 3 and 4) only.

- **Typed:** `uint16`, `int16`, `uint32`, `int32`, `float32`, with scale, unit and word order per point; since 0.2.0 also `uint8`, `int8`, `bool` and `string`.
- **Range-checked:** each point can declare the range a real measurement can have. A value outside it comes back as `out_of_range` with a note, so the model does not calculate with `0xFFFF` as if it were 6553.5 %.
- **Failures are data:** an unreachable device or a device exception comes back as `read_failed` with the reason. A wrong point name comes back as a retry that lists the valid names.
- **Testable without hardware:** `SimulatedDevice` serves the same register map over real TCP on a local port.
- **No extra dependencies:** the Modbus client is about 100 lines of standard library; the map is a TOML file.

## Example

`battery.toml` (an invented device, see `examples/`):

```toml
device = "Example 12 V battery system"

[[points]]
name = "battery_voltage"
address = 100
type = "uint16"
scale = 0.01
unit = "V"
description = "Battery terminal voltage"
valid_min = 8.0
valid_max = 16.0
```

```python
from pydantic_ai import Agent
from pydantic_ai_modbus import ModbusDevice, load_map

device = ModbusDevice(load_map("battery.toml"), host="192.168.1.50", unit_id=1)
agent = Agent("anthropic:claude-sonnet-5-5", capabilities=[device])
print(agent.run_sync("How is the battery?").output)
```

The agent gets one tool, `read_points(names)`, and the list of points in its instructions. A tool result looks like this:

```json
[
  {"name": "battery_voltage", "value": 13.28, "unit": "V", "status": "ok"},
  {"name": "state_of_charge", "value": 6553.5, "unit": "%", "status": "out_of_range",
   "note": "outside the declared range 0.0 to 100.0 %; treat as a sensor, scaling or map error, not as a measurement"}
]
```

## Testing your agent without the device

```python
from pydantic_ai_modbus import ModbusDevice, SimulatedDevice, load_map

register_map = load_map("battery.toml")
simulated = SimulatedDevice(register_map)
simulated.set("battery_voltage", 11.2)          # the situation you want to test

async with simulated.running() as target:
    device = ModbusDevice(register_map, host=target.host, port=target.port)
    ...  # run the agent, assert on what it says or does
```

## Register map reference

| Field | Default | Meaning |
|---|---|---|
| `name` | required | Lower case, digits, underscores; what the agent uses |
| `address` | required | 0 to 65535, zero-based protocol address |
| `table` | `holding` | `holding` (function 3) or `input` (function 4) |
| `type` | `uint16` | `uint16`, `int16`, `uint32`, `int32`, `float32` |
| | | Since 0.2.0: `uint8`, `int8` (value in the low byte of one register, high byte ignored), `bool` (one register, not zero means true), `string` (two ASCII characters per register, high byte first, ends at the first NUL, trailing spaces removed; needs `length`) |
| `length` | none | Number of registers of a `string`; required there, not allowed elsewhere |

| `scale` | `1.0` | value = raw × scale |
| `unit`, `description` | empty | Shown to the model |
| `word_order` | `big` | `little` if the low word comes first |
| `valid_min`, `valid_max` | none | Range of a plausible measurement |

`scale`, `valid_min` and `valid_max` do not apply to `bool` and `string`. A reading's `value` is a number, `true`/`false` or text, depending on the point's type (0.1.0: always a number).

Unknown fields are rejected, so a typing error in the map fails at load time.

## Limits

- Read-only by design. There is no write support and no option to switch it on.
- Modbus TCP only; no serial RTU, no coils or discrete inputs, no strings or 64-bit types.
- One TCP connection per point read. Simple, not fast.
- The range check catches implausible values, not wrong ones. A wrong scale that still lands inside the range is not detected.
- This is not a safety device. Do not let any decision that can damage equipment or harm people depend on it alone.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
```

```bash
.venv/bin/python -m pytest
```

The tests need no API key: the agent tests use a scripted model. `tests/test_interop_pymodbus.py` reads the example map from a pymodbus server, so client and simulated device cannot share a misunderstanding of the protocol unnoticed.

## Layout

| File | Content |
|---|---|
| `src/pydantic_ai_modbus/registers.py` | Register map models, decode, encode, range check (pure) |
| `src/pydantic_ai_modbus/modbus_tcp.py` | Frames (pure) and the async read client |
| `src/pydantic_ai_modbus/simulator.py` | Simulated device |
| `src/pydantic_ai_modbus/capability.py` | The `ModbusDevice` capability |

## Licence

MIT, see `LICENSE`.
