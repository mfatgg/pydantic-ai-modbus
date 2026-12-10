"""Read-only, typed and range-checked Modbus TCP access for Pydantic AI agents."""

from .capability import ModbusDevice, read_point
from .modbus_tcp import ModbusError, Target, read_words
from .registers import Point, Reading, RegisterMap, decode, encode, judge, load_map
from .simulator import SimulatedDevice

__all__ = [
    "ModbusDevice",
    "ModbusError",
    "Point",
    "Reading",
    "RegisterMap",
    "SimulatedDevice",
    "Target",
    "decode",
    "encode",
    "judge",
    "load_map",
    "read_point",
    "read_words",
]
