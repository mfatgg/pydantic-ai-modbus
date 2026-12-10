"""The Pydantic AI capability: named, read-only, range-checked device access."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import ModelRetry
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import FunctionToolset

from .modbus_tcp import ModbusError, Target, read_words
from .registers import Point, Reading, RegisterMap, decode, judge, load_map

MAX_POINTS_PER_CALL = 20


async def read_point(target: Target, point: Point) -> Reading:
    words = await read_words(target, point.table, point.address, point.word_count)
    return judge(point, decode(point, words))


def describe(register_map: RegisterMap) -> str:
    lines = [
        f"You can read live values of '{register_map.device}' by point name. "
        "Access is read-only. A reading with status 'out_of_range' is not a "
        "measurement: report it as suspect and do not calculate with it.",
        "Points:",
    ]
    for point in register_map.points:
        unit = f" [{point.unit}]" if point.unit else ""
        text = f": {point.description}" if point.description else ""
        lines.append(f"- {point.name}{unit}{text}")
    return "\n".join(lines)


@dataclass
class ModbusDevice(AbstractCapability[Any]):
    """Gives an agent the tool `read_points` for one Modbus TCP device.

    The agent addresses points by the names of the register map. It never
    sees addresses and cannot write: this package sends read requests only.
    """

    register_map: RegisterMap
    host: str
    port: int = 502
    unit_id: int = 1
    timeout: float = 3.0
    tool_name: str = "read_points"
    _target: Target = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._target = Target(self.host, self.port, self.unit_id, self.timeout)

    @classmethod
    def from_spec(cls, *args: Any, **kwargs: Any) -> ModbusDevice:
        """In an agent spec, `register_map` is the path of a TOML file."""
        if args:
            raise TypeError("ModbusDevice takes keyword arguments only in a spec")
        if isinstance(kwargs.get("register_map"), str):
            kwargs["register_map"] = load_map(kwargs["register_map"])
        return cls(**kwargs)

    def get_instructions(self) -> str:
        return describe(self.register_map)

    def get_toolset(self) -> FunctionToolset[Any]:
        register_map, target = self.register_map, self._target

        async def read_points(names: list[str]) -> list[dict[str, Any]]:
            """Read current values of the device by point name.

            Args:
                names: Point names from the list in the instructions.
            """
            unknown = [name for name in names if register_map.get(name) is None]
            if unknown:
                raise ModelRetry(
                    f"Unknown point(s): {', '.join(unknown)}. "
                    f"Valid names: {', '.join(register_map.names)}"
                )
            if not 1 <= len(names) <= MAX_POINTS_PER_CALL:
                raise ModelRetry(f"Ask for 1 to {MAX_POINTS_PER_CALL} points per call.")
            results: list[dict[str, Any]] = []
            for name in dict.fromkeys(names):
                point = register_map.get(name)
                assert point is not None
                try:
                    reading = await read_point(target, point)
                    results.append(reading.model_dump(exclude_defaults=True) | {
                        "status": reading.status
                    })
                except ModbusError as error:
                    results.append(
                        {"name": name, "status": "read_failed", "note": str(error)}
                    )
            return results

        read_points.__name__ = self.tool_name
        return FunctionToolset([read_points])
