"""Register map: what a device offers, and how raw words become values.

Pure code, no I/O apart from `load_map`.
"""

from __future__ import annotations

import struct
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DataType = Literal["uint16", "int16", "uint32", "int32", "float32"]
Table = Literal["holding", "input"]

_FORMATS: dict[str, str] = {
    "uint16": ">H",
    "int16": ">h",
    "uint32": ">I",
    "int32": ">i",
    "float32": ">f",
}


class Point(BaseModel):
    """One named value of the device."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    address: int = Field(ge=0, le=0xFFFF)
    table: Table = "holding"
    type: DataType = "uint16"
    scale: float = 1.0
    unit: str = ""
    description: str = ""
    word_order: Literal["big", "little"] = "big"
    valid_min: float | None = None
    valid_max: float | None = None

    @property
    def word_count(self) -> int:
        return struct.calcsize(_FORMATS[self.type]) // 2

    @model_validator(mode="after")
    def _check(self) -> Point:
        if self.scale == 0:
            raise ValueError(f"{self.name}: scale must not be 0")
        if self.address + self.word_count - 1 > 0xFFFF:
            raise ValueError(f"{self.name}: runs past address 65535")
        if (
            self.valid_min is not None
            and self.valid_max is not None
            and self.valid_min > self.valid_max
        ):
            raise ValueError(f"{self.name}: valid_min is above valid_max")
        return self


class RegisterMap(BaseModel):
    """All points of one device."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device: str = "Modbus device"
    points: tuple[Point, ...]

    @model_validator(mode="after")
    def _unique_names(self) -> RegisterMap:
        names = [p.name for p in self.points]
        doubles = sorted({n for n in names if names.count(n) > 1})
        if doubles:
            raise ValueError(f"point names used twice: {', '.join(doubles)}")
        if not names:
            raise ValueError("a register map needs at least one point")
        return self

    def get(self, name: str) -> Point | None:
        return next((p for p in self.points if p.name == name), None)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.points]


class Reading(BaseModel):
    """A decoded value with the verdict of the range check."""

    name: str
    value: float
    unit: str
    status: Literal["ok", "out_of_range"]
    note: str = ""


def load_map(path: str | Path) -> RegisterMap:
    """Read a register map from a TOML file."""
    with open(path, "rb") as handle:
        return RegisterMap.model_validate(tomllib.load(handle))


def decode(point: Point, words: list[int]) -> float:
    """Turn the raw 16-bit words of a point into its scaled value."""
    if len(words) != point.word_count:
        raise ValueError(
            f"{point.name}: expected {point.word_count} words, got {len(words)}"
        )
    ordered = words if point.word_order == "big" else list(reversed(words))
    raw = b"".join(struct.pack(">H", word) for word in ordered)
    (number,) = struct.unpack(_FORMATS[point.type], raw)
    return number * point.scale


def encode(point: Point, value: float) -> list[int]:
    """Inverse of `decode`; used by the simulated device and by tests."""
    number = value / point.scale
    if point.type != "float32":
        number = round(number)
    raw = struct.pack(_FORMATS[point.type], number)
    words = [int.from_bytes(raw[i : i + 2], "big") for i in range(0, len(raw), 2)]
    return words if point.word_order == "big" else list(reversed(words))


def judge(point: Point, value: float) -> Reading:
    """Range check: a value outside the declared range is flagged, never hidden."""
    low, high = point.valid_min, point.valid_max
    too_low = low is not None and value < low
    too_high = high is not None and value > high
    if value != value:  # NaN
        too_low = True
    if too_low or too_high:
        bounds = f"{'-inf' if low is None else low} to {'inf' if high is None else high}"
        return Reading(
            name=point.name,
            value=value,
            unit=point.unit,
            status="out_of_range",
            note=(
                f"outside the declared range {bounds} {point.unit}".rstrip()
                + "; treat as a sensor, scaling or map error, not as a measurement"
            ),
        )
    return Reading(name=point.name, value=value, unit=point.unit, status="ok")
