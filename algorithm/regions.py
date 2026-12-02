"""Semantic constraints for analog regions and physical channels."""
from __future__ import annotations

from gauge.core.types import CIRCULAR_HYGRO, PRESSURE_GAUGE, ROUND_HYGRO

EXPECTED_REGIONS = {
    PRESSURE_GAUGE: ("pressure",),
    ROUND_HYGRO: ("temperature", "humidity"),
    CIRCULAR_HYGRO: ("temperature", "humidity"),
}
QUANTITY_UNITS = {
    "pressure": {"MPa", "kPa", "bar", "psi", "kgf/cm²"},
    "temperature": {"°C", "°F"},
    "humidity": {"%RH", "%"},
}
PRIMARY_QUANTITY = {
    PRESSURE_GAUGE: "pressure",
    ROUND_HYGRO: "temperature",
    CIRCULAR_HYGRO: "temperature",
}


def expected_regions(phenotype: str | None) -> tuple[str, ...]:
    return EXPECTED_REGIONS.get(phenotype or "", ())


def primary_quantity(phenotype: str | None, quantities: list[str]) -> str | None:
    if phenotype in PRIMARY_QUANTITY:
        return PRIMARY_QUANTITY[phenotype]
    if "pressure" in quantities:
        return "pressure"
    if "temperature" in quantities:
        return "temperature"
    return quantities[0] if quantities else None


def unit_matches(quantity: str, unit: str | None) -> bool:
    return unit in QUANTITY_UNITS.get(quantity, set())


def quantity_for_unit(unit: str | None) -> str:
    groups = {
        **QUANTITY_UNITS,
        "displacement": {"mm", "inch", "in"},
        "voltage": {"kV", "V", "mV", "μV"},
        "current": {"A", "mA", "μA"},
        "resistance": {"Ω", "mΩ", "μΩ"},
        "inductance": {"H", "mH", "μH", "nH"},
        "capacitance": {"F", "mF", "μF", "nF"},
    }
    return next((quantity for quantity, units in groups.items() if unit in units), "unknown")


def channel_id(quantity: str) -> str:
    return "pressure_primary" if quantity == "pressure" else quantity
