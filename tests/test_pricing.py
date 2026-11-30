from __future__ import annotations

from app.pricing import lookup_price, parse_discount


def test_lookup_price() -> None:
    assert lookup_price({"standard": 10.0, "pro": 25.0}, "standard") == 10.0


def test_parse_discount() -> None:
    assert parse_discount("12.5") == 12.5
