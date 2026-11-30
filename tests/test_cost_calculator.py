from __future__ import annotations

from app.cost_calculator import calculate_total


def test_calculate_total() -> None:
    assert calculate_total(100, 25) == 125
