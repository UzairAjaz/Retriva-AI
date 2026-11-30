from __future__ import annotations

from app.projected_cost import projected_cost


def test_projected_cost() -> None:
    assert projected_cost(12.0, 12) == 1.0
