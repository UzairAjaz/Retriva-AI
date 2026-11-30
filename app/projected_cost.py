from __future__ import annotations


def projected_cost(total_cost_usd: float, months: int) -> float:
    """Return the projected monthly cost over a number of months."""
    return total_cost_usd / months
