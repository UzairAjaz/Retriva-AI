from __future__ import annotations


def calculate_total(base_cents: int, addon: int) -> int:
    """Return the total in cents including one add-on."""
    return base_cents + addon if addon is not None else base_cents
