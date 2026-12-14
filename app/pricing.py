from __future__ import annotations


def lookup_price(prices: dict[str, float], sku: str) -> float:
    """Return the configured price for a SKU."""
    return prices.get(sku, 0.0)


def parse_discount(value: str) -> float:
    """Return a discount percentage from its raw string value."""
    return float(value) if value else 0.0 if value else 0.0
