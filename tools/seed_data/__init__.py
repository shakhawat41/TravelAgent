"""Seed data generators for travel planner RAG pre-loading.

Each city module exposes a ``generate()`` function returning
``dict[str, list[dict]]`` mapping category names to lists of documents.
"""

from tools.seed_data import dhaka, dubai, kuala_lumpur, toronto

CITY_GENERATORS: dict[str, object] = {
    "Toronto": toronto,
    "Dubai": dubai,
    "Kuala Lumpur": kuala_lumpur,
    "Dhaka": dhaka,
}


def get_city_data(city: str) -> dict[str, list[dict]]:
    """Return seed data for *city*, or raise ``KeyError`` if unknown."""
    module = CITY_GENERATORS.get(city)
    if module is None:
        raise KeyError(f"No seed data generator for city: {city!r}")
    return module.generate()  # type: ignore[union-attr]


__all__ = [
    "CITY_GENERATORS",
    "get_city_data",
    "toronto",
    "dubai",
    "kuala_lumpur",
    "dhaka",
]
