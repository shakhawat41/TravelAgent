"""Shared utilities for seed data generators."""

from datetime import datetime, timezone
from typing import Any


def make_doc(content: str, category: str, subcategory: str, city: str, source: str = "seed_data") -> dict[str, Any]:
    """Create a standard seed data document dict.

    Each document has ``content`` (str) and ``metadata`` (dict) keys,
    ready for RAG ingestion.
    """
    return {
        "content": content,
        "metadata": {
            "category": category,
            "subcategory": subcategory,
            "city": city,
            "source": source,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
        },
    }


CATEGORIES = [
    "cost_of_living",
    "activities",
    "visa_rules",
    "travel_tips",
    "transport",
    "hotels",
    "food_costs",
    "weather",
]
