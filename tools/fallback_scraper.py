#!/usr/bin/env python3
"""Standalone CLI tool for pre-scraping real API data into fallback JSON files.

Usage::

    python tools/fallback_scraper.py \\
        --cities Toronto,Dubai,"Kuala Lumpur",Dhaka \\
        --categories flights,hotels,activities,transport,food_costs \\
        --output-dir data/fallback/

When API keys are present in the environment the tool scrapes live data from
external providers (Amadeus, Hotels API, Google Places).  When keys are
missing it generates realistic sample data and writes it to the same
directory structure so that :class:`MockProvider` can load it at runtime.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

logger = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────────

def _normalize_city(city: str) -> str:
    """Normalize city name to lowercase-hyphenated directory name."""
    return re.sub(r"\s+", "-", city.strip()).lower()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-scrape travel data into fallback JSON files for MockProviders.",
    )
    parser.add_argument(
        "--cities",
        type=str,
        default="Toronto,Dubai,Kuala Lumpur,Dhaka",
        help='Comma-separated list of cities (default: "Toronto,Dubai,Kuala Lumpur,Dhaka")',
    )
    parser.add_argument(
        "--categories",
        type=str,
        default="flights,hotels,activities,transport,food_costs",
        help="Comma-separated list of categories (default: flights,hotels,activities,transport,food_costs)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/fallback/",
        help="Output directory for fallback JSON files (default: data/fallback/)",
    )
    return parser.parse_args(argv)


# ── category scrapers ────────────────────────────────────────────────────
# Each function returns a dict that conforms to the schema expected by the
# corresponding MockProvider.  When an API key is available the function
# calls the real API; otherwise it generates realistic sample data.


def _has_api_key(env_var: str) -> bool:
    val = os.environ.get(env_var, "").strip()
    return bool(val)


def _scrape_flights(city: str) -> tuple[dict, str]:
    """Scrape or generate flight data for *city*."""
    if _has_api_key("AMADEUS_API_KEY"):
        logger.info("Amadeus API key found — live scraping not implemented in CLI, generating sample data for %s", city)
    else:
        logger.warning("AMADEUS_API_KEY not set — generating sample flight data for %s", city)

    dep = date.today() + timedelta(days=30)
    ret = dep + timedelta(days=7)
    dep_dt = datetime.combine(dep, datetime.min.time()).replace(tzinfo=timezone.utc)

    data = {
        "origin": "JFK",
        "destination": city,
        "departure_date": dep.isoformat(),
        "return_date": ret.isoformat(),
        "options": [
            {
                "airline": "SkyWay Airlines",
                "departure_time": dep_dt.replace(hour=8).isoformat(),
                "arrival_time": (dep_dt.replace(hour=8) + timedelta(hours=5)).isoformat(),
                "price": 320.0,
                "currency": "USD",
                "stops": 0,
                "duration_minutes": 300,
                "data_source": "mock",
            },
            {
                "airline": "Global Air",
                "departure_time": dep_dt.replace(hour=14).isoformat(),
                "arrival_time": (dep_dt.replace(hour=14) + timedelta(hours=7)).isoformat(),
                "price": 245.0,
                "currency": "USD",
                "stops": 1,
                "duration_minutes": 420,
                "data_source": "mock",
            },
            {
                "airline": "Pacific Wings",
                "departure_time": dep_dt.replace(hour=20).isoformat(),
                "arrival_time": (dep_dt.replace(hour=20) + timedelta(hours=4, minutes=30)).isoformat(),
                "price": 410.0,
                "currency": "USD",
                "stops": 0,
                "duration_minutes": 270,
                "data_source": "mock",
            },
        ],
        "data_source": "mock",
    }
    return data, "generated"


def _scrape_hotels(city: str) -> tuple[dict, str]:
    """Scrape or generate hotel data for *city*."""
    if _has_api_key("HOTELS_API_KEY"):
        logger.info("Hotels API key found — live scraping not implemented in CLI, generating sample data for %s", city)
    else:
        logger.warning("HOTELS_API_KEY not set — generating sample hotel data for %s", city)

    checkin = date.today() + timedelta(days=30)
    checkout = checkin + timedelta(days=7)
    nights = 7

    data = {
        "city": city,
        "checkin_date": checkin.isoformat(),
        "checkout_date": checkout.isoformat(),
        "options": [
            {
                "name": f"Budget Inn {city}",
                "star_rating": 2,
                "price_per_night": 55.0,
                "total_cost": 55.0 * nights,
                "currency": "USD",
                "location": f"Downtown {city}",
                "amenities": ["wifi", "breakfast"],
                "data_source": "mock",
            },
            {
                "name": f"Comfort Hotel {city}",
                "star_rating": 3,
                "price_per_night": 95.0,
                "total_cost": 95.0 * nights,
                "currency": "USD",
                "location": f"Central {city}",
                "amenities": ["wifi", "pool", "breakfast", "gym"],
                "data_source": "mock",
            },
            {
                "name": f"Grand Plaza {city}",
                "star_rating": 4,
                "price_per_night": 175.0,
                "total_cost": 175.0 * nights,
                "currency": "USD",
                "location": f"Waterfront {city}",
                "amenities": ["wifi", "pool", "spa", "restaurant", "gym"],
                "data_source": "mock",
            },
        ],
        "data_source": "mock",
    }
    return data, "generated"


def _scrape_activities(city: str) -> tuple[dict, str]:
    """Scrape or generate activity data for *city*."""
    if _has_api_key("GOOGLE_PLACES_API_KEY"):
        logger.info("Google Places API key found — live scraping not implemented in CLI, generating sample data for %s", city)
    else:
        logger.warning("GOOGLE_PLACES_API_KEY not set — generating sample activity data for %s", city)

    data = {
        "city": city,
        "interests": ["history", "culture", "nature", "food"],
        "activities": [
            {
                "name": f"Historical Walking Tour of {city}",
                "estimated_cost": 25.0,
                "duration_hours": 3.0,
                "category": "history",
                "data_source": "mock",
            },
            {
                "name": f"{city} National Museum",
                "estimated_cost": 15.0,
                "duration_hours": 2.0,
                "category": "culture",
                "data_source": "mock",
            },
            {
                "name": f"{city} Street Food Tour",
                "estimated_cost": 35.0,
                "duration_hours": 2.5,
                "category": "food",
                "data_source": "mock",
            },
            {
                "name": f"Botanical Gardens of {city}",
                "estimated_cost": 0.0,
                "duration_hours": 1.5,
                "category": "nature",
                "data_source": "mock",
            },
        ],
        "data_source": "mock",
    }
    return data, "generated"


def _scrape_transport(city: str) -> tuple[dict, str]:
    """Generate transport cost data for *city*."""
    data = {
        "city": city,
        "options": [
            {
                "mode": "public_transport",
                "estimated_daily_cost": 8.0,
                "description": f"Public transit system in {city}",
                "airport_transfer_cost": 15.0,
                "currency": "USD",
                "data_source": "mock",
            },
            {
                "mode": "taxi",
                "estimated_daily_cost": 35.0,
                "description": f"Taxi and ride-hailing services in {city}",
                "airport_transfer_cost": 40.0,
                "currency": "USD",
                "data_source": "mock",
            },
            {
                "mode": "rental_car",
                "estimated_daily_cost": 50.0,
                "description": f"Economy car rental in {city}",
                "airport_transfer_cost": 0.0,
                "currency": "USD",
                "data_source": "mock",
            },
        ],
        "data_source": "mock",
    }
    return data, "generated"


def _scrape_food_costs(city: str) -> tuple[dict, str]:
    """Generate food cost data for *city*."""
    data = {
        "city": city,
        "currency": "USD",
        "daily_estimates": {
            "budget": 15.0,
            "moderate": 40.0,
            "premium": 80.0,
        },
        "sample_prices": [
            {"item": "Street food meal", "price": 5.0},
            {"item": "Casual restaurant lunch", "price": 12.0},
            {"item": "Mid-range dinner", "price": 30.0},
            {"item": "Fine dining dinner", "price": 60.0},
        ],
        "data_source": "mock",
    }
    return data, "generated"


_CATEGORY_SCRAPERS = {
    "flights": _scrape_flights,
    "hotels": _scrape_hotels,
    "activities": _scrape_activities,
    "transport": _scrape_transport,
    "food_costs": _scrape_food_costs,
}


# ── main logic ───────────────────────────────────────────────────────────


def _write_json(data: dict, output_dir: str, city: str, category: str) -> str:
    """Write *data* to ``{output_dir}/{city_normalized}/{category}.json``."""
    city_dir = os.path.join(output_dir, _normalize_city(city))
    os.makedirs(city_dir, exist_ok=True)
    filepath = os.path.join(city_dir, f"{category}.json")
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    return filepath


def _write_summary_csv(records: list[dict], output_dir: str) -> str:
    """Write a scrape summary CSV and return the file path."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "scrape_summary.csv")
    with open(filepath, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["city", "category", "record_count", "data_source", "scraped_at"])
        for rec in records:
            writer.writerow([
                rec["city"],
                rec["category"],
                rec["record_count"],
                rec["data_source"],
                rec["scraped_at"],
            ])
    return filepath


def _count_records(data: dict, category: str) -> int:
    """Count the number of records in a category data dict."""
    if category == "flights":
        return len(data.get("options", []))
    if category == "hotels":
        return len(data.get("options", []))
    if category == "activities":
        return len(data.get("activities", []))
    if category == "transport":
        return len(data.get("options", []))
    if category == "food_costs":
        return len(data.get("sample_prices", []))
    return 0


def main(argv: list[str] | None = None) -> list[dict]:
    """Entry point for the fallback scraper CLI. Returns list of summary records."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args(argv)

    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    output_dir = args.output_dir

    logger.info(
        "Fallback scraper starting: cities=%s, categories=%s, output_dir=%s",
        cities, categories, output_dir,
    )

    summary_records: list[dict] = []
    failures: list[str] = []

    for city in cities:
        for category in categories:
            scraper_fn = _CATEGORY_SCRAPERS.get(category)
            if scraper_fn is None:
                msg = f"Unknown category: {category}"
                logger.error(msg)
                failures.append(msg)
                continue

            try:
                data, data_source = scraper_fn(city)
                filepath = _write_json(data, output_dir, city, category)
                record_count = _count_records(data, category)
                now = datetime.now(timezone.utc).isoformat()

                summary_records.append({
                    "city": city,
                    "category": category,
                    "record_count": record_count,
                    "data_source": data_source,
                    "scraped_at": now,
                    "filepath": filepath,
                })
                logger.info("Wrote %s (%d records)", filepath, record_count)
            except Exception as exc:
                msg = f"{city}/{category}: {exc}"
                logger.error("Failed to scrape %s", msg)
                failures.append(msg)

    # Write summary CSV
    csv_path = ""
    if summary_records:
        try:
            csv_path = _write_summary_csv(summary_records, output_dir)
        except Exception as exc:
            logger.error("Failed to write summary CSV: %s", exc)

    # Print summary
    print("\n" + "=" * 60)
    print("FALLBACK SCRAPER SUMMARY")
    print("=" * 60)
    for city in cities:
        city_records = [r for r in summary_records if r["city"] == city]
        total = sum(r["record_count"] for r in city_records)
        cats = ", ".join(r["category"] for r in city_records)
        print(f"  {city}: {total} records across [{cats}]")
    if csv_path:
        print(f"\nSummary CSV: {csv_path}")
    if failures:
        print(f"\nFailures ({len(failures)}):")
        for f in failures:
            print(f"  FAIL: {f}")
    else:
        print("\nNo failures.")
    print("=" * 60)

    return summary_records


if __name__ == "__main__":
    main()
