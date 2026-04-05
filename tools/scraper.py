#!/usr/bin/env python3
"""Standalone CLI scraper that loads city travel data into ChromaDB and exports CSV.

Usage::

    python tools/scraper.py --cities Toronto,Dubai,"Kuala Lumpur",Dhaka --mode initial --output-dir data/exports/

The scraper uses seed-data generators from ``tools/seed_data/`` to produce
structured travel documents for each city across 8 categories, ingests them
into ChromaDB via :class:`~travel_planner.services.rag_service.RAGService`,
and writes a per-city CSV export.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure the project root is on sys.path so imports work when invoked as
# ``python tools/scraper.py`` from the repo root.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import chromadb  # noqa: E402

from tools.seed_data import get_city_data  # noqa: E402
from tools.seed_data.common import CATEGORIES  # noqa: E402
from travel_planner.services.rag_service import RAGService  # noqa: E402

logger = logging.getLogger(__name__)

COLLECTION_NAME = "travel_knowledge"


def _normalize_city(city: str) -> str:
    return re.sub(r"\s+", "-", city.strip()).lower()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape / generate city travel data, load into ChromaDB, and export CSV.",
    )
    parser.add_argument(
        "--cities",
        type=str,
        default="Toronto,Dubai,Kuala Lumpur,Dhaka",
        help='Comma-separated list of cities (default: "Toronto,Dubai,Kuala Lumpur,Dhaka")',
    )
    parser.add_argument(
        "--mode",
        choices=["initial", "refresh"],
        default="initial",
        help="initial = full ingest; refresh = update existing docs (default: initial)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/exports/",
        help="Directory for CSV exports (default: data/exports/)",
    )
    return parser.parse_args(argv)


def _export_csv(city: str, documents: list[dict], output_dir: str) -> str:
    """Write a CSV file for *city* and return the file path."""
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{_normalize_city(city)}.csv"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["category", "subcategory", "content", "source", "scraped_at"])
        for doc in documents:
            meta = doc.get("metadata", {})
            writer.writerow([
                meta.get("category", ""),
                meta.get("subcategory", ""),
                doc.get("content", ""),
                meta.get("source", ""),
                meta.get("scraped_at", ""),
            ])
    return filepath


def _process_city(
    city: str,
    mode: str,
    rag: RAGService,
    output_dir: str,
) -> dict:
    """Process a single city: generate data, load into ChromaDB, export CSV.

    Returns a summary dict with keys: city, docs_loaded, csv_path, failures.
    """
    summary: dict = {"city": city, "docs_loaded": 0, "csv_path": "", "failures": []}
    all_docs: list[dict] = []

    try:
        city_data = get_city_data(city)
    except KeyError:
        msg = f"No seed data generator for city: {city}"
        logger.error(msg)
        summary["failures"].append(msg)
        return summary

    for category in CATEGORIES:
        try:
            docs = city_data.get(category, [])
            if not docs:
                continue

            # Ensure city metadata is set on every document
            for doc in docs:
                doc.setdefault("metadata", {})
                doc["metadata"]["city"] = city

            if mode == "refresh":
                for doc in docs:
                    prefix = f"{_normalize_city(city)}_{category}"
                    rag.update_document(
                        doc_id_prefix=prefix,
                        content=doc["content"],
                        metadata=doc["metadata"],
                        collection_name=COLLECTION_NAME,
                    )
            else:
                rag.ingest(documents=docs, collection_name=COLLECTION_NAME)

            all_docs.extend(docs)
            summary["docs_loaded"] += len(docs)
        except Exception as exc:
            msg = f"{city}/{category}: {exc}"
            logger.error("Failed to process %s", msg)
            summary["failures"].append(msg)

    # Export CSV
    if all_docs:
        try:
            summary["csv_path"] = _export_csv(city, all_docs, output_dir)
        except Exception as exc:
            msg = f"CSV export for {city}: {exc}"
            logger.error(msg)
            summary["failures"].append(msg)

    return summary


def main(argv: list[str] | None = None) -> list[dict]:
    """Entry point for the scraper CLI. Returns list of per-city summaries."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args(argv)

    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    mode = args.mode
    output_dir = args.output_dir

    logger.info("Scraper starting: cities=%s, mode=%s, output_dir=%s", cities, mode, output_dir)

    # Connect to ChromaDB (ephemeral by default; persistent if CHROMA_DIR is set)
    chroma_dir = os.environ.get("CHROMA_DIR")
    if chroma_dir:
        client = chromadb.PersistentClient(path=chroma_dir)
    else:
        client = chromadb.Client()

    rag = RAGService(chroma_client=client)

    summaries: list[dict] = []
    for city in cities:
        result = _process_city(city, mode, rag, output_dir)
        summaries.append(result)

    # Print summary
    print("\n" + "=" * 60)
    print("SCRAPER SUMMARY")
    print("=" * 60)
    total_docs = 0
    total_failures = 0
    for s in summaries:
        status = "OK" if not s["failures"] else f"PARTIAL ({len(s['failures'])} failures)"
        csv_info = s["csv_path"] if s["csv_path"] else "none"
        print(f"  {s['city']}: {s['docs_loaded']} docs loaded, CSV: {csv_info} [{status}]")
        total_docs += s["docs_loaded"]
        total_failures += len(s["failures"])
        for f in s["failures"]:
            print(f"    FAIL: {f}")
    print(f"\nTotal: {total_docs} documents loaded, {total_failures} failures")
    print("=" * 60)

    return summaries


if __name__ == "__main__":
    main()
