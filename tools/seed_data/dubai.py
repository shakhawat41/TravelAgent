"""Seed data generator for Dubai, UAE."""

from tools.seed_data.common import CATEGORIES, make_doc


def generate() -> dict[str, list[dict]]:
    """Return a dict of category → list of document dicts for Dubai."""
    city = "Dubai"
    data: dict[str, list[dict]] = {cat: [] for cat in CATEGORIES}

    # ── cost_of_living ───────────────────────────────────────────────
    data["cost_of_living"] = [
        make_doc(
            "Dubai cost of living index: high. Average meal at inexpensive restaurant: 35-50 AED ($10-14 USD). "
            "Mid-range restaurant dinner for two: 200-350 AED ($55-95 USD). Water bottle (1.5L): 2 AED. "
            "Average hotel night (3-star): 300-500 AED ($80-135 USD).",
            "cost_of_living", "general", city,
        ),
        make_doc(
            "Dubai taxi start fare: 12 AED ($3.30 USD), per km: 1.96 AED. Metro single trip: 3-7.50 AED. "
            "Monthly Nol card: 350 AED. No income tax. VAT: 5%.",
            "cost_of_living", "daily_expenses", city,
        ),
        make_doc(
            "Dubai accommodation ranges: hostels $20-40 USD/night, budget hotels $50-80 USD/night, "
            "mid-range $100-200 USD/night, luxury $250-800 USD/night. Peak season (Nov-Mar) prices 30-50% higher.",
            "cost_of_living", "accommodation", city,
        ),
    ]

    # ── activities ───────────────────────────────────────────────────
    data["activities"] = [
        make_doc(
            "Burj Khalifa: world's tallest building at 828m. At the Top observation deck (124th floor): "
            "169 AED ($46 USD). Duration: 1.5 hours. Category: landmark.",
            "activities", "landmarks", city,
        ),
        make_doc(
            "Dubai Mall: world's largest shopping mall with 1,200+ stores, aquarium, and ice rink. "
            "Free entry (attractions extra). Aquarium: 120 AED ($33 USD). Duration: 3-5 hours.",
            "activities", "shopping", city,
        ),
        make_doc(
            "Desert Safari: 4x4 dune bashing, camel riding, BBQ dinner, and belly dancing show. "
            "Cost: 150-300 AED ($40-80 USD). Duration: 6 hours. Category: adventure.",
            "activities", "adventure", city,
        ),
        make_doc(
            "Dubai Creek & Gold Souk: traditional abra boat ride (1 AED) across the creek. "
            "Explore Gold Souk and Spice Souk. Free to browse. Duration: 2-3 hours. Category: culture.",
            "activities", "culture", city,
        ),
        make_doc(
            "Palm Jumeirah & Atlantis: iconic palm-shaped island. Aquaventure Waterpark: 340 AED ($93 USD). "
            "Beach access at public beaches: free. Duration: 4-6 hours. Category: beach, family.",
            "activities", "beach", city,
        ),
    ]

    # ── visa_rules ───────────────────────────────────────────────────
    data["visa_rules"] = [
        make_doc(
            "UAE visa: citizens of 50+ countries get visa on arrival (30-90 days). "
            "US, UK, EU, Canada, Australia: 30-day visa on arrival, free. "
            "Others may need pre-arranged visa ($80-150 USD). Apply through airlines or sponsors.",
            "visa_rules", "entry_requirements", city,
        ),
    ]

    # ── travel_tips ──────────────────────────────────────────────────
    data["travel_tips"] = [
        make_doc(
            "Dubai travel tips: dress modestly in public (cover shoulders and knees in malls/souks). "
            "Alcohol only in licensed venues. Friday is the holy day. Tipping 10-15% appreciated. "
            "Best time to visit: November-March (cooler weather, 20-30°C).",
            "travel_tips", "general", city,
        ),
        make_doc(
            "Dubai safety: extremely safe, very low crime rate. Strict laws on public behaviour. "
            "No public displays of affection. Photography of government buildings prohibited. "
            "Emergency: 999 (police), 998 (ambulance).",
            "travel_tips", "safety", city,
        ),
    ]

    # ── transport ────────────────────────────────────────────────────
    data["transport"] = [
        make_doc(
            "Dubai Metro: modern, air-conditioned. Red and Green lines. Single trip: 3-7.50 AED. "
            "Day pass: 22 AED. Runs 5am-midnight (Fri until 1am). Covers major tourist areas.",
            "transport", "public_transit", city,
        ),
        make_doc(
            "Dubai taxi: metered, reliable. Airport to downtown: 60-80 AED ($16-22 USD). "
            "Car rental: $30-60 USD/day. Ride-hailing: Careem and Uber available. "
            "Water taxi (abra): 1 AED across Dubai Creek.",
            "transport", "taxi_rental", city,
        ),
    ]

    # ── hotels ───────────────────────────────────────────────────────
    data["hotels"] = [
        make_doc(
            "Rove Downtown Dubai: modern budget hotel near Dubai Mall. "
            "Rates from $70 USD/night. Rooftop pool, free wifi.",
            "hotels", "budget", city,
        ),
        make_doc(
            "Hilton Dubai Jumeirah: beachfront mid-range hotel. "
            "Rates from $150 USD/night. Private beach, multiple restaurants.",
            "hotels", "mid_range", city,
        ),
        make_doc(
            "Burj Al Arab Jumeirah: iconic 7-star luxury hotel on private island. "
            "Rates from $1,500 USD/night. Butler service, private beach, helipad.",
            "hotels", "luxury", city,
        ),
    ]

    # ── food_costs ───────────────────────────────────────────────────
    data["food_costs"] = [
        make_doc(
            "Dubai daily food costs: budget traveler $20-35 USD/day (shawarma, cafeterias, food courts). "
            "Moderate traveler $50-80 USD/day (casual dining). Premium traveler $100-250 USD/day "
            "(fine dining, hotel restaurants). Popular areas: Al Fahidi, JBR, DIFC.",
            "food_costs", "daily_estimates", city,
        ),
    ]

    # ── weather ──────────────────────────────────────────────────────
    data["weather"] = [
        make_doc(
            "Dubai weather: desert climate. Summer (Jun-Sep) 38-48°C, extremely hot and humid. "
            "Winter (Nov-Mar) 18-28°C, pleasant. Very little rainfall (avg 100mm/year). "
            "Best months: November-March. Avoid June-August.",
            "weather", "overview", city,
        ),
    ]

    return data
