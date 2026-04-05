"""Seed data generator for Toronto, Canada."""

from tools.seed_data.common import CATEGORIES, make_doc


def generate() -> dict[str, list[dict]]:
    """Return a dict of category → list of document dicts for Toronto."""
    city = "Toronto"
    data: dict[str, list[dict]] = {cat: [] for cat in CATEGORIES}

    # ── cost_of_living ───────────────────────────────────────────────
    data["cost_of_living"] = [
        make_doc(
            "Toronto cost of living index: moderate-high. Average meal at inexpensive restaurant: $18-25 CAD. "
            "Mid-range restaurant dinner for two: $80-120 CAD. Monthly transit pass: $156 CAD. "
            "Average hotel night (3-star): $150-220 CAD. Cappuccino: $5.50 CAD.",
            "cost_of_living", "general", city,
        ),
        make_doc(
            "Toronto grocery prices: milk (1L) $3.20 CAD, bread $3.50 CAD, eggs (12) $4.80 CAD. "
            "Taxi start fare: $4.25 CAD, per km: $1.75 CAD. Uber average ride: $15-25 CAD.",
            "cost_of_living", "daily_expenses", city,
        ),
        make_doc(
            "Toronto accommodation ranges: hostels $40-60 CAD/night, budget hotels $100-150 CAD/night, "
            "mid-range $150-250 CAD/night, luxury $300-600 CAD/night. Airbnb average: $120-180 CAD/night.",
            "cost_of_living", "accommodation", city,
        ),
    ]

    # ── activities ───────────────────────────────────────────────────
    data["activities"] = [
        make_doc(
            "CN Tower: iconic 553m tower with glass floor and revolving restaurant. "
            "Admission: $43 CAD adult, $33 CAD child. Duration: 1.5-2 hours. Category: landmark.",
            "activities", "landmarks", city,
        ),
        make_doc(
            "Royal Ontario Museum (ROM): Canada's largest museum of world cultures and natural history. "
            "Admission: $23 CAD adult, $14 CAD child. Duration: 2-3 hours. Category: museum.",
            "activities", "museums", city,
        ),
        make_doc(
            "Kensington Market: vibrant multicultural neighbourhood with vintage shops, cafes, and street art. "
            "Free to explore. Duration: 2-3 hours. Category: culture, shopping.",
            "activities", "culture", city,
        ),
        make_doc(
            "Toronto Islands: car-free island park with beaches, gardens, and skyline views. "
            "Ferry: $8.70 CAD round trip. Duration: 3-5 hours. Category: nature, family.",
            "activities", "nature", city,
        ),
        make_doc(
            "St. Lawrence Market: historic market with over 120 vendors. Named world's best food market. "
            "Free entry. Duration: 1-2 hours. Category: food, culture.",
            "activities", "food", city,
        ),
    ]

    # ── visa_rules ───────────────────────────────────────────────────
    data["visa_rules"] = [
        make_doc(
            "Canada visa: US citizens need valid passport, no visa required for stays up to 180 days. "
            "EU/UK citizens need eTA ($7 CAD). Most other nationalities require a visitor visa. "
            "Processing time: 1-4 weeks. Apply online at canada.ca.",
            "visa_rules", "entry_requirements", city,
        ),
    ]

    # ── travel_tips ──────────────────────────────────────────────────
    data["travel_tips"] = [
        make_doc(
            "Toronto travel tips: TTC day pass ($13.50 CAD) is best for tourists. "
            "Tipping 15-20% expected at restaurants. Tax (HST) is 13% added at checkout. "
            "Best time to visit: June-September for warm weather, December for holiday markets.",
            "travel_tips", "general", city,
        ),
        make_doc(
            "Toronto safety: generally very safe. Avoid walking alone late at night in Moss Park area. "
            "Emergency: 911. Healthcare is expensive for visitors — travel insurance recommended.",
            "travel_tips", "safety", city,
        ),
    ]

    # ── transport ────────────────────────────────────────────────────
    data["transport"] = [
        make_doc(
            "Toronto public transit (TTC): single fare $3.35 CAD (Presto card). Subway, buses, streetcars. "
            "UP Express to Pearson Airport: $12.35 CAD. Taxi from airport: $55-65 CAD flat rate.",
            "transport", "public_transit", city,
        ),
        make_doc(
            "Toronto car rental: $50-80 CAD/day for economy. Parking downtown: $20-40 CAD/day. "
            "Ride-share (Uber/Lyft) widely available. Bike Share Toronto: $7 CAD/day pass.",
            "transport", "car_rental", city,
        ),
    ]

    # ── hotels ───────────────────────────────────────────────────────
    data["hotels"] = [
        make_doc(
            "HI Toronto Hostel: budget option in downtown. Dorm beds from $45 CAD/night. "
            "Private rooms from $120 CAD/night. Free wifi, kitchen access.",
            "hotels", "budget", city,
        ),
        make_doc(
            "Chelsea Hotel Toronto: large mid-range hotel near Yonge-Dundas. "
            "Rates from $180 CAD/night. Pool, fitness centre, family-friendly.",
            "hotels", "mid_range", city,
        ),
        make_doc(
            "Fairmont Royal York: luxury landmark hotel near Union Station. "
            "Rates from $350 CAD/night. Spa, multiple restaurants, historic elegance.",
            "hotels", "luxury", city,
        ),
    ]

    # ── food_costs ───────────────────────────────────────────────────
    data["food_costs"] = [
        make_doc(
            "Toronto daily food costs: budget traveler $30-45 CAD/day (street food, food courts). "
            "Moderate traveler $60-90 CAD/day (casual restaurants). Premium traveler $120-200 CAD/day "
            "(fine dining). Popular areas: Kensington Market, Chinatown, Queen West.",
            "food_costs", "daily_estimates", city,
        ),
    ]

    # ── weather ──────────────────────────────────────────────────────
    data["weather"] = [
        make_doc(
            "Toronto weather: continental climate. Summer (Jun-Aug) 20-30°C, humid. "
            "Winter (Dec-Feb) -10 to -1°C, snow common. Spring/Fall 5-18°C, variable. "
            "Best months: June-September. Rainy season: April-May.",
            "weather", "overview", city,
        ),
    ]

    return data
