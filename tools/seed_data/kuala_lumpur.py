"""Seed data generator for Kuala Lumpur, Malaysia."""

from tools.seed_data.common import CATEGORIES, make_doc


def generate() -> dict[str, list[dict]]:
    """Return a dict of category → list of document dicts for Kuala Lumpur."""
    city = "Kuala Lumpur"
    data: dict[str, list[dict]] = {cat: [] for cat in CATEGORIES}

    # ── cost_of_living ───────────────────────────────────────────────
    data["cost_of_living"] = [
        make_doc(
            "Kuala Lumpur cost of living index: low-moderate. Average meal at inexpensive restaurant: "
            "10-15 MYR ($2-3 USD). Mid-range restaurant dinner for two: 60-120 MYR ($13-26 USD). "
            "Average hotel night (3-star): 150-300 MYR ($32-65 USD).",
            "cost_of_living", "general", city,
        ),
        make_doc(
            "KL daily expenses: Grab ride (5km): 8-15 MYR ($2-3 USD). LRT single trip: 1.20-2.80 MYR. "
            "Water bottle: 1.50 MYR. Coffee at kopitiam: 3-5 MYR. SST (sales tax): 6%.",
            "cost_of_living", "daily_expenses", city,
        ),
        make_doc(
            "KL accommodation ranges: hostels $8-15 USD/night, budget hotels $20-40 USD/night, "
            "mid-range $40-80 USD/night, luxury $100-300 USD/night. Prices very affordable by global standards.",
            "cost_of_living", "accommodation", city,
        ),
    ]

    # ── activities ───────────────────────────────────────────────────
    data["activities"] = [
        make_doc(
            "Petronas Twin Towers: iconic 452m twin skyscrapers. Skybridge + observation deck: "
            "80 MYR ($17 USD) adult. Duration: 1.5 hours. Book in advance. Category: landmark.",
            "activities", "landmarks", city,
        ),
        make_doc(
            "Batu Caves: Hindu temple complex with 272 rainbow steps and 43m golden statue. "
            "Free entry. Duration: 2-3 hours. 13km north of city centre. Category: culture, religion.",
            "activities", "culture", city,
        ),
        make_doc(
            "Jalan Alor: famous street food paradise in Bukit Bintang. Satay, char kway teow, "
            "durian. Average meal: 15-30 MYR ($3-7 USD). Duration: 1.5-2 hours. Category: food.",
            "activities", "food", city,
        ),
        make_doc(
            "KL Bird Park: world's largest free-flight walk-in aviary. 3,000+ birds. "
            "Admission: 67 MYR ($14 USD) adult. Duration: 2-3 hours. Category: nature, family.",
            "activities", "nature", city,
        ),
        make_doc(
            "Islamic Arts Museum Malaysia: largest museum of Islamic arts in Southeast Asia. "
            "Admission: 14 MYR ($3 USD). Duration: 1.5-2 hours. Category: museum, culture.",
            "activities", "museums", city,
        ),
    ]

    # ── visa_rules ───────────────────────────────────────────────────
    data["visa_rules"] = [
        make_doc(
            "Malaysia visa: citizens of 160+ countries get visa-free entry (30-90 days). "
            "US, UK, EU, Canada, Australia: 90 days visa-free. "
            "Bangladesh, India, China: visa required ($20-80 USD). Apply at embassy or eVisa online.",
            "visa_rules", "entry_requirements", city,
        ),
    ]

    # ── travel_tips ──────────────────────────────────────────────────
    data["travel_tips"] = [
        make_doc(
            "KL travel tips: Grab (ride-hailing) is the best way to get around. "
            "Tipping not expected but appreciated. Remove shoes when entering homes/temples. "
            "Best time to visit: May-July and December-February (drier months).",
            "travel_tips", "general", city,
        ),
        make_doc(
            "KL safety: generally safe for tourists. Watch for petty theft in crowded areas. "
            "Tap water not recommended for drinking. Emergency: 999. "
            "Dress modestly when visiting mosques.",
            "travel_tips", "safety", city,
        ),
    ]

    # ── transport ────────────────────────────────────────────────────
    data["transport"] = [
        make_doc(
            "KL public transit: LRT, MRT, Monorail, KTM Komuter. Single trip: 1.20-6.40 MYR. "
            "Touch 'n Go card recommended. KLIA Ekspres to airport: 55 MYR ($12 USD), 28 minutes.",
            "transport", "public_transit", city,
        ),
        make_doc(
            "KL taxi/ride-hailing: Grab widely used, very affordable. Airport to city: 70-100 MYR ($15-22 USD). "
            "Car rental: $25-50 USD/day. Traffic congestion common during rush hours.",
            "transport", "taxi_rental", city,
        ),
    ]

    # ── hotels ───────────────────────────────────────────────────────
    data["hotels"] = [
        make_doc(
            "BackHome KL: popular backpacker hostel in Chinatown. "
            "Dorm beds from $8 USD/night. Private rooms from $25 USD/night.",
            "hotels", "budget", city,
        ),
        make_doc(
            "Impiana KLCC Hotel: mid-range hotel near Petronas Towers. "
            "Rates from $60 USD/night. Pool, spa, city views.",
            "hotels", "mid_range", city,
        ),
        make_doc(
            "Mandarin Oriental KL: luxury hotel at the base of Petronas Towers. "
            "Rates from $200 USD/night. Award-winning spa, fine dining.",
            "hotels", "luxury", city,
        ),
    ]

    # ── food_costs ───────────────────────────────────────────────────
    data["food_costs"] = [
        make_doc(
            "KL daily food costs: budget traveler $8-15 USD/day (hawker stalls, kopitiams). "
            "Moderate traveler $20-40 USD/day (casual restaurants). Premium traveler $50-100 USD/day "
            "(fine dining, hotel restaurants). Popular areas: Jalan Alor, Bangsar, KLCC.",
            "food_costs", "daily_estimates", city,
        ),
    ]

    # ── weather ──────────────────────────────────────────────────────
    data["weather"] = [
        make_doc(
            "KL weather: tropical climate, warm year-round. Temperature: 27-35°C. "
            "Humidity: 70-90%. Rainfall throughout the year, heaviest Oct-Dec. "
            "Afternoon thunderstorms common. Best months: May-July, January-February.",
            "weather", "overview", city,
        ),
    ]

    return data
