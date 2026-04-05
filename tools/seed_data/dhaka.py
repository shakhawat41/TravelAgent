"""Seed data generator for Dhaka, Bangladesh."""

from tools.seed_data.common import CATEGORIES, make_doc


def generate() -> dict[str, list[dict]]:
    """Return a dict of category → list of document dicts for Dhaka."""
    city = "Dhaka"
    data: dict[str, list[dict]] = {cat: [] for cat in CATEGORIES}

    # ── cost_of_living ───────────────────────────────────────────────
    data["cost_of_living"] = [
        make_doc(
            "Dhaka cost of living index: very low. Average meal at inexpensive restaurant: "
            "150-300 BDT ($1.40-2.80 USD). Mid-range restaurant dinner for two: 1,000-2,500 BDT ($9-23 USD). "
            "Average hotel night (3-star): 3,000-6,000 BDT ($28-55 USD).",
            "cost_of_living", "general", city,
        ),
        make_doc(
            "Dhaka daily expenses: CNG auto-rickshaw ride: 50-150 BDT ($0.50-1.40 USD). "
            "Ride-share (Pathao/Uber): 100-300 BDT. Water bottle: 20 BDT. Tea: 10-20 BDT. VAT: 15%.",
            "cost_of_living", "daily_expenses", city,
        ),
        make_doc(
            "Dhaka accommodation ranges: guesthouses $10-20 USD/night, budget hotels $20-40 USD/night, "
            "mid-range $40-80 USD/night, luxury $80-200 USD/night. Very affordable for international travelers.",
            "cost_of_living", "accommodation", city,
        ),
    ]

    # ── activities ───────────────────────────────────────────────────
    data["activities"] = [
        make_doc(
            "Lalbagh Fort: 17th-century Mughal fort complex with gardens and museum. "
            "Admission: 20 BDT ($0.20 USD) locals, 200 BDT ($1.85 USD) foreigners. "
            "Duration: 1.5-2 hours. Category: history, landmark.",
            "activities", "landmarks", city,
        ),
        make_doc(
            "Ahsan Manzil (Pink Palace): stunning 19th-century palace museum on the Buriganga River. "
            "Admission: 20 BDT locals, 100 BDT foreigners. Duration: 1-1.5 hours. Category: history, museum.",
            "activities", "museums", city,
        ),
        make_doc(
            "Sadarghat: one of the busiest river ports in the world. Watch hundreds of ferries, "
            "launches, and wooden boats. Boat ride: 20-50 BDT. Duration: 1-2 hours. Category: culture.",
            "activities", "culture", city,
        ),
        make_doc(
            "Old Dhaka walking tour: explore Shankhari Bazar (Hindu street), Star Mosque, "
            "Armenian Church. Guide: 500-1,000 BDT. Duration: 3-4 hours. Category: history, culture.",
            "activities", "culture", city,
        ),
        make_doc(
            "National Parliament House (Jatiya Sangsad Bhaban): architectural masterpiece by Louis Kahn. "
            "Free exterior visit. Interior tours by appointment. Duration: 1 hour. Category: architecture.",
            "activities", "architecture", city,
        ),
    ]

    # ── visa_rules ───────────────────────────────────────────────────
    data["visa_rules"] = [
        make_doc(
            "Bangladesh visa: most nationalities require a visa. Visa on arrival available for many countries "
            "($51 USD, 30 days). US, UK, EU citizens can get visa on arrival. "
            "Apply online at evisa.gov.bd. Processing: 3-5 business days.",
            "visa_rules", "entry_requirements", city,
        ),
    ]

    # ── travel_tips ──────────────────────────────────────────────────
    data["travel_tips"] = [
        make_doc(
            "Dhaka travel tips: traffic is extremely congested — allow extra travel time. "
            "Rickshaws are iconic and cheap for short distances. Bargain at markets. "
            "Best time to visit: November-February (cool, dry season). Avoid June-September (monsoon).",
            "travel_tips", "general", city,
        ),
        make_doc(
            "Dhaka safety: exercise caution, especially at night. Petty theft in crowded areas. "
            "Drink only bottled water. Emergency: 999. Dress conservatively. "
            "Friday is the weekly holiday.",
            "travel_tips", "safety", city,
        ),
    ]

    # ── transport ────────────────────────────────────────────────────
    data["transport"] = [
        make_doc(
            "Dhaka public transit: buses (10-30 BDT), CNG auto-rickshaws (metered, 50-200 BDT). "
            "Dhaka Metro Rail Line 6 opened 2022: 20-100 BDT. Airport to city: taxi 800-1,200 BDT ($7-11 USD).",
            "transport", "public_transit", city,
        ),
        make_doc(
            "Dhaka ride-hailing: Pathao and Uber available. Bike rides: 30-80 BDT. Car rides: 100-400 BDT. "
            "Car rental with driver: $30-50 USD/day. Self-drive not recommended due to traffic.",
            "transport", "taxi_rental", city,
        ),
    ]

    # ── hotels ───────────────────────────────────────────────────────
    data["hotels"] = [
        make_doc(
            "Hotel 71: popular budget-friendly hotel in Gulshan. "
            "Rates from $35 USD/night. Clean rooms, restaurant, wifi.",
            "hotels", "budget", city,
        ),
        make_doc(
            "Lakeshore Hotel: mid-range hotel in Banani near Gulshan Lake. "
            "Rates from $60 USD/night. Lake views, restaurant, business centre.",
            "hotels", "mid_range", city,
        ),
        make_doc(
            "Pan Pacific Sonargaon Dhaka: luxury 5-star hotel in Motijheel. "
            "Rates from $120 USD/night. Pool, spa, multiple restaurants, heritage property.",
            "hotels", "luxury", city,
        ),
    ]

    # ── food_costs ───────────────────────────────────────────────────
    data["food_costs"] = [
        make_doc(
            "Dhaka daily food costs: budget traveler $5-10 USD/day (street food, local restaurants). "
            "Moderate traveler $15-30 USD/day (casual dining). Premium traveler $30-60 USD/day "
            "(hotel restaurants, fine dining). Popular areas: Gulshan, Banani, Old Dhaka.",
            "food_costs", "daily_estimates", city,
        ),
    ]

    # ── weather ──────────────────────────────────────────────────────
    data["weather"] = [
        make_doc(
            "Dhaka weather: tropical monsoon climate. Summer (Mar-May) 30-40°C, very hot. "
            "Monsoon (Jun-Sep) 25-33°C, heavy rainfall. Winter (Nov-Feb) 12-25°C, pleasant and dry. "
            "Best months: November-February. Avoid monsoon season.",
            "weather", "overview", city,
        ),
    ]

    return data
