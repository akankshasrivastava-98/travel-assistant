"""Generate the mock booking platform's data.

Same seed + same start date + same number of days = exactly the same data.
All operator names are fictional.
"""
import random
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# (city A, city B, distance km, duration minutes) -> both directions are created
ROUTES = [
    ("Delhi", "Jaipur", 280, 330),
    ("Mumbai", "Pune", 150, 210),
    ("Bengaluru", "Chennai", 345, 390),
    ("Bengaluru", "Hyderabad", 570, 600),
    ("Delhi", "Lucknow", 555, 540),
    ("Mumbai", "Goa", 590, 660),
    ("Hyderabad", "Vijayawada", 275, 330),
    ("Ahmedabad", "Mumbai", 525, 540),
]

OPERATORS = [
    "Neelkamal Roadways", "Saffron Wheels", "Monsoon Coachlines",
    "Tarang Travels", "Chandni Intercity", "Peacock Sleeper Lines",
    "Vayu Coaches", "Banyan Bus Co.", "Ganga Gati Travels",
    "Deccan Dawn Travels", "Kaveri Starliner", "Indradhanush Motors",
    "Sahyadri Night Express", "Marigold Journeys", "Ashoka Highway Lines",
]

# Dates when buses are fuller and pricier (festivals, long weekends)
FESTIVAL_DATES = [date(2027, 1, 14), date(2027, 1, 26)]

# Each operator picks one shape of refund bands: (min_hours, max_hours)
RULE_TEMPLATES = [
    [(0, 12), (12, 24), (24, 48), (48, None)],
    [(0, 6), (6, 24), (24, 72), (72, None)],
    [(0, 12), (12, 48), (48, None)],
]
POLICY_V1_DATE = date(2026, 6, 1)
POLICY_V2_DATE = date(2026, 12, 1)   # one operator changes its policy

FIRST_NAMES = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Sneha", "Arjun",
               "Kavya", "Rahul", "Meera", "Aditya", "Pooja", "Karan", "Divya",
               "Siddharth", "Neha", "Ishaan", "Riya", "Manish", "Shreya"]
LAST_NAMES = ["Sharma", "Iyer", "Reddy", "Patel", "Singh", "Nair", "Gupta",
              "Rao", "Joshi", "Mehta", "Das", "Kulkarni", "Verma", "Menon"]


def build_rules(rng, operator_ids):
    """Refund rules per operator. The first operator also gets a stricter v2."""
    rules = []
    for op_id in operator_ids:
        bands = rng.choice(RULE_TEMPLATES)
        pcts = [rng.choice([0, 0, 10])] + sorted(
            rng.sample([25, 40, 50, 60, 75, 80, 90], len(bands) - 1))
        for (lo, hi), pct in zip(bands, pcts):
            rules.append(dict(operator_id=op_id, policy_version=1,
                              effective_from=POLICY_V1_DATE,
                              min_hours_before=lo, max_hours_before=hi,
                              refund_pct=pct))
        if op_id == operator_ids[0]:  # the "policy changed" operator
            for (lo, hi), pct in zip(bands, pcts):
                rules.append(dict(operator_id=op_id, policy_version=2,
                                  effective_from=POLICY_V2_DATE,
                                  min_hours_before=lo, max_hours_before=hi,
                                  refund_pct=max(0, pct - 15)))
    return rules


def refund_pct(rules, operator_id, departure_at, cancelled_at):
    """Refund % under the policy in force on the cancellation date."""
    own = [r for r in rules if r["operator_id"] == operator_id
           and r["effective_from"] <= cancelled_at.date()]
    latest = max(r["policy_version"] for r in own)
    hours = (departure_at - cancelled_at).total_seconds() / 3600
    for r in own:
        if r["policy_version"] != latest:
            continue
        if r["min_hours_before"] <= hours and (
                r["max_hours_before"] is None or hours < r["max_hours_before"]):
            return r["refund_pct"]
    return 0


def occupancy(rng, day):
    """Share of seats already booked: fuller on Fridays, Sundays, festivals."""
    occ = 0.35 + {4: 0.30, 5: 0.10, 6: 0.20}.get(day.weekday(), 0)
    if day in FESTIVAL_DATES or day + timedelta(days=1) in FESTIVAL_DATES:
        occ += 0.35
    occ += rng.uniform(-0.10, 0.10)
    return min(max(occ, 0.05), 0.95)


def seat_layout(bus_type):
    if bus_type == "sleeper":   # 15 berths per deck
        return ([(f"L{i}", "lower") for i in range(1, 16)]
                + [(f"U{i}", "upper") for i in range(1, 16)])
    return [(f"S{i}", "lower") for i in range(1, 37)]   # 2+2 seater, 9 rows


def round10(x):
    return int(round(x / 10) * 10)


def generate(seed=42, start=date(2027, 1, 1), days=30):
    rng = random.Random(seed)
    data = {k: [] for k in ["operators", "routes", "trips", "seats",
                            "users", "bookings", "cancellation_rules"]}

    # operators
    fare_mult = {}
    for i, name in enumerate(OPERATORS, start=1):
        data["operators"].append(dict(id=i, name=name,
                                      rating=round(rng.uniform(3.2, 4.8), 1)))
        fare_mult[i] = rng.uniform(0.9, 1.25)
    op_ids = [o["id"] for o in data["operators"]]

    # cancellation rules
    rules = build_rules(rng, op_ids)
    for i, r in enumerate(rules, start=1):
        data["cancellation_rules"].append(dict(id=i, **r))

    # routes (both directions)
    for a, b, km, mins in ROUTES:
        for origin, dest in [(a, b), (b, a)]:
            data["routes"].append(dict(id=len(data["routes"]) + 1,
                                       origin=origin, destination=dest,
                                       distance_km=km, duration_min=mins))

    # users
    for i in range(1, 301):
        data["users"].append(dict(
            id=i,
            name=f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            email=f"user{i}@example.com",
            preferred_language="hi" if rng.random() < 0.3 else "en"))
    user_ids = [u["id"] for u in data["users"]]

    # timetable: which operators run each route, at what times, on which bus
    timetable = []
    for route in data["routes"]:
        long_route = route["distance_km"] >= 400
        for op_id in sorted(rng.sample(op_ids, rng.randint(4, 6))):
            bus_type = ("sleeper" if long_route or rng.random() < 0.3
                        else "seater")
            n_departures = 1 if long_route else rng.choice([1, 2])
            hours = (rng.sample([19, 20, 21, 22, 23], n_departures) if long_route
                     else rng.sample(range(6, 23), n_departures))
            for h in sorted(hours):
                timetable.append((route, op_id, bus_type,
                                  time(h, rng.choice([0, 15, 30, 45]))))

    # trips, seats and bookings, day by day
    for d in range(days):
        day = start + timedelta(days=d)
        occ = occupancy(rng, day)
        surge = 1.0
        if day.weekday() >= 4:
            surge *= 1.15
        if day in FESTIVAL_DATES:
            surge *= 1.3

        for route, op_id, bus_type, dep_time in timetable:
            departure = datetime.combine(day, dep_time, tzinfo=IST)
            per_km = 2.1 if bus_type == "sleeper" else 1.5
            fare = round10(route["distance_km"] * per_km
                           * fare_mult[op_id] * surge)
            trip_id = len(data["trips"]) + 1
            data["trips"].append(dict(
                id=trip_id, route_id=route["id"], operator_id=op_id,
                departure_at=departure,
                arrival_at=departure + timedelta(minutes=route["duration_min"]),
                bus_type=bus_type, base_fare=fare))

            for seat_no, deck in seat_layout(bus_type):
                seat_id = len(data["seats"]) + 1
                booked = rng.random() < occ
                data["seats"].append(dict(id=seat_id, trip_id=trip_id,
                                          seat_no=seat_no, deck=deck,
                                          status="booked" if booked else "free",
                                          held_until=None))
                booked_at = departure - timedelta(
                    hours=rng.uniform(2, 20 * 24))
                if booked:
                    data["bookings"].append(dict(
                        id=len(data["bookings"]) + 1,
                        user_id=rng.choice(user_ids), seat_id=seat_id,
                        status="confirmed", fare_paid=fare,
                        booked_at=booked_at, cancelled_at=None,
                        refund_amount=None))
                elif rng.random() < 0.06:   # someone booked, then cancelled
                    gap = (departure - booked_at).total_seconds()
                    cancelled_at = booked_at + timedelta(
                        seconds=rng.uniform(0, gap - 1800))
                    pct = refund_pct(rules, op_id, departure, cancelled_at)
                    data["bookings"].append(dict(
                        id=len(data["bookings"]) + 1,
                        user_id=rng.choice(user_ids), seat_id=seat_id,
                        status="cancelled", fare_paid=fare,
                        booked_at=booked_at, cancelled_at=cancelled_at,
                        refund_amount=fare * pct // 100))
    return data


TABLE_ORDER = ["operators", "routes", "users", "cancellation_rules",
               "trips", "seats", "bookings"]


def load(conn, data):
    """Bulk-insert with COPY, then move each id sequence past the max id."""
    with conn.cursor() as cur:
        for table in TABLE_ORDER:
            rows = data[table]
            cols = list(rows[0].keys())
            with cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
                for r in rows:
                    cp.write_row([r[c] for c in cols])
            cur.execute(f"SELECT setval(pg_get_serial_sequence('{table}', 'id'),"
                        f" (SELECT max(id) FROM {table}))")