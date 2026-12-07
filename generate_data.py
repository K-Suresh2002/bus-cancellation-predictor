"""Create a simulated bus-booking SQLite database (3 tables, ~28,700 bookings).

SKIP THIS FILE if you already have your own database from the
Bus Booking Data Analysis project: just point DB_PATH in train_model.py to it
(see the README for the columns the model expects).
"""
import random
import sqlite3
from datetime import date, timedelta

import numpy as np

SEED = 42
DB_PATH = "bus_booking.db"
random.seed(SEED)
rng = np.random.default_rng(SEED)

ROUTES = [
    (1, "Hyderabad", "Bengaluru", 570, 1100),
    (2, "Hyderabad", "Chennai", 630, 1200),
    (3, "Hyderabad", "Vijayawada", 275, 600),
    (4, "Hyderabad", "Pune", 560, 1000),
    (5, "Hyderabad", "Mumbai", 710, 1300),
    (6, "Hyderabad", "Warangal", 150, 350),
    (7, "Hyderabad", "Tirupati", 560, 950),
    (8, "Hyderabad", "Goa", 640, 1250),
]  # route_id, source, destination, distance_km, base_fare


def build():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.executescript(
        """
        DROP TABLE IF EXISTS bookings;
        DROP TABLE IF EXISTS schedules;
        DROP TABLE IF EXISTS routes;
        CREATE TABLE routes (
            route_id INTEGER PRIMARY KEY, source TEXT, destination TEXT,
            distance_km INTEGER, base_fare INTEGER);
        CREATE TABLE schedules (
            schedule_id INTEGER PRIMARY KEY,
            route_id INTEGER REFERENCES routes(route_id),
            travel_date TEXT, departure_hour INTEGER, total_seats INTEGER);
        CREATE TABLE bookings (
            booking_id INTEGER PRIMARY KEY,
            schedule_id INTEGER REFERENCES schedules(schedule_id),
            seat_no INTEGER, booking_date TEXT, fare REAL, status TEXT,
            UNIQUE (schedule_id, seat_no));
        """
    )
    cur.executemany("INSERT INTO routes VALUES (?,?,?,?,?)", ROUTES)

    start = date(2025, 1, 1)
    schedules = []
    sid = 1
    for day in range(180):  # 180 days x 8 routes = 1,440 schedules
        for route_id, *_ in ROUTES:
            travel = start + timedelta(days=day)
            hour = random.choice([6, 9, 18, 21, 22])
            schedules.append((sid, route_id, travel.isoformat(), hour, 40))
            sid += 1
    cur.executemany("INSERT INTO schedules VALUES (?,?,?,?,?)", schedules)

    route_info = {r[0]: r for r in ROUTES}
    bookings, bid = [], 1
    for sch_id, route_id, travel_iso, hour, seats in schedules:
        travel = date.fromisoformat(travel_iso)
        n = int(np.clip(rng.normal(20, 5), 5, seats))  # ~20 bookings per bus
        for seat in random.sample(range(1, seats + 1), n):
            lead = int(np.clip(rng.exponential(8), 0, 45))
            book_date = travel - timedelta(days=lead)
            base = route_info[route_id][4]
            fare = round(base * rng.uniform(0.9, 1.25), 2)
            # Simulated behaviour: cancellations are likelier for long lead
            # times, weekdays, expensive fares and night departures, plus noise.
            logit = (-2.1 + 0.05 * lead + 0.25 * (travel.weekday() < 5)
                     + 0.0006 * (fare - 800) + 0.2 * (hour >= 21)
                     + rng.normal(0, 0.6))
            p = 1 / (1 + np.exp(-logit))
            status = "cancelled" if rng.random() < p else "confirmed"
            bookings.append((bid, sch_id, seat, book_date.isoformat(), fare, status))
            bid += 1
    cur.executemany("INSERT INTO bookings VALUES (?,?,?,?,?,?)", bookings)
    con.commit()
    con.close()
    print(f"Created {DB_PATH}: {len(ROUTES)} routes, {len(schedules)} schedules, {len(bookings)} bookings")


if __name__ == "__main__":
    build()
