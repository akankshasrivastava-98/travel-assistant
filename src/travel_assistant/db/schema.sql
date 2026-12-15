DROP TABLE IF EXISTS bookings, seats, trips, cancellation_rules,
                     routes, users, operators CASCADE;

CREATE TABLE operators (
    id          SERIAL PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    rating      NUMERIC(2,1) CHECK (rating BETWEEN 1 AND 5)
);

CREATE TABLE routes (
    id            SERIAL PRIMARY KEY,
    origin        TEXT NOT NULL,
    destination   TEXT NOT NULL,
    distance_km   INT  NOT NULL CHECK (distance_km > 0),
    duration_min  INT  NOT NULL CHECK (duration_min > 0),
    UNIQUE (origin, destination)
);

CREATE TABLE trips (
    id            SERIAL PRIMARY KEY,
    route_id      INT NOT NULL REFERENCES routes(id),
    operator_id   INT NOT NULL REFERENCES operators(id),
    departure_at  TIMESTAMPTZ NOT NULL,
    arrival_at    TIMESTAMPTZ NOT NULL,
    bus_type      TEXT NOT NULL CHECK (bus_type IN ('sleeper', 'seater')),
    base_fare     INT  NOT NULL CHECK (base_fare > 0),   -- whole rupees
    CHECK (arrival_at > departure_at)
);
CREATE INDEX trips_search_idx ON trips (route_id, departure_at);

CREATE TABLE seats (
    id           SERIAL PRIMARY KEY,
    trip_id      INT  NOT NULL REFERENCES trips(id) ON DELETE CASCADE,
    seat_no      TEXT NOT NULL,                     -- e.g. 'L1', 'U12', 'S7'
    deck         TEXT NOT NULL CHECK (deck IN ('lower', 'upper')),
    status       TEXT NOT NULL DEFAULT 'free'
                 CHECK (status IN ('free', 'held', 'booked')),
    held_until   TIMESTAMPTZ,                       -- used from v2
    UNIQUE (trip_id, seat_no)
);

CREATE TABLE users (
    id                  SERIAL PRIMARY KEY,
    name                TEXT NOT NULL,
    email               TEXT NOT NULL UNIQUE,
    preferred_language  TEXT NOT NULL DEFAULT 'en'
                        CHECK (preferred_language IN ('en', 'hi'))
);

CREATE TABLE bookings (
    id             SERIAL PRIMARY KEY,
    user_id        INT NOT NULL REFERENCES users(id),
    seat_id        INT NOT NULL REFERENCES seats(id),
    status         TEXT NOT NULL CHECK (status IN ('confirmed', 'cancelled')),
    fare_paid      INT NOT NULL CHECK (fare_paid > 0),
    booked_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    cancelled_at   TIMESTAMPTZ,
    refund_amount  INT CHECK (refund_amount >= 0)
);
-- a seat can have many cancelled bookings, but only ONE confirmed one
CREATE UNIQUE INDEX one_confirmed_booking_per_seat
    ON bookings (seat_id) WHERE status = 'confirmed';

CREATE TABLE cancellation_rules (
    id                SERIAL PRIMARY KEY,
    operator_id       INT  NOT NULL REFERENCES operators(id),
    policy_version    INT  NOT NULL DEFAULT 1,
    effective_from    DATE NOT NULL,
    min_hours_before  INT  NOT NULL CHECK (min_hours_before >= 0),
    max_hours_before  INT,                          -- NULL = no upper limit
    refund_pct        INT  NOT NULL CHECK (refund_pct BETWEEN 0 AND 100),
    CHECK (max_hours_before IS NULL OR max_hours_before > min_hours_before)
);