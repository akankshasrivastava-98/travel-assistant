"""Generate the policy documents the assistant answers from.

Cancellation rules are read from the database (single source of truth), so the
documents always agree with what the booking system will do in v2. Other
operator terms (luggage, rescheduling, ...) are generated with their own fixed
seed, so the database data is not affected.

    python scripts/build_policies.py
"""
import random
import shutil
from pathlib import Path

import psycopg

from travel_assistant.config import settings

OUT = Path(__file__).parent.parent / "data/policies"
SEED = 7


def slugify(name):
    return name.lower().replace(".", "").replace(" ", "-")


def hours_label(lo, hi):
    if hi is None:
        return f"{lo} hours or more"
    if lo == 0:
        return f"Less than {hi} hours"
    return f"{lo} to under {hi} hours"


def band_sentence(lo, hi, pct):
    when = (f"{lo} hours or more" if hi is None
            else f"less than {hi} hours" if lo == 0
            else f"at least {lo} hours but less than {hi} hours")
    refund = "no refund" if pct == 0 else f"a refund of {pct}% of the fare"
    return f"- If you cancel {when} before departure, you get {refund}."


def front_matter(**meta):
    lines = ["---"] + [f"{k}: {v}" for k, v in meta.items()] + ["---", ""]
    return "\n".join(lines)


def operator_terms(rng):
    """Operator-specific terms beyond cancellation, fixed by the seed."""
    return dict(
        luggage_kg=rng.choice([15, 20, 25]),
        extra_per_kg=rng.choice([20, 30, 50]),
        reschedule_hours=rng.choice([None, 12, 24, 48]),
        reschedule_fee=rng.choice([50, 100, 150]),
        partial_cancel=rng.random() < 0.6,
        delay_hours=rng.choice([2, 3, 4]),
        pets=rng.random() < 0.2,
    )


def operator_doc(op_name, version, effective_from, rules, terms):
    lines = [
        front_matter(doc_type="operator_policy", operator=op_name,
                     policy_version=version, effective_from=effective_from,
                     source="generated"),
        f"# {op_name}: Cancellation and travel policy",
        "",
        f"Policy version {version}, effective from {effective_from}.",
        "",
        "## Cancellation and refunds",
        "",
        "Hours are counted from the scheduled departure time at your boarding point.",
        "",
        "| Time before departure | Refund |",
        "|---|---|",
    ]
    for lo, hi, pct in rules:
        lines.append(f"| {hours_label(lo, hi)} | {pct}% |")
    lines.append("")
    for lo, hi, pct in rules:
        lines.append(band_sentence(lo, hi, pct))

    lines += ["", "## Partial cancellation", ""]
    lines.append(
        "You can cancel some seats in a booking and keep the others. Each "
        "cancelled seat is refunded under the table above."
        if terms["partial_cancel"] else
        "Partial cancellation is not allowed. To cancel one seat you must "
        "cancel the whole booking.")

    lines += ["", "## Rescheduling", ""]
    if terms["reschedule_hours"] is None:
        lines.append(f"{op_name} does not allow rescheduling. Cancel the "
                     "booking and book a new trip instead.")
    else:
        lines.append(
            f"You can move your booking to another {op_name} trip on the same "
            f"route up to {terms['reschedule_hours']} hours before departure, "
            f"for a fee of Rs {terms['reschedule_fee']} plus any fare "
            "difference. Rescheduling is allowed once per booking.")

    lines += ["", "## Luggage", "",
              f"Each passenger may carry {terms['luggage_kg']} kg of luggage "
              f"free. Extra luggage costs Rs {terms['extra_per_kg']} per kg, "
              "paid to the bus staff."]

    lines += ["", "## Delays", "",
              f"If the bus departs more than {terms['delay_hours']} hours late, "
              "you can cancel and get a full refund, whatever the table above "
              "says."]

    lines += ["", "## Pets", "",
              "Small pets in a closed carrier are allowed on sleeper buses, "
              "on the lower deck only." if terms["pets"]
              else "Pets are not allowed, except certified service animals."]
    return "\n".join(lines) + "\n"


GENERAL_PAGES = {
    "refund-processing": ("How refunds are paid", """
Refunds go back to the original payment method.

- UPI and wallets: within 2 working days.
- Debit and credit cards: 5 to 7 working days.
- Net banking: 5 to 7 working days.

The refund amount is set by the operator's cancellation policy. The platform's
convenience fee is not refunded, except when the operator cancels the trip.
"""),
    "operator-cancelled-trips": ("When the operator cancels your trip", """
If the operator cancels the trip, you get a full refund of the fare and the
convenience fee, whatever the operator's cancellation policy says. You can also
choose a free move to another trip by the same operator on the same route
within 3 days, if seats are available.
"""),
    "boarding": ("Boarding and missed buses", """
Reach the boarding point at least 15 minutes before departure. Carry a valid
photo ID; the name must match the booking.

If you miss the bus, it counts as a no-show and no refund is given. A booking
cannot be cancelled after the scheduled departure time.
"""),
    "booking-changes": ("Changing passenger details", """
You can correct a passenger's name or age up to 6 hours before departure, free
of charge, once per booking. The boarding point can be changed up to 12 hours
before departure, if the operator allows it. The travel date cannot be changed
this way; use rescheduling instead, if the operator allows it.
"""),
}


def main():
    rng = random.Random(SEED)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    with psycopg.connect(settings.database_url) as conn:
        ops = conn.execute("SELECT id, name FROM operators ORDER BY id").fetchall()
        for op_id, name in ops:
            terms = operator_terms(rng)
            versions = conn.execute(
                "SELECT DISTINCT policy_version, effective_from "
                "FROM cancellation_rules WHERE operator_id = %s "
                "ORDER BY policy_version", (op_id,)).fetchall()
            for version, effective_from in versions:
                rules = conn.execute(
                    "SELECT min_hours_before, max_hours_before, refund_pct "
                    "FROM cancellation_rules "
                    "WHERE operator_id = %s AND policy_version = %s "
                    "ORDER BY min_hours_before", (op_id, version)).fetchall()
                fname = f"{slugify(name)}_v{version}.md"
                (OUT / fname).write_text(
                    operator_doc(name, version, effective_from, rules, terms))

    for slug, (title, body) in GENERAL_PAGES.items():
        (OUT / f"general_{slug}.md").write_text(
            front_matter(doc_type="general_policy", operator="all",
                         policy_version=1, effective_from="2026-06-01",
                         source="generated")
            + f"# {title}\n" + body)

    files = sorted(OUT.glob("*.md"))
    print(f"{len(files)} documents written to {OUT}")
    for f in files:
        print(" ", f.name)


if __name__ == "__main__":
    main()