import os, random
from datetime import date, timedelta
import pandas as pd
from sqlalchemy import create_engine

random.seed(42)
os.makedirs("data", exist_ok=True)
today = date.today()
d_str = lambda delta: (today + timedelta(days=delta)).isoformat()

CATS = ["dairy", "bakery", "produce", "snacks"]
ITEMS = {
    "dairy": ["Whole Milk 1L", "Greek Yogurt", "Cheddar Block", "Butter 250g", "Kefir 500ml", "Cottage Cheese", "Oat Creamer", "Mozzarella"],
    "bakery": ["Sourdough Loaf", "Croissants 4pk", "Brioche Buns", "Bagels 6pk", "Rye Bread", "Cinnamon Rolls", "Focaccia"],
    "produce": ["Baby Spinach", "Strawberries", "Avocados 3pk", "Cherry Tomatoes", "Blueberries", "Mixed Salad", "Fresh Basil", "Raspberries"],
    "snacks": ["Hummus Dip", "Protein Bar", "Trail Mix", "Guacamole", "Pita Chips", "Granola Bites", "Cheese Crisps"],
}

products = [
    {"sku": "SKU001", "name": "Whole Milk 1L", "category": "dairy", "cost": 45.0, "price": 70.0, "qty": 80, "expiry_date": d_str(1), "min_margin_pct": 15},
    {"sku": "SKU002", "name": "Greek Yogurt", "category": "dairy", "cost": 100.0, "price": 110.0, "qty": 32, "expiry_date": d_str(2), "min_margin_pct": 5},
]
pool = [(c, n) for c in CATS for n in ITEMS[c] if n not in {"Whole Milk 1L", "Greek Yogurt"}]
random.shuffle(pool)
for i, (cat, name) in enumerate(pool[:28], start=3):
    price = round(random.uniform(60, 420), 2)
    cost = round(price * random.uniform(0.45, 0.72), 2)
    exp = [1, 2, 3, 5, 6, 9, 11][i % 7] if i <= 9 else random.randint(1, 12)
    products.append({
        "sku": f"SKU{i:03d}", "name": name, "category": cat, "cost": cost, "price": price,
        "qty": random.randint(14, 55), "expiry_date": d_str(exp), "min_margin_pct": random.choice([10, 15, 20, 25]),
    })

FIRST = ["Ava", "Liam", "Mia", "Noah", "Zoe", "Eli", "Nora", "Leo", "Iris", "Omar", "Maya", "Hugo", "Lina", "Owen", "Sara", "Ezra"]
LAST = ["Patel", "Kim", "Silva", "Chen", "Rossi", "Baker", "Ng", "Diaz", "Shah", "Cole"]
TIERS, SENS, CHANS = ["Bronze", "Silver", "Gold", "Platinum"], ["low", "med", "high"], ["push", "sms", "email"]

def make_cust(i, name, tier, v30, basket, lp, fav, sens, red, lo, cyc, opt):
    slug = name.lower().replace(" ", ".")
    return {
        "id": f"C{i:03d}", "name": name, "email": f"{slug}{i}@example.com", "preferred_channel": CHANS[i % 3],
        "loyalty_tier": tier, "visits_30d": v30, "avg_basket": basket, "last_purchase_date": d_str(lp),
        "fav_categories": fav, "discount_sensitivity": sens, "redemption_rate": red,
        "last_offer_date": d_str(lo) if lo is not None else "", "typical_cycle_days": cyc, "opt_in": opt,
    }

customers = [
    make_cust(1, "Ava Patel", "Gold", 10, 420.0, -2, "dairy", "low", 0.25, -10, 3, True),
    make_cust(2, "Liam Kim", "Bronze", 1, 280.0, -25, "dairy|bakery", "high", 0.75, -20, 7, True),
    make_cust(3, "Mia Silva", "Silver", 4, 350.0, -6, "dairy|produce", "med", 0.50, -1, 7, True),
    make_cust(4, "Noah Chen", "Silver", 5, 310.0, -4, "dairy|snacks", "med", 0.40, -12, 6, False),
]
for i in range(5, 81):
    nm = f"{FIRST[(i - 1) % len(FIRST)]} {LAST[(i * 3) % len(LAST)]}"
    lp = -random.randint(1, 28)
    lo = -random.randint(3, 25) if random.random() > 0.15 else None
    customers.append(make_cust(
        i, nm, random.choices(TIERS, weights=[35, 30, 25, 10])[0], random.randint(1, 12),
        round(random.uniform(150, 850), 2), lp, "|".join(random.sample(CATS, k=random.randint(1, 2))),
        random.choice(SENS), round(random.uniform(0.15, 0.85), 2), lo, random.randint(3, 18), True,
    ))

pmap = {p["sku"]: p for p in products}
txns = []
for delta in range(-29, -1, 3):
    txns.append({"customer_id": "C001", "sku": "SKU001", "date": d_str(delta), "price_paid": pmap["SKU001"]["price"], "discount": 0})
for delta, sku in [(-25, "SKU001"), (-28, "SKU002")]:
    txns.append({"customer_id": "C002", "sku": sku, "date": d_str(delta), "price_paid": round(pmap[sku]["price"] * 0.8, 2), "discount": 20})
for cid, delta, sku in [("C003", -6, "SKU001"), ("C003", -13, "SKU002"), ("C004", -4, "SKU001")]:
    txns.append({"customer_id": cid, "sku": sku, "date": d_str(delta), "price_paid": pmap[sku]["price"], "discount": 0})
for c in customers[4:]:
    p = random.choice([x for x in products if x["category"] in c["fav_categories"].split("|")])
    txns.append({"customer_id": c["id"], "sku": p["sku"], "date": c["last_purchase_date"], "price_paid": p["price"], "discount": 0})
for _ in range(30):
    c, p = random.choice(customers[4:]), random.choice(products)
    txns.append({"customer_id": c["id"], "sku": p["sku"], "date": d_str(-1), "price_paid": p["price"], "discount": 0})

regulars = [c for c in customers if c["id"] not in {"C001", "C002", "C003", "C004"}]
while len(txns) < 800:
    c = random.choice(regulars)
    favs = c["fav_categories"].split("|")
    p = random.choice([x for x in products if x["category"] in favs] if random.random() < 0.75 else products)
    disc = random.choice([0, 0, 0, 10, 15, 20])
    lp_days = max(1, (today - date.fromisoformat(c["last_purchase_date"])).days)
    txns.append({"customer_id": c["id"], "sku": p["sku"], "date": d_str(-random.randint(lp_days, 30)), "price_paid": round(p["price"] * (1 - disc / 100), 2), "discount": disc})

by_cust = {}
for t in txns:
    by_cust.setdefault(t["customer_id"], []).append(t)
for c in customers:
    ct = by_cust[c["id"]]
    c["last_purchase_date"] = max(t["date"] for t in ct)
    c["visits_30d"] = len(ct)

def seed_db(eng=None):
    target = eng or create_engine(os.environ.get("DATABASE_URL", "sqlite:///data/store.db"))
    for name, rows, cols in [
        ("products", products, ["sku", "name", "category", "cost", "price", "qty", "expiry_date", "min_margin_pct"]),
        ("customers", customers, ["id", "name", "email", "preferred_channel", "loyalty_tier", "visits_30d", "avg_basket", "last_purchase_date", "fav_categories", "discount_sensitivity", "redemption_rate", "last_offer_date", "typical_cycle_days", "opt_in"]),
        ("transactions", txns, ["customer_id", "sku", "date", "price_paid", "discount"]),
        ("campaign_log", [], ["date", "customer", "sku", "strategy", "discount_pct", "reason", "cost", "status"]),
        ("budget", [{"spent": 0.0}], ["spent"]),
    ]:
        pd.DataFrame(rows, columns=cols).to_sql(name, target, if_exists="replace", index=False)

if __name__ == "__main__":
    seed_db()
