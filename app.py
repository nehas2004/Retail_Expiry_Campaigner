import hashlib, heapq, json, math, os, random, re
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from typing import Literal
import google.generativeai as genai
import pandas as pd
import plotly.express as px
import streamlit as st
from pydantic import BaseModel, Field, TypeAdapter
from sqlalchemy import create_engine, inspect

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

Strategy = Literal["no_action", "notify_only", "small_discount", "deep_discount", "bundle_bogo", "loyalty_points", "reservation_offer", "weekday_time_limited"]
LABELS = {"notify_only": "Just notify", "small_discount": "Small discount", "deep_discount": "Big discount", "bundle_bogo": "Bundle/BOGO", "loyalty_points": "Bonus points", "reservation_offer": "Reserve for you", "weekday_time_limited": "Weekday offer", "no_action": "No message"}
BUCKETS = ["Today-1d", "2-3d", "4-7d", "8d+"]
BUCKET_COLORS = {"Today-1d": "#e74c3c", "2-3d": "#e67e22", "4-7d": "#f1c40f", "8d+": "#2ecc71"}

@dataclass
class Candidate:
    seg_id: str; sku: str; product: str; bucket: str; days_left: int; price: float; cost: float; max_discount_pct: float
    customer_id: str; customer: str; email: str; channel: str; tier: str; visits_30d: int; lp: int; cyc: int
    sensitivity: str; redemption_rate: float; lo: int; opt_in: bool; buys_often: bool; at_risk: float

@dataclass
class Decision:
    strategy: str; discount_pct: int; reason_template: str

@dataclass
class Offer:
    customer_id: str; sku: str; strategy: str; discount_pct: int; cost: float; guardrail: str

class SegmentDecision(BaseModel):
    segment_id: str
    strategy: Strategy
    discount_pct: int = Field(ge=0, le=100)
    reason_template: str

SEG_ADAPTER = TypeAdapter(list[SegmentDecision])
SYSTEM_PROMPT = """You are a retail expiry campaign planner. Return ONLY a strict JSON array:
[{"segment_id": str, "strategy": str, "discount_pct": int, "reason_template": str}]
Strategies: no_action, notify_only, small_discount, deep_discount, bundle_bogo, loyalty_points, reservation_offer, weekday_time_limited.
Goals & principles:
- Protect margin: never discount customers likely to buy anyway; use notify_only (Rs 0) to remind them instead of no_action.
- Use discounts on low-likelihood, high-sensitivity customers when expiry urgency is high.
- Prioritise segments with high at_risk_value and stay within remaining_budget.
- Keep reason_template terse, honour any manager_feedback, and return one entry for EVERY input segment_id."""

def _get_secret(key: str, default: str = "") -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        return str(st.secrets[key]).strip()
    except Exception:
        return default

os.makedirs("data", exist_ok=True)
_db_url = st.session_state.get("db_url") or _get_secret("DATABASE_URL", "sqlite:///data/store.db")
engine = create_engine(_db_url)
if not inspect(engine).has_table("products"):
    import seed
    seed.seed_db(engine)

def load_data(table: str) -> pd.DataFrame:
    return pd.read_sql(f"SELECT * FROM {table}", engine)

def save_data(df: pd.DataFrame, table: str):
    df.to_sql(table, engine, if_exists="replace", index=False)

def scan(prods: pd.DataFrame) -> pd.DataFrame:
    today = date.today()
    df = prods.copy()
    df["days_left"] = pd.to_datetime(df["expiry_date"]).dt.date.apply(lambda d: (d - today).days)
    df = df[(df["days_left"] >= 0) & (df["qty"] > 0)].copy()
    df["bucket"] = df["days_left"].apply(lambda d: "Today-1d" if d <= 1 else ("2-3d" if d <= 3 else ("4-7d" if d <= 7 else "8d+")))
    df["stock_value"] = (df["qty"] * df["cost"]).round(2)
    return df.sort_values(["days_left", "stock_value"], ascending=[True, False])

def expiry_buckets(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby("bucket").agg(count=("sku", "count"), stock_value=("stock_value", "sum")).reindex(BUCKETS, fill_value=0).reset_index()
    grp["label"] = grp.apply(lambda r: f"{r['bucket']}: {int(r['count'])} products, Rs {r['stock_value']:,.0f}", axis=1)
    return grp

def compute_auto_budget(df_scan: pd.DataFrame, txns: pd.DataFrame, prods: pd.DataFrame, max_days: int, selected_skus: set[str] | None = None):
    today = date.today()
    tx = txns.merge(prods[["sku", "cost"]], on="sku", how="left")
    tx["tx_date"] = pd.to_datetime(tx["date"]).dt.date
    tx["profit"] = tx["price_paid"] - tx["cost"].fillna(0)
    tx14 = tx[tx["tx_date"] >= today - timedelta(days=14)]
    sales14 = tx14.groupby("sku").size().div(14.0).to_dict()
    mask = df_scan["days_left"] <= max_days
    if selected_skus is not None:
        mask = mask & df_scan["sku"].isin(selected_skus)
    df_s = df_scan[mask].copy()
    df_s["avg_daily_sales"] = df_s["sku"].map(lambda s: sales14.get(s, 0.0))
    df_s["expected_sold"] = df_s.apply(lambda r: min(r["qty"], r["avg_daily_sales"] * max(0, r["days_left"])), axis=1)
    df_s["at_risk"] = (df_s["qty"] - df_s["expected_sold"]).clip(lower=0) * df_s["cost"]
    total_at_risk = float(df_s["at_risk"].sum())
    yest_profit = float(tx.loc[tx["tx_date"] == today - timedelta(days=1), "profit"].sum())
    ref_profit = yest_profit if yest_profit > 0 else float(tx14["profit"].sum()) / 14.0
    budget = max(50, int(round(min(0.25 * total_at_risk, 0.15 * ref_profit) / 50.0) * 50))
    expl = f"Today's max discount allowance: Rs {budget:,} (up to 15% of yesterday's Rs {ref_profit:,.0f} profit to help clear Rs {total_at_risk:,.0f} of stock expiring within {max_days}d)."
    return budget, expl, df_s.set_index("sku")["at_risk"].to_dict()

def build_indexes(custs: pd.DataFrame, prods: pd.DataFrame, txns: pd.DataFrame):
    today = date.today()
    customers_by_id = custs.set_index("id").to_dict("index")
    products_by_sku = prods.set_index("sku").to_dict("index")
    idx_sku = txns.groupby("sku")["customer_id"].apply(set).to_dict()
    idx_cat = {cat: set().union(*(idx_sku.get(s, set()) for s in skus)) for cat, skus in prods.groupby("category")["sku"].apply(set).to_dict().items()}
    opted_out = {cid for cid, c in customers_by_id.items() if str(c["opt_in"]).strip().lower() not in ("true", "1", "1.0")}
    recent_offer_ids = {cid for cid, c in customers_by_id.items() if pd.notna(c["last_offer_date"]) and str(c["last_offer_date"]).strip() and (today - date.fromisoformat(str(c["last_offer_date"]).strip())).days <= 2}
    return customers_by_id, products_by_sku, idx_sku, idx_cat, opted_out, recent_offer_ids

def match(prod: pd.Series, idx_sku: dict, idx_cat: dict) -> set:
    return idx_sku.get(prod["sku"], set()) | idx_cat.get(prod["category"], set())

def build_candidates(df_scan: pd.DataFrame, customers_by_id: dict, idx_sku: dict, idx_cat: dict, opted_out: set, recent_offer_ids: set, max_days: int, at_risk_map: dict, selected_skus: set[str] | None = None):
    today = date.today()
    skipped = {"opted out": 0, "recent offer": 0, "out of scope": 0, "budget": 0}
    already_targeted, pairs, segs = set(), [], {}
    for _, prod in df_scan.sort_values("days_left", ascending=True).iterrows():
        matched = match(prod, idx_sku, idx_cat)
        if int(prod["days_left"]) > max_days or (selected_skus is not None and prod["sku"] not in selected_skus):
            skipped["out of scope"] += len(matched)
            continue
        price, cost, mm = float(prod["price"]), float(prod["cost"]), float(prod["min_margin_pct"])
        max_disc = max(0.0, (price - cost * (1 + mm / 100.0)) / price * 100.0)
        for cid in matched:
            if (cid, prod["sku"]) in already_targeted or cid not in customers_by_id:
                continue
            if cid in opted_out:
                skipped["opted out"] += 1
                continue
            if cid in recent_offer_ids:
                skipped["recent offer"] += 1
                continue
            already_targeted.add((cid, prod["sku"]))
            c = customers_by_id[cid]
            lp = (today - date.fromisoformat(str(c["last_purchase_date"]))).days
            lo_s = str(c["last_offer_date"]) if pd.notna(c["last_offer_date"]) else ""
            lo = (today - date.fromisoformat(lo_s.strip())).days if lo_s.strip() else 999
            cyc = int(c["typical_cycle_days"])
            buys_often = lp <= cyc
            seg_id = f"{prod['sku']}|{c['loyalty_tier']}|{c['discount_sensitivity']}|{'often' if buys_often else 'lapsed'}|ok"
            item = Candidate(
                seg_id, prod["sku"], prod["name"], prod["bucket"], int(prod["days_left"]), price, cost, max_disc,
                cid, c["name"], c["email"], c["preferred_channel"], c["loyalty_tier"], int(c["visits_30d"]), lp, cyc,
                c["discount_sensitivity"], float(c["redemption_rate"]), lo, True, buys_often, float(at_risk_map.get(prod["sku"], prod["stock_value"])),
            )
            pairs.append(item)
            segs.setdefault(seg_id, []).append(asdict(item))
    return pairs, segs, skipped

def mock_decide(seg_list: list[dict], feedback: str = "") -> list[SegmentDecision]:
    fb = feedback.lower()
    out = []
    for s in seg_list:
        _, tier, sens, freq, _ = s["id"].split("|")
        if freq == "often" and sens == "low":
            strat, disc, r = "notify_only", 0, "Regular buyer; notify without margin loss"
        elif freq == "lapsed" and sens == "high" and s["days_left"] <= 2:
            strat, disc, r = "deep_discount", 25, "Lapsed high-sensitivity buyer with urgent expiry"
        elif s["days_left"] <= 1 or s["at_risk_value"] > 1500:
            strat, disc, r = ("small_discount", 15, "Urgent stock clearance") if sens != "low" else ("loyalty_points", 0, "Reward loyal buyer")
        else:
            strat, disc, r = "weekday_time_limited", 10, "Time-limited nudge to clear stock"
        if fb:
            if any(k in fb for k in ("no discount", "notify only", "less discount", "lower")) and (s["product"].lower() in fb or tier.lower() in fb or not any(p["product"].lower() in fb for p in seg_list)):
                strat, disc, r = "notify_only", 0, f"Adjusted per feedback: {feedback[:45]}"
            elif any(k in fb for k in ("more", "higher", "bigger", "increase")) and (s["product"].lower() in fb or not any(p["product"].lower() in fb for p in seg_list)):
                disc = min(40, disc + 10)
                strat = "deep_discount" if disc >= 20 else "small_discount"
                r = f"Boosted per feedback: {feedback[:45]}"
        out.append(SegmentDecision(segment_id=s["id"], strategy=strat, discount_pct=disc, reason_template=r))
    return out

def decide_segments(segs: dict, rem_budget: float, use_ai: bool, feedback: str = "", prev_plan: dict | None = None):
    seg_list = [{
        "id": sid, "product": items[0]["product"], "days_left": items[0]["days_left"],
        "margin_room_pct": round(items[0]["max_discount_pct"], 1), "n_customers": len(items),
        "avg_visits": round(sum(x["visits_30d"] for x in items) / len(items), 1),
        "avg_redemption": round(sum(x["redemption_rate"] for x in items) / len(items), 2),
        "at_risk_value": round(items[0]["at_risk"], 0), "remaining_budget": round(rem_budget, 2),
    } for sid, items in segs.items()]
    if not seg_list:
        return {}, False, 0
    cache = json.load(open("data/cache.json", encoding="utf-8")) if os.path.exists("data/cache.json") else {}
    key_hash = hashlib.sha256(json.dumps({"segments": seg_list, "feedback": feedback}, sort_keys=True).encode()).hexdigest()
    if use_ai and key_hash in cache:
        return {d["segment_id"]: SegmentDecision(**d) for d in cache[key_hash]}, False, 0
    api_key = _get_secret("GEMINI_API_KEY")
    if not use_ai or not api_key:
        return {d.segment_id: d for d in mock_decide(seg_list, feedback)}, True, 0
    genai.configure(api_key=api_key)
    body = {"remaining_budget": round(rem_budget, 2), "segments": seg_list}
    if feedback:
        body["manager_feedback"] = feedback
        if prev_plan:
            body["previous_plan_summary"] = prev_plan
    prompt = json.dumps(body)
    for model_name in ("models/gemini-3.5-flash-lite", "models/gemini-3.1-flash-lite"):
        try:
            model = genai.GenerativeModel(model_name, system_instruction=SYSTEM_PROMPT)
            resp = model.generate_content(prompt, generation_config={"max_output_tokens": 16384, "response_mime_type": "application/json"})
            raw = re.sub(r"^```(?:json)?|```$", "", resp.text.strip(), flags=re.MULTILINE).strip()
            decs = SEG_ADAPTER.validate_json(raw)
            dmap = {d.segment_id: d for d in decs}
            for s in seg_list:
                dmap.setdefault(s["id"], mock_decide([s], feedback)[0])
            cache[key_hash] = [d.model_dump() for d in dmap.values()]
            json.dump(cache, open("data/cache.json", "w", encoding="utf-8"))
            return dmap, False, 1
        except Exception:
            continue
    return {d.segment_id: d for d in mock_decide(seg_list, feedback)}, True, 1

def build_message(c: dict, strat: str, disc: int) -> str:
    p3 = re.sub(r"[^A-Z0-9]", "", c["product"].upper())[:3] or "PRD"
    n2 = re.sub(r"[^A-Z0-9]", "", c["customer"].upper())[:2] or "CU"
    code = f"{p3}-{n2}-{disc:02d}"
    first = c["customer"].split()[0]
    if strat == "notify_only":
        return f"Hi {first}, fresh {c['product']} is in stock—pick yours up today, valid today until 8 PM! Code {code}."
    offers = {
        "small_discount": f"{disc}% off", "deep_discount": f"{disc}% off", "bundle_bogo": f"bundle deal ({disc}% off)",
        "loyalty_points": "2x bonus points", "reservation_offer": f"reserved hold ({disc}% off)", "weekday_time_limited": f"weekday {disc}% off",
    }
    return f"Hi {first}, enjoy {offers.get(strat, f'{disc}% off')} on {c['product']}! Valid today until 8 PM. Code {code}."

def apply_and_guardrail(pairs: list[Candidate], dec_map: dict, rem_budget: float, skipped: dict):
    heap, zero_items, ordered = [], [], []
    for idx, c in enumerate(pairs):
        sd = dec_map.get(c.seg_id)
        dec = Decision(sd.strategy, sd.discount_pct, sd.reason_template) if sd else Decision("notify_only", 0, "Notify")
        est_cost = round(dec.discount_pct / 100.0 * c.price, 2)
        if dec.discount_pct > 0 and dec.strategy not in ("no_action", "notify_only", "loyalty_points"):
            pl = min(0.95, max(0.05, 1.0 - c.lp / max(1, 2 * c.cyc)))
            score = c.at_risk * (1.0 - pl) / max(est_cost, 1.0)
            heapq.heappush(heap, (-score, idx, c, dec))
        else:
            zero_items.append((idx, c, dec))
    popped = [heapq.heappop(heap)[1:] for _ in range(len(heap))] + zero_items
    rows, audit = [], []
    for _, c, dec in popped:
        strat, disc, flags = dec.strategy, dec.discount_pct, []
        if not c.opt_in:
            strat, disc = "no_action", 0
            flags.append("opted out")
        elif c.lo <= 2:
            strat, disc = "no_action", 0
            flags.append(f"offered {c.lo}d ago")
        else:
            if strat in ("no_action", "notify_only", "loyalty_points") and disc > 0:
                disc = 0
                flags.append(f"zeroed discount for {LABELS[strat]}")
            cap = math.floor(c.max_discount_pct)
            if disc > cap:
                disc = cap
                flags.append(f"capped to {cap}% margin limit")
        offer_cost = round(disc / 100.0 * c.price, 2) if strat != "no_action" else 0.0
        if offer_cost > rem_budget and offer_cost > 0:
            strat, disc, offer_cost = "notify_only", 0, 0.0
            flags.append("budget exhausted -> Just notify")
            skipped["budget"] += 1
        rem_budget = round(rem_budget - offer_cost, 2)
        cd = asdict(c)
        beh = f"Buys every {c.cyc}d, last bought {c.lp}d ago"
        dec_txt = f"{LABELS[strat]} ({disc}% off)" if disc else LABELS[strat]
        ai_note = f" [{dec.reason_template}]" if dec.reason_template else ""
        gain = f"saves Rs {round(c.price * 0.20 - offer_cost, 0):.0f} vs 20%" if offer_cost < c.price * 0.20 else f"targets Rs {c.at_risk:.0f} at-risk"
        exp_u = 0.0 if strat == "no_action" else round(min(1.0, max(0.05, c.redemption_rate * (1 + disc / 50.0))), 2)
        gr = f"Guardrail: {'; '.join(flags)}" if flags else ""
        ofr = Offer(c.customer_id, c.sku, strat, disc, offer_cost, gr)
        audit.append(f"{ofr.sku} | {c.customer}: {dec_txt}" + (f" ({gr})" if gr else ""))
        rows.append({
            **cd, "strategy": ofr.strategy, "strategy_label": LABELS[ofr.strategy], "discount_pct": ofr.discount_pct, "cost": ofr.cost,
            "reason": f"{beh} -> {dec_txt}{ai_note} -> {gain}", "guardrail": ofr.guardrail,
            "message": build_message(cd, ofr.strategy, ofr.discount_pct) if ofr.strategy != "no_action" else "", "exp_units": exp_u, "approved": ofr.strategy != "no_action",
        })
    return rows, rem_budget, audit

def render_message(row: dict) -> dict:
    msg, ch = row["message"], row["channel"]
    if ch == "push":
        return {"channel": "push", "body": msg[:97] + "..." if len(msg) > 99 else msg}
    if ch == "sms":
        return {"channel": "sms", "body": msg[:157] + "..." if len(msg) > 159 else msg}
    return {"channel": "email", "to": row["email"], "from": "offers@freshmart.example.com", "subject": f"Fresh Pick Today: {row['product']}", "body": msg}

def deliver(msg: dict):
    # swap for SMTP/API in production
    if msg["channel"] == "push":
        st.info(f"**PUSH:** {msg['body']}")
    elif msg["channel"] == "sms":
        with st.chat_message("assistant"):
            st.write(f"**SMS:** {msg['body']}")
    else:
        st.text(f"To: {msg['to']}\nFrom: {msg['from']}\nSubject: {msg['subject']}\n\n{msg['body']}")

def advance_day():
    shift = lambda s: (date.fromisoformat(str(s).strip()) - timedelta(days=1)).isoformat() if pd.notna(s) and str(s).strip() else ""
    for tbl, cols in [("products", ["expiry_date"]), ("customers", ["last_purchase_date", "last_offer_date"]), ("transactions", ["date"])]:
        df = load_data(tbl)
        for col in cols:
            df[col] = df[col].apply(shift)
        save_data(df, tbl)
    save_data(pd.DataFrame([{"spent": 0.0}]), "budget")

st.set_page_config(page_title="Retail Expiry Campaigner", page_icon="🛒", layout="wide")
st.title("🛒 Retail Expiry Campaigner")
st.caption("Clear perishable inventory before expiry, protect profit margins, and send targeted offers.")
try:
    _pw = st.secrets["APP_PASSWORD"]
except Exception:
    _pw = None
if _pw and st.session_state.get("auth") != _pw:
    if st.text_input("Password", type="password") != _pw:
        st.stop()
    st.session_state["auth"] = _pw
prods, custs, txns = load_data("products"), load_data("customers"), load_data("transactions")
budget = {"spent": float(load_data("budget")["spent"].iloc[0])}
customers_by_id, products_by_sku, idx_sku, idx_cat, opted_out, recent_offer_ids = build_indexes(custs, prods, txns)
df_scan = scan(prods)
b_df = expiry_buckets(df_scan)

with st.sidebar:
    st.subheader("⚙️ Controls")
    use_ai = st.toggle("Use AI", value=True, help="Turn off to use fast offline heuristic rules")
    if st.button("Advance a day", width="stretch"):
        advance_day()
        st.session_state.pop("campaign", None)
        st.rerun()
    st.divider()
    with st.expander("📁 Data & Database", expanded=False):
        db_in = st.text_input("Database URL", value=_db_url, help="SQLite or PostgreSQL URL (e.g. postgresql://user:pass@host:5432/db)")
        if st.button("Connect DB", width="stretch"):
            try:
                test_eng = create_engine(db_in.strip())
                with test_eng.connect():
                    pass
                if not inspect(test_eng).has_table("products"):
                    import seed
                    seed.seed_db(test_eng)
                st.session_state["db_url"] = db_in.strip()
                st.session_state.pop("campaign", None)
                st.session_state.pop("outbox", None)
                st.rerun()
            except Exception as exc:
                st.error(f"DB connection failed: {exc}")
        req_cols = {
            "products": {"sku", "name", "category", "cost", "price", "qty", "expiry_date", "min_margin_pct"},
            "customers": {"id", "name", "email", "preferred_channel", "loyalty_tier", "visits_30d", "avg_basket", "last_purchase_date", "fav_categories", "discount_sensitivity", "redemption_rate", "last_offer_date", "typical_cycle_days", "opt_in"},
            "transactions": {"customer_id", "sku", "date", "price_paid", "discount"},
        }
        up_tbl = st.selectbox("Target table", ["products", "customers", "transactions"])
        up_file = st.file_uploader("Upload CSV", type=["csv"])
        if up_file and st.button("Import CSV", width="stretch"):
            df_up = pd.read_csv(up_file)
            missing = req_cols[up_tbl] - set(df_up.columns)
            if missing:
                st.error(f"Missing columns for {up_tbl}: {sorted(missing)}")
            else:
                save_data(df_up, up_tbl)
                st.session_state.pop("campaign", None)
                st.success(f"Imported {len(df_up)} rows into {up_tbl}.")
                st.rerun()
        if st.button("Reset demo data", width="stretch"):
            import seed
            seed.seed_db(engine)
            st.session_state.pop("campaign", None)
            st.session_state.pop("outbox", None)
            st.rerun()
    st.divider()
    st.caption("**Expiry Legend**\n\n🔴 `Today-1d` Urgent\n\n🟠 `2-3d` Soon\n\n🟡 `4-7d` Watch\n\n🟢 `8d+` Safe")

tab1, tab2, tab3 = st.tabs(["📣 Campaign", "📬 Outbox", "📜 History"])

with tab1:
    exp3_df = df_scan[df_scan["days_left"] <= 3]
    urg1_df = df_scan[df_scan["days_left"] <= 1]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Expiring ≤ 3 Days", f"{len(exp3_df)} SKUs", f"Rs {exp3_df['stock_value'].sum():,.0f} value", border=True)
    k2.metric("Urgent (Today–1d)", f"{len(urg1_df)} SKUs", f"{int(urg1_df['qty'].sum())} units", delta_color="inverse", border=True)
    k3.metric("Store Shoppers", f"{len(customers_by_id) - len(opted_out)}", f"{len(recent_offer_ids)} in cooldown", border=True)
    k4.metric("Spent Today", f"Rs {budget['spent']:,.0f}", f"{len(df_scan)} active SKUs", border=True)

    c_chart, c_inv = st.columns([1.05, 1.25])
    with c_chart:
        fig = px.pie(b_df, names="label", values="stock_value", color="bucket", color_discrete_map=BUCKET_COLORS, hole=0.45, title="Stock Value by Expiry Bucket")
        fig.update_layout(margin=dict(t=40, b=10, l=10, r=10), legend=dict(orientation="h", y=-0.15), paper_bgcolor="rgba(0,0,0,0)")
        ev = st.plotly_chart(fig, on_select="rerun", selection_mode="points", width="stretch")
    with c_inv:
        st.caption("Expiring Inventory Snapshot (sorted by urgency)")
        st.dataframe(df_scan[["sku", "name", "category", "days_left", "qty", "stock_value"]].rename(columns={"sku": "SKU", "name": "Product", "category": "Category", "days_left": "Days Left", "qty": "Qty", "stock_value": "Stock Cost (Rs)"}), height=320, width="stretch", hide_index=True)

    with st.container(border=True):
        st.subheader("🎯 Plan Today's Offers")
        scope_opt = st.radio("Include items expiring within", ["<= 1 day", "<= 3 days", "<= 5 days", "Custom"], index=1, horizontal=True, key="scope_expiry_opt")
        max_days = {"<= 1 day": 1, "<= 3 days": 3, "<= 5 days": 5}.get(scope_opt) or st.slider("Max days to expiry", 1, 12, 3, key="scope_expiry_days")
        scope_prods = df_scan[df_scan["days_left"] <= max_days]
        sku_labels = {r["sku"]: f"{r['name']} ({r['sku']}, {int(r['days_left'])}d left, {int(r['qty'])} qty)" for _, r in scope_prods.iterrows()}
        selected_skus = set(st.multiselect("Select products to offer discounts on", list(sku_labels), default=list(sku_labels), format_func=lambda s: sku_labels[s]))
        auto_b, b_expl, at_risk_map = compute_auto_budget(df_scan, txns, prods, max_days, selected_skus)
        st.info(b_expl)
        with st.expander("Advanced", expanded=False):
            budget_limit = st.number_input("Max discount allowance override (Rs)", min_value=0, value=int(auto_b), step=50, key=f"budget_{auto_b}")
        if st.button("Generate campaign", type="primary"):
            rem = max(0.0, float(budget_limit) - float(budget["spent"]))
            pairs, segs, skipped = build_candidates(df_scan, customers_by_id, idx_sku, idx_cat, opted_out, recent_offer_ids, max_days, at_risk_map, selected_skus)
            dec_map, is_mock, ai_calls = decide_segments(segs, rem, use_ai)
            rows, rem_after, audit = apply_and_guardrail(pairs, dec_map, rem, skipped)
            st.session_state["audit"] = st.session_state.get("audit", []) + audit
            st.session_state["campaign"] = {"rows": rows, "mock": is_mock, "ai_calls": ai_calls, "skipped": skipped, "budget_limit": float(budget_limit), "at_risk": sum(at_risk_map.values()), "max_days": max_days, "n_prods": len(selected_skus), "skus": selected_skus, "feedback": ""}

    camp = st.session_state.get("campaign")
    if camp:
        if camp["mock"]:
            st.badge("Mock mode") if hasattr(st, "badge") else st.warning("Mock mode")
        if camp.get("feedback"):
            st.info(f"Regenerated with manager feedback: \"{camp['feedback']}\"")
        st.caption(f"AI calls this run: {camp['ai_calls']}")
        rows = camp["rows"]
        df_r = pd.DataFrame(rows)
        proj_cost = df_r["cost"].sum() if len(df_r) else 0.0
        flat_cost = (df_r["price"] * 0.20).sum() if len(df_r) else 0.0
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Products", f"{camp.get('n_prods', 0)}", f"≤ {camp.get('max_days', 3)}d", border=True)
        m2.metric("At-Risk Stock", f"Rs {camp['at_risk']:,.0f}", border=True)
        m3.metric("Planned Offers", f"{len(df_r)}", border=True)
        m4.metric("Projected Cost", f"Rs {proj_cost:,.0f}", border=True)
        m5.metric("Saved vs 20% Flat", f"Rs {flat_cost - proj_cost:,.0f}", border=True)

        with st.container(border=True):
            st.subheader("Manager Decision: Accept or Reject")
            c_acc, c_rej = st.columns([1, 2.2])
            with c_acc:
                if st.button("✅ Accept & Send", type="primary", width="stretch") and rows:
                    app_rows = [r for r in rows if st.session_state.get(f"app_{r['sku']}_{r['customer_id']}", r["approved"]) and r["strategy"] != "no_action"]
                    if app_rows:
                        today_s = date.today().isoformat()
                        log_df = load_data("campaign_log")
                        new_log = pd.DataFrame([{"date": today_s, "customer": r["customer"], "sku": r["sku"], "strategy": r["strategy_label"], "discount_pct": r["discount_pct"], "reason": r["reason"], "cost": r["cost"], "status": "Sent (simulated)"} for r in app_rows])
                        save_data(new_log if log_df.empty else pd.concat([log_df, new_log], ignore_index=True), "campaign_log")
                        custs.loc[custs["id"].isin({r["customer_id"] for r in app_rows}), "last_offer_date"] = today_s
                        save_data(custs, "customers")
                        cleared = pd.DataFrame(app_rows).groupby("sku")["exp_units"].sum().to_dict()
                        prods["qty"] = prods.apply(lambda r: max(0, int(round(r["qty"] - cleared.get(r["sku"], 0)))), axis=1)
                        save_data(prods, "products")
                        budget["spent"] = round(float(budget["spent"]) + sum(r["cost"] for r in app_rows), 2)
                        save_data(pd.DataFrame([budget]), "budget")
                        st.session_state["outbox"] = app_rows
                        st.success(f"Sent {len(app_rows)} simulated offers. Check Outbox tab.")
            with c_rej:
                fb_txt = st.text_input("Feedback for AI (if rejecting)", placeholder="e.g. Give bigger discounts on Whole Milk 1L, or notify only for Gold tier")
                if st.button("❌ Reject & Send Feedback", width="stretch"):
                    if not fb_txt.strip():
                        st.warning("Enter feedback for the AI before rejecting.")
                    else:
                        rem = max(0.0, camp["budget_limit"] - float(budget["spent"]))
                        skus_used = camp.get("skus", selected_skus)
                        _, _, arm_fb = compute_auto_budget(df_scan, txns, prods, camp.get("max_days", max_days), skus_used)
                        pairs_fb, segs_fb, skip_fb = build_candidates(df_scan, customers_by_id, idx_sku, idx_cat, opted_out, recent_offer_ids, camp.get("max_days", max_days), arm_fb, skus_used)
                        prev_sum = df_r.groupby("product").agg(offers=("sku", "count"), avg_disc=("discount_pct", "mean"), cost=("cost", "sum")).round(1).to_dict("index") if not df_r.empty else {}
                        dec_fb, mock_fb, calls_fb = decide_segments(segs_fb, rem, use_ai, feedback=fb_txt.strip(), prev_plan=prev_sum)
                        rows_fb, _, audit_fb = apply_and_guardrail(pairs_fb, dec_fb, rem, skip_fb)
                        st.session_state["audit"] = st.session_state.get("audit", []) + [f"MANAGER REJECTED -> Feedback: {fb_txt.strip()}"] + audit_fb
                        st.session_state["campaign"] = {**camp, "rows": rows_fb, "mock": mock_fb, "ai_calls": calls_fb, "skipped": skip_fb, "feedback": fb_txt.strip()}
                        st.rerun()

        pts = ev.get("selection", {}).get("points", []) if isinstance(ev, dict) else getattr(getattr(ev, "selection", None), "points", [])
        clicked_bucket = pts[0].get("label", "").split(":")[0] if pts and pts[0].get("label", "").split(":")[0] in BUCKETS else None
        if clicked_bucket and not df_r.empty:
            st.caption(f"Filtered by clicked chart slice: {clicked_bucket}")
            view_df = df_r[df_r["bucket"] == clicked_bucket]
        else:
            view_df = df_r

        if view_df.empty and not df_r.empty:
            st.info("No offers match the selected expiry filter.")
        elif not view_df.empty:
            st.caption("Chosen Strategy & Reason Overview")
            st.dataframe(view_df[["product", "customer", "days_left", "strategy_label", "discount_pct", "reason", "cost", "guardrail"]].rename(columns={"product": "Product", "customer": "Customer", "days_left": "Days Left", "strategy_label": "Strategy", "discount_pct": "Discount %", "reason": "Reason", "cost": "Cost (Rs)", "guardrail": "Guardrail"}), height=260, width="stretch", hide_index=True)
            icons = {"Today-1d": "🔴", "2-3d": "🟠", "4-7d": "🟡", "8d+": "🟢"}
            for sku, grp in view_df.groupby("sku", sort=False):
                p0 = grp.iloc[0]
                with st.expander(f"{icons.get(p0['bucket'], '⚪')} {p0['product']} ({sku}) — {p0['days_left']}d left | {len(grp)} offers | Rs {grp['cost'].sum():.0f} discounts"):
                    for i, r in grp.iterrows():
                        c1, c2, c3, c4, c5, c6 = st.columns([1.8, 1.5, 0.8, 3.2, 0.9, 1.1])
                        c1.markdown(f"**{r['customer']}**")
                        c2.write(f"`{r['strategy_label']}`")
                        c3.write(f"**{r['discount_pct']}%**")
                        c4.write(r["reason"])
                        c5.write(f"Rs {r['cost']:.0f}")
                        rows[i]["approved"] = c6.checkbox("Approve", value=rows[i]["approved"], key=f"app_{sku}_{r['customer_id']}")
                        if r["guardrail"]:
                            st.caption(f"🛡️ {r['guardrail']}")
                        if r["message"]:
                            with st.expander("Preview message", expanded=False):
                                deliver(render_message(r))

        sk = camp["skipped"]
        st.caption(f"Skipped: {sum(sk.values())} (opted out: {sk['opted out']}, recent offer: {sk['recent offer']}, out of scope: {sk['out of scope']}, budget: {sk['budget']})")

        committed = sum(r["cost"] for r in rows if r["approved"])
        cap = max(1.0, camp["budget_limit"])
        st.progress(min(1.0, (float(budget["spent"]) + committed) / cap), text=f"Spent: Rs {budget['spent']:,.0f} | Committed: Rs {committed:,.0f} | Remaining: Rs {max(0.0, cap - budget['spent'] - committed):,.0f}")
        s1, s2 = st.columns(2)
        if not df_r.empty:
            s_counts = df_r["strategy_label"].value_counts().reset_index()
            s_counts.columns = ["Strategy", "Offers"]
            fig_s = px.bar(s_counts, x="Offers", y="Strategy", orientation="h", title="Strategy Mix", color="Strategy")
            fig_s.update_layout(showlegend=False, margin=dict(t=40, b=10, l=10, r=10), paper_bgcolor="rgba(0,0,0,0)")
            s1.plotly_chart(fig_s, width="stretch")
            ag_u = df_r["exp_units"].sum()
            ag_m = (df_r["exp_units"] * (df_r["price"] * (1 - df_r["discount_pct"] / 100.0) - df_r["cost"])).sum()
            bl_u_s = df_r.apply(lambda r: r["redemption_rate"] if r["buys_often"] else min(1.0, r["redemption_rate"] * 1.4), axis=1)
            bl_u = bl_u_s.sum()
            bl_m = (bl_u_s * (df_r["price"] * 0.80 - df_r["cost"])).sum()
            s2.caption("Agent vs Flat 20% Baseline (all matched shoppers)")
            s2.table(pd.DataFrame({
                "Metric": ["Total Discount Cost", "Est. Units Cleared", "Est. Net Margin"],
                "Agent": [f"Rs {proj_cost:,.0f}", f"{ag_u:.1f}", f"Rs {ag_m:,.0f}"],
                "Flat 20% Baseline": [f"Rs {flat_cost:,.0f}", f"{bl_u:.1f}", f"Rs {bl_m:,.0f}"],
            }))

with tab2:
    outbox = st.session_state.get("outbox", [])
    if not outbox:
        st.info("No approved offers sent yet. Generate and approve a campaign in the Campaign tab.")
    else:
        ch_counts = pd.Series([r["channel"] for r in outbox]).value_counts().to_dict()
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Queued Offers", len(outbox), border=True)
        o2.metric("Push", ch_counts.get("push", 0), border=True)
        o3.metric("SMS", ch_counts.get("sms", 0), border=True)
        o4.metric("Email", ch_counts.get("email", 0), border=True)
        if st.button("Simulate redemptions", type="primary"):
            log_df = load_data("campaign_log")
            mask = log_df["status"] == "Sent (simulated)"
            rate_map = {(r["customer"], r["sku"]): r["redemption_rate"] for r in outbox}
            cost_refund = 0.0
            for idx in log_df[mask].index:
                rr = rate_map.get((log_df.at[idx, "customer"], log_df.at[idx, "sku"]), 0.4)
                redeemed = random.random() < rr
                log_df.at[idx, "status"] = "Redeemed" if redeemed else "Expired"
                if not redeemed:
                    cost_refund += float(log_df.at[idx, "cost"])
                    prods.loc[prods["sku"] == log_df.at[idx, "sku"], "qty"] += 1
            save_data(log_df, "campaign_log")
            save_data(prods, "products")
            budget["spent"] = max(0.0, round(float(budget["spent"]) - cost_refund, 2))
            save_data(pd.DataFrame([budget]), "budget")
            st.success("Redemptions simulated and logs/inventory updated.")
        for r in outbox:
            with st.container(border=True):
                st.write(f"**{r['customer']}** · {r['product']} · `{r['strategy_label']} ({r['discount_pct']}%)` · Cost: **Rs {r['cost']:.0f}** · `Sent (simulated)`")
                deliver(render_message(r))

with tab3:
    hist = load_data("campaign_log")
    if hist.empty:
        st.info("No campaign history logged yet.")
    else:
        counts = hist["status"].value_counts().to_dict()
        red_n = counts.get("Redeemed", 0)
        tot_n = len(hist)
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Sent (Simulated)", counts.get("Sent (simulated)", 0), border=True)
        h2.metric("Redeemed", red_n, border=True)
        h3.metric("Expired", counts.get("Expired", 0), border=True)
        h4.metric("Redemption Rate", f"{(red_n / tot_n * 100):.1f}%" if tot_n else "0%", border=True)
        st.dataframe(hist, width="stretch", hide_index=True)
    if st.session_state.get("audit"):
        with st.expander(f"Decision & guardrail audit ({len(st.session_state['audit'])})"):
            st.text("\n".join(st.session_state["audit"]))
