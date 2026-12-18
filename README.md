# Retail Expiry Campaigner

A Streamlit decision-support app for store managers to clear perishable inventory before expiry while protecting profit margins, respecting offer-fatigue rules, and staying within a profit-based daily discount allowance.

## Features

- **Inventory Expiry Dashboard:** Scans active stock into expiry buckets (`Today-1d`, `2-3d`, `4-7d`, `8d+`) and visualizes stock value at risk with an interactive Plotly pie chart.
- **Profit-Based Auto Budget:** Estimates at-risk stock from 14-day sales velocity and caps daily discount spend at `min(25% of at-risk stock, 15% of yesterday's gross profit)` (minimum Rs 50), with optional overrides under **Advanced**.
- **Product & Expiry Filtering:** Select specific expiring products before generating a campaign and filter planned offers by `<= 1 day`, `<= 3 days`, `<= 5 days`, `Custom` slider, or by clicking a pie slice.
- **Segment-Level Gemini AI + Cache:** Groups eligible buyers into behavioral segments (`(sku, tier, sensitivity, buys_often, recent_offer)`) for a single Pydantic-validated Gemini call per unique run (`models/gemini-3.5-flash-lite` with `models/gemini-3.1-flash-lite` fallback), persisted in `data/cache.json` with a deterministic heuristic **Mock mode** fallback when **Use AI** is off or `GEMINI_API_KEY` is unset.
- **Max-Heap Prioritization & Guardrails:** Ranks discount offers by `at_risk * (1 - purchase_likelihood) / max(cost, 1)`, enforces opt-in, 2-day offer cooldowns, per-product `min_margin_pct` discount caps, and budget limits (always allowing Rs 0 `Just notify` offers).
- **3-Tab Manager Workflow:**
  - **Campaign:** Review and approve/reject per-product offers, preview simulated messages, inspect skipped counts, and compare projected cost/units/margin against a flat 20% baseline.
  - **Outbox:** Preview delivered offers formatted by each customer's preferred channel (`push`, `sms`, `email`) and simulate customer redemptions.
  - **History:** View persisted `campaign_log` records, redemption counts, and the decision/guardrail audit log.
- **SQLAlchemy Persistence:** Stores `products`, `customers`, `transactions`, `campaign_log`, and `budget` in SQLite (`data/store.db`) by default or any `DATABASE_URL` (e.g., PostgreSQL).

## Project Structure

- `app.py` — Streamlit UI, pipeline (`scan`, `compute_auto_budget`, `build_indexes`, `build_candidates`, `decide_segments`, `apply_and_guardrail`), message rendering, and SQLAlchemy I/O.
- `seed.py` — Deterministic (`random.seed(42)`) dataset generator creating 30 products, 80 customers, 800 transactions, and forced edge cases in `data/store.db`.
- `requirements.txt` — Python dependencies (`streamlit`, `pandas`, `pydantic`, `plotly`, `google-generativeai`, `sqlalchemy`, `psycopg2-binary`).
- `pyrefly.toml` — Pyrefly interpreter and site-packages configuration for IDE diagnostics.

## Setup & Usage

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Configure environment (optional for live AI / Postgres / password gate):**
   - Create a `.env` file (or set environment variables) with your Gemini API key:
     ```env
     GEMINI_API_KEY=your_gemini_api_key
     ```
   - Optional database override: `DATABASE_URL=postgresql://...` (defaults to `sqlite:///data/store.db`).
   - Optional UI password gate: set `APP_PASSWORD` in `.streamlit/secrets.toml` (skipped if unset).

3. **Seed the database (run once or to reset demo data):**
   ```powershell
   python seed.py
   ```

4. **Run the Streamlit app:**
   ```powershell
   streamlit run app.py
   ```
