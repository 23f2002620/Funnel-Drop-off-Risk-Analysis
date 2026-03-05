# Funnel Drop-off Risk Analyzer

Clean separation of backend and frontend — no mixing of Flask code with HTML.

```
funnel-analysis/
├── backend/
│   ├── app.py            ← Pure Flask JSON API (zero HTML)
│   └── requirements.txt
├── frontend/
│   └── index.html        ← Pure HTML/CSS/JS (fetches from API)
└── README.md
```

---

## How they connect

```
frontend/index.html
  └── fetch("http://localhost:5000/api/funnel/all")
        └── backend/app.py  →  returns JSON
              └── JS renders KPIs, charts, cards, insights
```

The frontend and backend are completely independent files.
Neither embeds nor imports the other.

---

## Running

### 1 · Start the backend

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
# Flask running at http://localhost:5000
```

### 2 · Open the frontend

Just open `frontend/index.html` in your browser.
*(No build step, no npm, no server needed for the frontend.)*

If the browser blocks the fetch due to CORS (rare with `file://`),
serve it with any static server:

```bash
cd frontend
python -m http.server 8080
# open http://localhost:8080
```

---

## API Endpoints

| Route                              | Description                          |
|------------------------------------|--------------------------------------|
| `GET /api/health`                  | Health check                         |
| `GET /api/funnel/summary`          | KPIs + stage averages + 30-day trend |
| `GET /api/funnel/dropoff-probabilities` | Beta-model per stage transition |
| `GET /api/funnel/highest-risk`     | Highest-risk transition + reason     |
| `GET /api/funnel/simulate-improvement?pct=0.10` | Simulation (pct adjustable) |
| `GET /api/funnel/insights`         | Ranked optimization tips             |
| `GET /api/funnel/all`              | All of the above in one call         |

---

## Deliverables coverage

| # | Deliverable | Where |
|---|-------------|-------|
| 1 | Drop-off probability model (Beta dist, 95% CI) | `model_dropoff_probabilities()` in `app.py` → **Risk Analysis** tab |
| 2 | Highest-risk funnel step identified | `identify_highest_risk()` in `app.py` → **Overview** callout banner |
| 3 | 10% improvement simulation (per stage + downstream propagation) | `simulate_improvement()` in `app.py` → **Simulation** tab |
| 4 | Structured optimization insights (Critical / High / Medium) | `generate_insights()` in `app.py` → **Insights** accordion tab |