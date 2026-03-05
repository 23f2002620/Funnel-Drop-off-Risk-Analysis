"""
Funnel Drop-off Risk Analysis — Backend API
Pure Flask JSON API. No HTML, no templates.
Frontend lives in /frontend/index.html and calls these endpoints.
"""

from flask import Flask, jsonify
from flask import request as flask_request
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime, timedelta
import random

app = Flask(__name__)

# ── CORS: allow the frontend (any origin) to call the API ──────────────────
@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    return response


# ═══════════════════════════════════════════════════════════════════
# 1.  SAMPLE DATA GENERATION
# ═══════════════════════════════════════════════════════════════════

def generate_funnel_data(n_days: int = 90, seed: int = 42) -> pd.DataFrame:
    """
    Generates 90 days of realistic funnel data with:
    - Weekly seasonality  (weekends −30 %)
    - Gradual growth trend (+0.2 %/day)
    - Per-stage Gaussian noise
    """
    np.random.seed(seed)
    random.seed(seed)

    stages = ["Landing Page", "Services Page", "Case Studies",
              "Contact Form", "Call Booking"]
    base_rates = {
        "Landing Page":   1.00,
        "Services Page":  0.62,
        "Case Studies":   0.41,
        "Contact Form":   0.18,
        "Call Booking":   0.09,
    }

    start = datetime.today() - timedelta(days=n_days - 1)
    records = []

    for d in range(n_days):
        date = start + timedelta(days=d)
        wf   = 0.70 if date.weekday() >= 5 else 1.00
        tf   = 1.00 + 0.002 * d
        cur  = int(1000 * wf * tf * np.random.normal(1.0, 0.08))

        for s in stages:
            if s != "Landing Page":
                cur = int(cur * np.random.normal(1.0, 0.05))
            records.append({
                "date":     date.strftime("%Y-%m-%d"),
                "stage":    s,
                "visitors": max(0, cur),
            })
            if s != "Call Booking":
                nxt = stages[stages.index(s) + 1]
                cur = int(
                    cur
                    * (base_rates[nxt] / base_rates[s])
                    * np.random.normal(1.0, 0.04)
                )

    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════════
# 2.  PROBABILITY MODELLING
# ═══════════════════════════════════════════════════════════════════

def model_dropoff_probabilities(df: pd.DataFrame) -> list:
    """
    For each consecutive stage pair computes:
      - Mean drop-off & conversion rates
      - Standard deviation
      - 95 % Beta-distribution confidence interval
      - Composite risk score  (0 – 100)
      - Trend direction (last-half vs first-half of window)
    """
    stages = ["Landing Page", "Services Page", "Case Studies",
              "Contact Form", "Call Booking"]
    pivot  = df.pivot_table(
        index="date", columns="stage", values="visitors", aggfunc="sum"
    )[stages]

    results   = []
    prev_mean = float(pivot["Landing Page"].mean())

    for i in range(1, len(stages)):
        ps, cs = stages[i - 1], stages[i]
        pv, cv = pivot[ps].values, pivot[cs].values

        with np.errstate(divide="ignore", invalid="ignore"):
            conv = np.where(pv > 0, cv / pv, 0).clip(0, 1)

        drop   = 1 - conv
        mean_d = float(np.mean(drop))
        std_d  = float(np.std(drop))
        mean_c = 1 - mean_d

        # Beta distribution 95 % CI
        a, b         = mean_c * 100, (1 - mean_c) * 100
        ci_lo, ci_hi = stats.beta.ppf([0.025, 0.975], a, b)

        # Risk score: 60 % drop-off magnitude + 40 % funnel-position weight
        pos_w      = i / (len(stages) - 1)
        risk_score = min(100.0, (mean_d * 0.6 + pos_w * 0.4) * 100)

        n  = len(drop)
        td = float(
            np.mean(drop[n // 2:]) - np.mean(drop[: n // 2])
        ) if n >= 60 else 0.0

        results.append({
            "from_stage":        ps,
            "to_stage":          cs,
            "transition":        f"{ps} → {cs}",
            "mean_drop_off":     round(mean_d, 4),
            "mean_conversion":   round(mean_c, 4),
            "std_dev":           round(std_d, 4),
            "ci_low":            round(float(1 - ci_hi), 4),
            "ci_high":           round(float(1 - ci_lo), 4),
            "risk_score":        round(risk_score, 2),
            "visitors_lost_avg": round(float(prev_mean * mean_d), 1),
            "trend_delta":       round(td, 4),
            "trend_label": (
                "Worsening" if td >  0.02 else
                "Improving" if td < -0.02 else
                "Stable"
            ),
        })
        prev_mean = float(np.mean(cv))

    return results


# ═══════════════════════════════════════════════════════════════════
# 3.  HIGHEST-RISK STEP
# ═══════════════════════════════════════════════════════════════════

def identify_highest_risk(probs: list) -> dict:
    h = max(probs, key=lambda x: x["risk_score"])
    return {
        "transition":    h["transition"],
        "risk_score":    h["risk_score"],
        "mean_drop_off": h["mean_drop_off"],
        "reason": (
            f"This transition loses {h['mean_drop_off'] * 100:.1f}% of visitors on average "
            f"(risk score: {h['risk_score']:.0f}/100). "
            f"Trend is currently {h['trend_label'].lower()}."
        ),
    }


# ═══════════════════════════════════════════════════════════════════
# 4.  10 % IMPROVEMENT SIMULATION
# ═══════════════════════════════════════════════════════════════════

def simulate_improvement(
    df: pd.DataFrame,
    probs: list,
    improvement_pct: float = 0.10,
) -> dict:
    """
    For every stage independently: raise its conversion rate by
    `improvement_pct`, propagate the change downstream, and report
    the incremental daily bookings gained.
    """
    stages = ["Landing Page", "Services Page", "Case Studies",
              "Contact Form", "Call Booking"]
    pivot  = df.pivot_table(
        index="date", columns="stage", values="visitors", aggfunc="sum"
    )[stages]
    base   = {s: float(pivot[s].mean()) for s in stages}
    sims   = []

    for prob in probs:
        imp_conv = min(1.0, prob["mean_conversion"] * (1 + improvement_pct))
        improved = dict(base)
        idx      = stages.index(prob["from_stage"])

        for j in range(idx + 1, len(stages)):
            if j == idx + 1:
                improved[stages[j]] = improved[stages[idx]] * imp_conv
            else:
                lp = next(p for p in probs if p["from_stage"] == stages[j - 1])
                improved[stages[j]] = improved[stages[j - 1]] * lp["mean_conversion"]

        add_bookings = improved["Call Booking"] - base["Call Booking"]

        sims.append({
            "transition":          prob["transition"],
            "from_stage":          prob["from_stage"],
            "baseline_conversion": round(prob["mean_conversion"], 4),
            "improved_conversion": round(imp_conv, 4),
            "baseline_drop_off":   round(prob["mean_drop_off"], 4),
            "improved_drop_off":   round(1 - imp_conv, 4),
            "additional_bookings": round(add_bookings, 1),
            "baseline_end":        round(base["Call Booking"], 1),
            "improved_end":        round(improved["Call Booking"], 1),
            "lift_pct":            round(
                add_bookings / max(base["Call Booking"], 1) * 100, 2
            ),
        })

    return {
        "improvement_applied":     improvement_pct,
        "baseline_daily_bookings": round(base["Call Booking"], 1),
        "simulations":             sims,
        "baseline_funnel":         {s: round(base[s], 1) for s in stages},
    }


# ═══════════════════════════════════════════════════════════════════
# 5.  OPTIMIZATION INSIGHTS
# ═══════════════════════════════════════════════════════════════════

INSIGHTS_LIBRARY = {
    "Landing Page → Services Page": [
        "Strengthen hero CTA with outcome-focused copy (e.g. 'See how we doubled revenue for SaaS teams').",
        "Add social-proof signals (logo wall, testimonial snippet) above the fold.",
        "Reduce page load time — every 1 s delay costs ~7 % conversions.",
        "A/B test headline variants targeting your primary ICP pain point.",
    ],
    "Services Page → Case Studies": [
        "Embed a case-study preview card directly on the Services page to reduce friction.",
        "Use industry-specific filtering so visitors see only relevant case studies.",
        "Add video testimonials — they outperform text testimonials by 2–3×.",
        "Surface ROI metrics (e.g. '3× pipeline in 60 days') in service descriptions.",
    ],
    "Case Studies → Contact Form": [
        "Insert a frictionless micro-CTA ('Book a 15-min intro call') at the bottom of each case study.",
        "Add exit-intent popups with a compelling lead magnet on case study pages.",
        "Display a trust badge cluster (security, privacy, NDA guarantee) near CTAs.",
        "Test a live-chat widget to remove objections in real time.",
    ],
    "Contact Form → Call Booking": [
        "Reduce form fields to 3–4 max; every extra field drops submission rate ~10 %.",
        "Add inline validation and progress indicators to reduce abandonment.",
        "Send an immediate confirmation email with a Calendly link as backup.",
        "Use conditional logic — show only relevant fields per company size/industry.",
    ],
}

def generate_insights(probs: list) -> list:
    result = []
    for rank, p in enumerate(
        sorted(probs, key=lambda x: x["risk_score"], reverse=True)
    ):
        result.append({
            "rank":       rank + 1,
            "transition": p["transition"],
            "priority":   (
                "Critical" if rank == 0 else
                "High"     if rank == 1 else
                "Medium"
            ),
            "risk_score": p["risk_score"],
            "drop_off":   p["mean_drop_off"],
            "tips":       INSIGHTS_LIBRARY.get(
                p["transition"], ["Review UX friction at this stage."]
            ),
        })
    return result


# ═══════════════════════════════════════════════════════════════════
# 6.  FUNNEL SUMMARY
# ═══════════════════════════════════════════════════════════════════

def funnel_summary(df: pd.DataFrame) -> dict:
    stages = ["Landing Page", "Services Page", "Case Studies",
              "Contact Form", "Call Booking"]
    pivot  = df.pivot_table(
        index="date", columns="stage", values="visitors", aggfunc="sum"
    )[stages]
    lm, bm = pivot["Landing Page"].mean(), pivot["Call Booking"].mean()

    daily_trends = [
        {"date": d, **{s: int(pivot.loc[d, s]) for s in stages}}
        for d in pivot.index[-30:]
    ]

    return {
        "overall_conversion_rate": round(float(bm / lm), 4),
        "avg_daily_landing":       round(float(lm), 1),
        "avg_daily_bookings":      round(float(bm), 1),
        "total_days_analyzed":     int(len(pivot)),
        "stage_averages": {
            s: round(float(pivot[s].mean()), 1) for s in stages
        },
        "daily_trends_last_30": daily_trends,
    }


# ═══════════════════════════════════════════════════════════════════
# 7.  PRE-COMPUTE ON STARTUP
# ═══════════════════════════════════════════════════════════════════

_df    = generate_funnel_data()
_probs = model_dropoff_probabilities(_df)
_risk  = identify_highest_risk(_probs)
_sim   = simulate_improvement(_df, _probs)
_ins   = generate_insights(_probs)
_summ  = funnel_summary(_df)


# ═══════════════════════════════════════════════════════════════════
# 8.  API ROUTES
# ═══════════════════════════════════════════════════════════════════

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "timestamp": datetime.utcnow().isoformat()})


@app.route("/api/funnel/summary")
def api_summary():
    return jsonify(_summ)


@app.route("/api/funnel/dropoff-probabilities")
def api_dropoff():
    return jsonify(_probs)


@app.route("/api/funnel/highest-risk")
def api_highest_risk():
    return jsonify(_risk)


@app.route("/api/funnel/simulate-improvement")
def api_simulate():
    pct = float(flask_request.args.get("pct", 0.10))
    return jsonify(simulate_improvement(_df, _probs, improvement_pct=pct))


@app.route("/api/funnel/insights")
def api_insights():
    return jsonify(_ins)


@app.route("/api/funnel/all")
def api_all():
    """Single composite endpoint — the frontend calls only this."""
    return jsonify({
        "summary":               _summ,
        "dropoff_probabilities": _probs,
        "highest_risk":          _risk,
        "simulation":            _sim,
        "insights":              _ins,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)