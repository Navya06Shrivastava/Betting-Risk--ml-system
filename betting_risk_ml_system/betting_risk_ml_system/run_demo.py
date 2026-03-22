"""
End-to-end demo: generate data → train models → start API → score sample bets.

Usage:
    cd betting_risk_ml_system
    pip install -r requirements.txt
    python run_demo.py
"""

import json
import time
import logging
import threading
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    # ── Step 1: Train all models ─────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1: Running training pipeline")
    logger.info("=" * 60)

    from src.pipeline.train_pipeline import run_pipeline
    metrics = run_pipeline(n_customers=1000, xgb_trials=5, lstm_epochs=10, seed=42)

    logger.info("\n--- Training Metrics Summary ---")
    for model, m in metrics.items():
        logger.info("  %s: %s", model, json.dumps(m, default=str))

    # ── Step 2: Start FastAPI server in background ───────────────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Starting API server on http://localhost:8000")
    logger.info("=" * 60)

    import uvicorn
    from src.api.app import app

    server_thread = threading.Thread(
        target=uvicorn.run,
        kwargs={"app": app, "host": "127.0.0.1", "port": 8000, "log_level": "warning"},
        daemon=True,
    )
    server_thread.start()
    time.sleep(3)  # wait for server startup

    # ── Step 3: Score sample bets ────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Scoring sample bets via API")
    logger.info("=" * 60)

    import requests

    base_url = "http://127.0.0.1:8000"

    # Health check
    resp = requests.get(f"{base_url}/health")
    logger.info("Health: %s", resp.json())

    # Sample bets covering different risk profiles
    sample_bets = [
        {
            "customer_id": "CUST_NORMAL_001",
            "bet_id": "BET_001",
            "stake": 25.0,
            "odds_decimal": 2.5,
            "sport_id": "football",
            "consecutive_losses": 0,
            "session_duration_min": 15,
            "session_bet_count": 3,
            "avg_stake_30d": 20.0,
            "std_stake_30d": 8.0,
            "account_age_days": 500,
            "lifetime_deposit_total": 3000.0,
        },
        {
            "customer_id": "CUST_CHASER_001",
            "bet_id": "BET_002",
            "stake": 200.0,
            "odds_decimal": 1.8,
            "sport_id": "football",
            "consecutive_losses": 6,
            "session_duration_min": 90,
            "session_bet_count": 25,
            "deposit_during_session": True,
            "avg_stake_30d": 30.0,
            "std_stake_30d": 10.0,
            "account_age_days": 120,
            "lifetime_deposit_total": 2000.0,
        },
        {
            "customer_id": "CUST_SPIKE_001",
            "bet_id": "BET_003",
            "stake": 5000.0,
            "odds_decimal": 3.2,
            "sport_id": "horse_racing",
            "league_tier": 4,
            "consecutive_losses": 1,
            "session_duration_min": 5,
            "session_bet_count": 2,
            "avg_stake_30d": 50.0,
            "std_stake_30d": 15.0,
            "account_age_days": 60,
            "lifetime_deposit_total": 1500.0,
        },
        {
            "customer_id": "CUST_ADDICT_001",
            "bet_id": "BET_004",
            "stake": 15.0,
            "odds_decimal": 4.0,
            "sport_id": "esports",
            "is_live_bet": True,
            "consecutive_losses": 3,
            "session_duration_min": 300,
            "session_bet_count": 80,
            "deposit_during_session": True,
            "avg_stake_30d": 12.0,
            "std_stake_30d": 5.0,
            "account_age_days": 45,
            "lifetime_deposit_total": 800.0,
        },
        {
            "customer_id": "CUST_VIP_001",
            "bet_id": "BET_005",
            "stake": 500.0,
            "odds_decimal": 1.5,
            "sport_id": "tennis",
            "consecutive_losses": 2,
            "session_duration_min": 60,
            "session_bet_count": 10,
            "avg_stake_30d": 400.0,
            "std_stake_30d": 150.0,
            "vip_tier": "platinum",
            "account_age_days": 1200,
            "lifetime_deposit_total": 50000.0,
        },
    ]

    logger.info("\n--- Individual Bet Scoring ---\n")
    for bet in sample_bets:
        resp = requests.post(f"{base_url}/score", json=bet)
        result = resp.json()
        logger.info(
            "  %s | %s | score=%.4f | tier=%-20s | action=%s | latency=%.1fms",
            result["customer_id"],
            result["bet_id"],
            result["risk_score"],
            result["risk_tier"],
            result["action"],
            result["latency_ms"],
        )
        logger.info("    components: %s", result["components"])
        logger.info("    top_drivers: %s\n", result["top_drivers"])

    # Batch scoring
    logger.info("--- Batch Scoring (all 5 bets) ---")
    resp = requests.post(f"{base_url}/score/batch", json={"bets": sample_bets})
    batch = resp.json()
    logger.info("  Total batch latency: %.1fms (%.1fms per bet)",
                batch["total_latency_ms"], batch["total_latency_ms"] / len(sample_bets))

    # Metrics endpoint
    logger.info("\n--- Model Metrics ---")
    resp = requests.get(f"{base_url}/models/metrics")
    logger.info("  %s", json.dumps(resp.json(), indent=2, default=str))

    logger.info("\n" + "=" * 60)
    logger.info("DEMO COMPLETE")
    logger.info("API still running at %s", base_url)
    logger.info("Try: curl %s/score -X POST -H 'Content-Type: application/json' -d '{...}'", base_url)
    logger.info("Press Ctrl+C to stop.")
    logger.info("=" * 60)

    # Keep alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down.")


if __name__ == "__main__":
    main()
