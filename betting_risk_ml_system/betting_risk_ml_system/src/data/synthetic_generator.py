"""
Synthetic data generator for the betting risk detection system.
Generates realistic bet sequences with injected behavioural patterns:
  - Normal betting behaviour (majority)
  - Loss chasing patterns
  - Sudden stake spikes
  - Arbitrage patterns
  - Session addiction signals

Produces both tabular features and bet sequences for LSTM training.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GeneratorConfig:
    n_customers: int = 2000
    bets_per_customer: tuple[int, int] = (20, 200)
    loss_chase_pct: float = 0.08       # 8% of customers
    stake_spike_pct: float = 0.05      # 5%
    arb_pct: float = 0.04              # 4%
    addiction_pct: float = 0.06        # 6%
    # Some customers exhibit multiple patterns
    multi_pattern_pct: float = 0.03    # 3%
    seed: int = 42


class SyntheticBettingDataGenerator:
    """Generates realistic synthetic betting data with labelled risk patterns."""

    SPORTS = ["football", "tennis", "basketball", "horse_racing", "cricket", "esports"]
    LEAGUE_TIERS = [1, 2, 3, 4]

    def __init__(self, config: Optional[GeneratorConfig] = None):
        self.config = config or GeneratorConfig()
        self.rng = np.random.RandomState(self.config.seed)

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Returns:
            bets_df: Individual bet records with features
            customers_df: Customer-level features with labels
        """
        all_bets = []
        customer_records = []

        n = self.config.n_customers
        # Assign patterns to customers
        patterns = self._assign_patterns(n)

        for cust_idx in range(n):
            cust_id = f"CUST_{cust_idx:05d}"
            cust_patterns = patterns[cust_idx]
            n_bets = self.rng.randint(*self.config.bets_per_customer)

            # Generate customer profile
            profile = self._generate_customer_profile(cust_id)

            # Generate bet sequence based on assigned patterns
            bets = self._generate_bet_sequence(cust_id, n_bets, cust_patterns, profile)
            all_bets.extend(bets)

            # Compute customer-level aggregates and labels
            cust_record = self._compute_customer_record(profile, bets, cust_patterns)
            customer_records.append(cust_record)

        bets_df = pd.DataFrame(all_bets)
        customers_df = pd.DataFrame(customer_records)

        return bets_df, customers_df

    def _assign_patterns(self, n: int) -> list[set[str]]:
        """Assign risk patterns to each customer."""
        patterns = [set() for _ in range(n)]
        indices = list(range(n))
        self.rng.shuffle(indices)

        ptr = 0
        for pattern, pct in [
            ("loss_chase", self.config.loss_chase_pct),
            ("stake_spike", self.config.stake_spike_pct),
            ("arb", self.config.arb_pct),
            ("addiction", self.config.addiction_pct),
        ]:
            count = int(n * pct)
            for i in range(count):
                patterns[indices[ptr + i]].add(pattern)
            ptr += count

        # Multi-pattern customers
        multi_count = int(n * self.config.multi_pattern_pct)
        for i in range(multi_count):
            idx = indices[ptr + i] if ptr + i < n else self.rng.randint(0, n)
            extra = self.rng.choice(["loss_chase", "stake_spike", "arb", "addiction"], size=2, replace=False)
            patterns[idx].update(extra)

        return patterns

    def _generate_customer_profile(self, cust_id: str) -> dict:
        """Generate static customer attributes."""
        return {
            "customer_id": cust_id,
            "account_age_days": int(self.rng.exponential(365) + 30),
            "lifetime_deposit_total": round(float(self.rng.lognormal(7, 1.5)), 2),
            "lifetime_withdrawal_total": round(float(self.rng.lognormal(6, 1.5)), 2),
            "avg_stake_amount": round(float(self.rng.lognormal(3, 1)), 2),
            "std_stake_amount": round(float(self.rng.lognormal(2, 0.8)), 2),
            "preferred_sport": self.rng.choice(self.SPORTS),
            "kyc_risk_tier": self.rng.choice(["low", "medium", "high"], p=[0.7, 0.2, 0.1]),
            "self_exclusion_history": bool(self.rng.random() < 0.05),
            "responsible_gambling_flags": int(self.rng.poisson(0.3)),
        }

    def _generate_bet_sequence(
        self, cust_id: str, n_bets: int, patterns: set[str], profile: dict
    ) -> list[dict]:
        """Generate a sequence of bets, injecting patterns where assigned."""
        base_stake = profile["avg_stake_amount"]
        stake_std = profile["std_stake_amount"]
        bets = []

        # Session tracking
        session_id = 0
        session_start = 0.0
        consecutive_losses = 0
        timestamp = float(self.rng.randint(0, 86400))  # start time in day

        for i in range(n_bets):
            # Time progression
            gap = float(self.rng.exponential(300))  # avg 5 min between bets
            if "addiction" in patterns and self.rng.random() < 0.6:
                gap = float(self.rng.exponential(60))  # rapid betting
            timestamp += gap

            # New session if gap > 30 min
            if gap > 1800:
                session_id += 1
                session_start = timestamp
                consecutive_losses = 0

            # Base stake
            stake = max(1.0, float(self.rng.normal(base_stake, stake_std)))

            # Odds
            odds = round(float(self.rng.uniform(1.1, 15.0)), 2)
            implied_prob = 1.0 / odds

            # Outcome (roughly calibrated to odds)
            win_prob = implied_prob * self.rng.uniform(0.85, 1.05)
            outcome = "win" if self.rng.random() < win_prob else "loss"

            sport = profile["preferred_sport"] if self.rng.random() < 0.7 else self.rng.choice(self.SPORTS)
            league_tier = int(self.rng.choice(self.LEAGUE_TIERS, p=[0.4, 0.3, 0.2, 0.1]))
            is_live = bool(self.rng.random() < 0.3)
            event_id = f"EVT_{self.rng.randint(0, 10000):05d}"

            # --- Inject patterns ---

            # Loss chasing: increase stake after consecutive losses
            if "loss_chase" in patterns and consecutive_losses >= 2:
                multiplier = 1.0 + (consecutive_losses * self.rng.uniform(0.3, 0.8))
                stake *= multiplier

            # Sudden stake spike: random large bets
            if "stake_spike" in patterns and self.rng.random() < 0.1:
                stake *= self.rng.uniform(5, 20)

            # Arbitrage: correlated opposing bets on same event
            is_arb = False
            if "arb" in patterns and self.rng.random() < 0.15:
                is_arb = True
                odds = round(float(self.rng.uniform(1.5, 3.0)), 2)
                league_tier = int(self.rng.choice([3, 4]))  # obscure markets

            # Addiction: long sessions, late night, deposits mid-session
            deposit_during_session = False
            if "addiction" in patterns:
                if (timestamp - session_start) > 7200 and self.rng.random() < 0.3:
                    deposit_during_session = True

            # Track consecutive losses
            if outcome == "loss":
                consecutive_losses += 1
            else:
                consecutive_losses = 0

            stake = round(stake, 2)
            hour_of_day = int((timestamp / 3600) % 24)
            day_of_week = int((timestamp / 86400) % 7)

            bet = {
                "customer_id": cust_id,
                "bet_id": f"BET_{cust_id}_{i:04d}",
                "event_id": event_id,
                "timestamp": timestamp,
                "stake": stake,
                "odds_decimal": odds,
                "selection_implied_prob": round(implied_prob, 4),
                "outcome": outcome,
                "pnl": round(stake * (odds - 1), 2) if outcome == "win" else round(-stake, 2),
                "sport_id": sport,
                "league_tier": league_tier,
                "is_live_bet": is_live,
                "is_arb_bet": is_arb,
                "session_id": f"{cust_id}_S{session_id}",
                "session_duration_min": round((timestamp - session_start) / 60, 1),
                "consecutive_losses": consecutive_losses,
                "deposit_during_session": deposit_during_session,
                "hour_of_day": hour_of_day,
                "day_of_week": day_of_week,
            }
            bets.append(bet)

        return bets

    def _compute_customer_record(self, profile: dict, bets: list[dict], patterns: set[str]) -> dict:
        """Compute customer-level features and labels from bet history."""
        stakes = [b["stake"] for b in bets]
        pnls = [b["pnl"] for b in bets]
        sessions = set(b["session_id"] for b in bets)

        record = {
            **profile,
            "total_bets": len(bets),
            "total_staked": round(sum(stakes), 2),
            "avg_bet_stake": round(float(np.mean(stakes)), 2),
            "std_bet_stake": round(float(np.std(stakes)), 2),
            "max_stake": round(max(stakes), 2),
            "total_pnl": round(sum(pnls), 2),
            "win_rate": round(sum(1 for b in bets if b["outcome"] == "win") / len(bets), 4),
            "n_sessions": len(sessions),
            "avg_session_bets": round(len(bets) / max(len(sessions), 1), 1),
            "max_consecutive_losses": max(b["consecutive_losses"] for b in bets),
            "arb_bet_count": sum(1 for b in bets if b["is_arb_bet"]),
            "late_night_bet_pct": round(
                sum(1 for b in bets if b["hour_of_day"] >= 23 or b["hour_of_day"] <= 4) / len(bets), 4
            ),
            "deposit_during_session_count": sum(1 for b in bets if b["deposit_during_session"]),
            # Labels
            "label_loss_chase": int("loss_chase" in patterns),
            "label_stake_spike": int("stake_spike" in patterns),
            "label_arb": int("arb" in patterns),
            "label_addiction": int("addiction" in patterns),
            "label_any_risk": int(len(patterns) > 0),
        }

        # Deposit to withdrawal ratio
        dep = record["lifetime_deposit_total"]
        wd = record["lifetime_withdrawal_total"]
        record["deposit_to_withdrawal_ratio"] = round(dep / max(wd, 1), 4)

        # Sport entropy
        sport_counts = {}
        for b in bets:
            sport_counts[b["sport_id"]] = sport_counts.get(b["sport_id"], 0) + 1
        probs = np.array(list(sport_counts.values())) / len(bets)
        record["preferred_sport_entropy"] = round(float(-np.sum(probs * np.log(probs + 1e-10))), 4)

        return record
