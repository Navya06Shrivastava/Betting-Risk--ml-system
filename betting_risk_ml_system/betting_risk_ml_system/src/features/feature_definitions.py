"""
Feature definitions for the betting risk detection system.
Covers customer-level, market-level, and real-time behavioural features.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class FeatureWindow(Enum):
    INSTANT = "instant"
    SESSION = "session"
    FIVE_MIN = "5min"
    THIRTY_MIN = "30min"
    ONE_HOUR = "1h"
    DAILY = "daily"
    THIRTY_DAY = "30d"


@dataclass
class FeatureSpec:
    name: str
    dtype: str
    window: FeatureWindow
    description: str
    nullable: bool = False
    default: Optional[float] = None


# --- Customer-level (batch, daily refresh) ---

CUSTOMER_FEATURES = [
    FeatureSpec("account_age_days", "int", FeatureWindow.DAILY, "Days since registration"),
    FeatureSpec("lifetime_deposit_total", "float", FeatureWindow.DAILY, "Sum of all deposits"),
    FeatureSpec("lifetime_withdrawal_total", "float", FeatureWindow.DAILY, "Sum of all withdrawals"),
    FeatureSpec("deposit_to_withdrawal_ratio", "float", FeatureWindow.DAILY, "Deposits / max(withdrawals, 1)"),
    FeatureSpec("avg_monthly_bet_count", "float", FeatureWindow.DAILY, "Mean bets per calendar month"),
    FeatureSpec("avg_stake_amount", "float", FeatureWindow.THIRTY_DAY, "Historical mean stake"),
    FeatureSpec("std_stake_amount", "float", FeatureWindow.THIRTY_DAY, "Historical stake std dev"),
    FeatureSpec("preferred_sport_entropy", "float", FeatureWindow.THIRTY_DAY, "Shannon entropy over sport categories"),
    FeatureSpec("self_exclusion_history", "bool", FeatureWindow.DAILY, "Ever self-excluded"),
    FeatureSpec("responsible_gambling_flags", "int", FeatureWindow.DAILY, "Count of prior RG interventions"),
]

# --- Market / bet-level (per event) ---

MARKET_FEATURES = [
    FeatureSpec("odds_decimal", "float", FeatureWindow.INSTANT, "Decimal odds at placement"),
    FeatureSpec("odds_movement_pct", "float", FeatureWindow.INSTANT, "% change in odds since market open"),
    FeatureSpec("market_liquidity_rank", "int", FeatureWindow.INSTANT, "Liquidity bucket 1-5"),
    FeatureSpec("event_minutes_to_start", "int", FeatureWindow.INSTANT, "Minutes until event starts"),
    FeatureSpec("is_live_bet", "bool", FeatureWindow.INSTANT, "In-play vs pre-match"),
    FeatureSpec("selection_implied_prob", "float", FeatureWindow.INSTANT, "1/odds — implied probability"),
    FeatureSpec("overround", "float", FeatureWindow.INSTANT, "Market overround (margin)"),
]

# --- Behavioural / session (real-time, Flink) ---

SESSION_FEATURES = [
    FeatureSpec("bets_last_5min", "int", FeatureWindow.FIVE_MIN, "Bet count in 5-min window"),
    FeatureSpec("bets_last_30min", "int", FeatureWindow.THIRTY_MIN, "Bet count in 30-min window"),
    FeatureSpec("stake_sum_last_30min", "float", FeatureWindow.THIRTY_MIN, "Total staked in 30-min window"),
    FeatureSpec("stake_zscore_vs_30d", "float", FeatureWindow.THIRTY_MIN, "(current - mean_30d) / std_30d"),
    FeatureSpec("consecutive_losses", "int", FeatureWindow.SESSION, "Running count of sequential losses"),
    FeatureSpec("stake_after_loss_ratio", "float", FeatureWindow.SESSION, "stake[i]/stake[i-1] when loss"),
    FeatureSpec("loss_chase_score", "float", FeatureWindow.SESSION, "consecutive_losses × stake_increase_pct"),
    FeatureSpec("session_duration_min", "float", FeatureWindow.SESSION, "Minutes since first bet in session"),
    FeatureSpec("session_bet_count", "int", FeatureWindow.SESSION, "Bets in current session"),
    FeatureSpec("time_between_bets_avg", "float", FeatureWindow.SESSION, "Mean seconds between bets"),
    FeatureSpec("time_between_bets_cv", "float", FeatureWindow.SESSION, "CV of inter-bet times"),
    FeatureSpec("deposit_during_session", "bool", FeatureWindow.SESSION, "Deposited mid-session"),
    FeatureSpec("unique_markets_session", "int", FeatureWindow.SESSION, "Distinct markets in session"),
    FeatureSpec("hour_of_day", "int", FeatureWindow.INSTANT, "0-23"),
    FeatureSpec("day_of_week", "int", FeatureWindow.INSTANT, "0-6"),
    FeatureSpec("correlated_bet_count_1h", "int", FeatureWindow.ONE_HOUR, "Opposing outcomes same event"),
    FeatureSpec("arb_profit_estimate", "float", FeatureWindow.ONE_HOUR, "Estimated guaranteed profit"),
]

ALL_FEATURES = CUSTOMER_FEATURES + MARKET_FEATURES + SESSION_FEATURES


def get_feature_names(feature_list: list[FeatureSpec]) -> list[str]:
    return [f.name for f in feature_list]
