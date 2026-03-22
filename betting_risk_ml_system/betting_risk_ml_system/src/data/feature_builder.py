"""
Transforms raw synthetic data into model-ready feature matrices.
Produces:
  - Tabular features for XGBoost (customer + session aggregates)
  - Sequence features for LSTM (bet-by-bet vectors)
  - Anomaly features for Isolation Forest (stake behaviour)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


class FeatureBuilder:
    """Builds train/test feature sets from raw bet and customer data."""

    # Tabular features used by XGBoost
    TABULAR_COLS = [
        "account_age_days", "lifetime_deposit_total", "lifetime_withdrawal_total",
        "deposit_to_withdrawal_ratio", "avg_bet_stake", "std_bet_stake", "max_stake",
        "total_bets", "total_staked", "win_rate", "n_sessions", "avg_session_bets",
        "max_consecutive_losses", "arb_bet_count", "late_night_bet_pct",
        "deposit_during_session_count", "preferred_sport_entropy",
        "responsible_gambling_flags",
    ]

    # Anomaly features for Isolation Forest
    ANOMALY_COLS = [
        "stake_zscore", "stake_ratio_to_avg", "max_stake_ratio",
        "deposit_during_session_count", "avg_session_duration",
    ]

    # Per-bet features for LSTM sequence
    SEQUENCE_FEATURES = ["stake_norm", "odds_norm", "outcome_bin", "time_delta_norm",
                         "sport_enc", "is_live", "session_flag"]

    def __init__(self):
        self.sport_encoder = LabelEncoder()
        self.tabular_scaler = StandardScaler()
        self._fitted = False

    def build_tabular(
        self, customers_df: pd.DataFrame, fit: bool = True
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """
        Build tabular feature matrix and label arrays.
        Returns: (X, labels_dict)
        """
        df = customers_df.copy()

        # Encode categoricals
        df["kyc_risk_encoded"] = df["kyc_risk_tier"].map({"low": 0, "medium": 1, "high": 2})
        df["self_exclusion_int"] = df["self_exclusion_history"].astype(int)

        feature_cols = self.TABULAR_COLS + ["kyc_risk_encoded", "self_exclusion_int"]
        X = df[feature_cols].fillna(0).values.astype(np.float32)

        if fit:
            X = self.tabular_scaler.fit_transform(X)
            self._fitted = True
        else:
            X = self.tabular_scaler.transform(X)

        labels = {
            "loss_chase": df["label_loss_chase"].values,
            "stake_spike": df["label_stake_spike"].values,
            "arb": df["label_arb"].values,
            "addiction": df["label_addiction"].values,
            "any_risk": df["label_any_risk"].values,
        }

        return X, labels

    def build_anomaly_features(self, customers_df: pd.DataFrame) -> np.ndarray:
        """Build the 5-feature matrix for Isolation Forest."""
        df = customers_df.copy()

        df["stake_zscore"] = (
            (df["avg_bet_stake"] - df["avg_stake_amount"])
            / df["std_stake_amount"].clip(lower=1)
        )
        df["stake_ratio_to_avg"] = df["max_stake"] / df["avg_bet_stake"].clip(lower=1)
        df["max_stake_ratio"] = df["max_stake"] / df["lifetime_deposit_total"].clip(lower=1)
        df["avg_session_duration"] = 60.0  # placeholder — would come from session data

        return df[["stake_zscore", "stake_ratio_to_avg", "max_stake_ratio",
                    "deposit_during_session_count", "avg_session_duration"]].fillna(0).values.astype(np.float32)

    def build_sequences(
        self, bets_df: pd.DataFrame, seq_len: int = 50
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Build LSTM input sequences grouped by customer.
        Returns: (X_seq, y_multi, customer_ids)
          X_seq: (n_customers, seq_len, 7)
          y_multi: (n_customers, 4) — [chase, spike, arb, addiction]
        """
        # Encode sports
        bets = bets_df.copy()
        if not hasattr(self.sport_encoder, 'classes_') or len(self.sport_encoder.classes_) == 0:
            bets["sport_enc"] = self.sport_encoder.fit_transform(bets["sport_id"])
        else:
            bets["sport_enc"] = self.sport_encoder.transform(bets["sport_id"])

        # Normalize continuous features
        stake_mean, stake_std = bets["stake"].mean(), bets["stake"].std()
        odds_mean, odds_std = bets["odds_decimal"].mean(), bets["odds_decimal"].std()

        bets["stake_norm"] = (bets["stake"] - stake_mean) / (stake_std + 1e-8)
        bets["odds_norm"] = (bets["odds_decimal"] - odds_mean) / (odds_std + 1e-8)
        bets["outcome_bin"] = (bets["outcome"] == "win").astype(float)
        bets["is_live"] = bets["is_live_bet"].astype(float)

        # Time delta between consecutive bets per customer
        bets = bets.sort_values(["customer_id", "timestamp"])
        bets["time_delta"] = bets.groupby("customer_id")["timestamp"].diff().fillna(0)
        td_mean, td_std = bets["time_delta"].mean(), bets["time_delta"].std()
        bets["time_delta_norm"] = (bets["time_delta"] - td_mean) / (td_std + 1e-8)

        # Session boundary flag
        bets["session_flag"] = (bets["time_delta"] > 1800).astype(float)

        # Sport encoding normalized
        n_sports = len(self.sport_encoder.classes_)
        bets["sport_enc"] = bets["sport_enc"] / max(n_sports - 1, 1)

        # Group by customer, take last seq_len bets
        feature_cols = self.SEQUENCE_FEATURES
        sequences = []
        customer_ids = []

        for cust_id, group in bets.groupby("customer_id"):
            seq = group[feature_cols].values[-seq_len:]
            # Zero-pad if shorter
            if len(seq) < seq_len:
                pad = np.zeros((seq_len - len(seq), len(feature_cols)))
                seq = np.vstack([pad, seq])
            sequences.append(seq)
            customer_ids.append(cust_id)

        X_seq = np.array(sequences, dtype=np.float32)
        return X_seq, customer_ids

    def get_tabular_feature_names(self) -> list[str]:
        return self.TABULAR_COLS + ["kyc_risk_encoded", "self_exclusion_int"]
