"""Versioned feature registry and ablation feature-group specification."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ml.data.schema import PAYSIM_TRANSACTION_TYPES


@dataclass(frozen=True, slots=True)
class FeatureDefinition:
    """Metadata specification for a single engineered feature."""

    name: str
    category: str
    description: str
    formula: str
    source_columns: tuple[str, ...]
    dtype: str
    missing_policy: str
    historical_window: str
    prediction_time_available: bool
    leakage_risk: str
    version: str
    applicable_models: tuple[str, ...]
    is_balance_derived: bool = False
    is_absolute_time: bool = False


def _f(
    name: str,
    category: str,
    description: str,
    formula: str,
    sources: tuple[str, ...],
    *,
    window: str = "current_pre_tx",
    missing: str = "0.0",
    leakage: str = "low_pre_tx",
    dtype: str = "float64",
    models: tuple[str, ...] = ("lr", "rf", "xgb", "lgbm", "isoforest"),
    balance: bool = False,
    abs_time: bool = False,
) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        category=category,
        description=description,
        formula=formula,
        source_columns=sources,
        dtype=dtype,
        missing_policy=missing,
        historical_window=window,
        prediction_time_available=True,
        leakage_risk=leakage,
        version="v1",
        applicable_models=models,
        is_balance_derived=balance,
        is_absolute_time=abs_time,
    )


def build_feature_registry(windows: tuple[int, ...] = (1, 6, 24, 72)) -> list[FeatureDefinition]:
    """Return the complete ordered Module 3 v1 feature registry."""
    defs: list[FeatureDefinition] = [
        # Transaction & base pre-tx features (Group A)
        _f(
            "transaction_amount",
            "transaction",
            "Raw transaction monetary amount.",
            "max(amount, 0.0)",
            ("amount",),
        ),
        _f(
            "origin_balance_before",
            "transaction",
            "Originator balance prior to authorization.",
            "max(oldbalanceOrg, 0.0)",
            ("oldbalanceOrg",),
            balance=True,
            leakage="low_simulator_zero_artifacts",
        ),
        _f(
            "destination_balance_before",
            "transaction",
            "Recipient balance prior to authorization.",
            "max(oldbalanceDest, 0.0)",
            ("oldbalanceDest",),
            balance=True,
            leakage="low_merchant_unrecorded_zeros",
        ),
        _f(
            "origin_is_merchant",
            "transaction",
            "Indicator whether originator ID starts with 'M'.",
            "1 if nameOrig.startswith('M') else 0",
            ("nameOrig",),
        ),
        _f(
            "destination_is_merchant",
            "transaction",
            "Indicator whether destination ID starts with 'M'.",
            "1 if nameDest.startswith('M') else 0",
            ("nameDest",),
        ),
        _f(
            "origin_zero_balance_flag",
            "transaction",
            "Indicator whether origin pre-tx balance equals 0.0.",
            "1 if oldbalanceOrg == 0 else 0",
            ("oldbalanceOrg",),
            balance=True,
        ),
        _f(
            "destination_zero_balance_flag",
            "transaction",
            "Indicator whether destination pre-tx balance equals 0.0.",
            "1 if oldbalanceDest == 0 else 0",
            ("oldbalanceDest",),
            balance=True,
        ),
        # Amount transformations (Group A)
        _f(
            "log_transaction_amount",
            "amount",
            "Natural log(1 + amount) compressing right-skewed amounts.",
            "ln(1 + amount)",
            ("amount",),
        ),
        _f(
            "amount_to_origin_balance_ratio",
            "amount",
            "Transaction amount divided by (origin pre-tx balance + 1).",
            "min(amount / (oldbalanceOrg + 1.0), 1e6)",
            ("amount", "oldbalanceOrg"),
            balance=True,
        ),
        _f(
            "amount_to_destination_balance_ratio",
            "amount",
            "Transaction amount divided by (destination pre-tx balance + 1).",
            "min(amount / (oldbalanceDest + 1.0), 1e6)",
            ("amount", "oldbalanceDest"),
            balance=True,
        ),
        _f(
            "origin_balance_after_hypothetical_transfer",
            "amount",
            "Pre-auth hypothetical origin balance after tx (NOT observed newbalanceOrig).",
            "oldbalanceOrg + amount if CASH_IN else max(oldbalanceOrg - amount, 0.0)",
            ("amount", "type", "oldbalanceOrg"),
            balance=True,
        ),
        _f(
            "amount_exceeds_available_balance",
            "amount",
            "Indicator if non-CASH_IN amount exceeds pre-tx origin balance.",
            "1 if (type != CASH_IN and amount > oldbalanceOrg) else 0",
            ("amount", "type", "oldbalanceOrg"),
            balance=True,
        ),
    ]

    # Categorical One-Hot encoded features (Group A)
    for tx_type in PAYSIM_TRANSACTION_TYPES:
        defs.append(
            _f(
                f"type_{tx_type}",
                "categorical",
                f"One-hot indicator for transaction type == {tx_type}.",
                f"1 if type == '{tx_type}' else 0",
                ("type",),
            )
        )

    # Temporal features (Group B)
    defs.extend(
        [
            _f(
                "simulated_step",
                "temporal",
                "Simulated hourly time step.",
                "step",
                ("step",),
                abs_time=True,
                leakage="medium_if_simulator_time_memorized",
            ),
            _f(
                "elapsed_simulation_hours",
                "temporal",
                "Hours elapsed since earliest training step.",
                "max(0, step - min_train_step)",
                ("step",),
                abs_time=True,
                leakage="medium_if_simulator_time_memorized",
            ),
            _f(
                "simulated_hour_of_day",
                "temporal",
                "Simulated hour modulo 24.",
                "step % 24",
                ("step",),
            ),
            _f(
                "simulated_day_index",
                "temporal",
                "Simulated day index.",
                "(step - 1) // 24",
                ("step",),
                abs_time=True,
            ),
            _f(
                "hour_sin",
                "temporal",
                "Cyclical sine encoding of simulated hour-of-day.",
                "sin(2 * pi * (step % 24) / 24)",
                ("step",),
            ),
            _f(
                "hour_cos",
                "temporal",
                "Cyclical cosine encoding of simulated hour-of-day.",
                "cos(2 * pi * (step % 24) / 24)",
                ("step",),
            ),
        ]
    )

    # Historical account profile features (Group C)
    account_specs = [
        (
            "origin_previous_transaction_count",
            "Prior total tx count for originator.",
            "out + in count (< t)",
        ),
        (
            "origin_previous_outgoing_count",
            "Prior outgoing tx count for originator.",
            "out count (< t)",
        ),
        (
            "origin_previous_incoming_count",
            "Prior incoming tx count for originator.",
            "in count (< t)",
        ),
        (
            "origin_historical_total_sent",
            "Cumulative prior sent amount by originator.",
            "sum(out amount, < t)",
        ),
        (
            "origin_historical_total_received",
            "Cumulative prior received amount by originator.",
            "sum(in amount, < t)",
        ),
        (
            "origin_historical_mean_amount",
            "Welford historical mean tx amount for originator.",
            "mean(amount, < t)",
        ),
        (
            "origin_historical_max_amount",
            "Maximum prior tx amount for originator.",
            "max(amount, < t)",
        ),
        (
            "origin_historical_amount_std",
            "Welford historical sample std for originator.",
            "std(amount, < t)",
        ),
        (
            "origin_unique_counterparty_count",
            "Distinct prior counterparties for originator.",
            "|unique counterparties (< t)|",
        ),
        (
            "origin_time_since_last_transaction",
            "Steps elapsed since originator's last tx (-1 if unseen).",
            "t - last_step",
            "-1.0",
        ),
        (
            "origin_previous_same_type_count",
            "Prior count of same tx type for originator.",
            "count(type == current, < t)",
        ),
        (
            "origin_cold_start_flag",
            "1 if originator has zero prior history before step t.",
            "1 if prev_count == 0 else 0",
            "1.0",
        ),
        (
            "origin_amount_relative_to_historical_mean",
            "Current amount / historical mean (1.0 if cold start).",
            "amount / mean",
            "1.0",
        ),
        (
            "origin_amount_relative_to_historical_max",
            "Current amount / historical max (0.0 if cold start).",
            "amount / max",
            "0.0",
        ),
        (
            "destination_previous_transaction_count",
            "Prior total tx count for destination.",
            "in + out count (< t)",
        ),
        (
            "destination_previous_incoming_count",
            "Prior incoming tx count for destination.",
            "in count (< t)",
        ),
        (
            "destination_previous_outgoing_count",
            "Prior outgoing tx count for destination.",
            "out count (< t)",
        ),
        (
            "destination_historical_total_received",
            "Cumulative prior received amount by destination.",
            "sum(in amount, < t)",
        ),
        (
            "destination_historical_total_sent",
            "Cumulative prior sent amount by destination.",
            "sum(out amount, < t)",
        ),
        (
            "destination_historical_mean_amount",
            "Welford historical mean amount for destination.",
            "mean(amount, < t)",
        ),
        (
            "destination_historical_max_amount",
            "Maximum prior amount for destination.",
            "max(amount, < t)",
        ),
        (
            "destination_historical_amount_std",
            "Welford historical sample std for destination.",
            "std(amount, < t)",
        ),
        (
            "destination_unique_counterparty_count",
            "Distinct prior counterparties for destination.",
            "|unique counterparties (< t)|",
        ),
        (
            "destination_time_since_last_transaction",
            "Steps elapsed since destination's last tx (-1 if unseen).",
            "t - last_step",
            "-1.0",
        ),
        (
            "destination_cold_start_flag",
            "1 if destination has zero prior history before step t.",
            "1 if prev_count == 0 else 0",
            "1.0",
        ),
    ]
    for item in account_specs:
        name, desc, formula = item[0], item[1], item[2]
        miss = item[3] if len(item) > 3 else "0.0"
        defs.append(
            _f(
                name,
                "account",
                desc,
                formula,
                ("step", "amount", "type", "nameOrig", "nameDest"),
                window="all_prior_steps (< t)",
                missing=miss,
            )
        )

    # Rolling-window features (Group C)
    for w in windows:
        w_str = f"t - {w} <= step_hist < t"
        defs.extend(
            [
                _f(
                    f"origin_tx_count_last_{w}h",
                    "rolling",
                    f"Origin tx count in [{w_str}].",
                    f"count({w_str})",
                    ("step", "nameOrig"),
                    window=f"{w}h",
                ),
                _f(
                    f"origin_amount_sent_last_{w}h",
                    "rolling",
                    f"Origin sent sum in [{w_str}].",
                    f"sum(out_amt, {w_str})",
                    ("step", "amount", "nameOrig"),
                    window=f"{w}h",
                ),
                _f(
                    f"origin_amount_received_last_{w}h",
                    "rolling",
                    f"Origin received sum in [{w_str}].",
                    f"sum(in_amt, {w_str})",
                    ("step", "amount", "nameOrig"),
                    window=f"{w}h",
                ),
                _f(
                    f"origin_mean_amount_last_{w}h",
                    "rolling",
                    f"Origin mean sent amount in [{w_str}].",
                    f"mean(out_amt, {w_str})",
                    ("step", "amount", "nameOrig"),
                    window=f"{w}h",
                ),
                _f(
                    f"origin_unique_recipients_last_{w}h",
                    "rolling",
                    f"Unique recipients for origin in [{w_str}].",
                    f"|unique dest({w_str})|",
                    ("step", "nameOrig", "nameDest"),
                    window=f"{w}h",
                ),
                _f(
                    f"destination_tx_count_last_{w}h",
                    "rolling",
                    f"Destination tx count in [{w_str}].",
                    f"count({w_str})",
                    ("step", "nameDest"),
                    window=f"{w}h",
                ),
                _f(
                    f"destination_amount_received_last_{w}h",
                    "rolling",
                    f"Destination received sum in [{w_str}].",
                    f"sum(in_amt, {w_str})",
                    ("step", "amount", "nameDest"),
                    window=f"{w}h",
                ),
                _f(
                    f"destination_amount_sent_last_{w}h",
                    "rolling",
                    f"Destination sent sum in [{w_str}].",
                    f"sum(out_amt, {w_str})",
                    ("step", "amount", "nameDest"),
                    window=f"{w}h",
                ),
                _f(
                    f"destination_mean_amount_last_{w}h",
                    "rolling",
                    f"Destination mean received amount in [{w_str}].",
                    f"mean(in_amt, {w_str})",
                    ("step", "amount", "nameDest"),
                    window=f"{w}h",
                ),
                _f(
                    f"destination_unique_senders_last_{w}h",
                    "rolling",
                    f"Unique senders to destination in [{w_str}].",
                    f"|unique orig({w_str})|",
                    ("step", "nameOrig", "nameDest"),
                    window=f"{w}h",
                ),
            ]
        )

    # Velocity features (Group C)
    velocity_specs = [
        (
            "origin_short_to_long_activity_ratio",
            "Origin 1h tx count relative to 24h hourly baseline.",
            "(tx_1h + 0.01) / (tx_24h/24 + 0.01)",
            "24h",
        ),
        (
            "origin_short_to_long_amount_ratio",
            "Origin 1h amount relative to 24h hourly amount rate.",
            "(amt_1h + 1) / (amt_24h/24 + 1)",
            "24h",
        ),
        (
            "destination_short_to_long_activity_ratio",
            "Destination 1h count relative to 24h hourly baseline.",
            "(dest_1h + 0.01) / (dest_24h/24 + 0.01)",
            "24h",
        ),
        (
            "destination_24h_to_72h_activity_ratio",
            "Destination 24h count relative to 72h daily baseline.",
            "(dest_24h + 0.01) / (dest_72h/3 + 0.01)",
            "72h",
        ),
        (
            "destination_24h_to_72h_amount_ratio",
            "Destination 24h received sum relative to 72h daily rate.",
            "(dest_amt_24h + 1) / (dest_amt_72h/3 + 1)",
            "72h",
        ),
        (
            "origin_time_since_prev_tx",
            "Mirror of recency in velocity group.",
            "t - last_step",
            "all_prior_steps",
        ),
    ]
    for name, desc, formula, win in velocity_specs:
        defs.append(
            _f(
                name,
                "velocity",
                desc,
                formula,
                ("step", "amount", "nameOrig", "nameDest"),
                window=win,
                missing="1.0",
            )
        )

    # Behavioral deviation features (Group C)
    behav_specs = [
        (
            "origin_amount_to_historical_mean_ratio",
            "Amount / (origin historical mean + 1).",
            "amount / (mean + 1)",
        ),
        (
            "origin_transaction_amount_zscore",
            "Clamped z-score of amount vs origin history (0 if < min_hist).",
            "clip((amount - mean)/std, -50, 50)",
        ),
        (
            "origin_amount_above_historical_max",
            "1 if amount > prior origin max.",
            "1 if amount > max else 0",
        ),
        (
            "origin_unusual_transaction_type_flag",
            "1 if origin has prior history but never used current type.",
            "1 if type_count == 0 and hist > 0 else 0",
        ),
        (
            "origin_insufficient_history_flag",
            "1 if origin has < min_history_for_zscore or zero std.",
            "1 if out_count < 3 or std == 0 else 0",
        ),
        (
            "first_time_counterparty_indicator",
            "1 if origin has never interacted with dest before step t.",
            "1 if dest not in origin_counterparties else 0",
        ),
        (
            "destination_amount_to_historical_mean_ratio",
            "Amount / (destination historical mean + 1).",
            "amount / (dest_mean + 1)",
        ),
        (
            "destination_transaction_amount_zscore",
            "Clamped z-score of amount vs destination incoming history.",
            "clip((amount - dest_mean)/dest_std, -50, 50)",
        ),
        (
            "destination_amount_above_historical_max",
            "1 if amount > prior destination incoming max.",
            "1 if amount > dest_max else 0",
        ),
        (
            "destination_insufficient_history_flag",
            "1 if destination has < min_history_for_zscore or zero std.",
            "1 if in_count < 3 or std == 0 else 0",
        ),
        (
            "destination_activity_deviation",
            "Normalized 1h destination count deviation from 72h hourly rate.",
            "(d1h - d72h/72) / (d72h/72 + 1)",
        ),
    ]
    for name, desc, formula in behav_specs:
        defs.append(
            _f(
                name,
                "behavioral",
                desc,
                formula,
                ("step", "amount", "type", "nameOrig", "nameDest"),
                window="all_prior_steps (< t)",
            )
        )

    # Counterparty relationship features (Group D)
    rel_specs = [
        (
            "previous_pair_transaction_count",
            "Prior count of (orig -> dest) transfers before step t.",
            "pair_count(< t)",
        ),
        (
            "previous_pair_total_amount",
            "Prior total amount sent on (orig -> dest) before step t.",
            "pair_sum(< t)",
        ),
        (
            "previous_pair_mean_amount",
            "Prior mean amount on (orig -> dest) before step t.",
            "pair_mean(< t)",
        ),
        (
            "time_since_previous_pair_transaction",
            "Steps since last (orig -> dest) transfer (-1 if unseen).",
            "t - pair_last_step",
        ),
        (
            "first_time_relationship_indicator",
            "1 if (orig -> dest) never occurred before step t.",
            "1 if pair_count == 0 else 0",
        ),
        (
            "previous_reverse_direction_transaction_count",
            "Prior count of reverse (dest -> orig) transfers.",
            "reverse_pair_count(< t)",
        ),
        (
            "origin_counterparty_diversity",
            "Unique counterparties / total tx for originator.",
            "|cp| / total_tx",
        ),
        (
            "destination_sender_diversity",
            "Unique counterparties / total tx for destination.",
            "|cp| / total_tx",
        ),
    ]
    for name, desc, formula in rel_specs:
        defs.append(
            _f(
                name,
                "relationship",
                desc,
                formula,
                ("step", "amount", "nameOrig", "nameDest"),
                window="all_prior_steps (< t)",
            )
        )

    return defs


def resolve_feature_groups(registry: list[FeatureDefinition]) -> dict[str, dict[str, Any]]:
    """Map ablation groups A, B, C, D, E and no-balance/no-abs-time variants."""
    group_a_cats = {"transaction", "amount", "categorical"}
    group_b_cats = group_a_cats | {"temporal"}
    group_c_cats = group_b_cats | {"account", "rolling", "velocity", "behavioral"}
    group_d_cats = group_c_cats | {"relationship"}

    def _names(cats: set[str]) -> list[str]:
        return [d.name for d in registry if d.category in cats]

    d_names = _names(group_d_cats)
    no_balance = [
        d.name for d in registry if d.category in group_d_cats and not d.is_balance_derived
    ]
    no_abs_time = [
        d.name for d in registry if d.category in group_d_cats and not d.is_absolute_time
    ]

    return {
        "A_transaction_baseline": {
            "description": (
                "Eligible transaction amount, categorical type encoding, and pre-tx balances."
            ),
            "feature_count": len(_names(group_a_cats)),
            "features": _names(group_a_cats),
        },
        "B_transaction_and_temporal": {
            "description": "Group A plus simulated cyclical and elapsed temporal features.",
            "feature_count": len(_names(group_b_cats)),
            "features": _names(group_b_cats),
        },
        "C_behavioral_enhanced": {
            "description": (
                "Group B plus causal historical account, rolling, velocity, and deviation features."
            ),
            "feature_count": len(_names(group_c_cats)),
            "features": _names(group_c_cats),
        },
        "D_relationship_enhanced": {
            "description": "Group C plus causal counterparty relationship features.",
            "feature_count": len(d_names),
            "features": d_names,
        },
        "E_graph_enhanced_reserved": {
            "description": (
                "Reserved for Module 6 graph centrality, PageRank, community, and cycle features."
            ),
            "feature_count": 0,
            "features": [],
            "reserved": True,
        },
        "no_balance_ablation": {
            "description": (
                "Group D excluding pre-transaction balance columns and balance-ratio derivations."
            ),
            "feature_count": len(no_balance),
            "features": no_balance,
        },
        "no_absolute_time_ablation": {
            "description": (
                "Group D excluding absolute simulated_step, elapsed hours, and day index."
            ),
            "feature_count": len(no_abs_time),
            "features": no_abs_time,
        },
    }


def save_registry_json(registry: list[FeatureDefinition], output_path: str | Path) -> Path:
    """Persist machine-readable feature registry JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "v1",
        "feature_count": len(registry),
        "features": [asdict(item) for item in registry],
        "groups": resolve_feature_groups(registry),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
