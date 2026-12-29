"""Canonical PaySim dataset schema, data dictionary, and feature eligibility manifest."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

PAYSIM_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)

PAYSIM_TRANSACTION_TYPES: tuple[str, ...] = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
)

PAYSIM_CSV_DTYPES: dict[str, str] = {
    "step": "int32",
    "type": "string",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}

PAYSIM_NUMERIC_COLUMNS: tuple[str, ...] = (
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)

# Strictly pre-authorization columns safe for downstream tabular feature construction.
# Account IDs are preserved for historical aggregation and graph edges only.
MODEL_ELIGIBLE_BASE_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
)

ENTITY_IDENTIFIER_COLUMNS: tuple[str, ...] = ("nameOrig", "nameDest")

EXCLUDED_COLUMNS_MANIFEST: dict[str, dict[str, str]] = {
    "isFraud": {
        "category": "target_variable",
        "reason": "Ground-truth target variable; never allowed as a model input feature.",
    },
    "isFlaggedFraud": {
        "category": "legacy_flag_leakage",
        "reason": (
            "Legacy simulator rule flag (>200,000 TRANSFER); creates shortcut learning "
            "and policy leakage if passed as a predictive input."
        ),
    },
    "newbalanceOrig": {
        "category": "post_transaction_leakage",
        "reason": (
            "Originator balance AFTER transaction completes; unavailable before transaction "
            "authorization and exposes simulator zeroing artifacts."
        ),
    },
    "newbalanceDest": {
        "category": "post_transaction_leakage",
        "reason": (
            "Destination balance AFTER transaction completes; unavailable before transaction "
            "authorization."
        ),
    },
    "nameOrig": {
        "category": "entity_identifier",
        "reason": (
            "Raw account identifier preserved for historical point-in-time aggregations "
            "and graph edges; must not be encoded directly as an ordinary numeric/one-hot feature."
        ),
    },
    "nameDest": {
        "category": "entity_identifier",
        "reason": (
            "Raw counterparty identifier preserved for historical point-in-time aggregations "
            "and graph edges; must not be encoded directly as an ordinary numeric/one-hot feature."
        ),
    },
}


@dataclass(frozen=True, slots=True)
class DataDictionaryEntry:
    """Structured schema documentation for a PaySim dataset column."""

    column_name: str
    data_type: str
    business_meaning: str
    example_values: str
    missing_value_behavior: str
    available_before_authorization: bool
    model_training_suitability: str
    leakage_risk: str


DATA_DICTIONARY: tuple[DataDictionaryEntry, ...] = (
    DataDictionaryEntry(
        column_name="step",
        data_type="int32",
        business_meaning="Simulated time unit (~1 hour of simulation time, 1..743).",
        example_values="1, 24, 350, 743",
        missing_value_behavior="Required non-null positive integer; cannot be inferred if missing.",
        available_before_authorization=True,
        model_training_suitability=(
            "Eligible for temporal ordering, chronological splitting, and window features."
        ),
        leakage_risk=(
            "Low if splits are strictly chronological; high if randomly shuffled across time."
        ),
    ),
    DataDictionaryEntry(
        column_name="type",
        data_type="string / categorical",
        business_meaning=(
            "Transaction channel: CASH_IN, CASH_OUT, DEBIT, PAYMENT, or TRANSFER."
        ),
        example_values="PAYMENT, TRANSFER, CASH_OUT",
        missing_value_behavior="Required non-null category from the 5 approved PaySim types.",
        available_before_authorization=True,
        model_training_suitability="Eligible after training-only encoding (one-hot/categorical).",
        leakage_risk="None when encoder is fitted on training partition only.",
    ),
    DataDictionaryEntry(
        column_name="amount",
        data_type="float64",
        business_meaning="Transaction monetary amount in simulated currency units.",
        example_values="181.00, 9839.64, 186100.00",
        missing_value_behavior="Required non-null, finite, non-negative float.",
        available_before_authorization=True,
        model_training_suitability=(
            "Eligible primary numeric feature and basis for log/rolling aggregations."
        ),
        leakage_risk=(
            "None at tx level; historical aggregations must exclude current/future steps."
        ),
    ),
    DataDictionaryEntry(
        column_name="nameOrig",
        data_type="string",
        business_meaning="Originating account ID ('C...' customer or 'M...' merchant).",
        example_values="C1231006815, C1666544295",
        missing_value_behavior="Required non-empty identifier.",
        available_before_authorization=True,
        model_training_suitability=(
            "Identifier only; use for point-in-time behavioral/graph grouping, NOT raw features."
        ),
        leakage_risk="High overfitting/memorization risk if one-hot or target-encoded naively.",
    ),
    DataDictionaryEntry(
        column_name="oldbalanceOrg",
        data_type="float64",
        business_meaning="Originator balance immediately prior to the transaction.",
        example_values="170136.00, 0.00",
        missing_value_behavior=(
            "Required finite non-negative float; 0.0 can reflect zero or unrecorded balance."
        ),
        available_before_authorization=True,
        model_training_suitability=(
            "Eligible pre-transaction balance feature (with zero-balance caveats)."
        ),
        leakage_risk="Low when used as pre-tx state; watch simulator zeroing correlations.",
    ),
    DataDictionaryEntry(
        column_name="newbalanceOrig",
        data_type="float64",
        business_meaning="Originator balance AFTER transaction settlement.",
        example_values="160296.36, 0.00",
        missing_value_behavior="Required finite float in raw schema.",
        available_before_authorization=False,
        model_training_suitability=(
            "EXCLUDED from pre-authorization models; preserved for retrospective EDA only."
        ),
        leakage_risk=(
            "CRITICAL: post-transaction outcome directly leaks settlement/fraud drain behavior."
        ),
    ),
    DataDictionaryEntry(
        column_name="nameDest",
        data_type="string",
        business_meaning="Recipient account ID ('C...' customer or 'M...' merchant).",
        example_values="M1979787155, C38997010",
        missing_value_behavior="Required non-empty identifier.",
        available_before_authorization=True,
        model_training_suitability=(
            "Identifier/prefix ('M' vs 'C') only; use for graph edges & causal history."
        ),
        leakage_risk="High memorization/leakage risk if encoded directly.",
    ),
    DataDictionaryEntry(
        column_name="oldbalanceDest",
        data_type="float64",
        business_meaning=(
            "Recipient balance before transaction (often 0.0 for 'M...' merchant accounts)."
        ),
        example_values="0.00, 21182.00",
        missing_value_behavior=(
            "Required finite non-negative float; 0.0 on 'M*' reflects unrecorded balances."
        ),
        available_before_authorization=True,
        model_training_suitability="Eligible with caution due to unrecorded merchant balances.",
        leakage_risk="Low as pre-tx value, though merchant prefix must be considered.",
    ),
    DataDictionaryEntry(
        column_name="newbalanceDest",
        data_type="float64",
        business_meaning="Recipient balance AFTER transaction settlement.",
        example_values="0.00, 40392.41",
        missing_value_behavior="Required finite float; unrecorded (0.0) for merchant destinations.",
        available_before_authorization=False,
        model_training_suitability=(
            "EXCLUDED from pre-authorization models; preserved for retrospective EDA only."
        ),
        leakage_risk="CRITICAL: post-transaction state unavailable prior to authorization.",
    ),
    DataDictionaryEntry(
        column_name="isFraud",
        data_type="int8",
        business_meaning=(
            "Target label indicating simulated fraudulent behavior (1) vs genuine (0)."
        ),
        example_values="0, 1",
        missing_value_behavior="Required binary integer (0 or 1).",
        available_before_authorization=False,
        model_training_suitability="TARGET VARIABLE ONLY.",
        leakage_risk=(
            "TOTAL LEAKAGE if included in features or unavailable label aggregates."
        ),
    ),
    DataDictionaryEntry(
        column_name="isFlaggedFraud",
        data_type="int8",
        business_meaning="Simulator legacy rule flag (attempts to mark TRANSFER > 200,000).",
        example_values="0, 1",
        missing_value_behavior="Required binary integer (0 or 1).",
        available_before_authorization=False,
        model_training_suitability=(
            "EXCLUDED from model inputs; kept for baseline/EDA comparison only."
        ),
        leakage_risk="HIGH: legacy simulator policy flag causes shortcut learning.",
    ),
)


def load_data_config(config_path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    """Load Module 2 YAML dataset configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid configuration structure in {path}")
    return data


def get_feature_manifest() -> dict[str, Any]:
    """Return machine-readable model-eligible vs excluded column manifest."""
    return {
        "target_column": "isFraud",
        "entity_identifier_columns": list(ENTITY_IDENTIFIER_COLUMNS),
        "model_eligible_base_columns": list(MODEL_ELIGIBLE_BASE_COLUMNS),
        "excluded_columns": EXCLUDED_COLUMNS_MANIFEST,
        "data_dictionary": [asdict(entry) for entry in DATA_DICTIONARY],
    }
