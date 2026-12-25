"""Prepare the RETRA COD RTO modelling dataset (Phase 2).

Input : backend/audit/outputs/rto_cod_only.csv  (Phase 1 output, never modified)
Output: backend/ml/outputs/
        - rto_modelling_dataset.csv  all COD rows with metadata + target + features
        - rto_features.csv           model feature matrix only (no ids, dates, target)
        - rto_target.csv             order_id and is_rto (0/1, target kept separate)
        - preparation_summary.json   counts, rules, checks and proposed period stats

This script does NOT train a model. It only applies deterministic preparation rules
that need no information from the target and no learned parameters:

1. COD rows only (already filtered in Phase 1: MPD and MPC).
2. Column names are snake_case; categorical text is trimmed and normalised.
3. OrderType missing -> "Unknown".
4. OrderSource missing / empty / "-1" -> "unknown". Other rare source labels are
   kept as recorded; grouping rare levels MUST be fitted on training data only.
5. District first letter is capitalised (fixes "khulna ..." variants). Rare district
   grouping MUST be fitted on training data only.
6. Zero OrderValue rows are kept and get a `zero_order_value` indicator.
7. The single missing DeliveryCharge row is kept, gets a
   `delivery_charge_missing` indicator, and its value stays empty. It must be
   imputed inside each training fold (for example with the training-fold median),
   never with a statistic from the full dataset.
8. Yes/No flags become 0/1.
9. Identifiers (OrderId, UserId), timestamps and PaymentType are metadata only.
   They are NOT in the feature matrix.
10. `late_period_unverified` is a review flag for orders placed on or after
    2019-06-21, where the outcome may be immature. It is NOT a certified maturity
    label and is NOT a feature.

Run from the project root:
    python3 backend/ml/prepare_rto_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = BACKEND_DIR / "audit" / "outputs" / "rto_cod_only.csv"
DEFAULT_OUTPUT_DIR = BACKEND_DIR / "ml" / "outputs"

COD_PAYMENT_TYPES = ("MPD", "MPC")
LATE_PERIOD_START = pd.Timestamp("2019-06-21")

FEATURE_COLUMNS = [
    "order_value",
    "zero_order_value",
    "delivery_charge",
    "delivery_charge_missing",
    "order_type",
    "order_source",
    "district",
    "is_cart_order",
    "order_from_promotional_event",
]

NUMERIC_FEATURES = ["order_value", "delivery_charge"]
BINARY_FEATURES = ["zero_order_value", "delivery_charge_missing", "is_cart_order", "order_from_promotional_event"]
CATEGORICAL_FEATURES = ["order_type", "order_source", "district"]

# Metadata columns kept for traceability and chronological splitting only.
METADATA_COLUMNS = ["order_id", "user_id", "placed_at", "placed_date", "payment_type", "late_period_unverified"]

# Columns deliberately NOT in the modelling file (kept or dropped for the reasons shown).
EXCLUDED_COLUMNS = {
    "OrderId": "Identifier and time proxy (perfectly ordered with placed time). Kept only as order_id metadata.",
    "UserId": "Identifier. Raw values must not be features. Kept only as user_id metadata for time-aware checks.",
    "PaymentType": "Constant inside the COD subset (MPD/MPC). Kept as metadata only.",
    "OrderPlacedDay": "Used only to build placed_at / placed_date for splitting. Not a feature.",
    "OrderConfirmDayOverPhone": "Post-placement and unreliable chronology. Excluded completely.",
    "courierService": "100% missing in the COD subset. Excluded completely.",
    "isRTO": "Target. Converted to is_rto (Yes=1, No=0) and kept separate from features.",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def normalise_district(value: object) -> object:
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    return text[:1].upper() + text[1:] if text else "Unknown"


def normalise_order_type(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip().lower()
    if text in ("", "unknown", "nan", "-1"):
        return "Unknown"
    require(text in ("normal", "express"), f"Unexpected OrderType value: {value!r}")
    return text


def normalise_order_source(value: object) -> str:
    if pd.isna(value):
        return "unknown"
    text = str(value).strip().lower()
    if text in ("", "-1", "unknown", "nan"):
        return "unknown"
    # Rare but recorded values (for example "byphone", "others") stay as they are.
    # Rare-level grouping happens on training data only.
    return text


def yes_no_to_int(series: pd.Series, column: str) -> pd.Series:
    mapping = {"Yes": 1, "No": 0, "yes": 1, "no": 0, "YES": 1, "NO": 0}
    unknown = set(series.dropna().unique()) - set(mapping)
    require(not unknown, f"Unexpected values in {column}: {sorted(unknown)}")
    require(series.notna().all(), f"Missing values in {column}")
    return series.map(mapping).astype("int64")


def build_modelling_table(cod_raw: pd.DataFrame) -> pd.DataFrame:
    df = cod_raw.copy()

    required = [
        "OrderId", "UserId", "OrderValue", "PaymentType", "District", "OrderSource",
        "OrderType", "DeliveryCharge", "OrderPlacedDay", "OrderConfirmDayOverPhone",
        "IsCartOrder", "OrderFromPromotionalEvent", "courierService", "isRTO",
    ]
    missing_columns = [column for column in required if column not in df.columns]
    require(not missing_columns, f"Missing input columns: {missing_columns}")
    require(df["OrderId"].is_unique, "OrderId is not unique")
    require(
        set(df["PaymentType"].dropna().unique()) <= set(COD_PAYMENT_TYPES),
        "Input is not COD-only (MPD/MPC)",
    )

    for column in ["PaymentType", "District", "OrderSource", "OrderType", "IsCartOrder", "OrderFromPromotionalEvent"]:
        df[column] = df[column].astype("string").str.strip().replace("", pd.NA)

    placed_at = pd.to_datetime(df["OrderPlacedDay"], errors="coerce", format="%m/%d/%Y %H:%M")
    require(placed_at.notna().all(), "OrderPlacedDay contains unparsable dates")

    out = pd.DataFrame(index=df.index)
    out["order_id"] = df["OrderId"].astype("int64")
    out["user_id"] = df["UserId"].astype("int64")
    out["placed_at"] = placed_at
    out["placed_date"] = placed_at.dt.strftime("%Y-%m-%d")
    out["payment_type"] = df["PaymentType"].astype("string")
    out["is_rto"] = yes_no_to_int(df["isRTO"], "isRTO")

    # Features
    out["order_value"] = pd.to_numeric(df["OrderValue"], errors="raise").astype("int64")
    require((out["order_value"] >= 0).all(), "Negative OrderValue found")
    out["zero_order_value"] = (out["order_value"] == 0).astype("int64")

    out["delivery_charge"] = pd.to_numeric(df["DeliveryCharge"], errors="coerce")
    require(
        (out["delivery_charge"].dropna() >= 0).all(),
        "Negative DeliveryCharge found",
    )
    out["delivery_charge_missing"] = out["delivery_charge"].isna().astype("int64")

    out["order_type"] = df["OrderType"].map(normalise_order_type)
    out["order_source"] = df["OrderSource"].map(normalise_order_source)
    out["district"] = df["District"].map(normalise_district)
    out["is_cart_order"] = yes_no_to_int(df["IsCartOrder"], "IsCartOrder")
    out["order_from_promotional_event"] = yes_no_to_int(
        df["OrderFromPromotionalEvent"], "OrderFromPromotionalEvent"
    )

    out["late_period_unverified"] = (placed_at >= LATE_PERIOD_START).astype("int64")

    out = out.sort_values(["placed_at", "order_id"], kind="mergesort").reset_index(drop=True)

    # Hard checks: no IDs, no timestamps, no target in the feature list.
    require(not set(FEATURE_COLUMNS) & set(METADATA_COLUMNS), "Feature/metadata column overlap")
    require("is_rto" not in FEATURE_COLUMNS, "Target leaked into feature list")
    require(len(df) == len(out), "Row count changed during preparation")
    require(out["order_id"].is_unique, "OrderId is not unique after preparation")
    return out


def period_stats(df: pd.DataFrame) -> dict:
    periods = {
        "train_2019-06-01_to_2019-06-10": (df["placed_date"] >= "2019-06-01") & (df["placed_date"] <= "2019-06-10"),
        "validation_2019-06-11_to_2019-06-15": (df["placed_date"] >= "2019-06-11") & (df["placed_date"] <= "2019-06-15"),
        "test_2019-06-16_to_2019-06-20": (df["placed_date"] >= "2019-06-16") & (df["placed_date"] <= "2019-06-20"),
        "early_1_to_20_2019-06": df["placed_date"] <= "2019-06-20",
        "late_unverified_2019-06-21_to_2019-06-26": df["placed_date"] >= "2019-06-21",
    }
    result = {}
    for name, mask in periods.items():
        subset = df.loc[mask]
        result[name] = {
            "rows": int(len(subset)),
            "rto_yes": int(subset["is_rto"].sum()),
            "rto_no": int((subset["is_rto"] == 0).sum()),
            "rto_rate": float(subset["is_rto"].mean()) if len(subset) else None,
            "date_min": str(subset["placed_date"].min()),
            "date_max": str(subset["placed_date"].max()),
        }
    return result


def leakage_checks(df: pd.DataFrame) -> dict:
    early = df.loc[df["placed_date"] <= "2019-06-20"]
    late = df.loc[df["placed_date"] >= "2019-06-21"]
    train = df.loc[df["placed_date"] <= "2019-06-10"]
    validation = df.loc[(df["placed_date"] >= "2019-06-11") & (df["placed_date"] <= "2019-06-15")]
    test = df.loc[(df["placed_date"] >= "2019-06-16") & (df["placed_date"] <= "2019-06-20")]

    def overlap(left: pd.DataFrame, right: pd.DataFrame) -> dict:
        users_left = set(left["user_id"])
        users_right = set(right["user_id"])
        return {
            "left_users": len(users_left),
            "right_users": len(users_right),
            "shared_users": len(users_left & users_right),
            "right_rows_from_shared_users": int(right["user_id"].isin(users_left).sum()),
        }

    # Equal feature rows across groups are coincidences of common values (price, charge...)
    # or repeat orders; OrderId is unique, so no duplicate order exists across groups.
    feature_rows = df[FEATURE_COLUMNS].astype("string").fillna("<NA>").agg("|".join, axis=1)
    train_keys = set(feature_rows.loc[train.index])
    return {
        "feature_columns_in_model": list(FEATURE_COLUMNS),
        "identifier_columns_in_features": sorted(set(FEATURE_COLUMNS) & {"order_id", "user_id"}),
        "timestamp_columns_in_features": sorted(set(FEATURE_COLUMNS) & {"placed_at", "placed_date"}),
        "target_in_features": "is_rto" in FEATURE_COLUMNS,
        "duplicate_feature_rows_within_prepared_data": int(feature_rows.duplicated().sum()),
        "duplicate_feature_rows_train_vs_test": int(
            pd.Series(feature_rows.loc[test.index]).isin(train_keys).sum()
        ),
        "exact_duplicate_order_ids": int(df["order_id"].duplicated().sum()),
        "user_overlap_train_vs_validation": overlap(train, validation),
        "user_overlap_train_vs_test": overlap(train, test),
        "user_overlap_validation_vs_test": overlap(validation, test),
        "user_overlap_early_vs_late_unverified": overlap(early, late),
        "confirmation_timestamp_column_present": any(
            "confirm" in column.lower() for column in df.columns
        ),
    }


def write_outputs(input_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    input_before = sha256(input_path)

    raw = pd.read_csv(input_path, low_memory=False)
    df = build_modelling_table(raw)

    dataset_columns = METADATA_COLUMNS + ["is_rto"] + FEATURE_COLUMNS
    dataset = df[dataset_columns]
    features = df[FEATURE_COLUMNS]
    target = df[["order_id", "is_rto"]]

    dataset.to_csv(output_dir / "rto_modelling_dataset.csv", index=False)
    features.to_csv(output_dir / "rto_features.csv", index=False)
    target.to_csv(output_dir / "rto_target.csv", index=False)

    input_after = sha256(input_path)
    require(input_before == input_after, "Phase 1 input file changed during preparation")

    summary = {
        "input_file": str(input_path),
        "input_sha256": input_before,
        "phase1_input_unchanged": input_before == input_after,
        "outputs": ["rto_modelling_dataset.csv", "rto_features.csv", "rto_target.csv"],
        "rows_input": int(len(raw)),
        "rows_prepared": int(len(df)),
        "rows_dropped": int(len(raw) - len(df)),
        "columns_dataset": dataset_columns,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_columns": EXCLUDED_COLUMNS,
        "target": {
            "is_rto_yes": int((df["is_rto"] == 1).sum()),
            "is_rto_no": int((df["is_rto"] == 0).sum()),
            "rto_rate": float(df["is_rto"].mean()),
        },
        "preparation_rules": {
            "coding_scope": "MPD and MPC only (already ensured by Phase 1 input)",
            "order_type_missing": 'Replaced with "Unknown"',
            "order_source_missing_or_minus_one": 'Replaced with "unknown"',
            "order_source_rare_values": "Kept as recorded; rare-level grouping must be fitted on training data only",
            "district_case": "First letter capitalised; rare-district grouping must be fitted on training data only",
            "delivery_charge_missing": "Left empty with delivery_charge_missing=1; impute inside training folds only",
            "zero_order_value": "Rows kept; zero_order_value=1 indicator added",
            "flags": "IsCartOrder and OrderFromPromotionalEvent mapped Yes->1, No->0",
            "late_period_unverified": "1 for placed_date >= 2019-06-21; review flag only, not a feature, not a certified maturity label",
        },
        "models_trained": False,
        "feature_missing_after_preparation": {
            column: int(features[column].isna().sum())
            for column in FEATURE_COLUMNS
            if features[column].isna().any()
        },
        "categorical_levels": {
            column: {str(k): int(v) for k, v in features[column].value_counts(dropna=False).items()}
            for column in CATEGORICAL_FEATURES
        },
        "placed_range": [str(df["placed_at"].min()), str(df["placed_at"].max())],
        "proposed_periods": period_stats(df),
        "leakage_checks": leakage_checks(df),
        "prepared_at": "2026-12-25",
        "notes": [
            "No rows were removed, imputed, resampled or relabelled.",
            "Outcome maturity cannot be established from the source file, notebook or public README.",
            "No model was trained in this phase.",
        ],
    }
    (output_dir / "preparation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = write_outputs(args.input, args.out_dir)
    print(f"Input rows: {summary['rows_input']}, prepared rows: {summary['rows_prepared']}, dropped: {summary['rows_dropped']}")
    print(f"Target: {summary['target']}")
    print(f"Features ({len(summary['feature_columns'])}): {summary['feature_columns']}")
    for name, stats in summary["proposed_periods"].items():
        print(f"  {name}: {stats['rows']} rows, {stats['rto_yes']} RTO ({stats['rto_rate']:.4f})")
    print(f"Outputs written to: {args.out_dir}")


if __name__ == "__main__":
    main()
