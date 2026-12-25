"""Phase 1 audit for the RETRA COD Return-to-Origin dataset.

This script inspects ``RTOdata.csv`` and writes:
- ``outputs/rto_cod_only.csv``: COD-only rows with trimmed column names and
  trimmed text values. No rows are dropped inside the COD subset, no values are
  imputed, and no numeric values are changed.
- ``outputs/audit_summary.json``: every number quoted in the audit report.

It does NOT train a model and does NOT modify the existing backend model or API.

Run from the project root:
    python3 backend/audit/rto_data_audit.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COD_PAYMENT_TYPES = ("MPD", "MPC")
DEFAULT_INPUT = Path(__file__).resolve().parents[2] / "files" / "RTOdata.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def load_raw(path: Path) -> pd.DataFrame:
    """Read the CSV without changing values. Keep raw headers for the report."""
    return pd.read_csv(path, low_memory=False)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace around headers and text cells, and turn '' into NA.

    This is the only transformation applied. In particular ``isRTO`` stays as
    ``Yes`` / ``No`` (it is NOT mapped to 0/1 in the CSV).
    """
    out = df.copy()
    out.columns = [str(column).strip() for column in out.columns]
    for column in out.columns:
        if out[column].dtype == "str" or out[column].dtype == object:
            out[column] = out[column].astype("string").str.strip().replace("", pd.NA)
    return out


def target_series(df: pd.DataFrame) -> pd.Series:
    """Map isRTO to 0/1 for calculations only."""
    mapping = {"No": 0, "Yes": 1}
    target = df["isRTO"].map(mapping)
    if target.isna().any():
        bad = df.loc[target.isna(), "isRTO"].value_counts(dropna=False).to_dict()
        raise ValueError(f"Unexpected isRTO values: {bad}")
    return target.astype("int64")


def basic_profile(raw: pd.DataFrame, df: pd.DataFrame) -> dict:
    return {
        "shape": list(df.shape),
        "raw_columns": [str(column) for column in raw.columns],
        "columns": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing": {column: int(count) for column, count in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_order_ids": int(df["OrderId"].duplicated().sum()),
        "unique_order_ids": int(df["OrderId"].nunique()),
        "unique_users": int(df["UserId"].nunique()),
        "order_id_sorted_descending": bool(df["OrderId"].is_monotonic_decreasing),
    }


def target_profile(df: pd.DataFrame) -> dict:
    target = target_series(df)
    cod_mask = df["PaymentType"].isin(COD_PAYMENT_TYPES)
    cod = df[cod_mask]
    cod_target = target[cod_mask]
    return {
        "raw_isRTO_values": {str(k): int(v) for k, v in df["isRTO"].value_counts(dropna=False).items()},
        "overall": {
            "rows": int(len(df)),
            "rto_yes": int(target.sum()),
            "rto_rate": float(target.mean()),
        },
        "payment_type_counts": {str(k): int(v) for k, v in df["PaymentType"].value_counts(dropna=False).items()},
        "payment_type_rto": {
            str(k): {"n": int(g.size), "rto": float(target[g.index].mean())}
            for k, g in df.groupby("PaymentType", dropna=False)
        },
        "cod_rows": int(cod_mask.sum()),
        "cod_share_of_rows": float(cod_mask.mean()),
        "cod_rto_yes": int(cod_target.sum()),
        "cod_rto_rate": float(cod_target.mean()),
        "cod_by_payment_type": {
            str(k): {"n": int(g.size), "rto": float(target[g.index].mean())}
            for k, g in cod.groupby("PaymentType")
        },
        "excluded_non_cod_rows": int((~cod_mask).sum()),
        "excluded_non_cod_rto_rate": float(target[~cod_mask].mean()),
        "e_cod_rows": int((df["PaymentType"] == "E-COD").sum()),
        "e_cod_rto_yes": int(target[df["PaymentType"] == "E-COD"].sum()),
    }


def cod_quality_profile(df: pd.DataFrame) -> dict:
    cod = df[df["PaymentType"].isin(COD_PAYMENT_TYPES)].copy()
    target = target_series(cod)
    value_counts = lambda series: {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}

    order_value = cod["OrderValue"]
    delivery_charge = cod["DeliveryCharge"]
    zeros = cod[order_value == 0]

    return {
        "rows": int(len(cod)),
        "fully_missing_columns": [c for c in cod.columns if cod[c].isna().all()],
        "missing_counts": {c: int(n) for c, n in cod.isna().sum().items() if n > 0},
        "order_type_missing": {
            "rows": int(cod["OrderType"].isna().sum()),
            "rto_rate": float(target[cod["OrderType"].isna()].mean()),
        },
        "categorical_values": {
            c: value_counts(cod[c])
            for c in [
                "PaymentType",
                "District",
                "OrderSource",
                "OrderType",
                "IsCartOrder",
                "OrderFromPromotionalEvent",
                "courierService",
            ]
        },
        "district_count": int(cod["District"].nunique()),
        "district_lowercase_variants": sorted(
            {d for d in cod["District"].dropna().unique() if any(w[:1].islower() for w in d.split())}
        ),
        "order_value": {
            "describe": {k: float(v) for k, v in order_value.describe().items()},
            "quantiles": {str(q): float(order_value.quantile(q)) for q in [0, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 1]},
            "zero_rows": int((order_value == 0).sum()),
            "negative_rows": int((order_value < 0).sum()),
            "zero_rto_rate": float(target[order_value == 0].mean()),
            "positive_rto_rate": float(target[order_value > 0].mean()),
            "zero_rows_profile": {
                "is_cart_yes": int((zeros["IsCartOrder"] == "Yes").sum()),
                "promo_yes": int((zeros["OrderFromPromotionalEvent"] == "Yes").sum()),
                "delivery_charge_zero": int((zeros["DeliveryCharge"] == 0).sum()),
            },
            "top_values": {str(k): int(v) for k, v in order_value.value_counts().head(10).items()},
        },
        "delivery_charge": {
            "missing_rows": int(delivery_charge.isna().sum()),
            "zero_rows": int((delivery_charge == 0).sum()),
            "negative_rows": int((delivery_charge < 0).sum()),
            "max": float(delivery_charge.max()),
            "zero_rto_rate": float(target[delivery_charge == 0].mean()),
            "positive_rto_rate": float(target[delivery_charge > 0].mean()),
            "top_values": {str(k): int(v) for k, v in delivery_charge.value_counts(dropna=False).head(10).items()},
        },
        "duplicate_rows_ignoring_order_id": int(cod.drop(columns=["OrderId"]).duplicated().sum()),
        "duplicate_user_placed_value": int(cod.duplicated(subset=["UserId", "OrderPlacedDay", "OrderValue"]).sum()),
    }


def timestamp_profile(df: pd.DataFrame) -> dict:
    cod = df[df["PaymentType"].isin(COD_PAYMENT_TYPES)].copy()
    target = target_series(cod)
    placed = pd.to_datetime(cod["OrderPlacedDay"], errors="coerce", format="mixed")
    confirm = pd.to_datetime(cod["OrderConfirmDayOverPhone"], errors="coerce", format="mixed")
    diff_hours = (confirm - placed).dt.total_seconds() / 3600.0

    def describe(series: pd.Series) -> dict:
        return {str(q): float(series.quantile(q)) for q in [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]}

    bins = pd.cut(
        diff_hours,
        [-np.inf, 0, 1, 6, 24, 48, 72, np.inf],
        labels=["<=0h", "0-1h", "1-6h", "6-24h", "24-48h", "48-72h", ">72h"],
    )
    bin_table = (
        pd.DataFrame({"bin": bins, "target": target.values})
        .groupby("bin", observed=True)
        .agg(rows=("target", "size"), rto_rate=("target", "mean"))
    )

    exactly_minus_6h = ((diff_hours > -6.05) & (diff_hours < -6.0)).groupby(placed.dt.day).sum()

    return {
        "parse_failures": {
            "OrderPlacedDay": int((cod["OrderPlacedDay"].notna() & placed.isna()).sum()),
            "OrderConfirmDayOverPhone": int((cod["OrderConfirmDayOverPhone"].notna() & confirm.isna()).sum()),
        },
        "placed_range": [str(placed.min()), str(placed.max())],
        "confirm_range": [str(confirm.min()), str(confirm.max())],
        "diff_hours_quantiles": describe(diff_hours),
        "negative_rows": int((diff_hours < 0).sum()),
        "negative_share": float((diff_hours < 0).mean()),
        "negative_rto_rate": float(target[diff_hours < 0].mean()),
        "zero_rows": int((diff_hours == 0).sum()),
        "over_24h_rows": int((diff_hours > 24).sum()),
        "over_72h_rows": int((diff_hours > 72).sum()),
        "min_diff_hours": float(diff_hours.min()),
        "max_diff_hours": float(diff_hours.max()),
        "same_calendar_day_rows": int((placed.dt.date == confirm.dt.date).sum()),
        "confirm_later_day_rows": int((confirm.dt.date > placed.dt.date).sum()),
        "confirm_earlier_day_rows": int((confirm.dt.date < placed.dt.date).sum()),
        "clump_minus_6h_rows": int(((-6.05 < diff_hours) & (diff_hours < -6.0)).sum()),
        "clump_first_day": int(exactly_minus_6h[exactly_minus_6h > 0].index.min())
        if (exactly_minus_6h > 0).any()
        else None,
        "shifted_by_361_min_negative_rows": int(((diff_hours * 60 + 361) < 0).sum()),
        "diff_by_bin": {
            str(index): {"rows": int(row["rows"]), "rto_rate": float(row["rto_rate"])}
            for index, row in bin_table.iterrows()
        },
        "example_negative_rows": cod.loc[
            (diff_hours < 0).values, ["OrderId", "OrderPlacedDay", "OrderConfirmDayOverPhone", "isRTO"]
        ]
        .assign(diff_hours=diff_hours[diff_hours < 0].round(3).values)
        .sort_values("diff_hours")
        .head(5)
        .to_dict(orient="records"),
        "example_large_positive_rows": cod.loc[
            (diff_hours > 72).values, ["OrderId", "OrderPlacedDay", "OrderConfirmDayOverPhone", "isRTO"]
        ]
        .assign(diff_hours=diff_hours[diff_hours > 72].round(3).values)
        .sort_values("diff_hours", ascending=False)
        .head(5)
        .to_dict(orient="records"),
    }


def temporal_profile(df: pd.DataFrame) -> dict:
    cod = df[df["PaymentType"].isin(COD_PAYMENT_TYPES)].copy()
    target = target_series(cod)
    placed = pd.to_datetime(cod["OrderPlacedDay"], format="mixed")
    daily = (
        pd.DataFrame({"date": placed.dt.date, "target": target.values})
        .groupby("date")
        .agg(rows=("target", "size"), rto_rate=("target", "mean"))
    )
    chronological = cod.assign(placed=placed, target=target).sort_values("placed")
    split = int(len(chronological) * 0.8)
    periods = {
        "Jun 1-10": (placed < "2019-06-11"),
        "Jun 11-20": (placed >= "2019-06-11") & (placed < "2019-06-21"),
        "Jun 21-26": placed >= "2019-06-21",
    }
    return {
        "range": [str(placed.min()), str(placed.max())],
        "days_covered": int(placed.dt.date.nunique()),
        "rows_per_day": {str(day): int(row["rows"]) for day, row in daily.iterrows()},
        "rto_rate_per_day": {str(day): float(row["rto_rate"]) for day, row in daily.iterrows()},
        "periods": {
            name: {"rows": int(mask.sum()), "rto_rate": float(target[mask].mean())}
            for name, mask in periods.items()
        },
        "chronological_80_20": {
            "train_rows": split,
            "train_rto_rate": float(chronological["target"].iloc[:split].mean()),
            "test_rows": int(len(chronological) - split),
            "test_rto_rate": float(chronological["target"].iloc[split:].mean()),
        },
        "placed_weekday_rto": {
            str(k): {"rows": int(len(g)), "rto_rate": float(target[g.index].mean())}
            for k, g in cod.assign(weekday=placed.dt.day_name()).groupby("weekday")
        },
    }


def feature_profile(df: pd.DataFrame) -> dict:
    cod = df[df["PaymentType"].isin(COD_PAYMENT_TYPES)].copy()
    target = target_series(cod)

    def rate_table(column: str) -> dict:
        grouped = (
            pd.DataFrame({"value": cod[column], "target": target.values})
            .groupby("value", dropna=False)
            .agg(rows=("target", "size"), rto_rate=("target", "mean"))
            .sort_values("rows", ascending=False)
        )
        return {
            str(index)
            if not pd.isna(index)
            else "MISSING": {"rows": int(row["rows"]), "rto_rate": float(row["rto_rate"])}
            for index, row in grouped.iterrows()
        }

    order_value_bins = pd.cut(
        cod["OrderValue"],
        [-1, 0, 100, 200, 300, 500, 1000, 2000, np.inf],
        labels=["0", "1-100", "101-200", "201-300", "301-500", "501-1000", "1001-2000", ">2000"],
    )
    charge_bins = pd.cut(
        cod["DeliveryCharge"],
        [-1, 0, 25, 35, 55, 75, 100, np.inf],
        labels=["0", "1-25", "25-35", "35-55", "55-75", "75-100", ">100"],
    )

    def bin_table(bins: pd.Series) -> dict:
        grouped = (
            pd.DataFrame({"bin": bins, "target": target.values})
            .groupby("bin", observed=True)
            .agg(rows=("target", "size"), rto_rate=("target", "mean"))
        )
        return {
            str(index): {"rows": int(row["rows"]), "rto_rate": float(row["rto_rate"])}
            for index, row in grouped.iterrows()
        }

    user_counts = cod["UserId"].value_counts()
    multi_users = user_counts[user_counts > 1].index
    multi = cod[cod["UserId"].isin(multi_users)]
    per_user = target[multi.index].groupby(cod.loc[multi.index, "UserId"]).mean()
    all_frame = df
    all_placed = pd.to_datetime(all_frame["OrderPlacedDay"], format="mixed")
    placed = pd.to_datetime(cod["OrderPlacedDay"], format="mixed")

    return {
        "categorical_rto": {
            column: rate_table(column)
            for column in [
                "District",
                "OrderSource",
                "OrderType",
                "IsCartOrder",
                "OrderFromPromotionalEvent",
            ]
        },
        "order_value_bins": bin_table(order_value_bins),
        "delivery_charge_bins": bin_table(charge_bins),
        "repeat_customers": {
            "cod_unique_users": int(cod["UserId"].nunique()),
            "users_with_one_order": int((user_counts == 1).sum()),
            "users_with_2_to_4_orders": int(((user_counts >= 2) & (user_counts <= 4)).sum()),
            "users_with_5_plus_orders": int((user_counts >= 5).sum()),
            "max_orders_per_user": int(user_counts.max()),
            "rows_from_repeat_users": int(cod["UserId"].isin(multi_users).sum()),
            "share_rows_from_repeat_users": float(cod["UserId"].isin(multi_users).mean()),
            "multi_order_users": int(len(multi_users)),
            "users_with_mixed_targets": int(((per_user > 0) & (per_user < 1)).sum()),
            "users_with_only_rto": int((per_user == 1).sum()),
            "users_with_no_rto": int((per_user == 0).sum()),
        },
        "leakage_checks": {
            "order_id_vs_placed_time_spearman": float(
                pd.Series(df["OrderId"]).corr(all_placed.astype("int64"), method="spearman")
            ),
            "order_id_sorted_descending": bool(df["OrderId"].is_monotonic_decreasing),
            "order_id_vs_order_value_pearson": float(cod["OrderId"].corr(cod["OrderValue"])),
            "placed_time_min": str(all_placed.min()),
            "placed_time_max": str(all_placed.max()),
        },
    }


def write_outputs(input_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(input_path)
    df = clean_columns(raw)
    cod = df[df["PaymentType"].isin(COD_PAYMENT_TYPES)].copy()
    for column in ["OrderValue", "DeliveryCharge", "OrderId", "UserId"]:
        if str(cod[column].dtype) not in ("int64", "float64"):
            cod[column] = pd.to_numeric(cod[column], errors="coerce")

    cod.to_csv(output_dir / "rto_cod_only.csv", index=False)

    summary = {
        "source_file": input_path.name,
        "coding_rule": "Rows kept where PaymentType is MPD or MPC (COD). isRTO stays Yes/No in CSV; mapped Yes=1, No=0 for calculations.",
        "basic_profile": basic_profile(raw, df),
        "target_profile": target_profile(df),
        "cod_quality": cod_quality_profile(df),
        "timestamps": timestamp_profile(df),
        "temporal": temporal_profile(df),
        "features": feature_profile(df),
    }
    (output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = write_outputs(args.input, args.out_dir)
    basic = summary["basic_profile"]
    target = summary["target_profile"]
    print(f"Rows: {basic['shape'][0]}, columns: {basic['shape'][1]}")
    print(f"COD rows (MPD/MPC): {target['cod_rows']} ({target['cod_share_of_rows']:.1%})")
    print(f"COD RTO rate: {target['cod_rto_rate']:.4f} ({target['cod_rto_yes']} Yes)")
    print(f"Missing values (COD): {summary['cod_quality']['missing_counts']}")
    print(f"OrderValue<=0 (COD): {summary['cod_quality']['order_value']['zero_rows']}")
    print(f"Confirm time before placed (COD): {summary['timestamps']['negative_rows']} rows")
    print(f"Outputs written to: {args.out_dir}")


if __name__ == "__main__":
    main()
