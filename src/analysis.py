"""End-to-end data download, cleaning, EDA, visualization, and reporting pipeline
for the IBM Telco Customer Churn dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
KAGGLE_SOURCE_URL = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]

EXPECTED_CONTRACT_TYPES = ["Month-to-month", "One year", "Two year"]
EXPECTED_PAYMENT_METHODS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0–12 months", "13–24 months", "25–48 months", "49–72 months"]

MONTHLY_CHARGE_BINS = [0.0, 35.0, 55.0, 75.0, 95.0, float("inf")]
MONTHLY_CHARGE_LABELS = [
    "Under $35",
    "$35–$55",
    "$55–$75",
    "$75–$95",
    "$95 and above",
]

CHART_FILENAMES = {
    "contract": "churn_by_contract_type.png",
    "tenure": "churn_by_tenure_group.png",
    "payment_method": "churn_by_payment_method.png",
    "monthly_charges": "monthly_charges_vs_churn.png",
}

CSV_FILENAMES = {
    "contract": "contract_churn.csv",
    "tenure": "tenure_churn.csv",
    "payment_method": "payment_method_churn.csv",
    "monthly_charges": "monthly_charges_churn.csv",
}

PALETTE = {
    "high_risk": "#C0392B",
    "mid_risk": "#E67E22",
    "low_risk": "#2E86AB",
    "retained": "#2E86AB",
    "churned": "#C0392B",
    "reference": "#34495E",
}


def download_dataset(
    output_path: Path = RAW_DATA_PATH,
    url: str = DATASET_URL,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download the raw IBM Telco Customer Churn CSV programmatically.

    Raises an exception if the download fails instead of fabricating or replacing data.
    """
    output_path = Path(output_path)
    if output_path.exists() and output_path.stat().st_size > 0 and not force:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()

    if not response.content or b"customerID" not in response.content[:512]:
        raise ValueError(f"Downloaded content from {url} does not look like the expected Telco CSV.")

    output_path.write_bytes(response.content)
    return output_path


def load_raw_data(csv_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the preserved raw CSV file without mutating it on disk."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. Run download_dataset() first."
        )
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Raw dataset at {csv_path} is empty.")
    return df


def _validate_categorical_values(
    series: pd.Series, expected_values: list[str], column_name: str
) -> None:
    """Ensure a column contains no nulls and no unexpected categories."""
    if series.isna().any():
        raise ValueError(f"Column '{column_name}' contains unexpected missing values.")
    observed = set(series.unique().tolist())
    unexpected = observed - set(expected_values)
    if unexpected:
        raise ValueError(
            f"Column '{column_name}' contains unexpected values: {sorted(unexpected)}"
        )


def inspect_and_clean_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect, validate, and clean the raw Telco Customer Churn dataframe.

    Cleaning policy:
    - Never silently drop records.
    - Convert TotalCharges using errors='coerce' and investigate blank entries.
    - Verify customerID uniqueness, Churn domain, Contract/PaymentMethod categories,
      and numeric validity of tenure and MonthlyCharges.
    - Derive TenureGroup and MonthlyChargesBand covering 100% of records.
    """
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in raw_df.columns]
    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")

    df = raw_df.copy()

    # Strip surrounding whitespace on string columns while preserving original values for audit
    raw_nulls = {col: int(df[col].isna().sum()) for col in df.columns}
    whitespace_only_counts: dict[str, int] = {}
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            ws_count = int(df[col].astype(str).str.strip().eq("").sum())
            if ws_count > 0:
                whitespace_only_counts[col] = ws_count

    duplicate_rows = int(df.duplicated().sum())
    duplicate_customer_ids = int(df["customerID"].duplicated().sum())
    if duplicate_customer_ids > 0:
        raise ValueError(f"Found {duplicate_customer_ids} duplicate customerID records.")

    # Validate target and key categorical fields
    _validate_categorical_values(df["Churn"], ["Yes", "No"], "Churn")
    _validate_categorical_values(df["Contract"], EXPECTED_CONTRACT_TYPES, "Contract")
    _validate_categorical_values(
        df["PaymentMethod"], EXPECTED_PAYMENT_METHODS, "PaymentMethod"
    )
    _validate_categorical_values(df["SeniorCitizen"].astype(str), ["0", "1"], "SeniorCitizen")

    # Validate numeric fields: tenure and MonthlyCharges
    df["tenure"] = pd.to_numeric(df["tenure"], errors="raise")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise")

    if df["tenure"].isna().any() or (df["tenure"] < 0).any():
        raise ValueError("Column 'tenure' contains missing or negative values.")
    if df["MonthlyCharges"].isna().any() or (df["MonthlyCharges"] < 0).any():
        raise ValueError("Column 'MonthlyCharges' contains missing or negative values.")

    # Convert TotalCharges with errors='coerce' and investigate blanks
    raw_total_charges_str = df["TotalCharges"].astype(str)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_tc_mask = df["TotalCharges"].isna()
    blank_tc_df = df.loc[blank_tc_mask]

    blank_tc_investigation = {
        "count": int(blank_tc_mask.sum()),
        "all_have_zero_tenure": bool((blank_tc_df["tenure"] == 0).all()),
        "total_zero_tenure_records": int((df["tenure"] == 0).sum()),
        "churn_breakdown": {
            str(k): int(v) for k, v in blank_tc_df["Churn"].value_counts().to_dict().items()
        },
        "contract_breakdown": {
            str(k): int(v) for k, v in blank_tc_df["Contract"].value_counts().to_dict().items()
        },
        "raw_string_values": sorted(raw_total_charges_str.loc[blank_tc_mask].unique().tolist()),
        "decision": (
            "Retain all 7,043 records. The 11 coerced NaN values in TotalCharges correspond "
            "exactly to the 11 new customers with tenure == 0 who have not yet completed a "
            "first billing cycle (all 11 have valid MonthlyCharges and Churn == 'No'). "
            "Because none of the core churn comparisons drop rows on TotalCharges, keeping "
            "all records prevents silent removal of valid customers."
        ),
    }

    # Check if any tenure value exceeds our maximum bin (72)
    max_tenure = int(df["tenure"].max())
    if max_tenure > TENURE_BINS[-1]:
        raise ValueError(f"Observed tenure {max_tenure} exceeds configured bin upper bound {TENURE_BINS[-1]}.")

    # Create analysis helper columns
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        right=True,
    )
    df["MonthlyChargesBand"] = pd.cut(
        df["MonthlyCharges"],
        bins=MONTHLY_CHARGE_BINS,
        labels=MONTHLY_CHARGE_LABELS,
        right=False,
    )

    if df["TenureGroup"].isna().any():
        raise ValueError("Some records were not assigned to any TenureGroup.")
    if df["MonthlyChargesBand"].isna().any():
        raise ValueError("Some records were not assigned to any MonthlyChargesBand.")

    cleaning_report = {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "cleaned_rows": int(len(df)),
        "cleaned_columns": int(df.shape[1]),
        "records_removed": int(len(raw_df) - len(df)),
        "columns": list(raw_df.columns),
        "raw_null_counts": raw_nulls,
        "whitespace_only_counts": whitespace_only_counts,
        "duplicate_rows": duplicate_rows,
        "duplicate_customer_ids": duplicate_customer_ids,
        "tenure_range": [int(df["tenure"].min()), int(df["tenure"].max())],
        "monthly_charges_range": [
            round(float(df["MonthlyCharges"].min()), 2),
            round(float(df["MonthlyCharges"].max()), 2),
        ],
        "total_charges_range": [
            round(float(df["TotalCharges"].min()), 2),
            round(float(df["TotalCharges"].max()), 2),
        ],
        "total_charges_blank_investigation": blank_tc_investigation,
    }
    return df, cleaning_report


def compute_overall_churn(df: pd.DataFrame) -> dict[str, Any]:
    """Compute overall customer churn counts and percentage."""
    total_customers = int(len(df))
    churned_customers = int((df["Churn"] == "Yes").sum())
    retained_customers = int((df["Churn"] == "No").sum())
    if churned_customers + retained_customers != total_customers:
        raise ValueError("Churned + retained customers does not equal total customers.")
    churn_rate_pct = (churned_customers / total_customers) * 100.0
    return {
        "total_customers": total_customers,
        "churned_customers": churned_customers,
        "retained_customers": retained_customers,
        "churn_rate_pct": round(churn_rate_pct, 2),
        "churn_rate_pct_exact": churn_rate_pct,
    }


def compute_group_churn_table(
    df: pd.DataFrame,
    group_col: str,
    output_col_name: str,
    category_order: list[str] | None = None,
    sort_by_churn_desc: bool = False,
) -> pd.DataFrame:
    """Compute within-group customer counts and churn percentages."""
    if df[group_col].isna().any():
        raise ValueError(f"Group column '{group_col}' contains missing values.")

    grouped = (
        df.groupby(group_col, observed=False)["ChurnFlag"]
        .agg(customers="count", churned_customers="sum")
        .reset_index()
    )
    grouped = grouped.rename(columns={group_col: output_col_name})
    grouped["customers"] = grouped["customers"].astype(int)
    grouped["churned_customers"] = grouped["churned_customers"].astype(int)
    grouped["retained_customers"] = (
        grouped["customers"] - grouped["churned_customers"]
    ).astype(int)
    grouped["churn_percentage"] = (
        (grouped["churned_customers"] / grouped["customers"]) * 100.0
    ).round(2)

    if category_order is not None:
        observed_cats = set(grouped[output_col_name].astype(str).tolist())
        expected_cats = set(category_order)
        if observed_cats != expected_cats:
            raise ValueError(
                f"Category mismatch for '{group_col}': expected {expected_cats}, got {observed_cats}"
            )
        grouped[output_col_name] = pd.Categorical(
            grouped[output_col_name].astype(str),
            categories=category_order,
            ordered=True,
        )
        grouped = grouped.sort_values(output_col_name).reset_index(drop=True)
    if sort_by_churn_desc:
        grouped = grouped.sort_values("churn_percentage", ascending=False).reset_index(drop=True)

    if int(grouped["customers"].sum()) != len(df):
        raise ValueError(f"Group '{group_col}' customer sum does not match total dataset rows.")

    return grouped


def compute_monthly_charges_by_churn(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize MonthlyCharges distribution statistics by Churn status."""
    stats = (
        df.groupby("Churn")["MonthlyCharges"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
            min="min",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
            max="max",
        )
        .reindex(["No", "Yes"])
        .reset_index()
    )
    numeric_cols = ["mean", "median", "std", "min", "q25", "q75", "max"]
    stats[numeric_cols] = stats[numeric_cols].round(2)
    return stats


def identify_top_churn_factors(
    tables: dict[str, pd.DataFrame],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank the primary analyzed factors by observed churn rate spread (percentage points)."""
    factor_specs = [
        ("contract", "Contract Type", "Contract"),
        ("tenure", "Tenure Group", "TenureGroup"),
        ("payment_method", "Payment Method", "PaymentMethod"),
        ("monthly_charges", "Monthly Charges Band", "MonthlyChargesBand"),
    ]

    ranked: list[dict[str, Any]] = []
    for key, factor_name, label_col in factor_specs:
        table = tables[key]
        # Compute exact unrounded percentage for ranking stability
        exact_pct = (table["churned_customers"] / table["customers"]) * 100.0
        high_idx = int(exact_pct.idxmax())
        low_idx = int(exact_pct.idxmin())

        high_rate = float(exact_pct.iloc[high_idx])
        low_rate = float(exact_pct.iloc[low_idx])
        diff_pp = high_rate - low_rate

        ranked.append(
            {
                "factor_key": key,
                "factor_name": factor_name,
                "highest_risk_category": str(table.iloc[high_idx][label_col]),
                "highest_risk_churn_rate_pct": round(high_rate, 2),
                "highest_risk_customer_count": int(table.iloc[high_idx]["customers"]),
                "highest_risk_churned_count": int(table.iloc[high_idx]["churned_customers"]),
                "comparison_category": str(table.iloc[low_idx][label_col]),
                "comparison_churn_rate_pct": round(low_rate, 2),
                "comparison_customer_count": int(table.iloc[low_idx]["customers"]),
                "absolute_diff_pp": round(diff_pp, 2),
                "min_group_sample_size": int(table["customers"].min()),
            }
        )

    ranked.sort(key=lambda item: item["absolute_diff_pp"], reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return ranked[:3], ranked


def compute_secondary_feature_scan(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute churn spread across secondary service/demographic columns for context."""
    excluded = {
        "customerID",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
        "ChurnFlag",
        "Contract",
        "TenureGroup",
        "PaymentMethod",
        "MonthlyChargesBand",
    }
    results: list[dict[str, Any]] = []
    for col in df.columns:
        if col in excluded:
            continue
        g = df.groupby(col, observed=False)["ChurnFlag"].agg(customers="count", churned="sum")
        g["churn_pct"] = (g["churned"] / g["customers"]) * 100.0
        high_cat = g["churn_pct"].idxmax()
        low_cat = g["churn_pct"].idxmin()
        results.append(
            {
                "feature": col,
                "highest_risk_category": str(high_cat),
                "highest_risk_churn_rate_pct": round(float(g.loc[high_cat, "churn_pct"]), 2),
                "highest_risk_customer_count": int(g.loc[high_cat, "customers"]),
                "comparison_category": str(low_cat),
                "comparison_churn_rate_pct": round(float(g.loc[low_cat, "churn_pct"]), 2),
                "absolute_diff_pp": round(
                    float(g.loc[high_cat, "churn_pct"] - g.loc[low_cat, "churn_pct"]), 2
                ),
            }
        )
    results.sort(key=lambda item: item["absolute_diff_pp"], reverse=True)
    return results


def build_recommendations(
    overall: dict[str, Any],
    top_factors: list[dict[str, Any]],
    tables: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    """Generate three grounded business recommendations tied directly to observed numbers."""
    contract_tbl = tables["contract"].set_index("Contract")
    tenure_tbl = tables["tenure"].set_index("TenureGroup")
    payment_tbl = tables["payment_method"].set_index("PaymentMethod")

    mtm = contract_tbl.loc["Month-to-month"]
    one_yr = contract_tbl.loc["One year"]
    two_yr = contract_tbl.loc["Two year"]

    early = tenure_tbl.loc["0–12 months"]
    loyal = tenure_tbl.loc["49–72 months"]

    echeck = payment_tbl.loc["Electronic check"]
    cc_auto = payment_tbl.loc["Credit card (automatic)"]
    bank_auto = payment_tbl.loc["Bank transfer (automatic)"]

    return [
        {
            "id": 1,
            "title": "Incentivize Transitions from Month-to-Month to Annual or Two-Year Contracts",
            "linked_factor": top_factors[0]["factor_name"],
            "problem_identified": (
                "Month-to-month subscribers represent more than half of the customer base "
                "and account for the vast majority of churned accounts."
            ),
            "supporting_evidence": (
                f"Month-to-month contracts show a {mtm['churn_percentage']:.2f}% churn rate "
                f"({int(mtm['churned_customers']):,} of {int(mtm['customers']):,} customers), "
                f"compared with {one_yr['churn_percentage']:.2f}% for One-year contracts "
                f"({int(one_yr['churned_customers']):,}/{int(one_yr['customers']):,}) and "
                f"{two_yr['churn_percentage']:.2f}% for Two-year contracts "
                f"({int(two_yr['churned_customers']):,}/{int(two_yr['customers']):,}) — a "
                f"{top_factors[0]['absolute_diff_pp']:.2f} percentage-point spread."
            ),
            "proposed_action": (
                "Introduce structured contract-migration offers (such as a modest multi-month bill "
                "credit, complimentary add-on trial like online security or tech support, or price-lock "
                "guarantees) targeted at eligible month-to-month subscribers after their initial billing cycles."
            ),
            "expected_business_benefit": (
                "Shifts at-risk flexible subscribers into longer commitment tiers associated with "
                "substantially lower observed turnover and more predictable recurring revenue."
            ),
            "success_metrics": [
                "Monthly conversion rate of month-to-month customers to 1-year or 2-year plans.",
                "Churn rate among the targeted cohort tracked via randomized A/B offer tests vs. holdout.",
                "Net customer retention rate across converted vs. non-converted month-to-month segments.",
            ],
        },
        {
            "id": 2,
            "title": "Launch Structured First-Year Onboarding and Proactive Retention Check-Ins",
            "linked_factor": top_factors[1]["factor_name"],
            "problem_identified": (
                "Customer attrition is heavily concentrated in the first 12 months of service, "
                "exceeding the overall churn rate of "
                f"{overall['churn_rate_pct']:.2f}% by more than 20 percentage points."
            ),
            "supporting_evidence": (
                f"Customers with 0–12 months of tenure exhibit a {early['churn_percentage']:.2f}% churn rate "
                f"({int(early['churned_customers']):,} of {int(early['customers']):,} customers), "
                f"which drops to {tenure_tbl.loc['13–24 months', 'churn_percentage']:.2f}% at 13–24 months, "
                f"{tenure_tbl.loc['25–48 months', 'churn_percentage']:.2f}% at 25–48 months, and "
                f"{loyal['churn_percentage']:.2f}% at 49–72 months — a "
                f"{top_factors[1]['absolute_diff_pp']:.2f} percentage-point difference."
            ),
            "proposed_action": (
                "Implement a milestone-based onboarding journey during the first 90 to 365 days "
                "(welcome setup verification, proactive service quality check-ins around month 3 and month 6, "
                "and rapid resolution routing for early support tickets)."
            ),
            "expected_business_benefit": (
                "Reduces early-lifecycle friction and billing/service surprises during the window "
                "when customers are most likely to leave before establishing long-term habits."
            ),
            "success_metrics": [
                "90-day, 180-day, and 12-month cohort survival rates for newly acquired customers.",
                "First-year support ticket resolution time and post-onboarding CSAT/NPS scores.",
                "Repeat-contact rate within 30 days of activation.",
            ],
        },
        {
            "id": 3,
            "title": "Streamline Electronic Check Billing and Promote Autopay Enrollment",
            "linked_factor": top_factors[2]["factor_name"],
            "problem_identified": (
                "Electronic check users experience a disproportionately high churn rate compared "
                "with automatic payment methods and mailed checks."
            ),
            "supporting_evidence": (
                f"Electronic check accounts record a {echeck['churn_percentage']:.2f}% churn rate "
                f"({int(echeck['churned_customers']):,} of {int(echeck['customers']):,} customers), "
                f"versus {cc_auto['churn_percentage']:.2f}% for Credit card (automatic) "
                f"({int(cc_auto['churned_customers']):,}/{int(cc_auto['customers']):,}) and "
                f"{bank_auto['churn_percentage']:.2f}% for Bank transfer (automatic) "
                f"({int(bank_auto['churned_customers']):,}/{int(bank_auto['customers']):,}) — a "
                f"{top_factors[2]['absolute_diff_pp']:.2f} percentage-point gap."
            ),
            "proposed_action": (
                "Audit the electronic check billing experience for payment friction or failed-payment drops, "
                "improve due-date reminders and payment UX, and offer one-time enrollment incentives "
                "(e.g., a small statement credit) for customers opting into automatic bank transfer or credit card payments."
            ),
            "expected_business_benefit": (
                "Lowers involuntary payment friction and manual renewal abandonment while shifting "
                "subscribers toward payment channels associated with stronger retention."
            ),
            "success_metrics": [
                "Percentage of electronic check subscribers switching to automatic bank transfer or credit card billing.",
                "Payment failure / late-payment rates by payment method.",
                "Comparative churn rate between autopay-enrolled cohorts and control electronic check users.",
            ],
        },
    ]


def _configure_chart_style() -> None:
    """Apply consistent publication-ready Matplotlib and Seaborn formatting."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "grid.color": "#EAEAEA",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def _plot_churn_bar_chart(
    table: pd.DataFrame,
    category_col: str,
    title: str,
    xlabel: str,
    overall_churn_pct: float,
    output_path: Path,
    label_map: dict[str, str] | None = None,
) -> Path:
    """Render a standardized high-resolution bar chart of churn percentages by group."""
    _configure_chart_style()
    fig, ax = plt.subplots(figsize=(9, 5.5))

    categories = [str(x) for x in table[category_col]]
    display_labels = [label_map.get(c, c) if label_map else c for c in categories]
    churn_pcts = table["churn_percentage"].to_numpy(dtype=float)
    counts = table["customers"].to_numpy(dtype=int)

    max_pct = float(churn_pcts.max())
    colors = [
        PALETTE["high_risk"] if val == max_pct else PALETTE["low_risk"]
        for val in churn_pcts
    ]

    x_pos = np.arange(len(display_labels))
    bars = ax.bar(
        x_pos,
        churn_pcts,
        width=0.56,
        color=colors,
        edgecolor="#1F2D3D",
        linewidth=0.6,
        zorder=3,
    )

    ref_line = ax.axhline(
        overall_churn_pct,
        color=PALETTE["reference"],
        linestyle="--",
        linewidth=1.4,
        zorder=4,
        label=f"Overall Churn Rate ({overall_churn_pct:.2f}%)",
    )

    # Legend showing highlight vs remaining categories and benchmark line
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=PALETTE["high_risk"], edgecolor="#1F2D3D", label="Highest-Risk Group"),
        Patch(facecolor=PALETTE["low_risk"], edgecolor="#1F2D3D", label="Comparison Groups"),
        ref_line,
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, framealpha=0.95)

    for bar, pct, n_cust in zip(bars, churn_pcts, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.1,
            f"{pct:.2f}%\n(n={n_cust:,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1F2D3D",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(display_labels)
    ax.set_ylim(0, max(58.0, max_pct + 12.0))
    ax.set_title(title, pad=14)
    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_ylabel("Churn Rate (%)", labelpad=10)
    ax.yaxis.grid(True, zorder=0)
    ax.xaxis.grid(False)
    sns.despine(ax=ax, top=True, right=True)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_monthly_charges_distribution(df: pd.DataFrame, output_path: Path) -> Path:
    """Render a two-panel box plot + KDE distribution comparing MonthlyCharges by Churn."""
    _configure_chart_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))

    plot_df = df[["Churn", "MonthlyCharges"]].copy()
    plot_df["Status"] = plot_df["Churn"].map({"No": "Retained", "Yes": "Churned"})
    order = ["Retained", "Churned"]
    status_palette = {"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]}

    # Left panel: Box plot
    ax_box = axes[0]
    sns.boxplot(
        data=plot_df,
        x="Status",
        y="MonthlyCharges",
        hue="Status",
        order=order,
        palette=status_palette,
        width=0.48,
        linewidth=1.3,
        legend=False,
        ax=ax_box,
    )
    medians = plot_df.groupby("Status")["MonthlyCharges"].median()
    for idx, status in enumerate(order):
        med = float(medians.loc[status])
        ax_box.text(
            idx,
            med + 3.0,
            f"Median: ${med:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="white",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#1B4F72" if status == "Retained" else "#78281F",
                edgecolor="none",
                alpha=0.92,
            ),
        )
    ax_box.set_title("Monthly Charges Distribution by Churn (Box Plot)", pad=12)
    ax_box.set_xlabel("Customer Status", labelpad=8)
    ax_box.set_ylabel("Monthly Charges ($)", labelpad=8)
    ax_box.set_ylim(10, 130)
    sns.despine(ax=ax_box, top=True, right=True)

    # Right panel: KDE density overlay
    ax_kde = axes[1]
    for status in order:
        subset = plot_df.loc[plot_df["Status"] == status, "MonthlyCharges"]
        med = float(subset.median())
        sns.kdeplot(
            subset,
            fill=True,
            alpha=0.28,
            linewidth=2.0,
            color=status_palette[status],
            label=f"{status} (n={len(subset):,}, Median=${med:.2f})",
            ax=ax_kde,
        )
        ax_kde.axvline(
            med,
            color=status_palette[status],
            linestyle="--",
            linewidth=1.3,
            alpha=0.9,
        )

    ax_kde.set_title("Monthly Charges Density by Churn Status", pad=12)
    ax_kde.set_xlabel("Monthly Charges ($)", labelpad=8)
    ax_kde.set_ylabel("Probability Density", labelpad=8)
    ax_kde.set_xlim(10, 125)
    y_top = ax_kde.get_ylim()[1]
    ax_kde.set_ylim(0, max(0.0255, y_top * 1.28))
    ax_kde.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=9)
    sns.despine(ax=ax_kde, top=True, right=True)

    fig.suptitle(
        "Monthly Charges vs. Customer Churn (IBM Telco Dataset, n=7,043)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_charts(
    df: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    overall: dict[str, Any],
    charts_dir: Path = CHARTS_DIR,
) -> dict[str, Path]:
    """Generate all four required high-resolution PNG charts in reports/charts/."""
    charts_dir = Path(charts_dir)
    charts_dir.mkdir(parents=True, exist_ok=True)
    overall_pct = float(overall["churn_rate_pct"])

    payment_labels = {
        "Electronic check": "Electronic\ncheck",
        "Mailed check": "Mailed\ncheck",
        "Bank transfer (automatic)": "Bank transfer\n(automatic)",
        "Credit card (automatic)": "Credit card\n(automatic)",
    }

    chart_paths = {
        "contract": _plot_churn_bar_chart(
            table=tables["contract"],
            category_col="Contract",
            title="Customer Churn Rate by Contract Type",
            xlabel="Contract Type",
            overall_churn_pct=overall_pct,
            output_path=charts_dir / CHART_FILENAMES["contract"],
        ),
        "tenure": _plot_churn_bar_chart(
            table=tables["tenure"],
            category_col="TenureGroup",
            title="Customer Churn Rate by Tenure Group",
            xlabel="Customer Tenure",
            overall_churn_pct=overall_pct,
            output_path=charts_dir / CHART_FILENAMES["tenure"],
        ),
        "payment_method": _plot_churn_bar_chart(
            table=tables["payment_method"],
            category_col="PaymentMethod",
            title="Customer Churn Rate by Payment Method",
            xlabel="Payment Method",
            overall_churn_pct=overall_pct,
            output_path=charts_dir / CHART_FILENAMES["payment_method"],
            label_map=payment_labels,
        ),
        "monthly_charges": _plot_monthly_charges_distribution(
            df=df,
            output_path=charts_dir / CHART_FILENAMES["monthly_charges"],
        ),
    }
    return chart_paths


def save_reports(
    tables: dict[str, pd.DataFrame],
    summary: dict[str, Any],
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Path]:
    """Save the four comparison CSVs and analysis_summary.json to reports/."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    saved_files: dict[str, Path] = {}
    for key, filename in CSV_FILENAMES.items():
        out_path = reports_dir / filename
        tables[key].to_csv(out_path, index=False, encoding="utf-8")
        saved_files[key] = out_path

    summary_path = reports_dir / "analysis_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    saved_files["summary"] = summary_path
    return saved_files


def run_full_pipeline(
    raw_data_path: Path = RAW_DATA_PATH,
    reports_dir: Path = REPORTS_DIR,
    charts_dir: Path = CHARTS_DIR,
    download_if_missing: bool = True,
) -> dict[str, Any]:
    """Execute the complete churn analysis pipeline and persist all reports and charts."""
    if download_if_missing:
        download_dataset(output_path=raw_data_path)

    raw_df = load_raw_data(csv_path=raw_data_path)
    cleaned_df, cleaning_report = inspect_and_clean_data(raw_df)
    overall = compute_overall_churn(cleaned_df)

    tables = {
        "contract": compute_group_churn_table(
            cleaned_df,
            group_col="Contract",
            output_col_name="Contract",
            category_order=EXPECTED_CONTRACT_TYPES,
        ),
        "tenure": compute_group_churn_table(
            cleaned_df,
            group_col="TenureGroup",
            output_col_name="TenureGroup",
            category_order=TENURE_LABELS,
        ),
        "payment_method": compute_group_churn_table(
            cleaned_df,
            group_col="PaymentMethod",
            output_col_name="PaymentMethod",
            category_order=EXPECTED_PAYMENT_METHODS,
            sort_by_churn_desc=True,
        ),
        "monthly_charges": compute_group_churn_table(
            cleaned_df,
            group_col="MonthlyChargesBand",
            output_col_name="MonthlyChargesBand",
            category_order=MONTHLY_CHARGE_LABELS,
        ),
    }

    monthly_charges_dist = compute_monthly_charges_by_churn(cleaned_df)
    top_factors, all_primary_factors_ranked = identify_top_churn_factors(tables)
    secondary_scan = compute_secondary_feature_scan(cleaned_df)
    recommendations = build_recommendations(overall, top_factors, tables)
    chart_paths = generate_charts(cleaned_df, tables, overall, charts_dir=charts_dir)

    summary: dict[str, Any] = {
        "dataset_source": {
            "primary_kaggle_url": KAGGLE_SOURCE_URL,
            "direct_csv_url": DATASET_URL,
            "local_raw_path": str(Path(raw_data_path).relative_to(PROJECT_ROOT)).replace("\\", "/")
            if Path(raw_data_path).is_relative_to(PROJECT_ROOT)
            else str(raw_data_path),
        },
        "cleaning_report": cleaning_report,
        "overall_churn": {
            "total_customers": overall["total_customers"],
            "churned_customers": overall["churned_customers"],
            "retained_customers": overall["retained_customers"],
            "churn_rate_pct": overall["churn_rate_pct"],
        },
        "group_comparisons": {
            key: table.assign(**{table.columns[0]: table.iloc[:, 0].astype(str)}).to_dict(
                orient="records"
            )
            for key, table in tables.items()
        },
        "monthly_charges_distribution_by_churn": monthly_charges_dist.to_dict(orient="records"),
        "top_three_churn_factors": top_factors,
        "all_primary_factors_ranked": all_primary_factors_ranked,
        "secondary_feature_scan": secondary_scan,
        "recommendations": recommendations,
        "generated_charts": {
            key: str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if path.is_relative_to(PROJECT_ROOT)
            else str(path)
            for key, path in chart_paths.items()
        },
    }

    saved_files = save_reports(tables, summary, reports_dir=reports_dir)
    return {
        "cleaned_df": cleaned_df,
        "tables": tables,
        "monthly_charges_distribution": monthly_charges_dist,
        "summary": summary,
        "saved_files": saved_files,
        "chart_paths": chart_paths,
    }


def main() -> None:
    """CLI entrypoint to run the full churn analysis pipeline."""
    result = run_full_pipeline()
    overall = result["summary"]["overall_churn"]
    print(
        f"Completed analysis on {overall['total_customers']:,} customers "
        f"({overall['churned_customers']:,} churned, {overall['retained_customers']:,} retained; "
        f"overall churn rate = {overall['churn_rate_pct']:.2f}%)."
    )
    print("Generated reports:", ", ".join(p.name for p in result["saved_files"].values()))
    print("Generated charts:", ", ".join(p.name for p in result["chart_paths"].values()))


if __name__ == "__main__":
    main()
