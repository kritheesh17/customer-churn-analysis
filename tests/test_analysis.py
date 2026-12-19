"""Automated validation suite for the Telecom Customer Churn Analysis project."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pandas as pd
import pytest
from nbclient import NotebookClient

from src.analysis import (
    CHARTS_DIR,
    CHART_FILENAMES,
    CSV_FILENAMES,
    EXPECTED_CONTRACT_TYPES,
    EXPECTED_PAYMENT_METHODS,
    MONTHLY_CHARGE_LABELS,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TENURE_LABELS,
    compute_group_churn_table,
    compute_overall_churn,
    identify_top_churn_factors,
    inspect_and_clean_data,
    load_raw_data,
    run_full_pipeline,
)

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "customer_churn_analysis.ipynb"


@pytest.fixture(scope="module")
def pipeline_outputs():
    """Run the full analysis pipeline once for verification tests."""
    return run_full_pipeline(
        raw_data_path=RAW_DATA_PATH,
        reports_dir=REPORTS_DIR,
        charts_dir=CHARTS_DIR,
        download_if_missing=False,
    )


def test_raw_dataset_dimensions_and_columns():
    """Verify raw dataset has 7,043 rows and 21 expected columns."""
    raw_df = load_raw_data(RAW_DATA_PATH)
    assert raw_df.shape == (7043, 21)
    assert raw_df["customerID"].nunique() == 7043


def test_cleaning_preserves_all_records_and_investigates_total_charges():
    """Verify no records are silently dropped and blank TotalCharges are accounted for."""
    raw_df = load_raw_data(RAW_DATA_PATH)
    cleaned_df, report = inspect_and_clean_data(raw_df)

    assert len(cleaned_df) == len(raw_df) == 7043
    assert report["records_removed"] == 0
    assert report["duplicate_customer_ids"] == 0
    assert report["total_charges_blank_investigation"]["count"] == 11
    assert report["total_charges_blank_investigation"]["all_have_zero_tenure"] is True
    assert cleaned_df["TotalCharges"].isna().sum() == 11
    assert cleaned_df["tenure"].isna().sum() == 0
    assert cleaned_df["MonthlyCharges"].isna().sum() == 0


def test_overall_churn_reconciles_independently(pipeline_outputs):
    """Overall customer count, churned + retained sum, and churn rate must match raw CSV."""
    raw_df = pd.read_csv(RAW_DATA_PATH)
    cleaned_df = pipeline_outputs["cleaned_df"]
    overall = compute_overall_churn(cleaned_df)

    expected_total = len(raw_df)
    expected_churned = int((raw_df["Churn"] == "Yes").sum())
    expected_retained = int((raw_df["Churn"] == "No").sum())
    expected_rate = round((expected_churned / expected_total) * 100.0, 2)

    assert overall["total_customers"] == len(cleaned_df) == expected_total
    assert overall["churned_customers"] + overall["retained_customers"] == overall["total_customers"]
    assert overall["churned_customers"] == expected_churned
    assert overall["retained_customers"] == expected_retained
    assert overall["churn_rate_pct"] == pytest.approx(expected_rate, abs=1e-9)


def test_group_comparisons_reconcile_and_bounds(pipeline_outputs):
    """Every comparison group must reconcile counts and have valid churn percentages [0, 100]."""
    cleaned_df = pipeline_outputs["cleaned_df"]
    overall = compute_overall_churn(cleaned_df)
    tables = pipeline_outputs["tables"]

    for key, table in tables.items():
        assert (table["churned_customers"] + table["retained_customers"] == table["customers"]).all(), key
        assert int(table["customers"].sum()) == overall["total_customers"], key
        assert int(table["churned_customers"].sum()) == overall["churned_customers"], key
        assert int(table["retained_customers"].sum()) == overall["retained_customers"], key
        assert ((table["churn_percentage"] >= 0.0) & (table["churn_percentage"] <= 100.0)).all(), key

        recomputed = ((table["churned_customers"] / table["customers"]) * 100.0).round(2)
        assert (table["churn_percentage"] == recomputed).all(), key


def test_no_unexpected_contract_or_payment_categories_silently_discarded():
    """Verify exact expected categories and raise explicitly on unexpected categories."""
    raw_df = load_raw_data(RAW_DATA_PATH)
    cleaned_df, _ = inspect_and_clean_data(raw_df)

    assert set(cleaned_df["Contract"].unique()) == set(EXPECTED_CONTRACT_TYPES)
    assert set(cleaned_df["PaymentMethod"].unique()) == set(EXPECTED_PAYMENT_METHODS)

    bad_contract = raw_df.copy()
    bad_contract.loc[0, "Contract"] = "Three year"
    with pytest.raises(ValueError, match="Contract"):
        inspect_and_clean_data(bad_contract)

    bad_payment = raw_df.copy()
    bad_payment.loc[0, "PaymentMethod"] = "Cryptocurrency"
    with pytest.raises(ValueError, match="PaymentMethod"):
        inspect_and_clean_data(bad_payment)


def test_tenure_and_monthly_charge_groups_cover_every_customer_exactly_once(pipeline_outputs):
    """Every customer must belong to exactly one tenure group and one monthly charge band."""
    cleaned_df = pipeline_outputs["cleaned_df"]
    tables = pipeline_outputs["tables"]

    assert cleaned_df["TenureGroup"].isna().sum() == 0
    assert cleaned_df["MonthlyChargesBand"].isna().sum() == 0
    assert list(tables["tenure"]["TenureGroup"].astype(str)) == TENURE_LABELS
    assert list(tables["monthly_charges"]["MonthlyChargesBand"].astype(str)) == MONTHLY_CHARGE_LABELS

    # Verify zero-tenure customers land in 0-12 months and boundary MonthlyCharges land cleanly
    zero_tenure_groups = cleaned_df.loc[cleaned_df["tenure"] == 0, "TenureGroup"].astype(str).unique()
    assert list(zero_tenure_groups) == ["0–12 months"]

    # Boundary checks: [0, 35), [35, 55), [55, 75), [75, 95), [95, inf)
    assert int(tables["tenure"]["customers"].sum()) == len(cleaned_df)
    assert int(tables["monthly_charges"]["customers"].sum()) == len(cleaned_df)
    assert cleaned_df.loc[cleaned_df["MonthlyCharges"] == 35.0, "MonthlyChargesBand"].astype(str).eq("$35–$55").all()
    assert cleaned_df.loc[cleaned_df["MonthlyCharges"] == 95.0, "MonthlyChargesBand"].astype(str).eq("$95 and above").all()


def test_comparison_csvs_and_summary_json_generated(pipeline_outputs):
    """All four comparison CSV files and analysis_summary.json must exist and match outputs."""
    for key, filename in CSV_FILENAMES.items():
        csv_path = REPORTS_DIR / filename
        assert csv_path.exists(), f"Missing CSV: {csv_path}"
        loaded = pd.read_csv(csv_path)
        expected = pipeline_outputs["tables"][key]
        assert len(loaded) == len(expected)
        assert int(loaded["customers"].sum()) == 7043

    summary_path = REPORTS_DIR / "analysis_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["overall_churn"]["total_customers"] == 7043
    assert summary["overall_churn"]["churned_customers"] == 1869
    assert summary["overall_churn"]["retained_customers"] == 5174
    assert summary["overall_churn"]["churn_rate_pct"] == 26.54
    assert len(summary["top_three_churn_factors"]) == 3
    assert len(summary["recommendations"]) == 3


def test_top_three_factors_ranking_matches_spread(pipeline_outputs):
    """Top three churn factors must be ranked in descending order of percentage-point difference."""
    top_factors, _ = identify_top_churn_factors(pipeline_outputs["tables"])
    assert len(top_factors) == 3
    diffs = [factor["absolute_diff_pp"] for factor in top_factors]
    assert diffs == sorted(diffs, reverse=True)
    assert [factor["factor_name"] for factor in top_factors] == [
        "Contract Type",
        "Tenure Group",
        "Payment Method",
    ]


def test_all_four_charts_generated(pipeline_outputs):
    """All four high-resolution PNG charts must exist and be non-empty PNG files."""
    for filename in CHART_FILENAMES.values():
        chart_path = CHARTS_DIR / filename
        assert chart_path.exists(), f"Missing chart: {chart_path}"
        header = chart_path.read_bytes()[:8]
        assert header == b"\x89PNG\r\n\x1a\n", f"Invalid PNG signature in {chart_path}"
        assert chart_path.stat().st_size > 10_000


def test_notebook_executes_without_errors():
    """Execute the analysis notebook end-to-end in memory and verify no cell errors occur."""
    assert NOTEBOOK_PATH.exists()
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    client = NotebookClient(
        nb,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}},
    )
    executed_nb = client.execute()

    code_cells = [cell for cell in executed_nb.cells if cell.cell_type == "code"]
    assert len(code_cells) >= 8
    for cell in code_cells:
        assert cell.execution_count is not None
        for output in cell.outputs:
            assert output.output_type != "error", f"Notebook cell failed: {output}"
