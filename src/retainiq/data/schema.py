"""Pandera schema for the cleaned Telco churn table (customerID as index)."""

from __future__ import annotations

import pandera.pandas as pa

YES_NO = ["Yes", "No"]
INTERNET_ADDON = ["Yes", "No", "No internet service"]

CleanTelcoSchema = pa.DataFrameSchema(
    columns={
        "gender": pa.Column(str, pa.Check.isin(["Female", "Male"])),
        "SeniorCitizen": pa.Column(int, pa.Check.isin([0, 1])),
        "Partner": pa.Column(str, pa.Check.isin(YES_NO)),
        "Dependents": pa.Column(str, pa.Check.isin(YES_NO)),
        "tenure": pa.Column(int, pa.Check.in_range(0, 120)),
        "PhoneService": pa.Column(str, pa.Check.isin(YES_NO)),
        "MultipleLines": pa.Column(str, pa.Check.isin(["Yes", "No", "No phone service"])),
        "InternetService": pa.Column(str, pa.Check.isin(["DSL", "Fiber optic", "No"])),
        "OnlineSecurity": pa.Column(str, pa.Check.isin(INTERNET_ADDON)),
        "OnlineBackup": pa.Column(str, pa.Check.isin(INTERNET_ADDON)),
        "DeviceProtection": pa.Column(str, pa.Check.isin(INTERNET_ADDON)),
        "TechSupport": pa.Column(str, pa.Check.isin(INTERNET_ADDON)),
        "StreamingTV": pa.Column(str, pa.Check.isin(INTERNET_ADDON)),
        "StreamingMovies": pa.Column(str, pa.Check.isin(INTERNET_ADDON)),
        "Contract": pa.Column(str, pa.Check.isin(["Month-to-month", "One year", "Two year"])),
        "PaperlessBilling": pa.Column(str, pa.Check.isin(YES_NO)),
        "PaymentMethod": pa.Column(
            str,
            pa.Check.isin(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ]
            ),
        ),
        "MonthlyCharges": pa.Column(float, pa.Check.ge(0)),
        "TotalCharges": pa.Column(float, pa.Check.ge(0), nullable=False),
        "Churn": pa.Column(int, pa.Check.isin([0, 1]), required=False),
    },
    index=pa.Index(str, name="customerID", unique=True),
    checks=[
        # A brand-new customer (tenure 0) has not been billed yet.
        pa.Check(
            lambda df: ~((df["tenure"] == 0) & (df["TotalCharges"] > 0)),
            element_wise=False,
            error="tenure == 0 rows must have TotalCharges == 0",
        ),
    ],
    strict=True,
    coerce=True,
)
