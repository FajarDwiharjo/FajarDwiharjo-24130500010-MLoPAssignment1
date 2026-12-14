"""Pydantic request/response schemas for the Fraud Scoring API.

All fields mirror the exact feature columns used in training (D2/D3). Every
feature is required. Categorical fields use ``Literal`` with the values
observed in the training data.

``PredictResponse`` keeps exactly the five contract fields (D4) so they are
easy to change in one place.
"""
from typing import Any, Literal

from pydantic import BaseModel, Field

PAYMENT_TYPE = Literal["AA", "AB", "AC", "AD", "AE"]
EMPLOYMENT_STATUS = Literal["CA", "CB", "CC", "CD", "CE", "CF", "CG"]
HOUSING_STATUS = Literal["BA", "BB", "BC", "BD", "BE", "BF", "BG"]
SOURCE = Literal["INTERNET", "TELEAPP"]
DEVICE_OS = Literal["linux", "macintosh", "other", "windows", "x11"]

_PREDICT_REQUEST_EXAMPLE = {
    "income": 0.2,
    "name_email_similarity": 0.728,
    "prev_address_months_count": 21,
    "current_address_months_count": 6,
    "customer_age": 30,
    "days_since_request": 0.027,
    "intended_balcon_amount": 37.45,
    "payment_type": "AA",
    "zip_count_4w": 1119,
    "velocity_6h": 7478.32,
    "velocity_24h": 6676.73,
    "velocity_4w": 4946.44,
    "bank_branch_count_8w": 1362,
    "date_of_birth_distinct_emails_4w": 10,
    "employment_status": "CA",
    "credit_risk_score": 203,
    "email_is_free": 0,
    "housing_status": "BC",
    "phone_home_valid": 0,
    "phone_mobile_valid": 1,
    "bank_months_count": 1,
    "has_other_cards": 0,
    "proposed_credit_limit": 200.0,
    "foreign_request": 0,
    "source": "INTERNET",
    "session_length_in_minutes": 6.19,
    "device_os": "other",
    "keep_alive_session": 1,
    "device_distinct_emails_8w": 1,
    "device_fraud_count": 0,
}

_PREDICT_RESPONSE_EXAMPLE = {
    "model_name": "fraud-hgb",
    "model_version": "90eccddc4392",
    "fraud_score": 0.074,
    "is_fraud": False,
    "threshold": 0.0513,
}


class PredictRequest(BaseModel):
    """One application's feature values (one row), keyed by training column name."""

    income: float = Field(..., description="Applicant income (normalized).", examples=[0.2])
    name_email_similarity: float = Field(..., description="Similarity between name and email.", examples=[0.728])
    prev_address_months_count: float = Field(..., description="Months at previous address; -1 = missing.", examples=[21])
    current_address_months_count: float = Field(..., description="Months at current address; -1 = missing.", examples=[6])
    customer_age: int = Field(..., description="Customer age in years.", examples=[30])
    days_since_request: float = Field(..., description="Days since the request.", examples=[0.027])
    intended_balcon_amount: float = Field(..., description="Intended balance/amount.", examples=[37.45])
    payment_type: PAYMENT_TYPE = Field(..., description="Payment type code.", examples=["AA"])
    zip_count_4w: float = Field(..., description="Zip count over 4 weeks.", examples=[1119])
    velocity_6h: float = Field(..., description="Velocity over 6 hours.", examples=[7478.32])
    velocity_24h: float = Field(..., description="Velocity over 24 hours.", examples=[6676.73])
    velocity_4w: float = Field(..., description="Velocity over 4 weeks.", examples=[4946.44])
    bank_branch_count_8w: float = Field(..., description="Bank branch count over 8 weeks.", examples=[1362])
    date_of_birth_distinct_emails_4w: float = Field(..., description="Distinct emails per DOB over 4 weeks.", examples=[10])
    employment_status: EMPLOYMENT_STATUS = Field(..., description="Employment status code.", examples=["CA"])
    credit_risk_score: float = Field(..., description="Credit risk score; -1 = missing.", examples=[203])
    email_is_free: int = Field(..., description="1 if email is from a free provider.", examples=[0])
    housing_status: HOUSING_STATUS = Field(..., description="Housing status code.", examples=["BC"])
    phone_home_valid: int = Field(..., description="1 if home phone is valid.", examples=[0])
    phone_mobile_valid: int = Field(..., description="1 if mobile phone is valid.", examples=[1])
    bank_months_count: float = Field(..., description="Months with the bank; -1 = missing.", examples=[1])
    has_other_cards: int = Field(..., description="1 if the applicant has other cards.", examples=[0])
    proposed_credit_limit: float = Field(..., description="Proposed credit limit.", examples=[200.0])
    foreign_request: int = Field(..., description="1 if the request is foreign.", examples=[0])
    source: SOURCE = Field(..., description="Application source channel.", examples=["INTERNET"])
    session_length_in_minutes: float = Field(..., description="Session length in minutes; -1 = missing.", examples=[6.19])
    device_os: DEVICE_OS = Field(..., description="Device operating system.", examples=["other"])
    keep_alive_session: int = Field(..., description="1 if keep-alive session.", examples=[1])
    device_distinct_emails_8w: float = Field(..., description="Distinct device emails over 8 weeks; -1 = missing.", examples=[1])
    device_fraud_count: int = Field(..., description="Device fraud count.", examples=[0])

    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Catatan bebas dari klien (mis. parameter1, parameter2, dst.). Tidak digunakan oleh model untuk prediksi.",
        examples=[{"parameter1": "0.1", "parameter2": "0.1"}],
    )

    model_config = {
        "json_schema_extra": {"example": _PREDICT_REQUEST_EXAMPLE},
    }


class PredictResponse(BaseModel):
    """Exactly the five contract fields (D4)."""

    model_name: str = Field(..., description="Model family name.", examples=["fraud-hgb"])
    model_version: str = Field(..., description="Short SHA-256 of the model file.", examples=["90eccddc4392"])
    fraud_score: float = Field(..., description="Fraud probability from predict_proba (class 1).", examples=[0.074])
    is_fraud: bool = Field(..., description="True when fraud_score >= threshold.", examples=[False])
    threshold: float = Field(..., description="Decision threshold applied to the score.", examples=[0.0513])

    model_config = {
        "json_schema_extra": {"example": _PREDICT_RESPONSE_EXAMPLE},
    }


class FeatureImportance(BaseModel):
    """Satu fitur dengan sebesar kepentingan dan confidence score (0-1)."""

    feature: str = Field(..., description="Nama fitur.", examples=["credit_risk_score"])
    importance: float = Field(..., description="Skor kepentingan mentah dari model.", examples=[0.24])
    confidence: float = Field(
        ...,
        description="Confidence score (importance dibagi importance tertinggi, rentang 0-1).",
        examples=[1.0],
    )


class ExplainResponse(PredictResponse):
    """PredictResponse ditambah top_features (hanya muncul saat ?explain=true)."""

    top_features: list[FeatureImportance] = Field(
        default=[],
        description="Delapan fitur paling berpengaruh terhadap skor (hanya saat explain=true).",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                **_PREDICT_RESPONSE_EXAMPLE,
                "top_features": [
                    {"feature": "credit_risk_score", "importance": 0.24, "confidence": 1.0},
                    {"feature": "velocity_24h", "importance": 0.18, "confidence": 0.75},
                ],
            }
        },
    }
