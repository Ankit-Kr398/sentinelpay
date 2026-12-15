from pydantic import BaseModel, ConfigDict, Field


class ScoreRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # a misspelled optional field should fail, not be ignored
        json_schema_extra={"example": {
            "transaction_id": "tx-1001", "timestamp": 1765800000, "user_id": "customer-42",
            "amount": 129.5, "currency": "USD", "product_code": "W", "card_network": "visa",
            "card_type": "debit", "email_domain": "gmail.com", "billing_zip": 315,
            "device_id": "Windows", "device_type": "desktop",
        }},
    )

    transaction_id: str = Field(min_length=1, max_length=100)
    timestamp: int = Field(ge=0, le=100_000_000_000, description="Event time in whole seconds")
    user_id: str = Field(min_length=1, max_length=200)
    amount: float = Field(gt=0, allow_inf_nan=False)
    currency: str | None = Field(default=None, max_length=3)
    product_code: str | None = Field(default=None, max_length=20)
    card_network: str | None = Field(default=None, max_length=30)
    card_type: str | None = Field(default=None, max_length=30)
    email_domain: str | None = Field(default=None, max_length=100)
    recipient_email_domain: str | None = Field(default=None, max_length=100)
    billing_zip: float | None = Field(default=None, allow_inf_nan=False, description="Region code (addr1)")
    billing_shipping_distance: float | None = Field(default=None, allow_inf_nan=False)
    device_id: str | None = Field(default=None, max_length=200)
    device_type: str | None = Field(default=None, max_length=20)
    ip_address: str | None = Field(default=None, max_length=45)  # accepted, not used or stored


class ScoreResponse(BaseModel):
    transaction_id: str
    fraud_score: float
    decision: str
    top_reasons: list[str]
    model_version: str
    processing_ms: float
    degraded: bool
