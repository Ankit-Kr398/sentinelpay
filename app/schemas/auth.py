import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EMAIL = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginRequest(StrictModel):
    email: str = Field(pattern=EMAIL, max_length=320)
    password: str = Field(min_length=1, max_length=200)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class MerchantCreate(StrictModel):
    name: str = Field(min_length=1, max_length=200)
    block_fpr: float = 0.01
    challenge_fpr: float = 0.05
    rate_limit_rps: int = Field(default=50, ge=1, le=10_000)


class MerchantOut(BaseModel):
    id: uuid.UUID
    name: str
    block_fpr: float
    challenge_fpr: float
    rate_limit_rps: int


class UserCreate(StrictModel):
    email: str = Field(pattern=EMAIL, max_length=320)
    password: str = Field(min_length=10, max_length=200)
    role: Literal["merchant_admin", "analyst"]
    merchant_id: uuid.UUID | None = None


class UserOut(BaseModel):
    id: uuid.UUID
    email: str
    role: str
    merchant_id: uuid.UUID | None


class ApiKeyCreate(StrictModel):
    label: str | None = Field(default=None, max_length=100)


class ApiKeyOut(BaseModel):
    id: uuid.UUID
    key_prefix: str
    label: str | None
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None


class ApiKeyCreated(ApiKeyOut):
    key: str = Field(description="Shown once. Store it now.")


class LabelRequest(StrictModel):
    label: Literal["CONFIRMED_FRAUD", "FALSE_POSITIVE"]
    notes: str | None = Field(default=None, max_length=1000)


class LabelOut(BaseModel):
    transaction_id: uuid.UUID
    label: str
    labeled_at: datetime
