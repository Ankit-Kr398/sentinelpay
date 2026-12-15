"""Who is calling. Stage 7 replaces the fixed dev merchant with an API-key lookup."""
from dataclasses import dataclass


@dataclass(frozen=True)
class MerchantContext:
    id: str
    block_fpr: float = 0.01
    challenge_fpr: float = 0.05


def current_merchant() -> MerchantContext:
    return MerchantContext(id="dev")
