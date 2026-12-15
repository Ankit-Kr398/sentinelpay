import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.api.deps import Principal, get_session, require_role
from app.db.models import FeedbackLabel, Transaction
from app.schemas.auth import LabelOut, LabelRequest

router = APIRouter()


@router.patch("/api/v1/transactions/{transaction_id}/label", response_model=LabelOut)
def label_transaction(transaction_id: uuid.UUID, body: LabelRequest,
                      who: Principal = Depends(require_role("analyst")),
                      db: Session = Depends(get_session)):
    # Filtering by the token's merchant means another merchant's transaction looks missing.
    found = db.scalar(select(Transaction.id).where(Transaction.id == transaction_id,
                                                   Transaction.merchant_id == who.merchant_id))
    if found is None:
        raise HTTPException(404, "Transaction not found")
    values = {"transaction_id": transaction_id, "analyst_id": who.user_id,
              "actual_label": 1 if body.label == "CONFIRMED_FRAUD" else 0, "notes": body.notes}
    stmt = insert(FeedbackLabel).values(**values)
    stmt = stmt.on_conflict_do_update(  # relabeling replaces the current label
        index_elements=[FeedbackLabel.transaction_id],
        set_={"analyst_id": stmt.excluded.analyst_id, "actual_label": stmt.excluded.actual_label,
              "notes": stmt.excluded.notes, "labeled_at": func.now()},
    ).returning(FeedbackLabel.labeled_at)
    labeled_at = db.execute(stmt).scalar_one()
    db.commit()
    return LabelOut(transaction_id=transaction_id, label=body.label, labeled_at=labeled_at)
