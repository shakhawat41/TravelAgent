"""POST /api/feedback — record user feedback on a generated plan."""

import logging

from fastapi import APIRouter, HTTPException, Request

from travel_planner.models.session_models import FeedbackRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["feedback"])

UPDATE_SQL = """
UPDATE session_records
   SET feedback_rating = $1,
       feedback_comment = $2
 WHERE session_id = $3
"""


@router.post("/feedback")
async def submit_feedback(body: FeedbackRequest, request: Request) -> dict:
    """Accept user feedback and update the corresponding session record.

    Returns HTTP 400 if rating is out of range (handled by Pydantic),
    HTTP 404 if session_id is not found, HTTP 200 on success.
    """
    # Rating range is enforced by Pydantic (ge=1, le=5).
    # FastAPI returns 422 for Pydantic validation errors by default,
    # but the spec asks for 400 — we add an explicit guard.
    if body.rating < 1 or body.rating > 5:
        raise HTTPException(status_code=400, detail="Rating must be between 1 and 5")

    db_pool = getattr(request.app.state, "db_pool", None)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    try:
        result = await db_pool.execute(
            UPDATE_SQL,
            body.rating,
            body.comment,
            body.session_id,
        )
        # asyncpg returns a status string like "UPDATE 1" or "UPDATE 0"
        rows_affected = int(result.split()[-1]) if result else 0
        if rows_affected == 0:
            raise HTTPException(
                status_code=404,
                detail=f"Session {body.session_id} not found",
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Feedback write failed for session %s: %s", body.session_id, exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    return {"status": "ok", "message": "Feedback recorded"}
