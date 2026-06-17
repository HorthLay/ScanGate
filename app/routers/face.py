"""
Face Recognition API Routes
POST /enroll   - Register a face
POST /verify   - Verify identity
POST /identify - Find who this person is
DELETE /enroll/{user_id} - Remove enrollment
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from services.face_service import (
    enroll_face, verify_face, identify_face, delete_enrollment
)
from app.services.mistral_service import speak_access_event



router = APIRouter()


class EnrollRequest(BaseModel):
    user_id:    str
    image_b64:  str   # base64 encoded image (JPEG/PNG)

class VerifyRequest(BaseModel):
    user_id:    str
    image_b64:  str
    speak:      bool = False   # Return voice response?


class IdentifyRequest(BaseModel):
    image_b64:  str
    top_k:      int = 3

@router.post("/enroll")
async def enroll(request: EnrollRequest):
    # Enroll a user's face for future verification.
    try:
        result = enroll_face(request.user_id, request.image_b64)
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Enrollment failed: {str(e)}")
    

@router.post("/verify")
async def verify(request: VerifyRequest):
    # Verify if the provided face matches the enrolled user.
    try:
        result = verify_face(request.user_id, request.image_b64)

        # optionally generate voice response via Mistral
        voice_data = None
        if request.speak:
            event = "granted" if result["is_match"] else "denied"
            voice_data = speak_access_event(
                event=event,
                user_id=request.user_id,
                confidence=result["confidence"],
            )
            return {
                "success": True,
                **result,
                "voice_data": voice_data,
            }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Verification failed: {str(e)}")


@router.post("/identify")
async def identify(request: IdentifyRequest):
    # Identify who this person is from the provided image.
    try:
        result = identify_face(request.image_b64, request.top_k)
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Identification failed: {str(e)}")
    


@router.delete("/enroll/{user_id}")
async def delete_enroll(user_id: str):
    # Delete a user's enrollment.
    try:
        result = delete_enrollment(user_id)
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Deletion failed: {str(e)}")