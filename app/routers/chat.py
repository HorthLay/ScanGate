"""
Mistral AI Agent Chat Routes
POST /message  - Send a chat message
POST /speak    - Text to speech
POST /event    - Generate + speak an access event
"""



from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from app.services.mistral_service import(
    chat_with_agent, text_to_speech, speak_access_event
)



router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
    context: Optional[dict] = None   # e.g. face match result


class TTSRequest(BaseModel):
    text: str
    lang: str = "en"

class AccessEventRequest(BaseModel):
    event: str 
    user_id: str
    confidence: float = 0.0


@router.post("/message")
async def chat(request: ChatRequest):
    #  Send message to Mistral AI agent
    try: 
        result = chat_with_agent(
            user_message=request.message,
            conversation_history=request.history,
            context=request.context
        )
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")
    

@router.post("/speak")
async def speak(request: TTSRequest):
    # Text to speech (base64 MP3)
    try: 
        audio_64 = text_to_speech(request.text, request.lang)
        return {
            "success": True,
            "audio_b64": audio_64,
            "audio_type": "audio/mp3"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)}")
    

@router.post("/event")
async def access_event(request: AccessEventRequest):
    # Generate an AI-written access event message and speak it.
    try:
        result = speak_access_event(
            event=request.event,
            user_id=request.user_id,
            confidence=request.confidence,
        )
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Event failed: {str(e)}")