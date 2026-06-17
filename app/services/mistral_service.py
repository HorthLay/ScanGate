"""
Mistral AI Agent Service
Handles: chat completions, function calling, and TTS (voice response).
"""
import os
import json
import base64
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from dotenv import load_dotenv
from gtts import gTTS
from io import BytesIO

load_dotenv()

MISTRAL_API_URL = "https://api.mistral.ai/v1/conversations"
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
MISTRAL_AGENT_ID = os.getenv("MISTRAL_AGENT_ID")

SYSTEM_PROMPT = """You are FaceGuard AI — a smart, friendly security assistant 
for a facial recognition access control system. 

Your responsibilities:
- Help users understand their access status
- Answer questions about the security system
- Guide users through enrollment or verification steps
- Notify and explain when access is denied or granted
- Speak concisely and clearly, as responses may be read aloud

Always be professional, reassuring, and helpful. 
If a face match fails, suggest re-trying in better lighting.
"""

# --- Chat ---

def _post_mistral_conversation(payload: dict) -> dict:
    api_key = os.environ["MISTRAL_API_KEY"]
    request = Request(
        MISTRAL_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8")
        raise RuntimeError(f"Mistral API error {exc.code}: {error_body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Mistral API connection failed: {exc.reason}") from exc


def _message_text(message: dict) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") in {"text", "input_text"}
        )
    return str(content)


def _conversation_input(messages: list[dict]) -> str:
    lines = []
    for message in messages:
        role = message.get("role", "user").title()
        text = _message_text(message).strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n\n".join(lines)


def _extract_reply(response: dict) -> str:
    if isinstance(response.get("output_text"), str):
        return response["output_text"]

    outputs = response.get("outputs") or response.get("output") or []
    if isinstance(outputs, dict):
        outputs = [outputs]

    text_parts = []
    for output in outputs:
        if not isinstance(output, dict):
            continue

        content = output.get("content")
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("content")
                    if isinstance(text, str):
                        text_parts.append(text)

    return "\n".join(part for part in text_parts if part).strip()


def _conversation_payload(
    messages: list[dict],
    temperature: float,
    max_tokens: int,
) -> dict:
    payload = {
        "inputs": _conversation_input(messages),
        "completion_args": {
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    }

    if MISTRAL_AGENT_ID:
        payload["agent_id"] = MISTRAL_AGENT_ID
    else:
        payload["model"] = MISTRAL_MODEL
        payload["instructions"] = SYSTEM_PROMPT

    return payload

def chat_with_agent(
    user_message: str,
    conversation_history: list[dict],
    context: Optional[dict] = None,
) -> dict:
    """
    Send a message to the Mistral agent with optional face-auth context.
    Returns text response + updated history.
    """
    # Inject context (e.g. face match result) into the user message
    if context:
        ctx_str = json.dumps(context, indent=2)
        enriched_msg = f"{user_message}\n\n[System Context]:\n{ctx_str}"
    else:
        enriched_msg = user_message

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += conversation_history
    messages.append({"role": "user", "content": enriched_msg})

    response = _post_mistral_conversation(
        _conversation_payload(messages, temperature=0.7, max_tokens=512)
    )
    reply = _extract_reply(response)
    if not reply:
        raise RuntimeError("Mistral response did not include text output")

    # Update history (without system prompt)
    updated_history = conversation_history + [
        {"role": "user",      "content": user_message},
        {"role": "assistant", "content": reply},
    ]

    return {
        "reply":   reply,
        "history": updated_history,
        "model":   response.get("model", MISTRAL_MODEL),
        "usage":   response.get("usage", {}),
        "conversation_id": response.get("conversation_id") or response.get("id"),
    }


# --- Access Event Messages ---

def generate_access_message(event: str, user_id: str, confidence: float) -> str:
    """
    Ask Mistral to generate a contextual access message.
    event: 'granted' | 'denied' | 'enrolled'
    """
    prompt = (
        f"Generate a short 1-2 sentence {event} access message for user '{user_id}' "
        f"with face confidence {confidence:.1f}%. Be friendly and professional."
    )
    response = _post_mistral_conversation(
        _conversation_payload([
            {"role": "system",  "content": SYSTEM_PROMPT},
            {"role": "user",    "content": prompt},
        ], temperature=0.7, max_tokens=100)
    )
    reply = _extract_reply(response)
    if not reply:
        raise RuntimeError("Mistral response did not include text output")
    return reply


# --- Text-to-Speech ---

def text_to_speech(text: str, lang: str = "en") -> str:
    """
    Convert text to speech using gTTS.
    Returns base64-encoded MP3 audio string.
    (Swap with Mistral/ElevenLabs TTS when available for higher quality)
    """
    tts = gTTS(text=text, lang=lang, slow=False)
    audio_buffer = BytesIO()
    tts.write_to_fp(audio_buffer)
    audio_buffer.seek(0)
    audio_b64 = base64.b64encode(audio_buffer.read()).decode("utf-8")
    return audio_b64


def speak_access_event(event: str, user_id: str, confidence: float) -> dict:
    """
    Generate an access event message AND convert it to speech.
    Returns both text and audio.
    """
    message = generate_access_message(event, user_id, confidence)
    audio   = text_to_speech(message)
    return {
        "text":       message,
        "audio_b64":  audio,
        "audio_type": "audio/mp3",
    }
