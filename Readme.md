# FaceAuth AI API

A FastAPI project combining face recognition and Mistral AI chat capabilities.

## Overview

This application exposes a REST API with:
- AI chat powered by Mistral
- Text-to-speech generation
- Placeholder routers for face recognition and health checks

## Requirements

Required Python packages are listed in `requirements.txt` and include:
- `fastapi`
- `uvicorn`
- `deepface`
- `opencv-python-headless`
- `mistralai`
- `gTTS`
- `python-dotenv`
- `pydantic`

## Installation

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## API Endpoints

### Chat

- `POST /api/v1/chat/message`
  - Send a user message to the Mistral AI agent.
  - Request body:
    ```json
    {
      "message": "Hello",
      "history": [],
      "context": null
    }
    ```
  - Response:
    - `success`: boolean
    - plus the AI response payload returned from `chat_with_agent`

- `POST /api/v1/chat/speak`
  - Convert text to speech and return base64-encoded MP3.
  - Request body:
    ```json
    {
      "text": "Hello world",
      "lang": "en"
    }
    ```
  - Response:
    - `success`: boolean
    - `audio_b64`: base64 MP3 audio
    - `audio_type`: `audio/mp3`

## Project Structure

- `main.py` — FastAPI app setup and router registration
- `app/routers/chat.py` — chat and text-to-speech routes
- `app/routers/face.py` — face recognition router placeholder
- `app/routers/health.py` — health check router placeholder
- `app/services/face_service.py` — face recognition service placeholder
- `app/services/mistral_service.py` — Mistral service placeholder

## Notes

- The face recognition and health routers are included in `main.py` but have no route logic in the current codebase.
- The chat router is the primary implemented feature in this repo.
- Add a `.env` file if you need to configure API keys or service credentials for Mistral or other providers.
- Mistral chat calls use `https://api.mistral.ai/v1/conversations`.
- Optional Mistral settings:
  ```env
  MISTRAL_API_KEY=your_api_key_here
  MISTRAL_MODEL=mistral-large-latest
  MISTRAL_AGENT_ID=your_agent_id_here
  ```
  If `MISTRAL_AGENT_ID` is set, requests are sent to that agent. Otherwise the service sends the configured model and system instructions directly.

## Contribution

1. Install dependencies
2. Run the server
3. Extend `app/routers/face.py` and `app/services/face_service.py` for face recognition
4. Add health endpoints in `app/routers/health.py`
