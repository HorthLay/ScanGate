"""
Face Recognition Service
Uses DeepFace for embedding extraction + cosine similarity for matching.
Embeddings are stored as JSON files (swap with PostgreSQL/pgvector in production).
"""
import os
import json
import base64
import numpy as np
from io import BytesIO
from pathlib import Path
from PIL import Image
from deepface import DeepFace
from typing import Optional

DB_PATH = Path("face_db")
DB_PATH.mkdir(exist_ok=True)

MODEL_NAME   = "Facenet512"   # High accuracy embedding model
DETECTOR     = "retinaface"   # Best face detector
THRESHOLD    = 0.40           # Cosine distance threshold (lower = stricter)


def _decode_image(b64_image: str) -> np.ndarray:
    """Decode base64 image string to numpy array."""
    # Strip data URL prefix if present
    if "," in b64_image:
        b64_image = b64_image.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_image)
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    return np.array(img)


def _embedding_path(user_id: str) -> Path:
    return DB_PATH / f"{user_id}.json"


def enroll_face(user_id: str, b64_image: str) -> dict:
    """
    Extract face embedding and save it for this user.
    Multiple enrollments are averaged for robustness.
    """
    img_array = _decode_image(b64_image)

    result = DeepFace.represent(
        img_path=img_array,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR,
        enforce_detection=True,
    )
    new_embedding = np.array(result[0]["embedding"])

    path = _embedding_path(user_id)
    if path.exists():
        # Average existing embeddings for better accuracy
        existing = json.loads(path.read_text())
        stored   = np.array(existing["embedding"])
        count    = existing.get("count", 1)
        averaged = (stored * count + new_embedding) / (count + 1)
        data = {"embedding": averaged.tolist(), "count": count + 1}
    else:
        data = {"embedding": new_embedding.tolist(), "count": 1}

    path.write_text(json.dumps(data))
    return {"status": "enrolled", "user_id": user_id, "count": data["count"]}


def verify_face(user_id: str, b64_image: str) -> dict:
    """
    Compare incoming face against stored embedding.
    Returns is_match, confidence score, and decision reason.
    """
    path = _embedding_path(user_id)
    if not path.exists():
        return {
            "is_match":   False,
            "confidence": 0.0,
            "reason":     "User not enrolled",
            "user_id":    user_id,
        }

    img_array = _decode_image(b64_image)
    result = DeepFace.represent(
        img_path=img_array,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR,
        enforce_detection=True,
    )
    incoming = np.array(result[0]["embedding"])

    stored_data  = json.loads(path.read_text())
    stored_embed = np.array(stored_data["embedding"])

    # Cosine similarity
    dot   = np.dot(incoming, stored_embed)
    norm  = np.linalg.norm(incoming) * np.linalg.norm(stored_embed)
    cosine_sim  = float(dot / (norm + 1e-10))
    cosine_dist = 1.0 - cosine_sim

    is_match   = cosine_dist < THRESHOLD
    confidence = round(cosine_sim * 100, 2)

    return {
        "is_match":      is_match,
        "confidence":    confidence,
        "cosine_distance": round(cosine_dist, 4),
        "threshold":     THRESHOLD,
        "reason":        "Face matched" if is_match else "Face did not match",
        "user_id":       user_id,
    }


def identify_face(b64_image: str, top_k: int = 3) -> dict:
    """
    Identify who this person is from ALL enrolled users.
    Returns ranked matches.
    """
    img_array = _decode_image(b64_image)
    result = DeepFace.represent(
        img_path=img_array,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR,
        enforce_detection=True,
    )
    incoming = np.array(result[0]["embedding"])

    matches = []
    for db_file in DB_PATH.glob("*.json"):
        user_id     = db_file.stem
        stored_data = json.loads(db_file.read_text())
        stored      = np.array(stored_data["embedding"])

        dot  = np.dot(incoming, stored)
        norm = np.linalg.norm(incoming) * np.linalg.norm(stored)
        sim  = float(dot / (norm + 1e-10))
        dist = 1.0 - sim

        matches.append({
            "user_id":    user_id,
            "confidence": round(sim * 100, 2),
            "distance":   round(dist, 4),
            "is_match":   dist < THRESHOLD,
        })

    matches.sort(key=lambda x: x["confidence"], reverse=True)
    best = matches[0] if matches else None

    return {
        "identified":  best["user_id"] if best and best["is_match"] else None,
        "is_match":    best["is_match"] if best else False,
        "top_matches": matches[:top_k],
    }


def delete_enrollment(user_id: str) -> dict:
    path = _embedding_path(user_id)
    if path.exists():
        path.unlink()
        return {"status": "deleted", "user_id": user_id}
    return {"status": "not_found", "user_id": user_id}
