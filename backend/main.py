import sys
import json
import random
from pathlib import Path

import requests
import joblib
import torch

from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from personalization.service import personalize
from personalization.features import (
    extract_preference_features,
    get_all_preference_candidates,
    get_preference_names
)
from ai_model.nlp_preprocessing import preprocess_text
from federated_learning.model import FederatedModel


app = FastAPI(title="Federated Meta-Learning AI Assistant API")

MODEL_PATH = ROOT / "ai_model" / "models" / "ai_model.pkl"
INTENTS_PATH = ROOT / "ai_model" / "intents.json"
FEEDBACK_PATH = ROOT / "data" / "user_feedback.json"

model_data = joblib.load(MODEL_PATH)

vectorizer = model_data["vectorizer"]
pattern_vectors = model_data["pattern_vectors"]
intent_tags = model_data["intent_tags"]

with open(INTENTS_PATH, "r", encoding="utf-8") as f:
    intents_data = json.load(f)

responses = {}

for intent in intents_data["intents"]:
    responses[intent["tag"]] = intent.get("responses", [])


FEDERATED_MODEL_PATH = ROOT / "models" / "federated_global_model.pt"

federated_model = FederatedModel()

federated_state = torch.load(
    FEDERATED_MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

federated_model.load_state_dict(federated_state)
federated_model.eval()


KNOWN_INTENTS = {"greeting", "reminder", "planning"}

VALID_PREFERENCES = {
    "Balanced",
    "Concise",
    "Detailed",
    "Step-by-step",
    "Technical"
}


def ask_ollama(user_message, preference="Balanced"):

    preference_instructions = {
        "Balanced": "Give a balanced and clear answer.",
        "Concise": "Give a short and concise answer.",
        "Detailed": "Give a detailed explanation with examples.",
        "Step-by-step": "Explain using numbered steps.",
        "Technical": "Give a technically accurate explanation."
    }

    instruction = preference_instructions.get(
        preference,
        preference_instructions["Balanced"]
    )

    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": "qwen2.5:3b",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful AI assistant. "
                            "Answer accurately and clearly. "
                            + instruction
                        )
                    },
                    {
                        "role": "user",
                        "content": user_message
                    }
                ],
                "stream": False
            },
            timeout=300
        )

        response.raise_for_status()

        return response.json()["message"]["content"]

    except requests.exceptions.Timeout:
        return "The AI model is taking longer than expected. Please try again."

    except requests.exceptions.ConnectionError:
        return "Ollama is not running. Please start Ollama and try again."

    except Exception as e:
        return f"AI error: {str(e)}"


class ChatRequest(BaseModel):
    message: str
    preference: str = "Balanced"


@app.get("/")
def home():
    return {
        "message": "AI Assistant Backend is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ai_model": "loaded",
        "personalization": "loaded",
        "ollama": "configured",
        "federated_model": "loaded"
    }


@app.post("/chat")
def chat(request: ChatRequest):

    user_message = request.message.strip()
    preference = request.preference

    if not user_message:
        return {
            "user_message": user_message,
            "response": "Please enter a message."
        }

    if preference not in VALID_PREFERENCES:
        preference = "Balanced"

    processed_text = preprocess_text(user_message)

    query_vector = vectorizer.transform([processed_text])

    similarities = query_vector @ pattern_vectors.T

    best_index = similarities.argmax()

    best_score = float(similarities[0, best_index])

    intent = intent_tags[best_index]

    if best_score >= 0.25 and intent in KNOWN_INTENTS:

        intent_responses = responses.get(intent, [])

        if intent_responses and preference == "Balanced":
            response = random.choice(intent_responses)
        else:
            response = ask_ollama(user_message, preference)

    else:
        response = ask_ollama(user_message, preference)
        intent = "general_qa"

    return {
        "user_message": user_message,
        "intent": intent,
        "confidence": best_score,
        "preference": preference,
        "response": response
    }


class FeedbackItem(BaseModel):
    features: list[float] = Field(min_length=8, max_length=8)
    liked: int = Field(ge=0, le=1)


class PersonalizeRequest(BaseModel):
    feedback: list[FeedbackItem]
    candidates: list[list[float]]


@app.post("/personalize")
def personalize_user(request: PersonalizeRequest):

    scores = personalize(
        [item.model_dump() for item in request.feedback],
        request.candidates
    )

    return {
        "personalization_scores": scores
    }


class FederatedPredictRequest(BaseModel):
    features: list[float] = Field(min_length=8, max_length=8)


@app.post("/federated-predict")
def federated_predict(request: FederatedPredictRequest):

    inputs = torch.tensor(
        [request.features],
        dtype=torch.float32
    )

    with torch.no_grad():
        output = federated_model(inputs)

        probabilities = torch.softmax(output, dim=1)

        prediction = int(output.argmax(dim=1).item())

    return {
        "prediction": prediction,
        "probabilities": probabilities.tolist()[0],
        "model": "Federated Global Model"
    }


class ChatFeedback(BaseModel):
    message: str
    response: str
    preference: str
    liked: int = Field(ge=0, le=1)


@app.post("/feedback")
def save_feedback(request: ChatFeedback):

    FEEDBACK_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    feedback_data = []

    if FEEDBACK_PATH.exists():
        try:
            with open(FEEDBACK_PATH, "r", encoding="utf-8") as f:
                feedback_data = json.load(f)

        except (json.JSONDecodeError, OSError):
            feedback_data = []

    features = extract_preference_features(
        request.preference
    )

    feedback_data.append({
        "message": request.message,
        "response": request.response,
        "preference": request.preference,
        "features": features,
        "liked": request.liked
    })

    with open(FEEDBACK_PATH, "w", encoding="utf-8") as f:
        json.dump(
            feedback_data,
            f,
            indent=4,
            ensure_ascii=False
        )

    return {
        "status": "success",
        "message": "Feedback saved successfully",
        "total_feedback": len(feedback_data),
        "features": features
    }


@app.get("/personalize-from-feedback")
def personalize_from_feedback():

    feedback_data = []

    if FEEDBACK_PATH.exists():
        try:
            with open(FEEDBACK_PATH, "r", encoding="utf-8") as f:
                feedback_data = json.load(f)

        except (json.JSONDecodeError, OSError):
            return {
                "status": "error",
                "message": "Feedback file could not be read."
            }

    feedback = []

    for item in feedback_data:

        if "liked" not in item:
            continue

        feedback.append({
            "features": item.get(
                "features",
                extract_preference_features(
                    item.get("preference", "Balanced")
                )
            ),
            "liked": item["liked"]
        })

    labels = {
        item["liked"]
        for item in feedback
    }

    if len(feedback) < 2 or len(labels) < 2:
        return {
            "status": "not_ready",
            "message": (
                "At least two feedback records with "
                "both like and dislike are required."
            ),
            "feedback_count": len(feedback)
        }

    candidates = get_all_preference_candidates()

    names = get_preference_names()

    scores = personalize(
        feedback,
        candidates
    )

    best_index = max(
        range(len(scores)),
        key=lambda i: scores[i]
    )

    return {
        "status": "success",
        "recommended_preference": names[best_index],
        "scores": dict(zip(names, scores)),
        "feedback_count": len(feedback)
    }