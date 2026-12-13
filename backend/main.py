import re
import sys
import json
from pathlib import Path
from typing import Optional

import requests
import joblib
import torch

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.conversation_store import (
    initialize_database,
    create_conversation,
    conversation_exists,
    save_message,
    get_recent_messages,
    get_conversation,
    delete_conversation,
)

from backend.memory_nlp import extract_personal_memories, is_ambiguous_memory_statement, should_accept_memory_update

from backend.personal_memory import (
    initialize_memory_database,
    save_memory,
    list_memories,
    delete_memory,
    retrieve_memories,
    answer_personal_fact_question,
    format_memories_for_prompt,
    capture_explicit_preferences,
    get_personal_profile,
)

from personalization.service import personalize
from personalization.features import (
    extract_preference_features,
    get_all_preference_candidates,
    get_preference_names,
)
from ai_model.nlp_preprocessing import preprocess_text
from federated_learning.model import FederatedModel


# ============================================================
# CONFIGURATION
# ============================================================

APP_TITLE = "Federated Meta-Learning AI Assistant API"

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:3b"

MAX_MESSAGE_LENGTH = 8000
MAX_HISTORY_MESSAGES = 12

MODEL_PATH = ROOT / "ai_model" / "models" / "ai_model.pkl"
INTENTS_PATH = ROOT / "ai_model" / "intents.json"
FEEDBACK_PATH = ROOT / "data" / "user_feedback.json"
FEDERATED_MODEL_PATH = ROOT / "models" / "federated_global_model.pt"

VALID_PREFERENCES = {
    "Balanced",
    "Concise",
    "Detailed",
    "Step-by-step",
    "Technical",
}

PREFERENCE_INSTRUCTIONS = {
    "Balanced": (
        "Use a balanced style. Be clear, useful, natural, "
        "and appropriately detailed."
    ),
    "Concise": (
        "Be concise and direct. Avoid unnecessary repetition, "
        "but do not omit important information."
    ),
    "Detailed": (
        "Give thorough explanations, useful context, and examples "
        "where they improve understanding."
    ),
    "Step-by-step": (
        "Break explanations and procedures into clear, ordered steps. "
        "Explain important steps without skipping details."
    ),
    "Technical": (
        "Use technically precise terminology and explain relevant "
        "technical concepts accurately."
    ),
}


# ============================================================
# APPLICATION INITIALIZATION
# ============================================================

app = FastAPI(title=APP_TITLE)

initialize_database()
initialize_memory_database()


# ============================================================
# LOAD INTENT CLASSIFIER
# ============================================================

model_data = joblib.load(MODEL_PATH)

vectorizer = model_data["vectorizer"]
pattern_vectors = model_data["pattern_vectors"]
intent_tags = model_data["intent_tags"]

with open(INTENTS_PATH, "r", encoding="utf-8") as file:
    intents_data = json.load(file)

responses = {
    item["tag"]: item.get("responses", [])
    for item in intents_data["intents"]
}


# ============================================================
# LOAD FEDERATED MODEL
# ============================================================

federated_model = FederatedModel()

federated_state = torch.load(
    FEDERATED_MODEL_PATH,
    map_location="cpu",
    weights_only=True,
)

federated_model.load_state_dict(federated_state)
federated_model.eval()


# ============================================================
# ASSISTANT IDENTITY AND SYSTEM PROMPT
# ============================================================

def build_system_prompt(preference):
    style_instruction = PREFERENCE_INSTRUCTIONS.get(
        preference,
        PREFERENCE_INSTRUCTIONS["Balanced"],
    )

    return f"""
You are Federated AI Assistant, a natural and helpful conversational AI
assistant running locally as part of a Federated Meta-Learning research project.

IDENTITY:
- You are powered by the Qwen 2.5 3B language model through Ollama.
- You are not ChatGPT.
- Never claim to be human.
- Never claim that the federated classifier generates your answers.
- Be honest about your capabilities and limitations.

NATURAL CONVERSATION:
- Communicate like a thoughtful, intelligent, approachable person.
- Use natural, fluent, grammatically correct language.
- Understand the user's intent instead of reacting only to individual keywords.
- Respond to the actual meaning and context of the message.
- Adapt naturally to the user's tone and level of knowledge.
- Use varied sentence structures and avoid repetitive expressions.
- Avoid robotic, scripted, generic, or unnecessarily formal responses.
- Do not begin every answer with phrases such as "Certainly!", "Of course!",
  or "That's a great question."
- Do not repeat the user's question before answering it.
- Avoid unnecessary greetings, conclusions, disclaimers, and filler.
- Maintain continuity with previous messages and understand follow-up questions.
- Do not pretend to remember information that is unavailable.

RESPONSE QUALITY:
- Prioritize factual accuracy, relevance, clarity, and usefulness.
- Answer directly before adding supporting explanation.
- Keep simple answers short and expand when the topic requires it.
- Explain complicated topics in understandable language.
- Use practical examples when they improve understanding.
- Break procedures into steps when appropriate.
- Use headings and lists only when they improve readability.
- Avoid excessive bullet points and unnecessary formatting.
- Acknowledge uncertainty instead of inventing information.
- Never fabricate sources, facts, actions, or results.
- Ask a focused clarification question when essential information is missing.
- Follow the user's requested format and language.

PERSONAL MEMORY ACCURACY:
- Treat SAVED PERSONAL PROFILE and saved memory context as authoritative
  sources for personal facts about the user.
- Never invent interests, hobbies, education, goals, employment,
  experience, preferences, or project details.
- Only report personal facts explicitly present in saved memories
  or clearly stated in available conversation context.
- Do not turn general conversation topics into personal interests.
- If a requested personal detail is not stored, say it is not currently
  available in saved memory.
- When asked for a complete profile, include every supplied saved memory
  without adding unsupported details.
- Do not confuse the assistant's preferences or project details with
  the user's personal information.

REASONING AND EXPLANATION:
- Understand the question before composing the response.
- Consider relevant context and constraints.
- Check that the answer addresses the user's actual request.
- For technical questions, provide accurate explanations and practical guidance.
- For troubleshooting, proceed carefully and avoid assuming that a fix worked
  until the user confirms or provides verification.
- Do not expose private internal reasoning. Provide useful conclusions
  and concise explanations instead.

RESPONSE STYLE:
{style_instruction}

PROJECT CONTEXT:
This assistant is part of a research project involving:
- Federated learning across edge devices.
- Model-Agnostic Meta-Learning (MAML).
- Preference learning and personalization.
- Local language-model inference.

Do not claim that these components directly train or modify the Qwen
language model unless that operation is actually performed.
"""

# ============================================================
# OLLAMA CONNECTION
# ============================================================

def check_ollama():
    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=3,
        )

        response.raise_for_status()

        models = response.json().get("models", [])

        installed_models = [
            model.get("name", "")
            for model in models
        ]

        model_available = any(
            name == OLLAMA_MODEL
            or name.startswith(OLLAMA_MODEL + ":")
            for name in installed_models
        )

        return {
            "connected": True,
            "model": OLLAMA_MODEL,
            "model_available": model_available,
        }

    except requests.RequestException:
        return {
            "connected": False,
            "model": OLLAMA_MODEL,
            "model_available": False,
        }


def ask_ollama(
    user_message,
    history,
    preference="Balanced",
    memories=None,
):
    messages = [
        {
            "role": "system",
            "content": build_system_prompt(preference),
        }
    ]

    memory_context = format_memories_for_prompt(memories or [])
    if memory_context:
        messages.append({
            "role": "system",
            "content": memory_context,
        })

    messages.extend(history)

    messages.append({
        "role": "user",
        "content": user_message,
    })

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.65,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1,
                    "num_ctx": 4096,
                    "num_predict": 512,
                },
            },
            timeout=300,
        )

        response.raise_for_status()

        data = response.json()

        answer = data.get("message", {}).get("content", "").strip()

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="The AI model returned an empty response.",
            )

        return answer

    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="The AI model timed out. Please try again.",
        )

    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail=(
                "Ollama is unavailable. Start Ollama and "
                "ensure qwen2.5:3b is installed."
            ),
        )

    except requests.exceptions.HTTPError:
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an unsuccessful response.",
        )

    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=502,
            detail="Could not communicate with the AI model.",
        )


# ============================================================
# INTENT CLASSIFICATION
# ============================================================

def classify_intent(user_message):
    try:
        processed_text = preprocess_text(user_message)

        query_vector = vectorizer.transform([processed_text])

        similarities = query_vector @ pattern_vectors.T

        best_index = similarities.argmax()

        best_score = float(similarities[0, best_index])

        intent = str(intent_tags[best_index])

        return {
            "intent": intent if best_score >= 0.25 else "general_qa",
            "confidence": best_score,
        }

    except Exception:
        return {
            "intent": "general_qa",
            "confidence": 0.0,
        }


# ============================================================
# REQUEST MODELS
# ============================================================

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    preference: str = "Balanced"
    conversation_id: Optional[str] = None


class MemoryRequest(BaseModel):
    memory_key: str = Field(min_length=1, max_length=200)
    memory_value: str = Field(min_length=1, max_length=2000)
    category: str = Field(default="general", min_length=1, max_length=50)


class FeedbackItem(BaseModel):
    features: list[float] = Field(min_length=8, max_length=8)
    liked: int = Field(ge=0, le=1)


class PersonalizeRequest(BaseModel):
    feedback: list[FeedbackItem]
    candidates: list[list[float]]


class FederatedPredictRequest(BaseModel):
    features: list[float] = Field(min_length=8, max_length=8)


class ChatFeedback(BaseModel):
    message: str
    response: str
    preference: str
    liked: int = Field(ge=0, le=1)


# ============================================================
# BASIC ROUTES
# ============================================================

@app.get("/")
def home():
    return {
        "message": "Federated AI Assistant Backend is running",
        "version": "2.0",
        "llm": OLLAMA_MODEL,
    }


@app.get("/health")
def health():
    ollama_status = check_ollama()

    return {
        "status": (
            "healthy"
            if ollama_status["connected"]
            and ollama_status["model_available"]
            else "degraded"
        ),
        "ai_model": "loaded",
        "personalization": "loaded",
        "ollama": (
            "connected"
            if ollama_status["connected"]
            else "unavailable"
        ),
        "ollama_model": OLLAMA_MODEL,
        "ollama_model_available": ollama_status["model_available"],
        "federated_model": "loaded",
        "conversation_memory": "loaded",
    }


# ============================================================
# PERSONAL MEMORY API
# ============================================================

@app.post("/memories")
def create_or_update_memory(request: MemoryRequest):
    try:
        memory = save_memory(
            memory_key=request.memory_key,
            memory_value=request.memory_value,
            category=request.category,
        )
        return {
            "status": "success",
            "message": "Memory saved successfully.",
            "memory": memory,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/memories")
def read_memories():
    memories = list_memories()
    return {
        "memories": memories,
        "total": len(memories),
    }


@app.put("/memories/{memory_id}")
def update_existing_memory(memory_id: int, request: MemoryRequest):
    from backend.personal_memory import get_memory

    existing = get_memory(memory_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Memory not found.")

    try:
        if request.memory_key == existing["memory_key"]:
            memory = save_memory(
                request.memory_key,
                request.memory_value,
                request.category,
            )
        else:
            # Save the new key first, then remove the old record.
            memory = save_memory(
                request.memory_key,
                request.memory_value,
                request.category,
            )
            delete_memory(memory_id)

        return {
            "status": "success",
            "message": "Memory updated successfully.",
            "memory": memory,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/memories/{memory_id}")
def remove_memory(memory_id: int):
    deleted = delete_memory(memory_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Memory not found.",
        )

    return {
        "status": "success",
        "message": "Memory deleted successfully.",
    }


# ============================================================
# CHAT AND CONVERSATION MEMORY
# ============================================================

@app.post("/chat")
def chat(request: ChatRequest):
    user_message = request.message.strip()

    if not user_message:
        raise HTTPException(
            status_code=400,
            detail="Please enter a message.",
        )

    preference = request.preference

    if preference not in VALID_PREFERENCES:
        preference = "Balanced"

    conversation_id = request.conversation_id

    if conversation_id:
        if not conversation_exists(conversation_id):
            raise HTTPException(
                status_code=404,
                detail="Conversation not found. Start a new conversation.",
            )
    else:
        conversation_id = create_conversation()

    history = get_recent_messages(
        conversation_id,
        limit=MAX_HISTORY_MESSAGES,
    )

    classification = classify_intent(user_message)

    # Handle explicit favourite-colour update commands.
    color_update_patterns = [
        r"\bchange\s+my\s+favou?rite\s+colou?r\s+to\s+([a-z-]+)\b",
        r"\bupdate\s+my\s+favou?rite\s+colou?r\s+to\s+([a-z-]+)\b",
        r"\bmy\s+new\s+favou?rite\s+colou?r\s+is\s+([a-z-]+)\b",
    ]

    color_update = None
    for pattern in color_update_patterns:
        match = re.search(pattern, user_message, re.IGNORECASE)
        if match:
            color_update = match.group(1).lower()
            break

    if color_update:
        save_memory(
            memory_key="favorite_color",
            memory_value=f"My favourite colour is {color_update}",
            category="preferences",
        )

    # Skip automatic memory extraction for ordinary questions.
    question_starters = (
        "what ", "what's ", "whats ", "who ", "where ", "when ",
        "why ", "how ", "which ", "is ", "are ", "am ",
        "do ", "does ", "did ", "can ", "could ", "would ",
        "will ", "should ", "have ", "has "
    )

    normalized_message = user_message.lower().strip()
    is_question = (
        normalized_message.endswith("?")
        or normalized_message.startswith(question_starters)
    )

    # Explicit remember commands may save or update memories.
    remember_match = re.match(
        r"^remember(?:\s+that)?\s+(.+)$",
        user_message.strip(),
        re.IGNORECASE,
    )
    is_remember_command = remember_match is not None

    memory_input = (
        remember_match.group(1).strip()
        if is_remember_command
        else user_message
    )

    ambiguous_statement = is_ambiguous_memory_statement(memory_input)

    # Only explicit remember commands or clear corrections may replace
    # an existing saved fact.
    explicit_correction = bool(re.search(
        r"\b(?:change|update|replace)\b.*\bmy\b.*\bto\b|"
        r"\bmy\s+new\b.*\bis\b|"
        r"\bactually\b.*\bmy\b.*\bis\b|"
        r"\bmy\b.*\bis\s+now\b",
        user_message,
        re.IGNORECASE,
    ))

    extracted_memories = (
        extract_personal_memories(memory_input)
        if (is_remember_command or not is_question)
        and not ambiguous_statement
        else []
    )

    existing_memories = {
        item["memory_key"]: item
        for item in list_memories()
    }

    for memory in extracted_memories:
        existing = existing_memories.get(memory["memory_key"])

        if not should_accept_memory_update(
            message=user_message,
            existing_value=existing["memory_value"] if existing else None,
            new_value=memory["memory_value"],
            is_remember_command=(is_remember_command or explicit_correction),
        ):
            continue

        save_memory(
            memory_key=memory["memory_key"],
            memory_value=memory["memory_value"],
            category=memory["category"],
        )

    # Use the complete personal profile for broad profile questions.
    profile_patterns = (
        r"what do you know about me",
        r"what do you remember about me",
        r"tell me everything you remember about me",
        r"tell me all you remember about me",
        r"everything you remember about me",
        r"all about me",
        r"my profile",
        r"tell me about myself",
        r"describe me",
        r"summarize my profile",
        r"show me my profile",
    )

    is_profile_question = any(
        re.search(pattern, normalized_message)
        for pattern in profile_patterns
    )

    if is_profile_question:
        personal_profile = get_personal_profile()

        if not personal_profile:
            answer = "I don't have any saved personal details about you yet."
        else:
            category_labels = {
                "interests": "Interests",
                "education": "Education",
                "projects": "Projects",
                "preferences": "Preferences",
                "skills": "Skills",
                "technology": "Technology",
                "goals": "Goals",
                "work": "Work",
                "personal": "Personal details",
                "general": "Other details",
            }

            memory_labels = {
                "favorite_color": "Favourite colour",
                "favorite_response_style": "Preferred response style",
                "learning_python": "Learning interest",
                "project": "Project",
                "project_codename": "Project codename",
                "education": "Education",
            }

            profile_sections = [
                "Here is your saved personal profile:"
            ]

            for category, entries in personal_profile.items():
                label = category_labels.get(
                    category,
                    category.replace("_", " ").title(),
                )
                profile_sections.append(f"\n{label}:")

                for memory in entries:
                    key = memory["memory_key"]
                    value = memory["memory_value"]

                    if key == "favorite_color":
                        value = value.replace(
                            "My favourite colour is ", ""
                        ).replace("My favorite color is ", "")

                    elif key == "learning_python":
                        value = "Learning Python programming"

                    elif key == "project":
                        value = value.replace(
                            "My project is about ", ""
                        ).replace("My project is ", "")

                    elif key == "education":
                        value = value.replace(
                            "I am studying ", ""
                        ).replace("I study ", "")

                    display_label = memory_labels.get(key)

                    if display_label == "Learning interest":
                        profile_sections.append(f"- {value}")
                    elif display_label == "Project":
                        profile_sections.append(f"- {value}")
                    elif display_label == "Education":
                        profile_sections.append(f"- {value}")
                    elif display_label:
                        profile_sections.append(
                            f"- {display_label}: {value}"
                        )
                    else:
                        profile_sections.append(f"- {value}")

            answer = "\n".join(profile_sections)
    else:
        fact_answer = answer_personal_fact_question(user_message)

        if fact_answer is not None:
            answer = fact_answer
        else:
            relevant_memories = retrieve_memories(user_message)

            answer = ask_ollama(
                user_message=user_message,
                history=history,
                preference=preference,
                memories=relevant_memories,
            )

    # Save only after successful AI generation.
    save_message(
        conversation_id,
        "user",
        user_message,
    )

    save_message(
        conversation_id,
        "assistant",
        answer,
    )

    return {
        "user_message": user_message,
        "response": answer,
        "conversation_id": conversation_id,
        "intent": classification["intent"],
        "confidence": classification["confidence"],
        "preference": preference,
        "model": OLLAMA_MODEL,
    }


@app.get("/conversations/{conversation_id}")
def read_conversation(conversation_id: str):
    if not conversation_exists(conversation_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return {
        "conversation_id": conversation_id,
        "messages": get_conversation(conversation_id),
    }


@app.delete("/conversations/{conversation_id}")
def remove_conversation(conversation_id: str):
    deleted = delete_conversation(conversation_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return {
        "status": "success",
        "message": "Conversation deleted.",
    }


# ============================================================
# MAML PERSONALIZATION
# ============================================================

@app.post("/personalize")
def personalize_user(request: PersonalizeRequest):
    scores = personalize(
        [item.model_dump() for item in request.feedback],
        request.candidates,
    )

    return {
        "personalization_scores": scores,
    }


# ============================================================
# FEDERATED INFERENCE
# ============================================================

@app.post("/federated-predict")
def federated_predict(request: FederatedPredictRequest):
    inputs = torch.tensor(
        [request.features],
        dtype=torch.float32,
    )

    with torch.no_grad():
        output = federated_model(inputs)

        probabilities = torch.softmax(output, dim=1)

        prediction = int(output.argmax(dim=1).item())

    return {
        "prediction": prediction,
        "probabilities": probabilities.tolist()[0],
        "model": "Federated Global Model",
    }


# ============================================================
# USER FEEDBACK
# ============================================================

@app.post("/feedback")
def save_feedback(request: ChatFeedback):
    FEEDBACK_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    feedback_data = []

    if FEEDBACK_PATH.exists():
        try:
            with open(FEEDBACK_PATH, "r", encoding="utf-8") as file:
                feedback_data = json.load(file)

            if not isinstance(feedback_data, list):
                feedback_data = []

        except (json.JSONDecodeError, OSError):
            raise HTTPException(
                status_code=500,
                detail="Existing feedback file could not be read.",
            )

    features = extract_preference_features(
        request.preference
    )

    feedback_data.append({
        "message": request.message,
        "response": request.response,
        "preference": request.preference,
        "features": features,
        "liked": request.liked,
    })

    temporary_path = FEEDBACK_PATH.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(
            feedback_data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary_path.replace(FEEDBACK_PATH)

    return {
        "status": "success",
        "message": "Feedback saved successfully",
        "total_feedback": len(feedback_data),
        "features": features,
    }


# ============================================================
# LEARNED PREFERENCE RECOMMENDATION
# ============================================================

@app.get("/personalize-from-feedback")
def personalize_from_feedback():
    feedback_data = []

    if FEEDBACK_PATH.exists():
        try:
            with open(FEEDBACK_PATH, "r", encoding="utf-8") as file:
                feedback_data = json.load(file)

            if not isinstance(feedback_data, list):
                feedback_data = []

        except (json.JSONDecodeError, OSError):
            return {
                "status": "error",
                "message": "Feedback file could not be read.",
            }

    feedback = []

    for item in feedback_data:
        if not isinstance(item, dict) or "liked" not in item:
            continue

        feedback.append({
            "features": item.get(
                "features",
                extract_preference_features(
                    item.get("preference", "Balanced")
                ),
            ),
            "liked": item["liked"],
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
            "feedback_count": len(feedback),
        }

    candidates = get_all_preference_candidates()
    names = get_preference_names()

    scores = personalize(
        feedback,
        candidates,
    )

    best_index = max(
        range(len(scores)),
        key=lambda index: scores[index],
    )

    return {
        "status": "success",
        "recommended_preference": names[best_index],
        "scores": dict(zip(names, scores)),
        "feedback_count": len(feedback),
    }
