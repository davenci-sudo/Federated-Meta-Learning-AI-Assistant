import json
import re
import requests

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:3b"

ALLOWED_CATEGORIES = {
    "preferences", "education", "projects", "skills",
    "technology", "goals", "interests", "personal",
    "work", "general",
}

BLOCKED_KEYWORDS = {
    "password", "passwd", "secret", "api_key",
    "apikey", "access_token", "refresh_token",
    "private_key", "credit_card", "cvv",
}


def is_sensitive_memory(key, value):
    text = f"{key} {value}".lower()
    return any(word in text for word in BLOCKED_KEYWORDS)




def is_ambiguous_memory_statement(message):
    """Reject questions, speculation and hypothetical statements as facts."""
    text = (message or "").strip().lower()

    if not text or text.endswith("?"):
        return True

    ambiguous_patterns = (
        r"\bi think\b",
        r"\bi suppose\b",
        r"\bi guess\b",
        r"\bmaybe\b",
        r"\bperhaps\b",
        r"\bpossibly\b",
        r"\bnot sure\b",
        r"\bwhat if\b",
        r"\bhypothetically\b",
        r"\bimagine\b",
        r"\bpretend\b",
        r"\bsuppose\b",
        r"\bi might\b",
        r"\bi may\b",
        r"\bi am considering\b",
        r"\bi'm considering\b",
        r"\bi am thinking about\b",
        r"\bi'm thinking about\b",
    )

    return any(re.search(pattern, text) for pattern in ambiguous_patterns)


def should_accept_memory_update(
    message, existing_value, new_value, is_remember_command=False
):
    """Protect existing facts unless the user clearly authorizes a correction."""
    import re

    if is_ambiguous_memory_statement(message):
        return False

    if not existing_value:
        return True

    if str(existing_value).strip().casefold() == str(new_value).strip().casefold():
        return True

    if is_remember_command:
        return True

    correction_patterns = (
        r"\b(?:change|update|replace)\b.*\bmy\b.*\bto\b",
        r"\bmy\s+new\b.*\bis\b",
        r"\bactually\b.*\bmy\b.*\bis\b",
        r"\bmy\b.*\bis\s+now\b",
    )

    return any(
        re.search(pattern, message or "", re.IGNORECASE)
        for pattern in correction_patterns
    )


def extract_personal_memories(message):
    """
    Use local Qwen NLP to extract explicitly stated personal information.
    Supports open-ended topics without topic-specific hardcoded rules.
    """
    if not isinstance(message, str):
        return []

    message = message.strip()

    if not message or len(message) > 4000:
        return []

    if is_ambiguous_memory_statement(message):
        return []

    instruction_starters = (
        "explain ", "define ", "describe ", "summarize ",
        "compare ", "translate ", "calculate ", "solve ",
        "write ", "debug ", "implement ", "show me how ",
    )

    if message.casefold().startswith(instruction_starters):
        return []

    system_prompt = """
You are the personal memory extraction engine for an AI assistant.

Your job is to understand natural language and identify information
that the user explicitly shares about themselves.

Extract information from natural statements, including:
- Likes, dislikes and preferences.
- Favourite things of any kind.
- Education and learning.
- Skills and technologies.
- Hobbies and interests.
- Goals and ambitions.
- Work and experience.
- Projects and personal facts.
- Stable habits and communication preferences.

Understand natural variations such as:
"My favourite anime is Naruto."
"I love playing chess."
"I prefer dark mode."
"Remember it, I like Python."
"I'm studying Information Technology."
"I want to become an AI engineer."

Generate memory keys dynamically.
Examples:
favorite_anime, favorite_color, favorite_food,
learning_python, education, career_goal.

Do not restrict extraction to these examples.
Use short, descriptive snake_case keys.

Return ONLY valid JSON in this structure:
{
  "memories": [
    {
      "memory_key": "short_snake_case_key",
      "memory_value": "clear factual statement",
      "category": "preferences"
    }
  ]
}

Allowed categories:
preferences, education, projects, skills, technology,
goals, interests, personal, work, general.

IMPORTANT RULES:
1. Extract only information explicitly stated by the user.
2. Preserve negation and the actual meaning.
3. Do not invent or assume personal information.
4. Do not convert questions into personal facts.
5. Do not save hypothetical examples or temporary instructions.
6. Do not save information about other people as facts about the user.
7. Combine duplicate information into one memory.
8. Use consistent keys for equivalent facts.
9. Update-worthy facts must use the same key as previously stored facts.
10. Extract multiple independent personal facts when present.
11. Do not extract passwords, API keys, tokens or financial credentials.
12. If there is no clear personal information, return:
{"memories": []}

Return JSON only. No Markdown or explanations.
"""

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message},
                ],
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0,
                    "num_predict": 500,
                },
            },
            timeout=120,
        )

        response.raise_for_status()

        content = response.json().get("message", {}).get("content", "")
        data = json.loads(content)

        if not isinstance(data, dict):
            return []

        candidates = data.get("memories", [])

        if not isinstance(candidates, list):
            return []

        validated = []
        seen_keys = set()

        for item in candidates[:15]:
            if not isinstance(item, dict):
                continue

            key = str(item.get("memory_key", "")).strip().lower()
            value = str(item.get("memory_value", "")).strip()
            category = str(
                item.get("category", "general")
            ).strip().lower()

            key = re.sub(r"[^a-z0-9_]", "_", key)
            key = re.sub(r"_+", "_", key).strip("_")

            if not re.fullmatch(r"[a-z0-9_]{2,100}", key):
                continue

            if not value or len(value) > 1000:
                continue

            # Reject placeholder and missing-information responses.
            value_lower = value.casefold().strip()
            placeholder_phrases = (
                "i do not have specific information",
                "i don't have specific information",
                "i do not have information",
                "i don't have information",
                "not provided",
                "not specified",
                "not available",
                "no information available",
                "information is unavailable",
                "unknown",
                "unspecified",
                "i don't know",
                "i do not know",
            )

            if any(phrase in value_lower for phrase in placeholder_phrases):
                continue

            if key in seen_keys:
                continue

            if category not in ALLOWED_CATEGORIES:
                category = "general"

            if is_sensitive_memory(key, value):
                continue

            seen_keys.add(key)

            validated.append({
                "memory_key": key,
                "memory_value": value,
                "category": category,
            })

        return validated

    except (
        requests.RequestException,
        ValueError,
        TypeError,
        AttributeError,
    ):
        return []
