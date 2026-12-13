import re
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "conversations.db"

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "am",
    "i", "me", "my", "mine", "you", "your", "we", "our",
    "to", "of", "in", "on", "at", "for", "and", "or",
    "that", "this", "it", "with", "about", "from",
    "what", "which", "who", "when", "where", "how",
    "do", "does", "did", "remember", "know", "tell",
}


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_memory_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_key TEXT NOT NULL UNIQUE,
                memory_value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_category
            ON memories(category)
        """)


def normalize_key(value):
    return " ".join(value.strip().lower().split())


def save_memory(memory_key, memory_value, category="general"):
    memory_key = normalize_key(memory_key)
    memory_value = memory_value.strip()
    category = category.strip().lower() or "general"

    if not memory_key or not memory_value:
        raise ValueError("Memory key and value cannot be empty.")

    if len(memory_key) > 200:
        raise ValueError("Memory key is too long.")

    if len(memory_value) > 2000:
        raise ValueError("Memory value is too long.")

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO memories (memory_key, memory_value, category)
            VALUES (?, ?, ?)
            ON CONFLICT(memory_key) DO UPDATE SET
                memory_value = excluded.memory_value,
                category = excluded.category,
                updated_at = CURRENT_TIMESTAMP
        """, (memory_key, memory_value, category))

        row = connection.execute(
            "SELECT * FROM memories WHERE memory_key = ?",
            (memory_key,)
        ).fetchone()

    return dict(row)


def list_memories():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT id, memory_key, memory_value, category,
                   created_at, updated_at
            FROM memories
            ORDER BY updated_at DESC, id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_memory(memory_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM memories WHERE id = ?",
            (memory_id,)
        ).fetchone()

    return dict(row) if row else None


def delete_memory(memory_id):
    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM memories WHERE id = ?",
            (memory_id,)
        )

    return cursor.rowcount > 0


def retrieve_memories(query, limit=5):
    """Retrieve relevant personal memories using contextual topic matching."""
    memories = list_memories()
    query_words = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))

    personal_references = {
        "my", "me", "mine", "i", "user", "personal", "profile"
    }
    memory_intents = {
        "what", "which", "who", "where", "when", "why", "how",
        "tell", "remember", "know", "list", "describe", "recall", "show"
    }

    if not query_words.intersection(personal_references):
        return []

    if not query_words.intersection(memory_intents):
        return []

    broad_intents = {
        "remember", "know", "tell", "list", "describe", "recall", "show"
    }
    broad_topics = {
        "everything", "all", "profile", "information", "interests"
    }

    if (
        query_words.intersection(broad_intents)
        and query_words.intersection(broad_topics)
    ):
        return memories[:max(1, min(limit, 20))]

    ignored_words = {
        "what", "which", "who", "where", "when", "why", "how",
        "is", "are", "am", "do", "does", "did", "the", "a", "an",
        "my", "me", "mine", "i", "you", "your", "it", "about", "tell",
        "please", "remember", "know", "have", "has", "had",
        "favorite", "favourite", "like", "likes", "love", "loves",
        "prefer", "preferences", "preference", "user", "personal",
        "information", "profile"
    }

    topic_words = query_words - ignored_words

    if not topic_words:
        return []

    scored = []

    for memory in memories:
        key_words = set(re.findall(
            r"[a-zA-Z0-9]+", memory["memory_key"].lower()
        )) - ignored_words

        value_words = set(re.findall(
            r"[a-zA-Z0-9]+", memory["memory_value"].lower()
        ))

        # A memory key must match the complete requested topic.
        key_match = bool(key_words) and key_words.issubset(topic_words)

        # Value-only matches require at least two meaningful words.
        value_match = topic_words & value_words

        if key_match:
            score = 12 + (2 * len(value_match))
        elif len(value_match) >= 2:
            score = 2 * len(value_match)
        else:
            continue

        scored.append((score, memory))

    scored.sort(
        key=lambda item: (item[0], item[1]["updated_at"]),
        reverse=True,
    )

    return [
        memory for score, memory in scored[:max(1, min(limit, 20))]
    ]



def answer_personal_fact_question(query):
    """Answer personal fact questions using saved memory keys."""
    if not query:
        return None

    q = query.lower().replace("?", "'").strip()

    # Only answer saved facts when the user explicitly asks for recall.
    fact_question = bool(re.match(
        r"^(what|which|who|where|when|tell me|do you know|remember|recall|show me)\b",
        q
    )) or bool(re.match(
        r"^(is|are)\b", q
    )) and "anime" in q and ("codename" in q or "code name" in q or "name of my project" in q)
    if not fact_question:
        return None
    memories = list_memories()

    # Broad personal-memory recall uses the filtered profile.
    broad_recall = any(phrase in q for phrase in (
        "everything", "all about me", "my profile", "about myself"
    ))

    if broad_recall:
        profile = get_personal_profile()
        facts = [
            (item["memory_key"], item["memory_value"])
            for entries in profile.values()
            for item in entries
        ]

        if not facts:
            return "I don't have any reliable personal facts saved yet."

        lines = ["Here's what I remember about you:"]
        lines.extend(
            f"- {key.replace('_', ' ').title()}: {value}"
            for key, value in facts
        )
        return "\n".join(lines)

    def key_of(memory):
        return str(memory.get("memory_key", "")).lower().replace("-", "_")

    def find_memory(*keys):
        for wanted in keys:
            for memory in memories:
                if key_of(memory) == wanted:
                    return memory
        return None

    def clean(value):
        return str(value).strip().rstrip(" .")

    if ("codename" in q or "code name" in q or "name of my project" in q) and "anime" in q:
        codename_memory = find_memory("project_codename", "codename")
        anime_memory = find_memory("favorite_anime", "favourite_anime")

        if codename_memory and anime_memory:
            anime_value = re.sub(
                r"^(my\\s+)?favou?rite\\s+anime\\s+is\\s+",
                "",
                clean(anime_memory["memory_value"]),
                flags=re.I
            )
            return (
                "Your project codename is "
                + clean(codename_memory["memory_value"])
                + ". Your favourite anime is "
                + anime_value
                + "."
            )

    if "codename" in q or "code name" in q:
        m = find_memory("project_codename", "codename")
        return "Your project codename is " + clean(m["memory_value"]) + "." if m else None

    if "anime" in q:
        m = find_memory("favorite_anime", "favourite_anime")
        if not m:
            return None
        value = re.sub(r"^(my\s+)?favou?rite\s+anime\s+is\s+", "", clean(m["memory_value"]), flags=re.I)
        return "Your favourite anime is " + value + "."

    if "colour" in q or "color" in q:
        m = find_memory("favorite_color", "favourite_color", "favorite_colour", "favourite_colour")
        if not m:
            return None
        value = re.sub(r"^(my\s+)?favou?rite\s+colou?r\s+is\s+", "", clean(m["memory_value"]), flags=re.I)
        return "Your favourite colour is " + value + "."

    if any(word in q for word in ("studying", "study", "education", "degree", "course")):
        m = find_memory("education", "study", "studies")
        if not m:
            return None
        value = re.sub(r"^(i am|i'm)\s+studying\s+", "", clean(m["memory_value"]), flags=re.I)
        return "You are studying " + value + "."

    if "project" in q:
        m = find_memory("project")
        if not m:
            return None
        value = re.sub(r"^my\s+project\s+is\s+about\s+", "", clean(m["memory_value"]), flags=re.I)
        return "Your project is about " + value + "."

    if not any(token in q for token in ("my ", " me ", "i am", "i'm", "mine")):
        return None

    matches = retrieve_memories(query, limit=1)
    if not matches:
        return None

    m = matches[0]
    value = clean(m["memory_value"])
    key = key_of(m)

    if key.startswith(("favorite_", "favourite_")):
        topic = key.split("_", 1)[1].replace("_", " ")
        value = re.sub(r"^(my\s+)?favou?rite\s+.+?\s+is\s+", "", value, flags=re.I)
        return "Your favourite " + topic + " is " + value + "."

    return "Your saved information says: " + value
def format_memories_for_prompt(memories):
    if not memories:
        return ""

    lines = [
        "RELEVANT SAVED USER MEMORIES:",
        "These are user-provided saved facts. Use them only when relevant.",
        "Do not invent additional personal facts.",
    ]

    for memory in memories:
        lines.append(
            f"- [{memory['category']}] "
            f"{memory['memory_key']}: {memory['memory_value']}"
        )

    return "\n".join(lines)


def capture_explicit_preferences(message):
    """Preserve compatibility with existing explicit preference handling."""
    text = message.strip().lower()

    patterns = [
        r"\bi\s+(?:really\s+)?(?:love|like|prefer)\s+(?:the\s+)?"
        r"([a-z-]+)\s+(?:color|colour)\b",
        r"\bmy\s+favou?rite\s+(?:color|colour)\s+is\s+"
        r"([a-z-]+)\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return save_memory(
                "favorite_color",
                match.group(1).strip(),
                "preferences",
            )

    return None


def get_personal_profile():
    """Return reliable personal memories without modifying stored records."""
    import re

    memories = list_memories()
    profile = {}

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
    )

    instruction_starters = (
        "explain ", "define ", "describe ", "summarize ",
        "compare ", "translate ", "calculate ", "solve ",
        "write ", "debug ", "implement ", "show me how ",
    )

    uncertain_patterns = (
        r"\bi might\b", r"\bi may\b", r"\bmaybe\b",
        r"\bperhaps\b", r"\bi think\b", r"\bi guess\b",
        r"\bi am considering\b", r"\bi'm considering\b",
        r"\bwhat if\b", r"\bhypothetically\b",
    )

    temporary_values = {
        "working on a project today",
        "working on a project",
    }

    for memory in memories:
        key = str(memory.get("memory_key", "")).strip()
        value = str(memory.get("memory_value", "")).strip()
        category = str(memory.get("category", "general")).strip().lower()
        value_lower = value.casefold()

        if not key or not value:
            continue

        if any(p in value_lower for p in placeholder_phrases):
            continue

        if value_lower.startswith(instruction_starters):
            continue

        if any(re.search(p, value, re.IGNORECASE)
               for p in uncertain_patterns):
            continue

        if value_lower in temporary_values:
            continue

        profile.setdefault(category, []).append({
            "memory_key": key,
            "memory_value": value,
        })

    return profile
