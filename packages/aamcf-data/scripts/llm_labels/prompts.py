"""Prompts and generation settings for the three LLM labels. Model-independent."""

GENERATION_SETTINGS = {
    "temperature": 0,
    "max_new_tokens": 64,
    "enable_thinking": False,
    "response_format": "json",
}

_OUTPUT = 'Reply with JSON only, no other text: {{"label": 0 or 1, "reason": "at most 15 words"}}'

_TURN = """Earlier turns:
{context}

Current turn:
{speaker}: {text}"""

SEMANTIC = """You label one turn of a conversation.
Label 1 if the current turn states the same fact as any candidate answer, even in different words.
Otherwise label 0. Sharing a few words is not enough. Use earlier turns only to understand the current turn.

""" + _TURN + """

Candidate answers:
{candidates}

""" + _OUTPUT

FUTURE_REUSE = """You label one turn of a conversation.
Label 1 if the current turn has a durable fact, plan, preference or event that a later conversation could need.
Label 0 for greetings, thanks, acknowledgements, and pure replies to the previous turn.
Judge only the current turn. Use earlier turns only to understand it.

""" + _TURN + """

""" + _OUTPUT

TEACHER_ASSISTED = """You label one turn of a conversation.
Label 1 only if a memory system should store this turn as a stand-alone fact about the user (the speaker of the current turn).
Most turns are 0.
Judge only the current turn. Use earlier turns only to understand it.

""" + _TURN + """

""" + _OUTPUT

PROMPTS = {"semantic": SEMANTIC, "future_reuse": FUTURE_REUSE, "teacher_assisted": TEACHER_ASSISTED}


def build_prompt(label_name: str, row: dict) -> str:
    """Fill one prompt from one input row."""
    fields = {
        "speaker": row["speaker"],
        "text": row["text"],
        "context": "\n".join(f"{t['speaker']}: {t['text']}" for t in row["context"]) or "(none)",
    }
    if label_name == "semantic":
        fields["candidates"] = "\n".join(f"- {c['answer']}" for c in row["candidate_answers"]) or "(none)"
    return PROMPTS[label_name].format(**fields)
