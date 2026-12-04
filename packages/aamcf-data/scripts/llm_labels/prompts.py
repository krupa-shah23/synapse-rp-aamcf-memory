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

_PRINCIPLE = """Judge only the current turn. Use earlier turns only to understand it.
A fact must be about a person in the conversation. Generic information, advice, opinions and chit-chat never count."""

SEMANTIC = """You label one turn of a conversation.
""" + _PRINCIPLE + """

Label 1 only if the current turn states the same fact as a candidate answer, even in different words.
Sharing words or the same topic is not enough.
Label 0 if the turn only asks about or reacts to the fact.

Example (candidate answer "Lives in Mumbai"):
"I finally settled down in Bombay." -> {{"label": 1, "reason": "states where the speaker lives"}}
"How do you like living in Mumbai?" -> {{"label": 0, "reason": "only asks about the fact"}}

""" + _TURN + """

Candidate answers:
{candidates}

""" + _OUTPUT

FUTURE_REUSE = """You label one turn of a conversation.
""" + _PRINCIPLE + """

Label 1 if the current turn states a durable fact about a person (hobby, preference, habit, job, relationship, past event) or gives a plan, appointment, deadline, goal or upcoming event that a later conversation might need. A durable fact always counts, even if the turn also reacts to the previous turn.
Label 0 only if the turn contains no such fact or plan: greetings, thanks, reactions, general opinions, recommendations of films or products, and generic statements about the world.

Examples:
"My driving test is on the 14th." -> {{"label": 1, "reason": "upcoming appointment"}}
"Haha, yes, that sounds fun!" -> {{"label": 0, "reason": "only reacts to previous turn"}}
"Earlier turn: 'Where do you work?' Current turn: 'At a hospital in Pune.'" -> {{"label": 1, "reason": "answer states where the speaker works"}}
"I really enjoy painting on weekends." -> {{"label": 1, "reason": "states a hobby"}}
"You should watch that new drama, it's great." -> {{"label": 0, "reason": "a recommendation, not a fact about the speaker"}}

""" + _TURN + """

""" + _OUTPUT

TEACHER_ASSISTED = """You label one turn of a conversation.
""" + _PRINCIPLE + """

Label 1 if the current turn states a stable fact about a person that a memory system should save as a stand-alone fact: identity, job or study, place, relationships, pets, hobbies, preferences, habits and routines, health routines, or a significant past event.
Label 0 for greetings, thanks, reactions, questions with no fact, generic advice or explanations, and short-lived facts.
Most turns are 0.

Examples:
"I take my blood pressure tablet every morning." -> {{"label": 1, "reason": "health routine of the speaker"}}
"Dairy-free desserts are my favorite." -> {{"label": 1, "reason": "states a food preference"}}
"I'm a bit sleepy right now." -> {{"label": 0, "reason": "short-lived state"}}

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
