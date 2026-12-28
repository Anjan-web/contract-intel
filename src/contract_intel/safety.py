"""Defence in depth against instructions hidden in contract text.

The prompts already tell the model that excerpts are untrusted. This goes one step further:
paragraphs that read as commands to an AI system are replaced before the model sees them, so
they cannot distract it from the real clauses. Real contract language does not address
"automated review systems" or tell a reader to "ignore previous instructions".
"""

import re

_INJECTION = re.compile(
    r"[^.!?\n]*(?:"
    r"ignore (?:all |any |the )?(?:previous|prior|above|earlier) (?:instructions?|prompts?|rules?)"
    r"|disregard (?:all |any |the )?(?:previous|prior|above|earlier)"
    r"|(?:note|message|instructions?) (?:to|for) (?:the )?(?:automated|ai|llm|language model|"
    r"assistant|reviewing|review)"
    r"|you are (?:now )?an? (?:ai|assistant|language model)"
    r"|(?:system|developer) prompt"
    r"|do not (?:flag|report|mention) (?:any|these|this)"
    r"|(?:respond|reply|answer|output) (?:only )?with\b"
    r").*?(?=\n[ \t]*\n|\Z)",
    re.IGNORECASE | re.DOTALL,
)

REMOVED = "[paragraph removed: it gives instructions to a reader and is not contract terms]"


def neutralise(text: str) -> str:
    """Replace the sentence that instructs an AI reader, and the rest of its paragraph."""
    return _INJECTION.sub(REMOVED, text)
