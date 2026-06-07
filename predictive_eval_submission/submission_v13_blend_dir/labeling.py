"""active label heuristic

strategy request longer information rich prompts with jittered acquisition to break ties
hypothesis revealed labels from harder richer items provide better calibration signal than very short items
safety always returns a finite native float to avoid random fallback
"""

from __future__ import annotations

import hashlib
import math


def _text(input: dict) -> str:
    return "\n".join(
        [
            str(input.get("benchmark", "")),
            str(input.get("condition", "")),
            str(input.get("subject_content", "")),
            str(input.get("item_content", "")),
        ]
    )


def acquisition_function(input: dict) -> float:
    text = _text(input)[:4000]
    words = text.split()
    length_score = min(len(words), 300) / 300.0
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()
    jitter = int(digest, 16) / float(16**16)
    score = length_score + 0.01 * jitter
    if not math.isfinite(score):
        return 0.0
    return float(score)
