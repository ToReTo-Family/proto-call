"""Выделение подтверждённых вставок и подозрительной английской речи."""

import re


SUBTITLE = re.compile(r"\bсубтитры\s+(?:сделал|создавал|создал)\s+dimatorzok\b[.!]?", re.I)
ENGLISH = re.compile(r"\b[A-Za-z]+(?:['’][A-Za-z]+)?(?:[\s,.!?]+[A-Za-z]+(?:['’][A-Za-z]+)?){2,}\b[.!?]?")
FUNCTION_WORDS = frozenset("i you he she we they it am is are was were do did don't have to the that this of what should yeah".split())
NAMES = frozenset({"excel", "docsvision", "microsoft", "office", "word", "powerpoint", "zip", "pdf"})
SHORT_ENGLISH = re.compile(r"\s*(?:yeah|yes|no|okay|thanks|thank you|hello|all right)[.!?,]*\s*", re.I)


def suspicious(text):
    if SHORT_ENGLISH.fullmatch(text):
        return [(0, len(text), "english_speech")]
    matches = [(match.start(), match.end(), "subtitle_credit") for match in SUBTITLE.finditer(text)]
    masked = list(text)
    for start, end, _ in matches:
        masked[start:end] = " " * (end - start)
    for name in re.finditer(r"\b[A-Za-z]+\b", text):
        if name.group().lower() in NAMES:
            masked[name.start():name.end()] = "#" * (name.end() - name.start())
    for match in ENGLISH.finditer("".join(masked)):
        words = re.findall(r"[a-z]+(?:['’][a-z]+)?", match.group().lower())
        if set(words) & FUNCTION_WORDS:
            matches.append((match.start(), match.end(), "english_speech"))
    return sorted(matches)


def clean_text(text, issues):
    for start, end, _ in reversed(issues):
        text = text[:start] + " " + text[end:]
    return " ".join(text.split())


def review_prediction(prediction):
    """Keep evaluation input intact and produce a separate readable transcript."""
    turns, issues = [], []
    for index, row in enumerate(prediction["utterances"]):
        text = row["transcript"]
        matches = suspicious(text)
        if not matches:
            turns.append(row)
            continue
        words = list(re.finditer(r"\S+", text))
        aligned = [word for word in prediction.get("words", ())
                   if row.get("speaker_id") == word.get("speaker_id")
                   and row["start_sec"] <= word["start_sec"] < row["end_sec"]]
        if [word.group() for word in words] != [word["transcript"] for word in aligned]:
            aligned = []
        for start, end, reason in matches:
            subset = [word for match, word in zip(words, aligned)
                      if match.start() < end and start < match.end()]
            issues.append({
                "utterance": index, "start_sec": subset[0]["start_sec"] if subset else row["start_sec"],
                "end_sec": max(word["end_sec"] for word in subset) if subset else row["end_sec"],
                "timing": "words" if subset else "utterance",
                "speaker_id": row["speaker_id"], "reason": reason, "text": text[start:end],
                "status": "removed" if reason == "subtitle_credit" else "unresolved",
            })
        if cleaned := clean_text(text, matches):
            turns.append({**row, "transcript": cleaned})
    # Word-level predictions still belong to the unchanged ASR artifact.
    result = {key: value for key, value in prediction.items() if key != "words"}
    return {**result, "utterances": turns, "asr_review": issues}
