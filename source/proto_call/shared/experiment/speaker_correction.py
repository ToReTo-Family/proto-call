"""Strict, transcript-preserving DiarizationLM correction."""
import re
from collections import defaultdict, deque
from itertools import groupby

MARK = re.compile(r"<speaker:([1-9]\d*)>")


def token_groups(turns, limit):
    batch, size = [], 0
    for i, turn in enumerate(turns):
        for match in re.finditer(r"\S+", turn["transcript"]):
            token = match[0]
            if any(marker in token for marker in ("<speaker:", "<|", "<turn|", "-->", "[eod]")):
                raise ValueError("Исходный текст содержит управляющий маркер DiarizationLM")
            cost = len(token) + 1
            if not batch or i != batch[-1][0]:
                cost += 20
            if cost > limit:
                raise ValueError("Слово не помещается в контекст DiarizationLM")
            if batch and size + cost > limit:
                yield batch
                batch, size = [], 0
            batch.append((i, token))
            size += cost
    if batch:
        yield batch


def correct(prediction, generate, limit):
    turns = prediction["utterances"]
    labels = defaultdict(list)
    for batch in token_groups(turns, limit):
        speakers, hypothesis = [], []
        previous = None
        for index, token in batch:
            speaker = turns[index]["speaker_id"]
            if speaker != previous:
                if speaker not in speakers:
                    speakers.append(speaker)
                hypothesis.append(f"<speaker:{speakers.index(speaker) + 1}>")
                previous = speaker
            hypothesis.append(token)
        prompt = "<|turn>user\n" + " ".join(hypothesis) + " --> <turn|>\n<|turn>model\n"
        completion = generate(prompt).strip().removesuffix("[eod]").strip()
        current, pos = None, 0
        for token in completion.split():
            marker = MARK.fullmatch(token)
            if marker:
                number = int(marker[1])
                if number > len(speakers):
                    raise ValueError("DiarizationLM вернул неизвестного говорящего")
                current = speakers[number - 1]
            else:
                if current is None or pos >= len(batch) or token != batch[pos][1]:
                    raise ValueError("Слова DiarizationLM расходятся с исходной репликой")
                labels[batch[pos][0]].append(current)
                pos += 1
        if pos != len(batch):
            raise ValueError("Неполный ответ DiarizationLM")

    # Native word boundaries are reused only when their association is unambiguous.
    words = [dict(word) for word in prediction.get("words", [])]
    queues = defaultdict(deque)
    for word in sorted(words, key=lambda w: w["start_sec"]):
        queues[word["speaker_id"]].append(word)
    revised = []
    for index, turn in enumerate(turns):
        spans = list(re.finditer(r"\S+", turn["transcript"]))
        assigned = labels[index]
        native = []
        if "words" in prediction:
            queue = queues[turn["speaker_id"]]
            for span, speaker in zip(spans, assigned, strict=True):
                if not queue:
                    raise ValueError("Нет соответствия между словами и репликами")
                word = queue.popleft()
                if (word["transcript"].strip() != span[0] or word["start_sec"] < turn["start_sec"] - 0.001
                        or word["end_sec"] > turn["end_sec"] + 0.001):
                    raise ValueError("Неоднозначная привязка слов к реплике")
                word["speaker_id"] = speaker
                native.append(word)
        if len(set(assigned)) <= 1:
            revised.append({**turn, "speaker_id": assigned[0] if assigned else turn["speaker_id"]})
            continue
        pos = 0
        for speaker, group in groupby(assigned):
            stop = pos + sum(1 for _ in group)
            first, last = turn["start_sec"], turn["end_sec"]
            if native:
                start, end = native[pos]["start_sec"], native[stop - 1]["end_sec"]
            else:
                step = (last - first) / len(spans)
                start, end = first + step * pos, min(last, first + step * stop)
            revised.append({**turn, "start_sec": start, "end_sec": end, "speaker_id": speaker,
                            "time_source": "native_words" if native else "uniform_within_source_turn",
                            "transcript": turn["transcript"][spans[pos].start():spans[stop - 1].end()]})
            pos = stop
    if any(queues.values()):
        raise ValueError("Остались несопоставленные слова прогноза")
    result = {key: prediction[key] for key in ("recording_id", "method", "audio_sha256", "schema_version",
                                                "sample_rate_hz", "audio_samples", "diarization") if key in prediction}
    result["utterances"] = sorted(revised, key=lambda t: t["start_sec"])
    if "words" in prediction:
        result["words"] = words
    return result
