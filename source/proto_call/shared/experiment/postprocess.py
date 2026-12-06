"""Optional meeting postprocessing for all active speech methods."""
import hashlib
import json
import logging
import sys
import tomllib
import urllib.request
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from .artifacts import digest, identifier, new_id, read, run_lock, write, write_text
from .evaluation import load_run
from .protocol_docx import render, template_outline
from .speaker_correction import correct


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def http(config, route, payload=None):
    body = None if payload is None else encode(payload).encode()
    request = urllib.request.Request(config["url"].rstrip("/") + route, data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=config["timeout_seconds"]) as response:
        return json.load(response)


@contextmanager
def generator(config, name, folder):
    if "ollama_gpu" in config:
        from .resources import gpu_lock
        with gpu_lock(str(config["ollama_gpu"])), model_session(config, name, folder) as session:
            yield session
    else:
        with model_session(config, name, folder) as session:
            yield session


@contextmanager
def model_session(config, name, folder):
    models = http(config, "/api/tags")["models"]
    names = {name, name + ":latest"}
    revision = next((model["digest"] for model in models if model["name"] in names), None)
    if not revision:
        raise ValueError(f"Ollama: отсутствует модель {name}")
    used = False
    last_response = None

    def request(prompt, **options):
        nonlocal used, last_response
        payload = {"model": name, "prompt": prompt, "stream": False, "keep_alive": "1m",
                   "options": {"temperature": 0, "seed": 42, "num_ctx": config["context"],
                               "num_predict": config["output_tokens"]}, **options}
        if options.get("raw"):
            payload["options"]["stop"] = [" [eod]", "<turn|>"]
        key = hashlib.sha256(encode([revision, payload]).encode()).hexdigest()
        cached = folder / (key + ".json")
        last_response = cached
        if cached.exists():
            return read(cached)["response"]
        write(folder / (key + ".request.json"), payload)
        used = True
        raw = http(config, "/api/generate", payload)
        if (not raw.get("done") or raw.get("done_reason") == "length" or raw.get("error")
                or not isinstance(raw.get("response"), str)
                or raw.get("prompt_eval_count", 0) + config["output_tokens"] >= config["context"]):
            write(folder / (key + ".incomplete.json"), raw)
            raise ValueError("Ollama: неполный ответ или исчерпан контекст")
        write(cached, raw)
        return raw["response"]

    try:
        yield revision, request
    except (ValueError, KeyError, TypeError):
        if last_response is not None and last_response.exists():
            last_response.replace(last_response.with_suffix(".rejected.json"))
        raise
    finally:
        if used:
            try:
                http(config, "/api/generate", {"model": name, "keep_alive": 0})
            except (OSError, ValueError, HTTPException) as error:
                print(f"Ollama: ошибка выгрузки {name}, срок удержания 1 минута: {error}", file=sys.stderr)
                logging.getLogger(__name__).warning("Ollama unload failed model=%s error=%s", name, error)


def records(turns, limit):
    rows = []
    for index, turn in enumerate(turns, 1):
        text = turn["transcript"]
        # Retain exact whitespace and parent time range when splitting a long turn.
        start, part = 0, 0
        while start < len(text):
            part += 1
            stop = min(start + limit, len(text))
            if stop < len(text):
                boundary = text.rfind(" ", start, stop)
                if boundary > start:
                    stop = boundary + 1
            rows.append({"id": f"U{index:05d}" + (f".{part}" if len(text) > limit else ""),
                         "speaker": turn["speaker_id"], "start": turn["start_sec"], "end": turn["end_sec"],
                         "text": text[start:stop]})
            start = stop
    return rows


def batches(rows, limit):
    batch, size = [], 2
    for row in rows:
        cost = len(encode(row)) + 1
        if cost > limit:
            raise ValueError("Строка превышает лимит контекста протокола")
        if batch and size + cost > limit:
            yield batch
            batch, size = [], 2
        batch.append(row)
        size += cost
    if batch:
        yield batch


def extract(generate, instruction, fields, batch, merging=False):
    schema = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
        "type": "object", "required": ["field", "text", "evidence"], "properties": {
            "field": {"type": "string", "enum": fields}, "text": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}, "minItems": 1}}}}}}
    task = "Объедини пункты встречи с учётом уточнений." if merging else "Извлеки сведения из реплик."
    result = json.loads(generate(task + "\nПоля шаблона: " + ", ".join(fields) + "\n" + encode(batch),
                                 system=instruction, format=schema))
    allowed = {key for row in batch for key in row["evidence"]} if merging else {row["id"] for row in batch}
    items = result["items"]
    if not isinstance(items, list):
        raise ValueError("Ответ LLM не содержит списка пунктов")
    for item in items:
        if (item["field"] not in fields or not isinstance(item["text"], str) or not item["text"].strip()
                or not isinstance(item["evidence"], list) or not item["evidence"]
                or any(key not in allowed for key in item["evidence"])):
            raise ValueError("LLM вернула недопустимое поле или ссылку на реплику")
    return items


def extract_meeting(config, template, instruction, rows, generate):
    outline, fields = template_outline(template)
    if not fields:
        raise ValueError("В шаблоне отсутствуют поля {{...}}")
    instruction += "\n\nСтруктура шаблона совещания:\n" + outline
    parts = list(batches(rows, config["batch_chars"]))
    items = [item for part in parts for item in extract(generate, instruction, fields, part)]
    if len(parts) > 1 and items:
        # Group distant mentions of the same field together when the full set will not fit.
        limit = config["batch_chars"] * 2
        if len(encode(items)) > limit:
            items.sort(key=lambda item: fields.index(item["field"]))
        items = [item for batch in batches(items, limit)
                 for item in extract(generate, instruction, fields, batch, merging=True)]
    return items


def make_documents(template, rows, folder, items):
    write(folder / "protocol.json", {"items": items})
    evidence = {row["id"]: row for row in rows}
    review = ["# Разбор совещания", ""]
    values = {}
    titles = {"agenda": "Повестка дня", "discussed_topics": "Обсуждение и решения",
              "action_items": "Поручения", "deadline": "Общий срок", "open_questions": "Открытые вопросы",
              "participants": "Присутствовали", "chair_name": "Председатель", "chair_role": "Должность председателя",
              "secretary_name": "Секретарь", "secretary_role": "Должность секретаря",
              "distribution": "Рассылка", "meeting_time": "Время", "meeting_date": "Дата",
              "meeting_title": "Тема", "meeting_number": "Номер", "meeting_place": "Место",
              "company_opf": "Правовая форма", "company_full": "Организация"}
    order = {field: index for index, field in enumerate(titles)}
    for item in sorted(items, key=lambda entry: order.get(entry["field"], len(order))):
        field, value = item["field"], item["text"]
        if field not in values:
            review.extend(["## " + titles.get(field, field), ""])
        values.setdefault(field, []).append(value)
        sources = [f"{key} ({evidence[key]['start']:.3f}–{evidence[key]['end']:.3f} с)"
                   for key in item["evidence"]]
        review.extend([f"- {value} — " + ", ".join(sources), ""])
    if not items:
        review.append("Подтверждённых сведений для полей протокола не извлечено.")
    write_text(folder / "meeting_review.md", "\n".join(review))
    return render(template, {field: "\n".join(dict.fromkeys(entries)) for field, entries in values.items()})


def atomic_docx(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_bytes(content)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def process(root, method, args):
    terminal = getattr(args, "terminal_progress", None)
    if terminal is not None:
        terminal.show("Подготовка постобработки")
    state, prediction = load_run(root, method)
    recording, run_id = identifier(state["recording_id"]), identifier(state["run_id"])
    config = tomllib.loads(args.protocol_config.read_text(encoding="utf-8-sig"))
    limit = config["batch_chars"]
    if limit < 512 or config["context"] <= config["output_tokens"] + limit:
        raise ValueError("Проверьте batch_chars, context и output_tokens")
    protocol_id = identifier(args.protocol_id or new_id())
    variant = "diarization_lm" if args.diarization_lm else "original"
    relative = Path(protocol_id) / variant
    folder = root / "protocol" / relative
    folder.mkdir(parents=True, exist_ok=True)
    print(folder, flush=True)
    logging.getLogger(__name__).info("postprocess started protocol_id=%s output=%s", protocol_id, folder)
    with run_lock(folder):
        template = Path(config["template"])
        fingerprint = {"config_sha256": digest(args.protocol_config),
                       "prediction_sha256": state["stages"]["attribution"]["sha256"],
                       "protocol": args.protocol, "diarization_lm": args.diarization_lm}
        if args.protocol:
            fingerprint.update(prompt_sha256=digest(config["prompt"]), template_sha256=digest(template))
        manifest = folder / "manifest.json"
        if manifest.exists():
            previous = read(manifest)
            if previous["fingerprint"] != fingerprint or previous["status"] == "completed":
                raise ValueError("Для изменённых условий или нового результата задайте новый --protocol-id")
        meta = {"method": method, "run_id": run_id, "recording_id": recording, "protocol_id": protocol_id,
                "fingerprint": fingerprint, "status": "running", "effective_input": "original"}
        write(manifest, meta)
        started = perf_counter()
        try:
            gaps = prediction.get("asr_quality", {}).get("unresolved", [])
            gap_note = ""
            if gaps:
                ranges = ", ".join(f"{gap['start_sec']:.3f}–{gap['end_sec']:.3f}" for gap in gaps)
                gap_note = f"Пробелы распознавания (секунды от начала встречи): {ranges}. Содержание неизвестно."
                meta["unresolved_audio"] = gaps
            if args.diarization_lm:
                if terminal is not None:
                    terminal.show("Коррекция меток через DiarizationLM")
                tick = perf_counter()
                try:
                    with generator(config, config["diarization_model"], folder / "diarization_requests") as (rev, ask):
                        meta["diarization_model"] = [config["diarization_model"], rev]
                        revised = correct(prediction, lambda prompt: ask(prompt, raw=True), limit)
                # This entire stage is optional, including backend/transport failures.
                except Exception as error:
                    meta["diarization_fallback"] = f"{type(error).__name__}: {error}"
                    logging.getLogger(__name__).warning("DiarizationLM fallback: %s", error)
                    print(f"DiarizationLM пропущен: {error}", file=sys.stderr)
                else:
                    write(folder / "prediction.corrected.json", revised)
                    meta.update(effective_input="diarization_lm",
                                corrected_sha256=digest(folder / "prediction.corrected.json"))
                    prediction = revised
                    logging.getLogger(__name__).info("DiarizationLM completed output=%s", folder / "prediction.corrected.json")
                    del revised
                meta["diarization_seconds"] = perf_counter() - tick
                write(manifest, meta)
            if terminal is not None:
                terminal.show("Сохранение расшифровки")
            rows = records(prediction["utterances"], limit // 2)
            del prediction
            write_text(folder / "transcript.md", (gap_note + "\n\n" if gaps else "") + "".join(
                f"[{row['id']}] {row['start']:.3f}–{row['end']:.3f} с · {row['speaker']}  \n{row['text']}\n\n"
                for row in rows))
            if args.protocol:
                if terminal is not None:
                    terminal.show("Генерация разбора совещания в Ollama")
                instruction = Path(config["prompt"]).read_text(encoding="utf-8-sig")
                if gaps:
                    instruction += "\n" + gap_note
                logging.getLogger(__name__).info("protocol model=%s input=%s", config["protocol_model"], meta["effective_input"])
                tick = perf_counter()
                with generator(config, config["protocol_model"], folder / "llm_requests") as (rev, ask):
                    meta["protocol_model"] = [config["protocol_model"], rev]
                    items = extract_meeting(config, template, instruction, rows, ask)
                if terminal is not None:
                    terminal.show("Сохранение протокола DOCX")
                document = make_documents(template, rows, folder, items)
                meta["protocol_seconds"] = perf_counter() - tick
                atomic_docx(folder / "protocol.docx", document)
                published = Path(config["publish_root"]) / recording / method / run_id / relative / "protocol.docx"
                atomic_docx(published, document)
                meta.update(published=str(published), docx_sha256=digest(folder / "protocol.docx"))
                logging.getLogger(__name__).info("protocol published=%s", published)
            meta["status"] = "completed"
        except BaseException as error:
            meta.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            meta["seconds"] = perf_counter() - started
            write(manifest, meta)
