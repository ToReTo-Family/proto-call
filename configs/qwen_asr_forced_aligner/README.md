# Метод 4 · Qwen3-ASR + Qwen3-ForcedAligner + Nemotron

Qwen3-ASR-1.7B распознаёт речь. Qwen3-ForcedAligner-0.6B определяет границы слов по аудио и расшифровке. Nemotron 3 Diarization определяет активность анонимных говорящих. Пайплайн назначает слова говорящим по времени и сохраняет полную акустическую диаризацию с перебиваниями. [Qwen3-ASR и ForcedAligner](https://github.com/QwenLM/Qwen3-ASR) · [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)

## 1. Окружение на сервере

Выполняйте команды в Bash из корня проекта на Linux x86_64. Нужны uv, Python 3.12, nvidia-smi и выделенная GPU с поддержкой CUDA 12.4 и BF16, например A100. Для Qwen используется qwen-asr 0.0.6 с Transformers 4.57.6 и PyTorch 2.6.0 cu124. Для Nemotron переиспользуется профиль метода № 2 с Transformers 5.24.1.

```bash
NEMOTRON=configs/parakeet_nemotron_diarization
PROFILE=configs/qwen_asr_forced_aligner

uv sync --project "$NEMOTRON" --locked --python 3.12
uv sync --project "$PROFILE" --locked --python 3.12

export PYTHONPATH="$PWD/source"
METHOD=proto_call.methods.qwen_asr_forced_aligner
```

Если среда Nemotron уже создана для второго или третьего метода, она используется повторно. В корневом .env можно задать HF_TOKEN, HF_ENDPOINT и HF_HUB_CACHE. Путь к кешу также можно передать через --cache.

## 2. Запуск встречи

```bash
RECORDING=meeting_001
RUN_ID=qwen_001
GPU=0
WAV="data/interim/$RECORDING/audio_16k_mono.wav"
RUN="data/runs/$RECORDING/qwen_asr_forced_aligner/$RUN_ID"

uv run --project "$PROFILE" --locked python -m "$METHOD" run \
  --recording-id "$RECORDING" --run-id "$RUN_ID" \
  --audio "$WAV" --gpu "$GPU" --allow-download
```

Укажите индекс или UUID выделенной GPU из nvidia-smi. Вход — полная моно WAV 16 кГц на шкале времени ручной разметки. Параметры, модели и пороги ресурсов настраиваются в [pipeline.toml](./pipeline.toml).

- ASR делит вход на основные блоки по 24 секунды и берёт до трёх секунд контекста с каждой стороны. ForcedAligner получает тот же аудиоблок и его текст. Середина интервала слова определяет основную область, в которую оно попадает. Это убирает двойное включение контекста по таймкодам.
- При неполном выравнивании сохраняется исходный текст блока, а авторство этого блока обозначается как unknown. Общий оценщик в таком запуске использует полные реплики. В резервной реплике может сохраниться текст соседнего контекста. Номера проблемных блоков указаны в incomplete_word_timing_blocks, нативные слова остаются в артефакте выравнивания.
- Nemotron обрабатывает запись одной сессией в среде второго метода. Для другого расположения этой среды укажите --diarization-python. Каждый тяжёлый этап загружает модель в отдельном процессе. Перед запуском проверяются свободные RAM, VRAM и диск. После выхода процесса его память освобождается.
- Для продолжения повторите команду с тем же RUN_ID и добавьте --resume. Пайплайн сверяет настройки, вход, версии пакетов и готовые артефакты. Для запуска по готовому кешу уберите --allow-download. Флаг --temporary-cache вместе с --allow-download изолирует и удаляет временный кеш после этапа.

## 3. Оценка качества

??? ?????? ??????????? ?????? `annotations.json`. ??????? ?????????? ??????, ?????? ???????? ? ????????? ?????? ??? ???? ???????.

```bash
GOLD="data/processed/manual_annotations/$RECORDING/annotations.json"
STATUS=draft
CLIP_ID=control_001
EVALUATION_ID=draft_001

uv run --project "$PROFILE" --locked python -m "$METHOD" transcribe-clips \
  --run-dir "$RUN" --reference "$GOLD" --status "$STATUS" --audio-root . \
  --clip-id "$CLIP_ID" --gpu "$GPU" --allow-download

uv run --project "$PROFILE" --locked python -m "$METHOD" evaluate \
  --run-dir "$RUN" --reference "$GOLD" --status "$STATUS" --audio-root . \
  --clip-id "$CLIP_ID" --evaluation-id "$EVALUATION_ID"
```

transcribe-clips нужен для WER и CER на ручных одноголосых фрагментах. evaluate считает метрики на CPU из сохранённого прогноза. Уберите --clip-id для оценки без WER и CER. Для tcpWER добавьте --tcpwer-collar с согласованным допуском в секундах. Для проверки текста при перебиваниях передайте --episodes. При переоценке задайте новый EVALUATION_ID. Если изменился только эталонный текст, прежний CLIP_ID можно использовать при совпадении ключей, границ и хешей WAV. [Формат общего оценщика](../../source/proto_call/shared/evaluation/README.md)

## 4. Результаты

```text
data/runs/<recording_id>/qwen_asr_forced_aligner/<run_id>/
├── config.toml
├── manifest.json
├── stages/
│   ├── asr/result.json
│   ├── alignment/result.json
│   ├── diarization/result.json
│   └── attribution/result.json
├── prediction.json
├── transcript.txt
├── performance.json
├── clip_runs/<clip_id>/
└── evaluation/<evaluation_id>/{manifest,metrics}.json
```

prediction.json содержит диаризацию, реплики и, при полном выравнивании, слова. Для DER и оценки перекрытий используются полные интервалы Nemotron, для VAD — их объединение. performance.json сохраняет время, RTF и наблюдаемые пики памяти по этапам. В metrics.json результаты представлены в methods.qwen_asr_forced_aligner.

Профиль зависимостей зафиксирован в uv.lock. Работоспособность CUDA, качество распознавания и потребление ресурсов предстоит измерить на сервере.
