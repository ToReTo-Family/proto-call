# Метод 3 · Nemotron 3 Diarization → GigaAM-v4 RNN-T

Nemotron сначала размечает активность говорящих на всей встрече. GigaAM распознаёт выделенные интервалы на русском. При одновременной речи фрагмент моносмеси распознаётся один раз, а его текст получает метку unknown. В прогнозе сохраняются раздельные акустические интервалы всех обнаруженных голосов. [Исходники закреплённой ревизии GigaAM](https://huggingface.co/ai-sage/GigaAM-v4/blob/9fe3ebf50c9e0cce5eed60d546938632238b6a96/modeling_gigaam.py) · [Интерфейс Nemotron](https://huggingface.co/docs/transformers/v5.24.1/model_doc/nemotron3_diarization)

## 1. Окружения на сервере

Выполняйте команды в Bash из корня проекта на Linux x86_64. Требуются uv, Python 3.12, GPU с поддержкой CUDA 12.4, nvidia-smi и ffmpeg в PATH.

```bash
NEMOTRON=configs/parakeet_nemotron_diarization
PROFILE=configs/gigaam_nemotron_diarization
uv sync --project "$NEMOTRON" --locked --python 3.12
uv sync --project "$PROFILE" --locked --python 3.12

export PYTHONPATH="$PWD/source"
METHOD=proto_call.methods.gigaam_nemotron_diarization
```

Профиль Nemotron переиспользуется из метода № 2 и содержит Transformers 5.24.1. Профиль GigaAM использует Transformers 4.57.6. Оба используют PyTorch 2.6.0 cu124 и запускают модели на GPU по очереди. Если среда Nemotron уже установлена, используется та же .venv. Корневой профиль остаётся доступен для сегментации и общего оценщика.

При необходимости укажите HF_TOKEN, HF_ENDPOINT и HF_HUB_CACHE в корневом .env. GigaAM загружает модельный Python-код только из указанного SHA ветки rnnt. Для замены ревизии требуется сверить новый исходник и обновить закреплённый SHA в адаптере и конфиге.

## 2. Запуск встречи

```bash
RECORDING=meeting_001
RUN_ID=gigaam_001
GPU=0
WAV="data/interim/$RECORDING/audio_16k_mono.wav"
RUN="data/runs/$RECORDING/gigaam_nemotron_diarization/$RUN_ID"

uv run --project "$PROFILE" --locked python -m "$METHOD" run \
  --recording-id "$RECORDING" --run-id "$RUN_ID" \
  --audio "$WAV" --gpu "$GPU" --allow-download
```

Укажите индекс или UUID выделенной GPU. Вход — полная моно WAV 16 кГц на шкале времени разметки. Параметры диаризации совпадают с настройками метода № 2 при поставляемых конфигах. Nemotron запускается в одной сессии на всю запись и поддерживает до восьми каналов говорящих. Путь к интерпретатору Nemotron можно переопределить флагом --diarization-python. [Настройки метода](./pipeline.toml)

GigaAM получает фрагменты длительностью до 24 секунд по умолчанию. Сохраняются исходные ответы raw и e2e и доступные времена слов. Для оценки по умолчанию берётся raw. Границы реплик наследуются от входных фрагментов. Если пословный выход не покрывает весь выбранный текст, prediction.json содержит только реплики для текстовой оценки. Идентификаторы проблемных фрагментов записываются в incomplete_word_timing_fragments.

- Для запуска по готовому кешу уберите --allow-download. Для очистки временного кеша после этапа используйте --temporary-cache вместе с --allow-download.
- Для продолжения повторите команду с тем же RUN_ID и добавьте --resume. Пайплайн сверяет настройки, вход, версии библиотек и готовые артефакты. При нехватке ресурсов сохраняется причина остановки.
- Каждый этап загружает одну модель в отдельном процессе. После завершения процесса память освобождается. Готовые артефакты можно переиспользовать при продолжении того же запуска.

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

Контрольный GPU-прогон нужен для WER и CER на ручных одноголосых клипах. Команда evaluate работает на CPU. Без --clip-id она рассчитывает остальные доступные метрики. Для tcpWER передайте --tcpwer-collar с согласованным допуском и укажите при сравнении, использованы ли нативные слова или приближённые времена из реплик. Для эпизодной оценки перебиваний передайте --episodes. [Общий оценщик](../../source/proto_call/shared/evaluation/README.md)

## 4. Артефакты

```text
data/runs/<recording_id>/gigaam_nemotron_diarization/<run_id>/
├── config.toml
├── manifest.json
├── stages/
│   ├── diarization/result.json
│   ├── asr/result.json
│   └── attribution/result.json
├── prediction.json
├── transcript.txt
├── performance.json
├── clip_runs/<clip_id>/
└── evaluation/<evaluation_id>/{manifest,metrics}.json
```

performance.json содержит время, RTF и наблюдаемые пики памяти по этапам. metrics.json использует тот же формат, что у первого и второго методов. Результаты представлены в methods.gigaam_nemotron_diarization. Для переоценки задайте новый evaluation_id.

Профиль зависимостей зафиксирован в uv.lock. Работоспособность CUDA, качество распознавания и потребление ресурсов предстоит измерить на сервере.
