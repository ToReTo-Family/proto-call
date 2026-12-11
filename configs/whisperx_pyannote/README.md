# Метод 1 · Whisper large-v3-turbo, WhisperX и pyannote Community-1

Пайплайн обрабатывает полную запись встречи. Whisper распознаёт русский текст, WhisperX уточняет время слов, а Community-1 определяет интервалы говорящих. Затем пайплайн связывает слова с анонимными говорящими и сохраняет прогноз для оценки.

## 1. Подготовить сервер и окружения

Выполняйте команды **из корня ProtoCall** на Linux x86_64. Нужны uv, NVIDIA GPU с драйвером, совместимым со сборками CUDA 12.4 и 12.6, команда nvidia-smi и системные библиотеки FFmpeg для TorchCodec. Укажите HF_TOKEN в корневом .env и примите условия доступа к [Community-1 на Hugging Face](https://huggingface.co/pyannote/speaker-diarization-community-1). При необходимости задайте HF_ENDPOINT там же.

| Профиль uv                         | Где выполняется | Что запускает                                                                                                                                                                                                       |
| ----------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| configs/whisperx_pyannote                 | GPU, PyTorch 2.6.0 cu124      | Whisper через Transformers, выравнивание WhisperX и управление запуском. Команда оценки тоже доступна из этого профиля и работает на CPU. |
| configs/whisperx_pyannote/diarization_gpu | GPU, PyTorch 2.8.0 cu126      | Community-1 через pyannote.audio 4.0.3. Пайплайн сам запускает интерпретатор этого окружения.                                                                               |

```bash
PROJECT_ROOT=/home/user/Kachanov/Active/proto-call
cd "$PROJECT_ROOT"
PROFILE="$PROJECT_ROOT/configs/whisperx_pyannote"
uv sync --project "$PROFILE" --locked --python 3.12
uv sync --project "$PROFILE/diarization_gpu" --locked --python 3.12
```

Каждая команда создаёт .venv рядом со своим pyproject.toml. Корневой pyproject.toml остаётся профилем основного проекта. При первом разрешении зависимостей uv создаст отдельный uv.lock для каждого профиля. При повторной установке с готовыми lock-файлами добавляйте --locked к обеим командам uv sync. [Структура проектов uv](https://docs.astral.sh/uv/concepts/projects/layout/)

## 2. Запустить пайплайн

Задайте переменные в той же оболочке. GPU должна быть выделена вам на сервере. Вместо индекса из nvidia-smi можно передать UUID. На вход подайте полную монофоническую WAV 16 кГц, соответствующую временной шкале ручной разметки.

```bash
export PYTHONPATH="$PROJECT_ROOT/source"
METHOD=proto_call.methods.whisperx_pyannote
RECORDING=meeting_001
RUN_ID=whisperx_b_local_alignment
GPU=1
WAV="$PROJECT_ROOT/data/interim/$RECORDING/audio_16k_mono.wav"
RUN="$PROJECT_ROOT/data/runs/$RECORDING/whisperx_pyannote/$RUN_ID"
GOLD="$PROJECT_ROOT/data/processed/manual_annotations/$RECORDING/annotations.json"
STATUS=draft
```

Ручной эталон нужен на этапе оценки. Используйте один экспорт разметки и одинаковый статус чанков при сравнении методов.

```bash
# Выберите режим перед запуском. По умолчанию сохраняется только речевой прогноз.
LLM_ARGS=()
# LLM_ARGS=(--protocol --protocol-id p01)
# LLM_ARGS=(--protocol --diarization-lm --protocol-id p01)
uv run --project "$PROFILE" --locked python -m "$METHOD" run \
  --recording-id "$RECORDING" --run-id "$RUN_ID" \
  --audio "$WAV" --gpu "$GPU" --allow-download \
  --config "$PROFILE/pipeline.toml" --runs-root "$PROJECT_ROOT/data/runs" "${LLM_ARGS[@]}"
```

Порядок этапов задан в коде. Модели, параметры распознавания и пороги ресурсов настраиваются в [pipeline.toml](./pipeline.toml). При первом запуске ссылки на ветки и теги разрешаются до commit SHA, которые записываются в манифест. Whisper, выравнивание и нейросетевые части pyannote выполняются на GPU в отдельных процессах. Загрузка аудио, кластеризация и сборка результата используют CPU. Время всех этапов входит в общий RTF. Пики VRAM, RSS и CPU измеряются выборочно. Для прогона после перехода на GPU укажите новый `run_id`. [Команды подготовки кеша](../../README.md#загрузка-и-проверка-кеша-моделей-на-сервере)

- **Повторный запуск с изменёнными настройками.** Задайте новый RUN_ID и заново вычислите RUN.
- **Продолжение прерванного запуска.** Повторите команду с тем же RUN_ID и добавьте --resume. Пайплайн сверит вход, настройки, исходники, версии пакетов и целостность готовых этапов.
- **Кеш моделей.** Флаг --allow-download разрешает загрузку весов на сервер. Уберите его для запуска по существующему кешу. Путь задаётся через --cache или HF_HUB_CACHE. Флаг --temporary-cache вместе с --allow-download удаляет изолированный кеш после каждого этапа.

## 3. Посчитать и сохранить метрики

Качество рассчитывается **после инференса** по сохранённому prediction.json и ручной разметке. Для полного отчёта с WER и CER сначала распознайте ручные одноголосые клипы. Это дополнительный GPU-прогон Whisper с конфигурацией и ревизией исходного запуска. Его время учитывается отдельно.

```bash
CLIP_ID=control_001

uv run --project "$PROFILE" --locked python -m "$METHOD" transcribe-clips \
  --run-dir "$RUN" --reference "$GOLD" --status "$STATUS" --audio-root "$PROJECT_ROOT" \
  --clip-id "$CLIP_ID" --gpu "$GPU" --allow-download
```

Затем создайте один отчёт качества для выбранного запуска. Команда `evaluate` работает на CPU.

```bash
EVALUATION_ID=draft_001

uv run --project "$PROFILE" --locked python -m "$METHOD" evaluate \
  --run-dir "$RUN" --reference "$GOLD" --status "$STATUS" --audio-root "$PROJECT_ROOT" \
  --clip-id "$CLIP_ID" --evaluation-id "$EVALUATION_ID"
```

В отчёте сохраняются DER, cpWER, метрики VAD и перекрытий, ошибки границ, WER и CER по контрольным клипам. Если контрольные клипы ещё не прогнаны, уберите `--clip-id`. Остальные доступные метрики будут рассчитаны по записи и прогнозу. Для tcpWER добавьте `--tcpwer-collar` с согласованным допуском в секундах. Для оценки сохранности текста при перебиваниях передайте `--episodes` с вручную проверенными эпизодами. [Формат входов общего оценщика](../../source/proto_call/shared/evaluation/README.md)

Для повторной оценки задайте новый `EVALUATION_ID`. Если изменился только текст эталона и совпадают состав клипов, границы в отсчётах и хеши WAV, можно переиспользовать прежний `CLIP_ID`.

## 4. Где лежат результаты

У каждого запуска одинаковое дерево. В корне хранится отчёт о работе пайплайна. Вложенный каталог оценки содержит метрики качества в общем JSON-формате и сведения о том, на каком эталоне они рассчитаны.

Во всех `metrics.json` сохраняются ID записи, список оценённых чанков и результаты в `methods.whisperx_pyannote`. Набор заполненных метрик зависит от входов оценки.

```text
data/runs/<recording_id>/whisperx_pyannote/<run_id>/
├── manifest.json
├── config.toml
├── stages/
│   ├── asr/
│   ├── alignment/
│   ├── diarization/
│   └── attribution/
├── prediction.json
├── transcript.txt
├── performance.json
├── clip_runs/<clip_id>/
│   ├── manifest.json
│   ├── result.json
│   └── performance.json
└── evaluation/<evaluation_id>/
    ├── manifest.json
    └── metrics.json
```

| Файл                                 | Содержимое                                                                                                                                                                                                                                                                                                                            |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| stages/<этап>/result.json            | Промежуточный результат. Для ASR сохраняются исходный ответ и сегменты. Для выравнивания указывается источник таймкодов. Для диаризации сохраняются обычные и эксклюзивные интервалы. |
| prediction.json                          | Прогноз для общего оценщика. Для DER и перекрытий используются обычные интервалы Community-1. Текст назначается по эксклюзивной дорожке. VAD выводится из объединения обычных интервалов.         |
| performance.json                         | Время обработки, RTF и наблюдаемые пики памяти по этапам.                                                                                                                                                                                                                                           |
| evaluation/<evaluation_id>/metrics.json  | Метрики качества и область оценки. Путь из примера — $RUN/evaluation/$EVALUATION_ID/metrics.json.                                                                                                                                                                                                  |
| evaluation/<evaluation_id>/manifest.json | ID запуска и оценки, хеши предсказания и разметки, выбранные чанки и параметры оценки.                                                                                                                                                                                     |

Разрешение серверных зависимостей и инференс предстоит проверить на целевой машине. Требования профилей сверены с исходными зависимостями. [PyTorch](https://pytorch.org/get-started/previous-versions/) · [WhisperX](https://github.com/m-bain/whisperX/blob/v3.4.2/pyproject.toml) · [pyannote.audio](https://github.com/pyannote/pyannote-audio/blob/4.0.2/pyproject.toml)

## Диагностика обратных и пропущенных таймкодов

Для нового серверного прогона после обновления кода выберите новый `RUN_ID`, например `baseline_002`. ASR читает полную запись отдельными рабочими областями по 20 с с контекстом до 5 с с каждой стороны. Нативные ответы сохраняются в контрольных точках батчей и в `stages/asr/result.json`. Выравнивание работает на локальном аудио окна. При повреждении таймкодов проверяется выравнивание текста всего окна, затем при необходимости один повтор ASR и выравнивания с изменённым контекстом. При слишком короткой записи для сдвига используется доступное аудио. Модели при повторе загружаются последовательно.

Внутри каталога запуска:

- `logs/events.jsonl` содержит события проблемных окон, их границы в отсчётах, причину и путь к артефакту. Эти же события попадают в вывод модельного процесса в корневом `logs/<method>/<recording>/<run_id>/workers/`.
- `logs/asr_diagnostics/<attempt_id>/<window_id>/` содержит JSON с исходными локальными таймкодами и текстом, ошибками проверки, результатами неудачного выравнивания и границами повторной попытки. Поля с суффиксом `_sample` заданы на шкале полной записи при 16 кГц.
- `logs/asr_diagnostics/summary.json` содержит число проблемных окон, повторов и восстановлений, список пропусков и их длительность. Сводка также входит в `prediction.json` под ключом `asr_quality`. Неподтверждённый текст хранится в диагностике. Пропуски отмечаются в расшифровке для протокола и остаются в области оценки, если на них есть ручная разметка. При отсутствии подтверждённых слов на всей записи этап завершается ошибкой после сохранения сводки.

## Windows PowerShell

Подготовка WAV и экспорт доступны в корневом окружении. Для модельного запуска используйте Bash на Linux. После копирования каталога запуска, полного WAV, чанков и эталона можно посчитать метрики на Windows. Если с сервера также скопированы результаты контрольных клипов, добавьте `--clip-id control_001` для WER и CER.

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv sync --locked --python 3.12 --group evaluation

uv run --locked --group evaluation python -m proto_call.methods.whisperx_pyannote evaluate `
  --run-dir "$ProjectRoot\data\runs\meeting_001\whisperx_pyannote\baseline_001" `
  --reference "$ProjectRoot\data\processed\manual_annotations\meeting_001\annotations.json" `
  --source-audio "$ProjectRoot\data\interim\meeting_001\audio_16k_mono.wav" `
  --audio-root "$ProjectRoot" --status draft --evaluation-id draft_win_001
```

Для генерации протокола по перенесённому запуску выполните в PowerShell следующий блок из той же корневой среды. Укажите доступный сервис Ollama в [настройках протокола](../protocol/README.md). Флаг `--diarization-lm` добавляет коррекцию голосов.

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv run --locked python -m proto_call.methods.whisperx_pyannote postprocess `
  --run-dir "$ProjectRoot\data\runs\meeting_001\whisperx_pyannote\baseline_001" `
  --protocol --protocol-id p01
```

[Сегментация и экспорт разметки](../segmentation/README.md)
