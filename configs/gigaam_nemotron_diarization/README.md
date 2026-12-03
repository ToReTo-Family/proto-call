# Метод 3 · Nemotron 3 Diarization → GigaAM-v4 RNN-T

Nemotron сначала размечает активность говорящих на всей встрече. GigaAM распознаёт выделенные интервалы на русском. При одновременной речи фрагмент моносмеси распознаётся один раз, а его текст получает метку unknown. В прогнозе сохраняются раздельные акустические интервалы всех обнаруженных голосов. [Исходники закреплённой ревизии GigaAM](https://huggingface.co/ai-sage/GigaAM-v4/blob/9fe3ebf50c9e0cce5eed60d546938632238b6a96/modeling_gigaam.py) · [Интерфейс Nemotron](https://huggingface.co/docs/transformers/v5.24.1/model_doc/nemotron3_diarization)

## 1. Окружения на сервере

Выполняйте команды в Bash из корня проекта на Linux x86_64. Требуются uv, Python 3.12, GPU с поддержкой CUDA 12.4, nvidia-smi и ffmpeg в PATH.

```bash
PROJECT_ROOT=/home/user/Kachanov/Active/proto-call
cd "$PROJECT_ROOT"
NEMOTRON="$PROJECT_ROOT/configs/parakeet_nemotron_diarization"
PROFILE="$PROJECT_ROOT/configs/gigaam_nemotron_diarization"
uv sync --project "$NEMOTRON" --locked --python 3.12
uv sync --project "$PROFILE" --locked --python 3.12

export PYTHONPATH="$PROJECT_ROOT/source"
METHOD=proto_call.methods.gigaam_nemotron_diarization
```

Профиль Nemotron переиспользуется из метода № 2 и содержит Transformers 5.24.1. Профиль GigaAM использует Transformers 4.57.6. Оба используют PyTorch 2.6.0 cu124 и запускают модели на GPU по очереди. Если среда Nemotron уже установлена, используется та же .venv. Корневой профиль остаётся доступен для сегментации и общего оценщика.

При необходимости укажите HF_TOKEN, HF_ENDPOINT и HF_HUB_CACHE в корневом .env. GigaAM загружает модельный Python-код только из указанного SHA ветки rnnt. Для замены ревизии требуется сверить новый исходник и обновить закреплённый SHA в адаптере и конфиге.

## 2. Запуск встречи

```bash
RECORDING=meeting_001
RUN_ID=gigaam_001
GPU=0
WAV="$PROJECT_ROOT/data/interim/$RECORDING/audio_16k_mono.wav"
RUN="$PROJECT_ROOT/data/runs/$RECORDING/gigaam_nemotron_diarization/$RUN_ID"

# Выберите режим перед запуском. По умолчанию сохраняется только речевой прогноз.
LLM_ARGS=()
# LLM_ARGS=(--protocol --protocol-id p01)
# LLM_ARGS=(--protocol --diarization-lm --protocol-id p01)
uv run --project "$PROFILE" --locked python -m "$METHOD" run \
  --recording-id "$RECORDING" --run-id "$RUN_ID" \
  --audio "$WAV" --gpu "$GPU" --allow-download \
  --config "$PROFILE/pipeline.toml" --runs-root "$PROJECT_ROOT/data/runs" "${LLM_ARGS[@]}"
```

Укажите индекс или UUID выделенной GPU. Вход — полная моно WAV 16 кГц на шкале времени разметки. Параметры диаризации совпадают с настройками метода № 2 при поставляемых конфигах. Nemotron запускается в одной сессии на всю запись и поддерживает до восьми каналов говорящих. Путь к интерпретатору Nemotron можно переопределить флагом --diarization-python. [Настройки метода](./pipeline.toml)

GigaAM получает фрагменты длительностью до 24 секунд по умолчанию. Сохраняются исходные ответы raw и e2e и доступные времена слов. Для оценки по умолчанию берётся raw. Границы реплик наследуются от входных фрагментов. Если пословный выход не покрывает весь выбранный текст, prediction.json содержит только реплики для текстовой оценки. Идентификаторы проблемных фрагментов записываются в incomplete_word_timing_fragments.

- Для запуска по готовому кешу уберите --allow-download. Для очистки временного кеша после этапа используйте --temporary-cache вместе с --allow-download.
- Для продолжения повторите команду с тем же RUN_ID и добавьте --resume. Пайплайн сверяет настройки, вход, версии библиотек и готовые артефакты. При нехватке ресурсов сохраняется причина остановки.
- Каждый этап загружает одну модель в отдельном процессе. После завершения процесса память освобождается. Готовые артефакты можно переиспользовать при продолжении того же запуска.

## 3. Оценка качества

Ручной эталон нужен на этапе оценки. Используйте один экспорт разметки и одинаковый статус чанков при сравнении методов.

```bash
GOLD="$PROJECT_ROOT/data/processed/manual_annotations/$RECORDING/annotations.json"
STATUS=draft
CLIP_ID=control_001
EVALUATION_ID=draft_001

uv run --project "$PROFILE" --locked python -m "$METHOD" transcribe-clips \
  --run-dir "$RUN" --reference "$GOLD" --status "$STATUS" --audio-root "$PROJECT_ROOT" \
  --clip-id "$CLIP_ID" --gpu "$GPU" --allow-download

uv run --project "$PROFILE" --locked python -m "$METHOD" evaluate \
  --run-dir "$RUN" --reference "$GOLD" --status "$STATUS" --audio-root "$PROJECT_ROOT" \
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

## Windows PowerShell

Подготовка WAV и экспорт доступны в корневом окружении. Для модельного запуска используйте Bash на Linux. После копирования каталога запуска, полного WAV, чанков и эталона можно посчитать метрики на Windows. Если с сервера также скопированы результаты контрольных клипов, добавьте `--clip-id control_001` для WER и CER.

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv sync --locked --python 3.12 --group evaluation

uv run --locked --group evaluation python -m proto_call.methods.gigaam_nemotron_diarization evaluate `
  --run-dir "$ProjectRoot\data\runs\meeting_001\gigaam_nemotron_diarization\gigaam_001" `
  --reference "$ProjectRoot\data\processed\manual_annotations\meeting_001\annotations.json" `
  --source-audio "$ProjectRoot\data\interim\meeting_001\audio_16k_mono.wav" `
  --audio-root "$ProjectRoot" --status draft --evaluation-id draft_win_001
```

Для генерации протокола по перенесённому запуску выполните в PowerShell следующий блок из той же корневой среды. Укажите доступный сервис Ollama в [настройках протокола](../protocol/README.md). Флаг `--diarization-lm` добавляет коррекцию голосов.

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv run --locked python -m proto_call.methods.gigaam_nemotron_diarization postprocess `
  --run-dir "$ProjectRoot\data\runs\meeting_001\gigaam_nemotron_diarization\gigaam_001" `
  --protocol --protocol-id p01
```

[Сегментация и экспорт разметки](../segmentation/README.md)
