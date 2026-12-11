# Метод 5 · Microsoft VibeVoice-ASR

VibeVoice-ASR одновременно выдаёт текст, границы реплик и анонимные номера говорящих. Пайплайн переводит границы на шкалу всей встречи и сопоставляет говорящих на стыках блоков. [Модель Microsoft](https://huggingface.co/microsoft/VibeVoice-ASR-HF) · [Интерфейс Transformers](https://huggingface.co/docs/transformers/model_doc/vibevoice_asr)

## 1. Окружение на сервере

Выполняйте команды в Bash из корня проекта на Linux x86_64. Нужны uv, Python 3.12, `nvidia-smi` и выделенная NVIDIA GPU с аппаратной поддержкой BF16 и драйвером, совместимым с CUDA 12.4. Профиль использует Transformers 5.24.1 и PyTorch 2.6.0 cu124. Для запуска используется одна среда в `configs/vibevoice_asr/.venv`.

```bash
PROJECT_ROOT=/home/user/Kachanov/Active/proto-call
cd "$PROJECT_ROOT"
PROFILE="$PROJECT_ROOT/configs/vibevoice_asr"
uv sync --project "$PROFILE" --locked --python 3.12

export PYTHONPATH="$PROJECT_ROOT/source"
METHOD=proto_call.methods.vibevoice_asr
```

Переменные `HF_TOKEN`, `HF_ENDPOINT` и `HF_HUB_CACHE` можно задать в корневом `.env`. Для явного выбора каталога кеша используйте `--cache`.

## 2. Запуск встречи

Вход — полная моно WAV 16 кГц на шкале ручной разметки. Путь ниже приведён для примера. На сервере подставьте путь к файлу своей встречи и индекс или UUID выделенной GPU.

```bash
RECORDING=meeting_001
RUN_ID=vibevoice_a_control
GPU=1
WAV="$PROJECT_ROOT/data/interim/$RECORDING/audio_16k_mono.wav"
RUN="$PROJECT_ROOT/data/runs/$RECORDING/vibevoice_asr/$RUN_ID"

# Выберите режим перед запуском. По умолчанию сохраняется только речевой прогноз.
LLM_ARGS=()
# LLM_ARGS=(--protocol --protocol-id p01)
# LLM_ARGS=(--protocol --diarization-lm --protocol-id p01)
uv run --project "$PROFILE" --locked python -m "$METHOD" run \
  --recording-id "$RECORDING" --run-id "$RUN_ID" \
  --audio "$WAV" --gpu "$GPU" --allow-download \
  --config "$PROFILE/pipeline.toml" --runs-root "$PROJECT_ROOT/data/runs" "${LLM_ARGS[@]}"
```

- **ASR.** По умолчанию шаг окон составляет 60 с, а перекрытие — 10 с. Каждый вход пересчитывается в 24 кГц в памяти. При лимите генерации, ошибке разбора ответа или нехватке VRAM проблемное окно делится. Сырой ответ, границы и статистика токенов сохраняются в JSON, если соответствующие данные получены. [Разбор изменений и эксперименты](../../md/vibevoice_improvements.md)
- **Сопоставление говорящих.** На общей части соседних блоков совпадение должно быть лучшим в обе стороны и пройти пороги по длительности, покрытию и отрыву от следующего кандидата. При слабом совпадении создаётся новый анонимный ID. Один участник может получить несколько ID, если его не слышно на стыке. Повторные реплики удаляются при совпадении ID и достаточном сходстве текста и времени. Сомнительные повторы остаются в прогнозе.
- **Ресурсы.** Предварительная проверка по умолчанию требует 28 GiB свободной VRAM, 16 GiB RAM и 25 GiB на дисках результатов и кеша. Это стартовые пороги, фактическое потребление зависит от длины блока и ответа. Пайплайн останавливается при нехватке ресурсов. После выхода GPU-процесса освобождаются его RAM и VRAM. При необходимости подберите меньший `core_seconds` в [pipeline.toml](./pipeline.toml) и начните запуск с новым ID.
- **Повторный запуск.** Добавьте `--resume` и сохраните тот же `RUN_ID`, вход, настройки и среду. Продолжение работает с завершённых этапов. При сбое ASR весь этап распознавания запускается заново, сохранённые результаты блоков доступны для разбора ошибки.
- **Кеш.** Для запуска с готовыми весами уберите `--allow-download`. Для временного хранения весов добавьте `--temporary-cache` вместе с `--allow-download`. Изолированный кеш тяжёлого этапа удаляется после выхода процесса.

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

`transcribe-clips` запускает модель на ручных одноголосых фрагментах для WER и CER. `evaluate` вычисляет метрики на CPU из сохранённых результатов. Для оценки без контрольных клипов пропустите первую команду и уберите `--clip-id` из второй. Для повторной оценки задайте новый `EVALUATION_ID`.

Основная метрика сравнения — **cpWER**. DER, VAD и обнаружение перекрытий считаются по интервалам распознанных реплик с источником `utterance_intervals`. Пропуск текста может увеличивать ошибку активности или диаризации. Таймкоды характеризуют границы реплик. В `tcpWER` с флагом `--tcpwer-collar` оценщик использует приближённые времена слов внутри реплик. Для проверки текста при перебиваниях передайте `--episodes`. [Формат общего оценщика](../../source/proto_call/shared/evaluation/README.md)

## 4. Результаты

```text
data/runs/<recording_id>/vibevoice_asr/<run_id>/
├── config.toml
├── manifest.json
├── stages/
│   ├── asr/
│   │   ├── blocks/block_00001.json
│   │   ├── result.json
│   │   └── performance.json
│   └── attribution/result.json
├── prediction.json
├── transcript.txt
├── performance.json
├── clip_runs/<clip_id>/
└── evaluation/<evaluation_id>/{manifest,metrics}.json
```

`prediction.json` содержит реплики и таблицу сопоставления локальных ID. `performance.json` содержит длительность, RTF и наблюдаемые пики памяти по этапам. В `metrics.json` показатели находятся в `methods.vibevoice_asr`.

Версии зависимостей зафиксированы в `uv.lock`. Работоспособность CUDA, потребление памяти и качество на встречах предстоит проверить на сервере.

## Windows PowerShell

Подготовка WAV и экспорт доступны в корневом окружении. Для модельного запуска используйте Bash на Linux. После копирования каталога запуска, полного WAV, чанков и эталона можно посчитать метрики на Windows. Если с сервера также скопированы результаты контрольных клипов, добавьте `--clip-id control_001` для WER и CER.

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv sync --locked --python 3.12 --group evaluation

uv run --locked --group evaluation python -m proto_call.methods.vibevoice_asr evaluate `
  --run-dir "$ProjectRoot\data\runs\meeting_001\vibevoice_asr\vibevoice_001" `
  --reference "$ProjectRoot\data\processed\manual_annotations\meeting_001\annotations.json" `
  --source-audio "$ProjectRoot\data\interim\meeting_001\audio_16k_mono.wav" `
  --audio-root "$ProjectRoot" --status draft --evaluation-id draft_win_001
```

Для генерации протокола по перенесённому запуску выполните в PowerShell следующий блок из той же корневой среды. Укажите доступный сервис Ollama в [настройках протокола](../protocol/README.md). Флаг `--diarization-lm` добавляет коррекцию голосов.

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv run --locked python -m proto_call.methods.vibevoice_asr postprocess `
  --run-dir "$ProjectRoot\data\runs\meeting_001\vibevoice_asr\vibevoice_001" `
  --protocol --protocol-id p01
```

[Сегментация и экспорт разметки](../segmentation/README.md)
