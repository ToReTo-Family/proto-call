
# Метод 2 · Parakeet TDT 0.6B v3 + Nemotron 3 Diarization

Parakeet распознаёт речь и выдаёт время токенов. Пайплайн собирает из них слова, а Nemotron определяет активность анонимных говорящих. Слова связываются с интервалами по времени. При близких вариантах назначения сохраняется признак неоднозначности и метка unknown. Обычная диаризация с перекрытиями сохраняется целиком. [Parakeet в Transformers](https://huggingface.co/docs/transformers/main/model_doc/parakeet) · [Nemotron 3 Diarization](https://huggingface.co/docs/transformers/v5.24.1/model_doc/nemotron3_diarization)

## 1. Окружение на сервере

Выполняйте команды в Bash из корня ProtoCall на Linux x86_64 с NVIDIA GPU и nvidia-smi. Один профиль uv фиксирует Python 3.12, PyTorch 2.6.0 cu124 и Transformers 5.24.1. Корневой профиль проекта продолжает использоваться, например, для команды segmentation.

```bash
PROJECT_ROOT=/home/user/Kachanov/Active/proto-call
cd "$PROJECT_ROOT"
PROFILE="$PROJECT_ROOT/configs/parakeet_nemotron_diarization"
uv sync --project "$PROFILE" --locked --python 3.12
export PYTHONPATH="$PROJECT_ROOT/source"
METHOD=proto_call.methods.parakeet_nemotron_diarization
```

Профиль создаст .venv рядом с серверным pyproject.toml. Корневой .env используется для HF_TOKEN, HF_ENDPOINT и настройки HF_HUB_CACHE при необходимости. При первом запуске задайте --allow-download, чтобы получить веса на сервере. Путь кеша можно передать явно через --cache.

## 2. Обработать встречу

```bash
RECORDING=meeting_001
RUN_ID=parakeet_d_attribution
GPU=1
WAV="$PROJECT_ROOT/data/interim/$RECORDING/audio_16k_mono.wav"
RUN="$PROJECT_ROOT/data/runs/$RECORDING/parakeet_nemotron_diarization/$RUN_ID"

# Выберите режим перед запуском. По умолчанию сохраняется только речевой прогноз.
LLM_ARGS=()
# LLM_ARGS=(--protocol --protocol-id p01)
# LLM_ARGS=(--protocol --diarization-lm --protocol-id p01)
uv run --project "$PROFILE" --locked python -m "$METHOD" run \
  --recording-id "$RECORDING" --run-id "$RUN_ID" \
  --audio "$WAV" --gpu "$GPU" --allow-download \
  --config "$PROFILE/pipeline.toml" --runs-root "$PROJECT_ROOT/data/runs" "${LLM_ARGS[@]}"
```

Укажите индекс или UUID выделенной GPU из nvidia-smi. Подайте полную монофоническую WAV 16 кГц, соответствующую манифесту нарезки. [Настройки моделей и ресурсов](./pipeline.toml)

- ASR делит вход на основные блоки по 24 с и берёт до 3 с контекста с каждой стороны. Слово включается по середине интервала в соответствующей основной области. Исходные ответы блоков сохраняются. Метки токенов переводятся в секунды встречи.
- Nemotron обрабатывает всю встречу одной потоковой сессией с переносом состояния между блоками. В модели восемь выходных каналов говорящих. Сохранение состояния не увеличивает этот предел.
- ASR и диаризация запускаются отдельными процессами. Для параллельной работы на двух GPU используйте `--parallel-diarization` и `--diarization-gpu`. Перед этапом проверяются свободные RAM, VRAM и диск. После выхода процесса освобождается его память. Вывод worker сохраняется в `logs/attempts/<attempt_id>/<stage>.log`.
- Для продолжения повторите команду с тем же RUN_ID и добавьте --resume. Пайплайн проверяет окружение, вход, конфиг, код и хеш завершённых артефактов. При изменении настроек задайте новый RUN_ID и пересчитайте RUN.
- Для запуска по уже заполненному кешу уберите --allow-download. Для удаления временных копий весов после каждого этапа используйте --temporary-cache вместе с --allow-download.

## 3. Оценить качество

GOLD указывает на итоговый JSON ручной разметки ProtoCall 2.0. Для предварительного сравнения используйте draft. Для итогового сравнения используйте reviewed. Для всех методов выбирайте одну версию эталона и одинаковые контрольные клипы.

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

transcribe-clips нужен для WER и CER на ручных одноголосых клипах. evaluate работает на CPU по сохранённому прогнозу. Уберите --clip-id для оценки без WER и CER. Для tcpWER передайте --tcpwer-collar с согласованным значением. Для проверки текстовых перебиваний передайте --episodes. VAD выводится из объединения интервалов Nemotron. [Формат общего оценщика](../../source/proto_call/shared/evaluation/README.md)

## 4. Результаты

```text
data/runs/<recording_id>/parakeet_nemotron_diarization/<run_id>/
├── config.toml
├── manifest.json
├── stages/
│   ├── asr/result.json
│   ├── diarization/result.json
│   └── attribution/result.json
├── prediction.json
├── transcript.txt
├── performance.json
├── clip_runs/<clip_id>/
└── evaluation/<evaluation_id>/
    ├── manifest.json
    └── metrics.json
```

В prediction.json находятся интервалы диаризации, слова и реплики с анонимными говорящими. performance.json содержит время, RTF и наблюдаемые пики памяти. Метрики сохраняются в общем формате в methods.parakeet_nemotron_diarization. Для переоценки задайте новый evaluation_id. При исправлении только текста можно переиспользовать сохранённые клипы с теми же ключами, границами и WAV.

uv.lock зафиксирован. Совместимость с драйвером, время, потребление памяти и качество на аудио предстоит проверить на целевом сервере.

## Windows PowerShell

Подготовка WAV и экспорт доступны в корневом окружении. Для модельного запуска используйте Bash на Linux. После копирования каталога запуска, полного WAV, чанков и эталона можно посчитать метрики на Windows. Если с сервера также скопированы результаты контрольных клипов, добавьте `--clip-id control_001` для WER и CER.

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv sync --locked --python 3.12 --group evaluation

uv run --locked --group evaluation python -m proto_call.methods.parakeet_nemotron_diarization evaluate `
  --run-dir "$ProjectRoot\data\runs\meeting_001\parakeet_nemotron_diarization\nvidia_001" `
  --reference "$ProjectRoot\data\processed\manual_annotations\meeting_001\annotations.json" `
  --source-audio "$ProjectRoot\data\interim\meeting_001\audio_16k_mono.wav" `
  --audio-root "$ProjectRoot" --status draft --evaluation-id draft_win_001
```

Для генерации протокола по перенесённому запуску выполните в PowerShell следующий блок из той же корневой среды. Укажите доступный сервис Ollama в [настройках протокола](../protocol/README.md). Флаг `--diarization-lm` добавляет коррекцию голосов.

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv run --locked python -m proto_call.methods.parakeet_nemotron_diarization postprocess `
  --run-dir "$ProjectRoot\data\runs\meeting_001\parakeet_nemotron_diarization\nvidia_001" `
  --protocol --protocol-id p01
```

[Сегментация и экспорт разметки](../segmentation/README.md)
