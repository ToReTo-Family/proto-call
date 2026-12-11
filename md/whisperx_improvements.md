# Улучшения WhisperX + pyannote

- WhisperX повторно выравнивает пропущенные слова и слова с подозрительными таймкодами между двумя надёжными границами. Используется исходный текст Whisper. При неудаче остаётся исходное выравнивание. Исправленные слова помечаются `whisperx_local_repair`, подробности пишутся в `logs/asr_diagnostics/`. В профиле по умолчанию до трёх локальных попыток на проход выравнивания окна и порог 3 секунды на слово. `alignment.local_retry_limit = 0` возвращает прежний режим.
- Допуск назначения ближайшего говорящего и пауза для объединения слов в реплику настраиваются отдельно. Оба по умолчанию равны 0,8 с. Команда `compare_attribution` пересчитывает допустимые расстояния 0,2, 0,4 и 0,8 с по сохранённым словам и диаризации на CPU, в новый каталог. Варианты можно передать общему оценщику в одном вызове.
- В новых отчётах `speaker_recall` показывает по каждой ручной метке пропуск речи, обнаруженную речь без активности сопоставленного кластера и полноту обнаружения этого кластера. Есть срезы по перекрытиям и тихим одноголосым репликам при наличии WAV. Для WER/CER тихого участника можно использовать штатные контрольные клипы и их детализацию по ключам ручных реплик. Сравнение `large-v3-turbo` и `large-v3` выполняется через отдельный TOML с другим `models.asr.repo` и новым ID прогона.

```powershell
$env:PYTHONPATH = 'source'
$Run = 'data/runs/meeting_001/whisperx_pyannote/baseline_gpu'
$Out = 'data/experiments/whisperx_attribution_001'
uv run --locked python -m proto_call.methods.whisperx_pyannote.compare_attribution --run-dir $Run --output-dir $Out
uv run --locked --group evaluation python -m proto_call.shared.evaluation `
  --reference data/processed/manual_annotations/meeting_001/annotations.json --status draft --audio-root . `
  --prediction "$Run/prediction.json" --prediction "$Out/whisperx_pyannote_gap_0.2.json" `
  --prediction "$Out/whisperx_pyannote_gap_0.4.json" --prediction "$Out/whisperx_pyannote_gap_0.8.json" `
  --output "$Out/metrics.json"
```

Локальная проверка на `baseline_gpu` воспроизвела исходные слова и реплики при 0,8 с. При 0,2, 0,4 и 0,8 с без назначения осталось соответственно 309, 229 и 146 слов. Сравнение cpWER требует окружения с группой `evaluation`. Улучшение таймкодов и качества предстоит проверить на Linux с GPU, на одной версии эталона и отдельно на репликах тихого участника.

## Четыре эксперимента с гиперпараметрами

Для каждого прогона сделайте отдельную копию [`configs/whisperx_pyannote/pipeline.toml`](../configs/whisperx_pyannote/pipeline.toml), замените значения в указанных секциях и передайте копию через `--config`. Блоки ниже показывают точные значения для секций `[models.asr]`, `[asr]` и `[alignment]`. Секции моделей выравнивания и диаризации, ресурсов и назначения говорящего берутся из исходного конфига. Каждый запуск получает новый `run_id`.

### A. Контроль без локального выравнивания

**Конфиг** `configs/whisperx_pyannote/experiment_a_control.toml` · **ID прогона** `whisperx_a_control`.

В копии рабочего профиля заменяем только `alignment.local_retry_limit` с `3` на `0`.

```toml
[models.asr]
repo = "openai/whisper-large-v3-turbo"
revision = "main"

[asr]
chunk_seconds = 30
stride_seconds = 5
batch_size = 4

[alignment]
max_word_seconds = 3.0
local_retry_limit = 0
```

Этот прогон даёт контрольную точку на текущем коде. Окно 30 с включает до 5 с контекста с каждой стороны, шаг основного участка равен 20 с. Ожидаем поведение, близкое к историческому `baseline_gpu`. Для следующих сравнений используем заново измеренные показатели A.

### B. Локальное повторное выравнивание

**Конфиг** `configs/whisperx_pyannote/experiment_b_local_alignment.toml` · **ID прогона** `whisperx_b_local_alignment`.

Значения совпадают с текущим рабочим профилем. По сравнению с A заменяем только `alignment.local_retry_limit` с `0` на `3`.

```toml
[models.asr]
repo = "openai/whisper-large-v3-turbo"
revision = "main"

[asr]
chunk_seconds = 30
stride_seconds = 5
batch_size = 4

[alignment]
max_word_seconds = 3.0
local_retry_limit = 3
```

**B против A.** Проверяем, восстанавливает ли повторное выравнивание уже распознанные слова и уточняет ли интервалы длиннее 3 с. Три попытки ограничивают дополнительную работу на каждом проходе по окну. Ожидаем меньше потерянных слов и подозрительно длинных интервалов. Подтверждаем это на вручную проверенных таймкодах, по удалённым словам в cpWER и по времени этапа.

### C. Больше контекста на стыках окон

**Конфиг** `configs/whisperx_pyannote/experiment_c_more_context.toml` · **ID прогона** `whisperx_c_more_context`.

По сравнению с B заменяем только `asr.stride_seconds` с `5` на `7.5`.

```toml
[models.asr]
repo = "openai/whisper-large-v3-turbo"
revision = "main"

[asr]
chunk_seconds = 30
stride_seconds = 7.5
batch_size = 4

[alignment]
max_word_seconds = 3.0
local_retry_limit = 3
```

**C против B.** Whisper получает до 7,5 с контекста с каждой стороны при той же максимальной длине входа. Шаг уменьшается с 20 до 15 с, поэтому меняется и расположение стыков. Проверяем, чаще ли сохраняются слова в эталонных репликах около границ окон и не добавляются ли дубли. Окон станет больше, поэтому отдельно измеряем стоимость изменения по времени обработки.

### D. Распознавание с Whisper large-v3

**Конфиг** `configs/whisperx_pyannote/experiment_d_large_v3.toml` · **ID прогона** `whisperx_d_large_v3`.

По сравнению с B заменяем только `models.asr.repo` на `openai/whisper-large-v3`. Значение `revision = "main"` относится к репозиторию выбранной модели. Для воспроизводимости фиксируем SHA снимка из манифеста.

```toml
[models.asr]
repo = "openai/whisper-large-v3"
revision = "main"

[asr]
chunk_seconds = 30
stride_seconds = 5
batch_size = 4

[alignment]
max_word_seconds = 3.0
local_retry_limit = 3
```

**D против B.** Проверяем, даёт ли `large-v3` меньше пропусков слов уже на этапе ASR при тех же окнах и выравнивании. В первую очередь сравниваем WER и долю удалений на одинаковых контрольных клипах тихого участника. На полной записи сверяем cpWER, время и пик VRAM.

### Условия сравнения

Все варианты обрабатывают один полный WAV. Для оценки используйте один SHA-256 эталона, одинаковые статусы разметки, покрытие и контрольные клипы. Зафиксируйте SHA моделей, устройство и настройки Community-1. При переиспользовании диаризации проверяйте совместимость штатной командой запуска. На одинаковых интервалах диаризации DER у вариантов совпадёт. Отдельно проверяйте полноту голоса и сохранность его слов на подтверждённых репликах тихого участника, в том числе при перебиваниях.
