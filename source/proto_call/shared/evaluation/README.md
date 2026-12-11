# Оценка одной встречи

Для предварительной оценки используйте сохранённый прогноз запуска `baseline_001` и текущий `annotations.json`.

### Linux Bash

```bash
PROJECT_ROOT=/home/user/Kachanov/Active/proto-call
cd "$PROJECT_ROOT"
uv sync --locked --python 3.12 --group evaluation

  --prediction "$PROJECT_ROOT/data/runs/meeting_001/parakeet_nemotron_diarization/parakeet_a_control/prediction.json" \

uv run --locked --group evaluation python -m proto_call.shared.evaluation \
  --reference "$PROJECT_ROOT/data/processed/manual_annotations/meeting_001/annotations.json" \
  --prediction "$PROJECT_ROOT/data/runs/meeting_001/parakeet_nemotron_diarization/parakeet_d_attribution/prediction.json" \
  --status draft --audio-root "$PROJECT_ROOT" \
  --output "$PROJECT_ROOT/data/runs/meeting_001/parakeet_nemotron_diarization/parakeet_d_attribution/comparison.json"
```

### Windows PowerShell

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv sync --locked --python 3.12 --group evaluation

uv run --locked --group evaluation python -m proto_call.shared.evaluation `
  --reference "$ProjectRoot\data\processed\manual_annotations\meeting_001\annotations.json" `
  --prediction "$ProjectRoot\data\runs\meeting_001\whisperx_pyannote\baseline_001\prediction.json" `
  --status draft --audio-root "$ProjectRoot" `
  --output "$ProjectRoot\data\runs\meeting_001\comparison.json"
```

Повторите `--prediction` для остальных методов одного сравнения. Для проверки хеша запуска, загрузки контрольных клипов и сохранения отчёта в `evaluation/<evaluation_id>/` используйте команду `evaluate` конкретного метода. Текстовая маска строится по ручной разметке и одинакова для всех методов. В оценку входит слово, середина которого попадает в маску. По умолчанию отбираются чанки `reviewed`. В `draft` область оценки ограничена явно размеченными интервалами.

## Прогноз

Пример структуры (время в секундах от начала совещания):

```json
{
  "method": "whisperx_pyannote",
  "recording_id": "meeting_001",
  "vad": [{"start_sec": 7.2, "end_sec": 8.6}],
  "diarization": [{"start_sec": 7.2, "end_sec": 8.6, "speaker_id": "S0"}],
  "utterances": [{"start_sec": 7.2, "end_sec": 8.6, "speaker_id": "S0", "transcript": "добрый день"}],
  "words": [{"start_sec": 7.2, "end_sec": 7.9, "speaker_id": "S0", "transcript": "добрый"},
            {"start_sec": 7.9, "end_sec": 8.6, "speaker_id": "S0", "transcript": "день"}]
}
```

Включайте только полученные этапы. Пустой массив означает выполненный этап с пустым результатом. Для VAD при отсутствии отдельного выхода используются акустические интервалы, затем интервалы реплик. Происхождение отмечено в отчёте. Метки спикеров должны быть сквозными во встрече. Для cpWER поле `words` имеет приоритет над `utterances`. При указанном `--tcpwer-collar` оценщик также считает tcpWER с симметричным расширением времени слов гипотезы на этот допуск. Слова внутри региона без пословных границ получают равные доли его длительности. Опциональный расчёт tcpWER использует динамическое программирование и на длинных записях может быть существенно медленнее cpWER.

Для WER/CER распознаватель отдельно обрабатывает фиксированные ручные одноголосые клипы. Передайте поле `clip_asr` со словарём «chunk_id/region_id → строка распознавания» для всех пригодных речевых клипов. Пустая строка означает, что ASR пропустила клип. В Python список клипов доступен через `solo_regions(reference.regions)` с фильтром `kind == "speech"`. Учитываются только полностью одноголосые регионы, в том числе для тихого среза.

Для проверки сохранности перебиваний `--episodes` принимает вручную составленный список объектов вида `{"start_sec": 12.0, "end_sec": 13.5, "speakers": {"spk_01": "сделаю", "spk_02": "да"}}`. Выберите эпизоды внутри общей маски с однозначным текстом и границами. На границе эпизода применяется то же правило середины слова. Если важна точность на стыках, передавайте пословные границы.

`--replacements` принимает JSON-словарь, например `{"2": "два"}`. Числовые преобразования применяются к отдельным токенам после приведения регистра и ё/е. Используйте один словарь во всех опытах.

## Чтение отчёта

WER, CER, cpWER и tcpWER представлены полем `error_pct` и исходными счётчиками. DER и его составляющие — в процентах и спикер-секундах. Precision, recall, F1 и покрытие — доли от 0 до 1. Временные ошибки — миллисекунды. Нулевой знаменатель даёт `null`; счётчики рядом показывают объём данных. Пропущенный вход этапа означает, что его отдельная оценка недоступна. При сравнении разных встреч суммируйте числители и знаменатели, сопоставление голосов всегда выполняется внутри одной встречи.
