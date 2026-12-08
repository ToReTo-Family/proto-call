# ProtoCall

Шесть активных методов распознают и размечают говорящих на полной записи совещания. Вход для сравнения — один и тот же WAV 16 кГц, моно. Каждый запуск сохраняет единый прогноз `prediction.json` на шкале записи.

## Запуск на Linux

Для модельных процессов по умолчанию действует лимит 8 часов на этап. Его можно задать в `[resources]` параметром `worker_timeout_seconds` соответствующего `pipeline.toml`. При превышении лимита в журнале появляется `worker_timeout`, а готовые контрольные точки доступны для продолжения.

Журналы команд сохраняются в `logs/<метод>/<recording_id>/<run_id>/` в корне проекта. Каждый вызов `run`, `transcribe-clips`, `evaluate` или `postprocess` получает отдельный UTF-8 файл с именем команды, временем UTC и идентификатором попытки. В `workers/` того же каталога находится вывод дочерних процессов по этапам. Если рабочие данные и проект расположены на разных файловых системах, этот вывод копируется по завершении этапа; во время работы он доступен в каталоге прогона. Журналы подготовки данных находятся в `logs/segmentation/`, отдельной оценки — в `logs/evaluation/`, агрегирования CSV — в `logs/summary/`, архивного метода — в `logs/nemotron_transcribe/`.

К команде `run` любого из шести методов можно добавить `--protocol` и опционально `--diarization-lm`. Для готового речевого прогона используйте `postprocess`. [Команды, настройка Ollama и файлы протокола](configs/protocol/README.md)

Запускайте команды Bash из `/home/user/Kachanov/Active/proto-call`. Модельные профили рассчитаны на Linux x86_64. В инструкции каждого метода есть команды для сервера и блок PowerShell для CPU-оценки на Windows из `C:\Projects\proto-call`.

| Метод | Профиль и команды |
|---|---|
| Whisper, WhisperX, pyannote | [WhisperX](configs/whisperx_pyannote/README.md) |
| Parakeet и Nemotron | [Parakeet](configs/parakeet_nemotron_diarization/README.md) |
| GigaAM и Nemotron | [GigaAM](configs/gigaam_nemotron_diarization/README.md) |
| Qwen и ForcedAligner | [Qwen](configs/qwen_asr_forced_aligner/README.md) |
| VibeVoice-ASR | [VibeVoice](configs/vibevoice_asr/README.md) |
| TS-SEP и GigaAM | [TS-SEP](configs/ts_sep_gigaam/README.md) |

### Где искать код метода

Шесть методов находятся в `source/proto_call/methods/<method>/`. `__main__.py` принимает команды, `pipeline.py` задаёт порядок этапов и окружения, `worker.py` выполняет запрос дочернего процесса. `segmentation.py` планирует участки аудио, `asr.py` распознаёт речь, `prediction.py` собирает итоговый прогноз. `alignment.py` содержит принудительное выравнивание WhisperX и Qwen. У VibeVoice `stitching.py` сшивает реплики и метки говорящих, у TS-SEP `embeddings.py` и `separation.py` отвечают за векторы и разделение голосов. Общие адаптеры GigaAM, Nemotron и pyannote находятся в `source/proto_call/models/`.

После переноса исходников используйте новый ID для речевого запуска. `--resume`, новый `transcribe-clips` для старого запуска и повторное использование диаризации проверяют отпечатки кода. Для готовых прогнозов используйте `evaluate` и `postprocess` с прежним каталогом запуска.

GigaAM и Qwen переиспользуют окружение Nemotron. WhisperX использует отдельный GPU-профиль Community-1. TS-SEP использует CPU-профиль Community-1 и окружение GigaAM. Корневой профиль нужен для подготовки данных и общей CPU-оценки. Архив Nemotron Transcribe использует отдельный профиль.

Перед запуском подготовьте выделенную GPU с драйвером для CUDA 12.4. Для Community-1 потребуется доступ Hugging Face и системные библиотеки FFmpeg для TorchCodec. GigaAM и TS-SEP требуют FFmpeg в PATH. TS-SEP дополнительно требует собранный Kaldi и закреплённые checkout из инструкции метода.

## Полная запись и ручной эталон

### Выбор режима для всех шести методов

Сначала выполните раздел установки из инструкции выбранного метода выше. В каждой инструкции команда `run` использует массив Bash `LLM_ARGS`. Выберите одно значение до вызова команды.

| Значение в Bash | Результат |
|---|---|
| `LLM_ARGS=()` | Речевой прогноз и расшифровка с анонимными говорящими, без обращения к Ollama |
| `LLM_ARGS=(--protocol --protocol-id p01)` | Речевой прогноз, разбор встречи и DOCX |
| `LLM_ARGS=(--protocol --diarization-lm --protocol-id p01)` | Коррекция голосов перед генерацией разбора и DOCX. При отказе коррекции используется исходный прогноз |

Для нового полного запуска выберите свободный `RUN_ID`. Если речевой прогноз уже готов, используйте `postprocess` по этому каталогу. Для DOCX на машине, где выполняется команда, нужен `data/raw/template/protocol.docx`; WAV, шаблон и локальные результаты хранятся отдельно от Git. [Настройка Ollama и команды постобработки](configs/protocol/README.md)

**Запуск GPU-пайплайна с Windows.** В PowerShell откройте сессию на Linux-сервере. Укажите свой SSH-адрес. В открывшейся оболочке выполните Bash-блоки выбранного метода, включая выбор `LLM_ARGS`. Так для всех трёх режимов используются серверные CUDA-профили и серверные пути.

```powershell
$GpuServer = Read-Host 'SSH-адрес GPU-сервера (user@host)'
ssh -t $GpuServer 'cd /home/user/Kachanov/Active/proto-call && exec bash -i'
```

Для локальной работы с готовым результатом скопируйте каталог речевого прогона с сервера в `C:\Projects\proto-call\data\runs\<recording_id>\<method>\<run_id>`. В конце каждой инструкции приведены команды PowerShell для генерации протокола и оценки. При постобработке на ноутбуке укажите доступный сервер Ollama в настройках. Параметр `ollama_gpu` применяется только при запуске клиента на Linux-хосте соответствующей GPU.

### Данные для оценки

[Подготовка WAV, сегментация и экспорт из Label Studio](configs/segmentation/README.md)

Для встречи `meeting_001` во все методы передаётся `data/interim/meeting_001/audio_16k_mono.wav` длительностью 81:42,113. Оценка берёт ручную разметку только из `data/processed/manual_annotations/meeting_001/annotations.json`. Для черновой проверки явно укажите `--status draft`. Для итоговой оценки используйте `--status reviewed` после проверки каждого выбранного чанка целиком.

`transcribe-clips` нужен для WER и CER на одноголосых ручных клипах. `evaluate` работает на CPU из опубликованного прогноза. Укажите новый `--evaluation-id` после правки эталона. При неизменных клипах используйте прежний `--clip-id`. Если часть клипов изменилась, передайте новый `--clip-id` и ID предыдущего проверенного набора через `--reuse-clips`. Совпавшие по PCM и границам клипы используются повторно. Для старого эталона без SHA оценщик проверяет PCM чанков по полному WAV. После переноса каталога укажите путь к полному WAV через `--source-audio` и корень чанков через `--audio-root`.

## Результаты и диагностика

Во время `run` терминал показывает текущий этап, прошедшее время и число обработанных блоков там, где известен их объём. Для параллельной диаризации выделяется отдельная строка. При сбое выводятся этап и путь к журналу, если он уже создан. При перенаправлении stderr выводятся обычные строки при смене операции и каждые 15 секунд. Команды `segmentation prepare` и `segmentation export` также показывают прогресс.

### Загрузка и проверка кеша моделей на сервере

Из корня проекта в Bash выберите метод и его профиль. Для TS-SEP укажите профиль GigaAM. Команды не требуют WAV или GPU.

```bash
export PYTHONPATH="$PWD/source"
CACHE="$HOME/.cache/huggingface/hub"
METHOD=whisperx_pyannote
PROFILE="configs/$METHOD"
if [[ "$METHOD" == ts_sep_gigaam ]]; then PROFILE=configs/gigaam_nemotron_diarization; fi

# Разово заполнить постоянный кеш моделей выбранного метода
uv run --project "$PROFILE" --locked python -m "proto_call.methods.$METHOD" download-models --cache "$CACHE"

# Проверить тот же кеш без сети
uv run --project "$PROFILE" --locked python -m "proto_call.methods.$METHOD" check-models --cache "$CACHE"
```

Для проверки всех шести методов используйте этот блок после установки всех профилей. Для предварительного скачивания вместо `check-models` укажите `download-models`.

```bash
cache_failed=0
for method in whisperx_pyannote parakeet_nemotron_diarization gigaam_nemotron_diarization qwen_asr_forced_aligner vibevoice_asr ts_sep_gigaam; do
  profile="configs/$method"
  if [[ "$method" == ts_sep_gigaam ]]; then profile=configs/gigaam_nemotron_diarization; fi
  uv run --project "$profile" --locked python -m "proto_call.methods.$method" check-models --cache "$CACHE" || cache_failed=1
done
if (( cache_failed )); then echo 'Не все кеши готовы. См. сообщения выше и журналы в logs/.'; fi
```

Укажите тот же `--cache "$CACHE"` в штатной команде `run` из инструкции метода. Перед запуском первого worker проверяются **все снимки выбранного речевого пайплайна**. При готовом кеше этапы начинаются без сетевых запросов. `--allow-download` разрешает заполнить недостающие снимки во время этой проверки. Ошибки выводятся в терминал, записываются в журнал команды и в `logs/events.jsonl` запуска. Отдельные команды пишут журналы в `logs/<method>/`. Kaldi для TS-SEP устанавливается отдельно. Модели Ollama для опциональной постобработки настраиваются отдельно.

Для чтения сохраняется `prediction.cleaned.json`. Из него исключаются подтверждённые подписи субтитров и подозрительные английские фразы, времена и причины записываются в `logs/asr_review.json`. Штатная оценка читает `prediction.json`. Сырой текст Whisper остаётся в `stages/asr/result.json`. В методе Parakeet + Nemotron подозрительные фразы повторно распознаёт Parakeet. Опция `retry_suspect_speech` включена по умолчанию, варианты сохраняются в `logs/asr_repair_candidates.json` для ручной проверки.

```text
data/runs/<recording_id>/<method>/<run_id>/
├── manifest.json
├── config.toml
├── prediction.json
├── transcript.txt
├── performance.json
├── stages/<stage>/result.json
├── clip_runs/<clip_id>/
├── evaluation/<evaluation_id>/{manifest,metrics}.json
└── logs/
    ├── events.jsonl
    ├── attempts/<attempt_id>/<stage>.log
    └── clips/<clip_id>.log
```

Для расследования сбоя найдите последнее событие в `logs/events.jsonl`, затем откройте журнал соответствующей попытки. Манифест показывает опубликованные и проверяемые этапы. Для продолжения передайте прежний `run_id` и `--resume`. Изменение кода, окружения, полного WAV или конфига требует нового ID. Некоторые ASR-этапы и выравнивание сохраняются по блокам. Потоковый Nemotron воспроизводит сессию с начала при сбое своего этапа. Ранее завершённые прогнозы остаются доступны для оценки.

На одной GPU запускайте модельные этапы по очереди. CPU-оценку готового запуска можно выполнять одновременно со следующим GPU-прогоном. На нескольких GPU запускайте независимые методы с разными UUID и отдельными ID. Блокировка GPU координирует запуски одного пользователя на одной машине и отклоняет занятое устройство. Учитывайте общие RAM, потоки и диск. Для переноса уже рассчитанной диаризации передайте `--reuse-diarization <каталог запуска>`. Этот режим проверяет отпечаток этапа и хеш результата.

Для параллельной диаризации WhisperX, Parakeet и Qwen используйте `--parallel-diarization` и `--diarization-gpu <индекс или UUID второй карты>`. GigaAM и TS-SEP выполняют диаризацию до ASR, поскольку её результат нужен следующим этапам.

В `stages/<stage>/performance.json` сохраняются выборочные пики RSS, VRAM и загрузки CPU дерева worker. Для CPU 100% соответствует одному логическому ядру. `max_sampled_stage_peaks` в корневом `performance.json` содержит максимумы по этапам, а журналы попыток сохраняют замеры каждой попытки. При параллельных этапах это максимумы отдельных workers. `null` означает, что измерение недоступно.

Для сводки из сохранённых файлов используйте корневой профиль.

```bash
PROJECT_ROOT=/home/user/Kachanov/Active/proto-call
cd "$PROJECT_ROOT"
uv run --locked python -m proto_call.shared.experiment.summary \
  --runs-root "$PROJECT_ROOT/data/runs" --output "$PROJECT_ROOT/data/runs/comparison.csv"
```

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv run --locked python -m proto_call.shared.experiment.summary `
  --runs-root "$ProjectRoot\data\runs" --output "$ProjectRoot\data\runs\comparison.csv"
```

Сравнивайте строки `primary=True` в одной группе `comparison_group`. При сравнении RTF учитывайте режим кеша, GPU, повторные попытки, переиспользование диаризации и дополнительный контроль смеси у TS-SEP. Медианы и P90 границ по нескольким встречам вычисляйте по отдельным парам интервалов. [Определения метрик](md/audio_quality_metrics.md)

Перед длинным прогоном проверьте реальный стык, последнюю неполную порцию, запись прогноза и CPU-оценку. Для TS-SEP дополнительно проверьте извлечение i-векторов, один отделённый WAV и восстановление после потери WAV на пробном запуске. Для VibeVoice проверьте сопоставление ID между двумя блоками. На полном WAV контролируйте завершение всех этапов, память, корректность границ и наличие одного итогового прогноза.
