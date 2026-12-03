# Сегментация и экспорт разметки

Для встречи `meeting_001` исходник лежит в `data/raw/meeting_audio/meeting_2026-10-12.mp3`. Команды используют Python 3.12 и корневое окружение ProtoCall. Параметры Silero VAD и длительность чанков задаются в [segmentation.toml](../segmentation.toml). Для модельных прогонов используйте моно WAV 16 кГц.

## 1. Подготовить WAV и чанки

Для уже подготовленной `meeting_001` переходите к разметке или экспорту. Команда `prepare` требует новый каталог и не перезаписывает существующий. Если нужна другая нарезка, используйте новый ID встречи и размечайте чанки по новому манифесту.

### Linux Bash

```bash
PROJECT_ROOT=/home/user/Kachanov/Active/proto-call
cd "$PROJECT_ROOT"
uv sync --locked --python 3.12

uv run --locked segmentation prepare \
  --input "$PROJECT_ROOT/data/raw/meeting_audio/meeting_2026-10-12.mp3" \
  --output "$PROJECT_ROOT/data/interim/meeting_001" \
  --config "$PROJECT_ROOT/configs/segmentation.toml"
```

### Windows PowerShell

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv sync --locked --python 3.12

uv run --locked segmentation prepare `
  --input "$ProjectRoot\data\raw\meeting_audio\meeting_2026-10-12.mp3" `
  --output "$ProjectRoot\data\interim\meeting_001" `
  --config "$ProjectRoot\configs\segmentation.toml"
```

| Выход в `data/interim/meeting_001/` | Назначение |
|---|---|
| `audio_16k_mono.wav` | Полная запись для модельных методов |
| `chunks/` | Фрагменты для ручной разметки |
| `manifest.json` | Границы чанков на шкале записи и хеши WAV |
| `tasks.json` | Задания для импорта в Label Studio |
| `audio_info.json`, `vad.json` | Свойства записи и результаты VAD для контроля нарезки |

## 2. Разметить чанки в Label Studio

Если запускаете ранее установленный Label Studio на той же машине, задайте корень локальных файлов перед запуском. В случае Docker используйте путь внутри контейнера, в который примонтирован `data/interim`. [Настройка локальных файлов Label Studio](https://labelstud.io/guide/storage_local)

**Linux Bash**

```bash
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/home/user/Kachanov/Active/proto-call/data/interim
label-studio start
```

**Windows PowerShell**

```powershell
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = 'true'
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = 'C:\Projects\proto-call\data\interim'
label-studio start
```

1. В настройках интерфейса проекта примените содержимое [label_studio.xml](../label_studio.xml). Импортируйте `data/interim/meeting_001/tasks.json`. Проверьте воспроизведение одного чанка.
2. Используйте один и тот же ID говорящего на протяжении встречи. Для `speech` заполните говорящего и текст, для `unintelligible` укажите говорящего и оставьте текст пустым. Если говорящий неизвестен, выберите `unknown`.
3. Черновую разметку сохраните как `draft`. Ставьте `reviewed` после проверки всего чанка. Оставьте одну действующую аннотацию на задание.
4. В Label Studio выберите полный экспорт **JSON**. Сохраните его как `data/interim/meeting_001/annotations/json_label.json`. Конвертер использует `annotations[].result` и ID регионов из полного экспорта. [Форматы экспорта Label Studio](https://labelstud.io/guide/export)

## 3. Собрать эталон `annotations.json`

Передайте полный JSON из Label Studio и манифест той же нарезки. При успешном завершении команда заменяет прежний `annotations.json` по указанному пути.

### Linux Bash

```bash
PROJECT_ROOT=/home/user/Kachanov/Active/proto-call
cd "$PROJECT_ROOT"
uv run --locked --python 3.12 segmentation export \
  --input "$PROJECT_ROOT/data/interim/meeting_001/annotations/json_label.json" \
  --manifest "$PROJECT_ROOT/data/interim/meeting_001/manifest.json" \
  --output "$PROJECT_ROOT/data/processed/manual_annotations/meeting_001/annotations.json"
```

### Windows PowerShell

```powershell
$ProjectRoot = 'C:\Projects\proto-call'
Set-Location -LiteralPath $ProjectRoot
uv run --locked --python 3.12 segmentation export `
  --input "$ProjectRoot\data\interim\meeting_001\annotations\json_label.json" `
  --manifest "$ProjectRoot\data\interim\meeting_001\manifest.json" `
  --output "$ProjectRoot\data\processed\manual_annotations\meeting_001\annotations.json"
```

Команда выведет число сохранённых чанков и интервалов. В оценщике укажите этот `annotations.json` и статус нужной разметки. После правок в Label Studio повторите экспорт JSON и команду `segmentation export`, затем запустите оценку с новым ID. Нарезка для этого уже есть. [Инструкция по оценке](../../source/proto_call/shared/evaluation/README.md)
