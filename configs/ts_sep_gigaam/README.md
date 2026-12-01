# Метод 6 · TS-SEP + GigaAM-v4 RNN-T

Pyannote определяет начальную активность говорящих, Kaldi извлекает i-векторы, TS-SEP уточняет активность и разделяет моносмесь. GigaAM восстанавливает текст отдельно для каждого отделённого голоса. Для измерения эффекта разделения та же GigaAM обрабатывает исходную смесь с теми же границами. [TS-SEP](https://merl.com/publications/docs/TR2024-006.pdf) · [Чекпойнт](https://huggingface.co/boeddeker/tssep_77_62000)

## 1. Окружения и внешние инструменты

Команды выполняются в Bash из корня проекта на Linux x86_64. Нужны uv, git, curl, ffmpeg, nvidia-smi, GPU с драйвером для CUDA 12.4 и собранный Kaldi с рецептом LibriSpeech s5. Kaldi и pyannote используются на CPU. TS-SEP и GigaAM работают на GPU последовательно. [Установка Kaldi](https://kaldi-asr.org/doc/install.html)

```bash
PYANNOTE=configs/whisperx_pyannote/diarization
GIGAAM=configs/gigaam_nemotron_diarization
PROFILE=configs/ts_sep_gigaam

uv sync --project "$PYANNOTE" --locked --python 3.12
uv sync --project "$GIGAAM" --locked --python 3.12
uv sync --project "$PROFILE" --locked --python 3.11

export PYTHONPATH="$PWD/source"
METHOD=proto_call.methods.ts_sep_gigaam
```

Метод использует готовые профили pyannote и GigaAM. В `configs/ts_sep_gigaam/.venv` устанавливаются зависимости для Kaldi-адаптера и TS-SEP. Код MERL подключается из закреплённого локального checkout. Репозиторий рецепта нужен для исходной конфигурации модели.

```bash
DEPS="$HOME/protocall-deps"
mkdir -p "$DEPS"

git clone https://github.com/merlresearch/tssep.git "$DEPS/tssep"
git -C "$DEPS/tssep" checkout --detach 797b2eb98a3dcb37a9793d8a996f03bcc51d4ea1
git clone https://github.com/fgnt/tssep_data.git "$DEPS/tssep_data"
git -C "$DEPS/tssep_data" checkout --detach 0129018f3258371d641f10004e0cd970418dbfd9

mkdir -p "$DEPS/kaldi-models"
curl -fL 'https://kaldi-asr.org/models/13/0013_librispeech_v1_extractor.tar.gz' \
  -o "$DEPS/kaldi-models/0013_librispeech_v1_extractor.tar.gz"
tar -xzf "$DEPS/kaldi-models/0013_librispeech_v1_extractor.tar.gz" -C "$DEPS/kaldi-models"

export TSSEP_SOURCE="$DEPS/tssep"
export TSSEP_RECIPE="$DEPS/tssep_data"
export KALDI_ROOT=/absolute/path/to/compiled/kaldi
export TSSEP_IVECTOR_EXTRACTOR="$DEPS/kaldi-models/exp/nnet3_cleaned/extractor"
```

Подставьте путь к собранному checkout Kaldi. В `KALDI_ROOT` нужны `egs/librispeech/s5/path.sh`, `tools/config/common_path.sh` и бинарники в `src/`. Если структура архива отличается, укажите папку с `final.ie` в `TSSEP_IVECTOR_EXTRACTOR`. Пути Kaldi, экстрактора и каталога результатов должны быть без пробелов и спецсимволов. Для извлечения используется готовый i-vector extractor LibriSpeech m13. Этапы обучения и подготовка LibriCSS для этого запуска не требуются. [Модель Kaldi m13](https://kaldi-asr.org/models/m13)

В корневом `.env` задайте `HF_TOKEN` с доступом к pyannote Community-1. При необходимости укажите `HF_ENDPOINT` и `HF_HUB_CACHE`. Вес TS-SEP берётся из закреплённой ревизии со сверкой SHA-256. Указать другой интерпретатор TS-SEP можно через `TSSEP_PYTHON`, а интерпретатор pyannote — через `--diarization-python`.

## 2. Запуск встречи

Вход — полная моно WAV 16 кГц на шкале ручной разметки. Подставьте действительный путь к записи и индекс или UUID выделенной GPU.

```bash
RECORDING=meeting_001
RUN_ID=ts_sep_001
GPU=0
WAV="data/interim/$RECORDING/audio_16k_mono.wav"
RUN="data/runs/$RECORDING/ts_sep_gigaam/$RUN_ID"

uv run --project "$GIGAAM" --locked python -m "$METHOD" run \
  --recording-id "$RECORDING" --run-id "$RUN_ID" \
  --audio "$WAV" --gpu "$GPU" --allow-download
```

- Pyannote работает на всей записи. i-векторы берутся только с одноголосых участков его разметки. Голоса с недостаточным количеством такого аудио отмечаются в артефакте. Их потеря учитывается в итоговой оценке.
- TS-SEP обрабатывает основные окна по 30 секунд и добавляет до двух секунд контекста с каждой стороны. Он переносит в прогноз только основную часть окна. Кандидатов берём из начальной диаризации, пустые слоты заполняем нулями. При превышении восьми кандидатов окно делится. Если получить допустимое окно не удаётся, запуск останавливается с таймкодом.
- Для моно-записи используем маскирование спектра и согласование средних и дисперсий акустических признаков встречи со статистикой из чекпойнта. Эффект нулевых слотов и качество разделения русской речи предстоит проверить на серверных записях.
- Настройки окон, активности, ресурсов и сравнения смеси находятся в [pipeline.toml](./pipeline.toml). Это стартовые настройки для моноаудио ProtoCall. Для выключения парного прогона GigaAM задайте `compare_mixture = false` и используйте новый ID. RTF запуска с контролем включает дополнительное распознавание смеси. Для сравнения производительности отдельно смотрите `separated_asr_seconds`, `comparison_seconds` и время остальных этапов.
- Для продолжения с завершённого этапа добавьте `--resume` и укажите прежний ID. Вход, код, зависимости и конфигурация должны совпасть. Каждый тяжёлый этап выполняется отдельным процессом и освобождает память при выходе. Для работы по готовому Hugging Face кешу уберите `--allow-download`. Для удаления временного кеша весов после этапа добавьте `--temporary-cache` вместе с `--allow-download`.

## 3. Оценка качества

??? ?????? ??????????? ?????? `annotations.json`. ??????? ?????????? ??????, ?????? ???????? ? ????????? ?????? ??? ???? ???????.

```bash
GOLD="data/processed/manual_annotations/$RECORDING/annotations.json"
STATUS=draft
CLIP_ID=control_001
EVALUATION_ID=draft_001

uv run --project "$GIGAAM" --locked python -m "$METHOD" transcribe-clips \
  --run-dir "$RUN" --reference "$GOLD" --status "$STATUS" --audio-root . \
  --clip-id "$CLIP_ID" --gpu "$GPU" --allow-download

uv run --project "$GIGAAM" --locked python -m "$METHOD" evaluate \
  --run-dir "$RUN" --reference "$GOLD" --status "$STATUS" --audio-root . \
  --clip-id "$CLIP_ID" --evaluation-id "$EVALUATION_ID"
```

Первая команда нужна для WER и CER на одноголосых контрольных клипах. Вторая работает на CPU с сохранёнными результатами. Чтобы пропустить контрольные клипы, уберите первую команду и аргумент `--clip-id` из второй. Для tcpWER добавьте `--tcpwer-collar` с согласованным допуском в секундах. Для восстановления слов обоих голосов передайте `--episodes путь/к/эпизодам.json`. При переоценке используйте новый `EVALUATION_ID`. [Формат эталона и эпизодов](../../source/proto_call/shared/evaluation/README.md)

В `metrics.json` под `methods.ts_sep_gigaam` находятся итоговые показатели, включая основную метрику **cpWER**. Запись `ts_sep_gigaam_initial_diarization` содержит VAD, DER и F1 перекрытия для pyannote. `ts_sep_gigaam_mixture_control` содержит показатели исходной смеси при тех же входных границах GigaAM. Для проверки всех голосов эпизода обе ветки используют одно сопоставление ID. Исходная смесь может вернуть одинаковый текст для нескольких целевых потоков. Общий оценщик учитывает лишние слова и неверное авторство в критерии успешности эпизода.

## 4. Артефакты

```text
data/runs/<recording_id>/ts_sep_gigaam/<run_id>/
├── config.toml
├── manifest.json
├── stages/
│   ├── diarization/result.json
│   ├── speaker_embeddings/result.json
│   ├── separation/
│   │   ├── result.json
│   │   └── audio/fragment_00001_00001.wav
│   ├── asr/result.json
│   └── attribution/result.json
├── prediction.json
├── transcript.txt
├── performance.json
├── clip_runs/<clip_id>/
└── evaluation/<evaluation_id>/{manifest,metrics}.json
```

Для модельных этапов сохраняются журналы в `logs/attempts/<attempt_id>/` и `performance.json`. Интервалы в прогнозе ведутся на шкале полной встречи, короткие WAV хранятся вместе со смещением и хешем в манифесте разделения. При продолжении окна с целыми WAV берутся из контрольных точек. Парная оценка с неполными пословными границами использует интервалы реплик. Если основной результат располагает пословными границами, его парный вариант по репликам выводится отдельно как `ts_sep_gigaam_paired_separated`. Нативный вывод GigaAM остаётся в артефакте ASR.
