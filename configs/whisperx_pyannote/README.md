# Метод 1 · Whisper large-v3-turbo, WhisperX и pyannote Community-1

Запуск из корня ProtoCall на Linux x86_64 с Python 3.12. Нужны uv, NVIDIA GPU с драйвером для CUDA 12.4, nvidia-smi и системные библиотеки FFmpeg для TorchCodec. В корневом .env укажите HF_TOKEN с доступом на чтение и примите условия Community-1 на Hugging Face. При необходимости задайте HF_ENDPOINT.

Whisper через Transformers и выравнивание WhisperX работают на GPU с PyTorch 2.6.0 cu124. Community-1 использует pyannote.audio 4.0.2, которая требует PyTorch 2.8.0. Для неё предусмотрен отдельный CPU-профиль. Его время входит в RTF всего метода. Профили фиксируют прямые версии. Первый uv sync на сервере разрешит зависимости и создаст два lock-файла. Последующие установки выполняйте с --locked.

    PROFILE=configs/whisperx_pyannote
    uv sync --project "$PROFILE" --python 3.12
    uv sync --project "$PROFILE/diarization" --python 3.12
    export PYTHONPATH="$PWD/source"
    PY="$PROFILE/.venv/bin/python"
    METHOD=proto_call.methods.whisperx_pyannote
    WAV=data/interim/meeting_001/audio_16k_mono.wav
    RUN=data/runs/meeting_001/whisperx_pyannote/baseline_001
    GOLD=data/processed/manual_annotations/meeting_001/annotations.json

Проверьте, какая GPU выделена вам на сервере. В примере указан её индекс 0 из nvidia-smi. Можно передать UUID. На вход подайте полную монофоническую WAV 16 кГц, соответствующую шкале времени разметки.

    "$PY" -m "$METHOD" run --audio "$WAV" --recording-id meeting_001 \
      --run-id baseline_001 --gpu 0 --allow-download

По умолчанию запуск использует локальный кеш. Флаг --allow-download разрешает получение весов на сервере. --cache задаёт размещение кеша. Флаг --temporary-cache вместе с --allow-download создаёт отдельный временный кеш для каждого этапа и удаляет его после выхода процесса. При продолжении повторите команду с тем же ID и добавьте --resume. Порядок моделей и начальные пороги ресурсов настраиваются в pipeline.toml. Допуск по памяти проверяется до загрузки. VRAM и RSS снимаются выборочно, поэтому короткие пики могут остаться между замерами.

## Как оценить результат

Качество считаем **после инференса** из prediction.json. Укажите draft для предварительной оценки черновой разметки и reviewed для проверенной. По умолчанию выбираются reviewed.

    "$PY" -m "$METHOD" evaluate --run-dir "$RUN" --reference "$GOLD" \
      --status draft --evaluation-id draft_001

Для WER/CER на одних и тех же контрольных клипах нужен дополнительный GPU-прогон Whisper. Границы берутся из разметки, конфигурация и ревизия Whisper из основного запуска. Используйте тот же статус разметки.

    "$PY" -m "$METHOD" transcribe-clips --run-dir "$RUN" --reference "$GOLD" \
      --status draft --clip-id control_001 --gpu 0 --allow-download

    "$PY" -m "$METHOD" evaluate --run-dir "$RUN" --reference "$GOLD" \
      --status draft --clip-id control_001 --evaluation-id draft_with_wer_001

Для tcpWER можно добавить --tcpwer-collar 0.5. Это пример допуска в секундах. Согласуйте значение для всех методов до сравнения. Флаг --episodes принимает JSON с вручную проверенными текстовыми перебиваниями. Для сравнения нескольких методов на общей маске используйте общий оценщик. [Инструкция общего оценщика](../../source/proto_call/shared/evaluation/README.md)

## Файлы запуска

    <run_id>/
      manifest.json
      config.toml
      stages/{asr,alignment,diarization,attribution}/result.json
      stages/{asr,alignment,diarization}/worker.log
      stages/{asr,alignment,diarization}/performance.json
      prediction.json
      transcript.txt
      performance.json
      clip_runs/<clip_id>/
      evaluation/<evaluation_id>/{manifest,metrics}.json

В result.json этапа ASR сохраняются исходный ответ и сегменты. У выравнивания сохраняется источник каждого таймкода. Если на сегменте отсутствует полное выравнивание, слова сохраняются с приблизительными границами внутри исходного сегмента. Community-1 пишет обычные и эксклюзивные интервалы. В прогноз для DER попадают обычные интервалы, включая перекрытия. VAD в оценщике выводится из объединения обычных интервалов. Текст назначается по эксклюзивной дорожке. У ресурсов и результатов контрольных клипов собственный учёт времени.

Требования профилей сверены по исходным зависимостям. Разрешение серверных зависимостей и реальный инференс предстоит проверить на целевой машине. [PyTorch](https://pytorch.org/get-started/previous-versions/) · [WhisperX](https://github.com/m-bain/whisperX/blob/v3.4.2/pyproject.toml) · [pyannote.audio](https://github.com/pyannote/pyannote-audio/blob/4.0.2/pyproject.toml) · [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
