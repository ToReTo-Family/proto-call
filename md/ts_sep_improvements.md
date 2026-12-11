# Проверки Kaldi для TS-SEP + GigaAM

- **Проверка установки до модельного прогона.** Проверяются исполняемые утилиты Kaldi, скрипты LibriSpeech s5 и комплект m13. Ошибка перечисляет отсутствующие файлы. Пустой файл-маркер `online_cmvn_iextractor` допустим, потому что скрипт Kaldi проверяет факт его наличия.
- **Два вида пути к m13.** `TSSEP_IVECTOR_EXTRACTOR` принимает каталог с `final.ie` или корень распаковки с вложенным `exp/nnet3_cleaned/extractor`. Если путь экстрактора содержит пробелы, worker временно копирует его в безопасный каталог. Для собранного checkout `KALDI_ROOT` по-прежнему нужен фактический путь без пробелов.
- **Рабочий каталог и журнал.** Когда каталог результатов содержит неподходящие символы, для скриптов используется `/tmp`. Можно задать существующий каталог через `TSSEP_KALDI_WORKDIR`. При ошибке скрипта подробные рабочие журналы остаются в `stages/speaker_embeddings/kaldi_logs`.

Из корня проекта на Linux проверку можно запустить без WAV и GPU:

```bash
PYTHONPATH="$PWD/source" uv run --project configs/gigaam_nemotron_diarization --locked \
  python -m proto_call.methods.ts_sep_gigaam.dependencies
```

Для извлечения используется готовый m13 и 100-мерный i-вектор. При проблеме со скачиванием перенесите распакованный экстрактор с другой машины. Проверка файлов не заменяет пробное извлечение и запуск TS-SEP. [Архив m13](https://kaldi-asr.org/models/m13) · [Инструкция по установке](../configs/ts_sep_gigaam/README.md)

## Четыре эксперимента

Начинайте после успешного извлечения i-вектора и получения одного отделённого WAV на короткой пробе. Создайте четыре копии `configs/ts_sep_gigaam/pipeline.toml` и замените значения в секциях `[embeddings]` и `[separation]` по блокам ниже. Передавайте копию через `--config` и используйте отдельный `run_id`. Сборка Kaldi, m13, ревизии моделей и ASR GigaAM одинаковы для всех вариантов.

### A. Контроль

**Конфиг** `configs/ts_sep_gigaam/experiment_a_control.toml` · **ID** `ts_sep_a_control`.

Рабочие значения сохраняются. Определяем исходное число участников с пригодным i-вектором, качество отделённых дорожек и результат GigaAM на них и на исходной смеси.

```toml
[embeddings]
min_segment_seconds = 0.3
min_total_seconds = 2.0
max_total_seconds = 75.0

[separation]
window_seconds = 30
context_seconds = 2
min_window_seconds = 4
activity_threshold = 0.3
median_frames = 21
min_activity_seconds = 0.12
seed = 0
```

### B. Меньше опорной речи для тихого участника

**Конфиг** `configs/ts_sep_gigaam/experiment_b_short_enrollment.toml` · **ID** `ts_sep_b_short_enrollment`.

Заменяем только `embeddings.min_total_seconds` с 2,0 на 1,0. Это позволяет попытаться извлечь i-вектор для участника, у которого pyannote нашёл от одной до двух секунд суммарной одиночной речи. Проверяем, появился ли вектор, стал ли виден участник в отделённых дорожках и не выросла ли путаница голосов. Короткий образец даёт меньше данных для i-вектора.

```toml
[embeddings]
min_segment_seconds = 0.3
min_total_seconds = 1.0
max_total_seconds = 75.0

[separation]
window_seconds = 30
context_seconds = 2
min_window_seconds = 4
activity_threshold = 0.3
median_frames = 21
min_activity_seconds = 0.12
seed = 0
```

### C. Короче окна разделения

**Конфиг** `configs/ts_sep_gigaam/experiment_c_short_windows.toml` · **ID** `ts_sep_c_short_windows`.

Заменяем только `separation.window_seconds` с 30 на 20. В каждом окне может быть меньше кандидатов, что особенно важно при восьми входах TS-SEP и частых сменах говорящих. Проверяем число принудительных делений, пик VRAM, качество на стыках и время обработки. Окон станет больше.

```toml
[embeddings]
min_segment_seconds = 0.3
min_total_seconds = 2.0
max_total_seconds = 75.0

[separation]
window_seconds = 20
context_seconds = 2
min_window_seconds = 4
activity_threshold = 0.3
median_frames = 21
min_activity_seconds = 0.12
seed = 0
```

### D. Чувствительнее к слабой активности

**Конфиг** `configs/ts_sep_gigaam/experiment_d_activity_threshold.toml` · **ID** `ts_sep_d_activity_threshold`.

Заменяем только `separation.activity_threshold` с 0,30 на 0,25. Проверяем, будут ли лучше сохраняться слабая речь и короткие перебивания в отделённой дорожке. Сравниваем полноту тихого участника, ложную активность и `cpWER`. Меньший порог полезен только если даёт больше правильного текста при приемлемой доле лишних фрагментов.

```toml
[embeddings]
min_segment_seconds = 0.3
min_total_seconds = 2.0
max_total_seconds = 75.0

[separation]
window_seconds = 30
context_seconds = 2
min_window_seconds = 4
activity_threshold = 0.25
median_frames = 21
min_activity_seconds = 0.12
seed = 0
```

Используйте один WAV, одинаковый эталон, статус и покрытие. Сохраняйте `asr.compare_mixture = true`: внутри каждого варианта это даёт сравнение отделённого голоса с исходной смесью на тех же границах. Состояние Kaldi проверено локальными тестами на путях и артефактах. Реальная сборка Kaldi, извлечение i-векторов и разделение на GPU ещё требуют серверной проверки.
