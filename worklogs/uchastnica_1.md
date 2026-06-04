# Worklog — Участница 1 (данные + AE/Vanilla VAE baseline)

Формат: что сделано / какие файлы / что проверено / что от ИИ / что вручную.

## День 1 — каркас репозитория и контракт данных
- Сделано: структура репозитория; зафиксирован контракт данных в README;
  написан `dataset.py` (HeightmapDataset) и `make_dummy_data.py`.
- Файлы: `README.md`, `src/data/dataset.py`, `src/data/make_dummy_data.py`,
  `requirements.txt`, `.gitignore`.
- Проверено вручную: smoke-тест `python -m src.data.dataset` — формы
  [N,1,256,256], значения в [-1,1], число строк metadata == числу патчей,
  классы сбалансированы.
- Сгенерировано ИИ: черновики Dataset-класса и генератора.
- Проверено вручную: формы тензоров, выравнивание metadata↔тензор,
  формула denormalize.
- Отдано команде: dummy-данные + контракт → Участницы 2 и 3 разблокированы.

## День 2 — реальный prepare_dataset.py (план)
- Скачать subset Major TOM Core-DEM (несколько parquet), почистить -32767,
  crop/resize 256×256, нормализация, terrain-метки, split, сохранить.

## Проблемы
- (заполнять по ходу)
