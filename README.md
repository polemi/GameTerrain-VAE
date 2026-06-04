# Генерация heightmap-плиток игровых ландшафтов с помощью VAE

Сравнение VAE-подходов (AE → Vanilla VAE → β-VAE → Conditional VAE) для
генерации heightmap-плиток на основе цифровых моделей рельефа Major TOM Core-DEM.

Командный курсовой проект, 3 участницы, 2 недели.

---

## Установка

```bash
# 1) PyTorch — отдельно, под свою видеокарту.
#    RTX 5060 (Blackwell, sm_120) требует CUDA 12.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
#    (На Kaggle torch уже стоит — пропустить.)

# 2) остальные зависимости
pip install -r requirements.txt
```

Проверка, что GPU виден:
```python
import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

---

## Быстрый старт для команды (День 1–2)

Реальный датасет ещё качается. Чтобы начать писать код параллельно —
сгенерируй dummy-данные ПО КОНТРАКТУ:

```bash
python -m src.data.make_dummy_data --n 300 --out data
python -m src.data.dataset          # smoke-тест: формы и баланс классов
```

После этого появятся `data/processed/{train,val,test}.pt` и `data/metadata.csv`
ровно того формата, что выдаст настоящий пайплайн. Участницы 2 и 3 могут
писать train.py, losses, metrics, CVAE и визуализацию уже сейчас.

---

## КОНТРАКТ ДАННЫХ (не менять без согласования всей команды)

Это интерфейс между Участницей 1 (производит) и Участницами 2, 3 (используют).
Код каждой опирается на него, поэтому формы и имена колонок фиксированы.

### Тензоры
| Файл | Формат | Описание |
|---|---|---|
| `data/processed/train.pt` | `Tensor [N, 1, 256, 256]` float32 | обучающая выборка |
| `data/processed/val.pt`   | `Tensor [N, 1, 256, 256]` float32 | валидация |
| `data/processed/test.pt`  | `Tensor [N, 1, 256, 256]` float32 | тест |

- Один канал (высота), размер 256×256.
- Значения нормализованы **per-patch min-max в [-1, 1]**.
- Порядок патчей в `.pt` совпадает с порядком строк нужного split в `metadata.csv`.

### Метаданные `data/metadata.csv`
| Колонка | Тип | Описание |
|---|---|---|
| `id` | str | уникальный id патча |
| `split` | str | `train` / `val` / `test` |
| `terrain_type` | str | `flat` / `hilly` / `mountain` (метка для CVAE) |
| `elevation_range` | float | max−min высоты в патче, метры |
| `slope_mean` | float | средний наклон, градусы |
| `slope_std` | float | разброс наклона, градусы |
| `orig_min` | float | мин. высота до нормализации, метры |
| `orig_max` | float | макс. высота до нормализации, метры |

`orig_min/orig_max` нужны, чтобы восстановить абсолютные высоты:
`height_m = (x_norm + 1)/2 * (orig_max − orig_min) + orig_min`
(см. `HeightmapDataset.denormalize`).

### Контракт результатов экспериментов (для каждой участницы)
| Артефакт | Описание |
|---|---|
| `outputs/<experiment>/metrics.json` | словарь метрик |
| `outputs/<experiment>/samples/*.png` | визуализации |
| `outputs/<experiment>/model_card.md` | краткое описание эксперимента |

---

## Структура

```
src/data/        prepare_dataset.py, dataset.py, terrain_labels.py, make_dummy_data.py
src/models/      ae.py, vae.py, beta_vae.py, cvae.py
src/training/    train.py, losses.py, checkpoints.py
src/evaluation/  metrics.py, terrain_descriptors.py, compare_experiments.py
src/visualization/ plot_samples.py, plot_latent.py, heightmap_3d.py
notebooks/       01_data_sanity, 02_model_training, 03_results_demo
configs/         ae.yaml, vae.yaml, beta_vae.yaml, cvae.yaml
outputs/ results/ figures/ report/ worklogs/
```

## Распределение
- **Участница 1** — данные, preprocessing, AE/Vanilla VAE baseline
- **Участница 2** — β-VAE, training loop, метрики
- **Участница 3** — Conditional VAE, controllability, визуализация, демо

Датасет: Major TOM Core-DEM (Copernicus DEM 30, CC-BY-SA-4.0),
1.84M патчей 356×356 @ 30m. Используется контролируемый subset 3k–10k.
