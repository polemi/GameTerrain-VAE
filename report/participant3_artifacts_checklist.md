# CVAE — artifacts checklist

## Done (код, встроен в репозиторий)

- `src/data/terrain_labels.py` — условные метки рельефа (пороги проекта:
  flat <100 м, hilly 100–500 м, mountain >500 м), баланс классов, масштабы классов.
- `src/models/cvae.py` — `ConvCVAE`: условное расширение `ConvBetaVAE`
  (то же тело и ёмкость), conditioning по классу (embedding) и непрерывному
  масштабу (elevation_range). `forward(x, label, scale) -> (recon, mu, logvar)`.
- `src/training/train_cvae.py` — обучение CVAE: петля повторяет `train.py`
  переиспользует `beta_vae_loss` и `metrics.py`, пишет `best.pt`,
  `history.csv`, `metrics.json` (плоский формат → попадает в общую таблицу),
  `samples/conditional_grid.png`, `model_card.md`.
- `src/visualization/cvae_viz.py` — condition-consistency, sample grid,
  reconstruction grid, latent interpolation, 3D surface, scale sweep.
- `configs/cvae.yaml` — конфиг E3 (рецепт от лучшего β-VAE + поля условия).
- `configs/cvae_smoke.yaml` — быстрый CPU smoke на dummy-данных.
- `notebooks/03_results_demo.ipynb` — демо для защиты (самодостаточный:
  Kaggle-данные + чекпойнт, либо dummy + короткое обучение).
- `src/models/__init__.py` — экспорт `ConvBetaVAE`, `ConvCVAE` (чинит импорт
  `from src.models import ConvBetaVAE`, который использует train.py).

## Проверено локально (CPU, против реального кода команды)

- Контракт форм: вход/выход `[B,1,256,256]`, латент `[B, latent_dim]`, выход в [-1,1].
- Conditioning имеет эффект: разный класс и разный масштаб → разный выход декодера.
- `beta_vae_loss` переиспользуется, backward работает, `kl_raw` не схлопывается в 0.
- `metrics.json` в том же плоском формате, что у β-VAE → `compare_experiments.py`
  кладёт CVAE в единую таблицу с `composite_score`.
- Notebook исполняется целиком без ошибок (nbconvert), сохраняет фигуры.

## Created by Kaggle runs (после обучения на 50k)

- `outputs/cvae/metrics.json`, `history.csv`, `best.pt`, `model_card.md`,
  `samples/conditional_grid.png`
- `figures/final/*.png` (condition-consistency, samples, recon, latent, 3D, scale sweep)
- строки CVAE в `results/experiment_summary.csv`

## Result interpretation (заполняется числами после прогона)

- Condition-consistency: `elevation_range` и `slope` сгенерированного рельефа
  растут flat → hilly → mountain — условие управляет генерацией.
- По чистой реконструкции CVAE ≈ β-VAE; главный выигрыш CVAE — управляемость,
  а не пиксельная точность (честный вывод).
- VAE сглаживает микрорельеф; conditioning возвращает контроль, но не убирает
  сглаживание (future work: FiLM, VQ-VAE, latent diffusion).
