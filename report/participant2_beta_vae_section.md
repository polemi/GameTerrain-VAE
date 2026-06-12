# Раздел отчета: beta-VAE, training loop, метрики и сравнение экспериментов

## Цель части

Цель части участницы 2 — исследовать, как beta-регуляризация влияет на качество реконструкции и генерации DEM heightmap-плиток, а также реализовать систему метрик для terrain generation

В отличие от обычной image reconstruction задачи, для рельефа недостаточно смотреть только MAE/RMSE: две heightmap могут быть близки пиксельно, но сильно отличаться по наклонам, хребтам и локальной шероховатости. Поэтому в работе используются terrain-specific metrics

- MAE/RMSE по нормализованной heightmap
- approximate MAE/RMSE в метрах через `elevation_range`
- gradient MAE
- slope difference
- roughness difference на основе Laplacian
- stratified metrics по `flat/hilly/mountain`

## Метод

Был реализован convolutional beta-VAE

- encoder: downsampling Conv2d-блоки
- latent space: `mu`, `logvar`, reparameterization trick
- decoder: ConvTranspose2d-блоки
- output: `tanh`, потому что входные heightmap нормализованы в `[-1, 1]`

Loss

```text
loss = reconstruction_loss + beta * KL + lambda_grad * gradient_loss
```

Дополнительно использовались

- KL annealing для стабильного старта обучения
- optional free bits как механизм против posterior collapse
- gradient loss как targeted-улучшение против сглаживания рельефа

## Основные эксперименты

Были проведены

- beta sweep: `beta=0.5/1/2/4`
- targeted sweep около лучшей зоны: `beta=0.25/0.5`
- gradient-loss ablation: `grad_loss_weight=0.03/0.05/0.10`
- latent-capacity ablation: `latent_dim=64` vs `latent_dim=128`
- final fine-tune лучшей модели с меньшим learning rate
- full-data confirmation
- generation calibration через latent temperature
- efficient DL pilots: torch.compile benchmark, DataLoader profiling, pruning/PTQ proxy, student distillation

## Результаты

На balanced Kaggle-прогоне лучшим первичным baseline стал `beta=0.5`

- RMSE около `0.1161`
- MAE около `0.0866`
- gradient MAE около `0.0235`

Большие значения beta ухудшали reconstruction и terrain metrics. Это ожидаемо: более сильный KL делает latent space регулярнее, но сильнее сглаживает детали рельефа

Лучший targeted вариант

- `beta=0.5`
- `grad_loss_weight=0.05`
- `latent_dim=128`
- fine-tune с `lr=1e-4`

Он дал

- RMSE около `0.0953`
- MAE около `0.0704`
- gradient MAE около `0.0214`

Относительно первичного `beta=0.5` это улучшение примерно

- RMSE: `+18%`
- MAE: `+18-19%`
- gradient MAE: `+9%`
- slope diff: небольшое улучшение

## Интерпретация

Главный вывод: для DEM heightmap чрезмерно сильная beta-регуляризация вредна, потому что модель начинает усреднять рельеф и терять микродетали. Лучший компромисс находится при слабом KL (`beta=0.5`) и небольшом gradient loss

Gradient loss оказался полезен, потому что он напрямую штрафует потерю локальных перепадов высоты. Это особенно важно для hill/mountain-плиток, где визуальное качество зависит не только от абсолютной ошибки высоты, но и от формы склонов и хребтов

## Итоговые артефакты

- `results/experiment_summary.csv`
- `outputs/<experiment>/loss_curves.png`
- `outputs/<experiment>/metrics.json`
- `reconstructions.png`: real vs reconstruction vs error
- `samples.png` и final generated examples
- `src/models/beta_vae.py`
- `src/training/train.py`
- `src/training/losses.py`
- `src/evaluation/metrics.py`
- `src/evaluation/compare_experiments.py`
- configs beta sweep and final run

## Личный вклад

В этой части реализованы beta-VAE model, training loop, beta/KL loss, terrain-specific metrics, comparison pipeline, configs для beta sweep и final generated examples pipeline
