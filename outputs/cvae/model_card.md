# Model card — cvae (Conditional VAE, E3)

Conditional β-VAE: управляемая генерация heightmap-плиток по типу
рельефа (flat / hilly / mountain) и непрерывному масштабу (elevation_range).

## Архитектура
- `ConvCVAE` — условное расширение `ConvBetaVAE`: то же тело
  (Conv+GroupNorm+SiLU, множители [1, 2, 4, 8, 16]), тот же латент latent_dim=128.
- Условие = [class_embed(terrain_type), scale_proj(elevation_range_norm)],
  подаётся в энкодер (доп. каналы) и в декодер (к z).
- Параметров: 18.99M, сопоставимо с β-VAE, поэтому сравнение честное.

## Лосс (та же функция, что у β-VAE)
- `src.training.losses.beta_vae_loss`: recon (mse) + β·(KL/num_pixels) + grad_loss.
- beta=0.5, kl_anneal_epochs=6, free_bits=0.0, grad_loss_weight=0.05.

## Данные и нормировка масштаба
- Контракт [N,1,256,256], per-patch min-max [-1, 1].
- elevation_range нормируется log1p + стандартизация по train:
  mean=5.0540, std=1.3171 (сохранено в чекпойнте, нужно для воспроизводимой генерации).

## Результаты на test (общие метрики команды)
- RMSE=0.0950, MAE=0.0701, gradient_MAE=0.0218, slope_diff=0.0267, roughness_diff=0.0285.
- Эпох обучено: 12, лучшая 11. Полные кривые — в `history.csv`,
  стратификация по классам — в `metrics.json`.

## Управляемость
- condition-consistency: распределения elevation_range и slope сгенерированных
  плиток растут от flat к mountain без перекрытия (медианы 36 / 186 / 839 м).
  См. `03_results_demo.ipynb` и `figures/final/condition_consistency.png`.

## Ограничения и future work
- Conditioning через конкатенацию; усиление — FiLM в декодере.
- VAE сглаживает микрорельеф; grad-loss частично компенсирует.
- Метрики масштаба в метрах приблизительные (через per-patch размах).
