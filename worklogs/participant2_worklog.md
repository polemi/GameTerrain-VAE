# Worklog участницы 2

## Задача

Реализовать beta-VAE, training loop, loss, метрики и сравнение экспериментов для heightmap-плиток Major TOM Core-DEM

## Что сделано

- Реализована модель `ConvBetaVAE`
- Реализован beta-VAE loss: reconstruction loss, beta * KL, KL annealing, free bits, optional gradient loss
- Реализован воспроизводимый training loop: seed, config-driven запуск, AMP, checkpoint, early stopping, history.csv, metrics.json, model_card.md
- Реализованы terrain-specific metrics: MAE/RMSE, approximate MAE/RMSE in meters, gradient MAE, slope diff, roughness diff, stratified metrics by terrain class
- Проведены эксперименты: beta sweep, gradient loss ablation, latent_dim 64 vs 128, final fine-tune, full-data confirmation, generation calibration, efficient DL extension

## Проверено вручную

- Shapes: `[B, 1, 256, 256]`
- Latent shape: `[B, latent_dim]`
- Loss signs and KL scaling
- Metadata alignment through `HeightmapDataset`
- Metrics on normalized scale and approximate meter scale
- Visual outputs: reconstructions, samples, final 3D showcase

## Короткий вывод

Увеличение beta выше 0.5 ухудшает terrain metrics. Лучший найденный режим: `beta=0.5`, `grad_loss_weight=0.05`, `latent_dim=128`, final fine-tune. Он заметно снижает RMSE и MAE по сравнению с первичным beta=0.5 baseline
