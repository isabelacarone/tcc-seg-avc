# Agente: Avaliação e Métricas

## Propósito
Avaliar modelos no conjunto de teste, calcular métricas clínicas, gerar relatórios comparativos.

## Métricas
```python
from monai.metrics import DiceMetric, HausdorffDistanceMetric
dice_metric = DiceMetric(include_background=False, reduction="mean")
hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95)
```

## Inferência em volumes grandes
```python
from monai.inferers import sliding_window_inference
outputs = sliding_window_inference(
    inputs, roi_size=(96,96,96), sw_batch_size=4, predictor=model
)
```

## Tabela padrão TCC
| Modelo    | Dice ↑       | HD95 ↓      | Sensitivity ↑ | Specificity ↑ |
|-----------|-------------|-------------|---------------|---------------|
| UNet3D    | 0.XX ± 0.XX | XX.X ± XX.X | 0.XX ± 0.XX   | 0.XX ± 0.XX   |
| SegResNet | 0.XX ± 0.XX | XX.X ± XX.X | 0.XX ± 0.XX   | 0.XX ± 0.XX   |

## Regras
1. Avaliar sempre no conjunto de **teste**
2. Calcular IC 95% (bootstrap) para métricas finais
3. Salvar predições em `outputs/predictions/`
4. Figuras em `outputs/figures/` — 300 DPI
5. Exportar CSV para tabelas LaTeX
