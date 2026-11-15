# Proveniência dos artefatos do nnU-Net (D-50)

Estes arquivos **não** são editados à mão. São cópias, com nome estável, do que o nnU-Net
decidiu sozinho para o `Dataset501_AVCTC2D`. A D-50 manda versionar a decisão do framework,
não corrigi-la: o `patch_size`/`batch_size` que aparecem aqui são exatamente o que a SEG-03
põe em avaliação.

Este registro existe porque o planejamento usou `-overwrite_plans_name nnUNetPlans_6GB`: o
arquivo de origem **não** se chama `nnUNetPlans.json`, e sem esta página ninguém saberá, meses
depois, se o `plans.json` do repositório é o do planejador default (8 GB) ou o nosso, de 5,5 GB.

## Comando que gerou os originais

```bash
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet nnUNetv2_plan_and_preprocess \
  -d 501 -c 2d -gpu_memory_target 5.5 -overwrite_plans_name nnUNetPlans_6GB \
  --verify_dataset_integrity -npfp 4 -np 4
```

Executado em 2026-11-15, sobre o commit `2b92fe5` (fim do plano 04-01), na RTX 2060 de 6.144 MiB.
A entrada do planejamento é o dataset materializado por
`04-experimentos/nnunet_trilha_b/conversao.py --csv 02-dados/splits/split_interno.csv`
(2.497 casos) com o `splits_final.json` do split congelado já em `$nnUNet_raw` (D-52).

## De onde veio cada cópia

| Arquivo versionado | Caminho de origem | Comando |
|---|---|---|
| `plans.json` | `$nnUNet_preprocessed/Dataset501_AVCTC2D/nnUNetPlans_6GB.json` | `cp` |
| `dataset_fingerprint.json` | `$nnUNet_preprocessed/Dataset501_AVCTC2D/dataset_fingerprint.json` | `cp` |
| `dataset.json` | `$nnUNet_raw/Dataset501_AVCTC2D/dataset.json` | `cp` (escrito por `conversao.py`) |

`$nnUNet_preprocessed` e `$nnUNet_raw` são resolvidos por `01-ambiente/guarda_nnunet.sh` e
apontam para `C:\dev\uvv\tcc-runs\nnunet\` (D-12). Os dados pré-processados (346 MiB de
`.b2nd` em `nnUNetPlans_6GB_2d/`) **não** entram no git.

**O nome do plano é contrato.** `nnUNetPlans_6GB` se propaga para todo comando do plano 04-03
(`-p nnUNetPlans_6GB`) e para os caminhos de `$nnUNet_results`
(`<trainer>__nnUNetPlans_6GB__2d`). O default de 8 GB (`nnUNetPlans.json`) **não existe** no
disco, de propósito: esquecer o `-p` falha ruidosamente, em vez de treinar a configuração errada.

## O que o planejador decidiu

- `patch_size = [512, 512]`, `batch_size = 8`, `batch_dice = true`
- `PlainConvUNet` com 8 estágios, `features_per_stage = (32, 64, 128, 256, 512, 512, 512, 512)`,
  `strides` com o primeiro em `(1, 1)` e `(2, 2)` nos demais
- `configurations` contém **apenas** `2d` — com a primeira dimensão da mediana de shape igual a 1,
  o planejador pula `3d_fullres`/`3d_lowres`
- `original_median_shape_after_transp == [1, 512, 512]` e
  `median_relative_size_after_cropping == 1.0`: a reamostragem e o `crop_to_nonzero` são **no-op**,
  a grade continua sendo a 512×512 da U-Net de referência (D-49/D-54)
- `normalization_schemes == ["CTNormalization"]`, `use_mask_for_norm == [false]`

## Janela HU efetiva do nnU-Net (D-58)

Do `dataset_fingerprint.json`, canal 0, **em HU** (a intensidade não foi tocada na conversão):

| Estatística | Valor (HU) |
|---|---|
| `mean` | 47,5168 |
| `std` | 20,0556 |
| `percentile_00_5` | 9,0 |
| `percentile_99_5` | 88,0 |
| `median` | 47,0 |
| `min` | −146,0 |
| `max` | 1622,0 |

A `CTNormalization` clipa em [`percentile_00_5`, `percentile_99_5`] = **[9, 88] HU** e então
subtrai `mean` e divide por `std`. Esta é a resposta à pergunta "qual janela o nnU-Net usou?".

Ela é **mais estreita** que a janela de parênquima do protocolo, com osso e ar saturados, e isso
é esperado: o extrator de fingerprint usa `foreground_mask = segmentation[0] > 0`, ou seja, as
estatísticas vêm **só de pixels de hemorragia** — as 750 imagens `Normal` do treino contribuem
com zero amostra. É o nnU-Net sendo nnU-Net, compatível com a D-49, e é o número que vai para a
descrição do modelo no artigo.
