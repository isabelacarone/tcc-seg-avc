# Proveniência dos artefatos do nnU-Net no protocolo v2 (D-81, Phase 06.1)

Estes arquivos **não** são editados à mão. São cópias, com nome estável, do que o nnU-Net decidiu
sozinho para o `Dataset502_AVCTC2D`, o dataset reconvertido a partir do split v2 (agrupado por
pseudo-paciente, congelado em `dea9620`). Os do v1 (`Dataset501_AVCTC2D`) ficam intactos em
`04-experimentos/configuracoes/nnunet/`.

**Plano recalculado no 502; igual ao do 501 exceto a janela de intensidade (D-81).** O fingerprint
depende das hemorragias de treino e validação, que mudaram com o split; o plano
`nnUNetPlans_6GB` foi recalculado, e o teste `test_artefatos_nnunet_v2.py` prova que nenhuma outra
chave do `plans.json` mudou. A medição de VRAM do `04-MEDICAO.md` (pico de treino 4.587 MiB,
validação 1.683 MiB, teto 5.632 MiB) continua valendo.

## Comandos que geraram os originais

Executados em 2026-12-03, só em CPU (nenhum processo de GPU), sobre o split v2 congelado em
`dea9620` e com o código no commit `f5b1a31`. nnunetv2 2.8.1, torch 2.14.1+cu130, SimpleITK 2.5.7.
`$nnUNet_raw` e `$nnUNet_preprocessed` são resolvidos por `01-ambiente/guarda_nnunet.sh`
(`C:\dev\uvv\tcc-runs\nnunet\`, que é uma junção para `D:\tcc-runs\nnunet\`).

```bash
# 1. conversão (3 min): 2.275 casos = 2 x 664 Bleeding de treino + 947 de validação
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet python 04-experimentos/nnunet_trilha_b/conversao.py \
  --config 04-experimentos/configuracoes/unet-base-v2.yaml --destino "$nnUNet_raw/Dataset502_AVCTC2D"

# 2. splits_final.json (fold 0 único), nos dois lugares
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet python 04-experimentos/nnunet_trilha_b/splits.py \
  --config 04-experimentos/configuracoes/unet-base-v2.yaml --destino-raw "$nnUNet_raw/Dataset502_AVCTC2D" \
  --destino-versionado 02-dados/splits/v2/nnunet/splits_final.json

# 3. planejamento e pré-processamento (CPU, 9 min)
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet nnUNetv2_plan_and_preprocess \
  -d 502 -c 2d -gpu_memory_target 5.5 -overwrite_plans_name nnUNetPlans_6GB \
  --verify_dataset_integrity -npfp 4 -np 4 --clean
```

Log do passo 3: `C:\dev\uvv\tcc-runs\nnunet\plan_and_preprocess-06.1-14.log` (fora do git). O
`--clean` só limpa o `Dataset502_AVCTC2D`; nenhum artefato do `Dataset501_AVCTC2D` (raw,
preprocessed, results) foi alterado, e o `splits_final.json` do v1 segue com sha256
iniciando em `6f1a79d4c9ba` (travado por teste).

## De onde veio cada cópia

| Arquivo versionado | Caminho de origem | Comando |
|---|---|---|
| `plans.json` | `$nnUNet_preprocessed/Dataset502_AVCTC2D/nnUNetPlans_6GB.json` | `cp` |
| `dataset_fingerprint.json` | `$nnUNet_preprocessed/Dataset502_AVCTC2D/dataset_fingerprint.json` | `cp` |
| `dataset.json` | `$nnUNet_raw/Dataset502_AVCTC2D/dataset.json` | `cp` (escrito por `conversao.py`) |
| `../../../02-dados/splits/v2/nnunet/splits_final.json` | gerado pelo passo 2 | `splits.py` |

O nnU-Net, no Windows, grava `plans.json` e `dataset_fingerprint.json` com fim de linha CRLF; as
duas cópias foram normalizadas para LF (`sed 's/\r$//'`), que é o que o `.gitattributes`
(`*.json text eol=lf`) manda e o que o v1 tem. O conteúdo JSON é o mesmo.

## Contagens

| Conjunto | Casos |
|---|---|
| treino (1:1) | 1.328 = 664 Bleeding + 664 Normal (semente 42, `selecionar_casos`) |
| validação | 947 = 142 Bleeding + 165 Ischemia + 640 Normal (a validação v2 inteira) |
| `imagesTr` / `labelsTr` | 2.275 / 2.275 |
| teste v2 em train/val | 0 (travado por teste) |

Rótulo zerado em todo caso que não é Bleeding (CR-01): 0 labels não vazios em 1.469 casos
não-Bleeding. Spacing e shape são uniformes (`(999, 1, 1)` e `(1, 512, 512)`), como no v1.

## O que o planejador decidiu (igual ao v1)

- `patch_size = [512, 512]`, `batch_size = 8`, 8 estágios, `normalization_schemes == ["CTNormalization"]`
- `configurations` contém apenas `2d`

## Equivalência com o plano do 501

Diferenças campo a campo entre o `plans.json` do 501 e o do 502 (todas as demais chaves, em
qualquer profundidade, são idênticas):

| Chave | 501 (v1) | 502 (v2) |
|---|---|---|
| `dataset_name` | `Dataset501_AVCTC2D` | `Dataset502_AVCTC2D` |
| `foreground_intensity_properties_per_channel.0.mean` | 51,4657 | 51,0702 |
| `foreground_intensity_properties_per_channel.0.std` | 18,6759 | 18,8882 |
| `foreground_intensity_properties_per_channel.0.percentile_00_5` | 15,0 | 16,0 |

`median`, `min`, `max` e `percentile_99_5` do fingerprint são iguais (51,0; −146,0; 1356,0; 89,0).

## Janela HU efetiva do nnU-Net v2 (D-58)

Do `dataset_fingerprint.json` versionado, canal 0, em HU (a intensidade não é tocada na conversão):

| Estatística | Valor (HU) |
|---|---|
| `mean` | 51,0702 |
| `std` | 18,8882 |
| `percentile_00_5` | 16,0 |
| `percentile_99_5` | 89,0 |
| `median` | 51,0 |
| `min` | −146,0 |
| `max` | 1356,0 |

A `CTNormalization` clipa em [`percentile_00_5`, `percentile_99_5`] = **[16, 89] HU** e então
subtrai `mean` e divide por `std` (no v1, [15, 89] HU). As estatísticas vêm só dos pixels de
hemorragia anotada das imagens `Bleeding` de treino **e** de validação (no nnU-Net a validação
vive em `imagesTr`), como no v1.
