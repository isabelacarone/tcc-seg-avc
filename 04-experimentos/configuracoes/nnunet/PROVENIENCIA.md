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
  --verify_dataset_integrity -npfp 4 -np 4 --clean
```

Executado em 2026-11-17 (plano 04-07), sobre o commit `1cf16ea`, com o
`$nnUNet_preprocessed/Dataset501_AVCTC2D` anterior já movido para a quarentena (o `--clean` é a
segunda camada: sem ele o nnU-Net 2.8.1 reaproveitaria um `dataset_fingerprint.json` existente).
As cópias foram versionadas no commit `3ed7ec6`. A entrada do planejamento é o dataset
**reconvertido após o CR-01** por
`source 01-ambiente/guarda_nnunet.sh && uv run python 04-experimentos/nnunet_trilha_b/conversao.py --forcar`
(2.497 casos; só os labels de 171 Ischemia da validação mudaram, `imagesTr` byte a byte igual),
com o `splits_final.json` do split congelado já em `$nnUNet_raw` (D-52), inalterado.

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

**Equivalência com o plano medido (04-07).** O plano refeito foi provado igual ao de `61a246b`
(o que o `04-MEDICAO.md` mediu) em tudo, exceto `foreground_intensity_properties_per_channel`:

```bash
source 01-ambiente/guarda_nnunet.sh && uv run python -c "import json,os;r=os.environ['TCC_RAIZ_SAIDA']+'/nnunet/invalidado-cr01/';a=json.load(open(r+'plans-61a246b.json'));b=json.load(open(os.environ['nnUNet_preprocessed']+'/Dataset501_AVCTC2D/nnUNetPlans_6GB.json'));k='foreground_intensity_properties_per_channel';fa=a.pop(k);fb=b.pop(k);assert a==b,'PLANO MUDOU';assert fa!=fb,'FINGERPRINT VELHO';c=b['configurations']['2d'];print(c['patch_size'],c['batch_size'],c['architecture']['arch_kwargs']['n_stages'])"
# [512, 512] 8 8
```

`patch_size`, `batch_size`, spacing e a arquitetura inteira (estágios, features, kernels, strides,
convs por estágio) são os mesmos; no fingerprint, `spacings`, `shapes_after_crop` e
`median_relative_size_after_cropping` também. Por isso a medição de VRAM do `04-MEDICAO.md`
(pico de treino 4.587 MiB, validação 1.683 MiB, teto 5.632 MiB) continua válida.

## Janela HU efetiva do nnU-Net (D-58)

Do `dataset_fingerprint.json` versionado, canal 0, **em HU** (a intensidade não foi tocada na
conversão). Saída literal do comando de leitura (04-07, 2026-11-17):

```text
mean 51.46570313540418
std 18.675936920049523
median 51.0
min -146.0
max 1356.0
percentile_00_5 15.0
percentile_99_5 89.0
```

| Estatística | Valor (HU) |
|---|---|
| `mean` | 51,4657 |
| `std` | 18,6759 |
| `percentile_00_5` | 15,0 |
| `percentile_99_5` | 89,0 |
| `median` | 51,0 |
| `min` | −146,0 |
| `max` | 1356,0 |

A `CTNormalization` clipa em [`percentile_00_5`, `percentile_99_5`] = **[15, 89] HU** e então
subtrai `mean` e divide por `std`. Esta é a resposta à pergunta "qual janela o nnU-Net usou?".

Ela é **mais estreita** que a janela de parênquima do protocolo, com osso e ar saturados, e isso
é esperado: o extrator de fingerprint usa `foreground_mask = segmentation[0] > 0`, ou seja, as
estatísticas vêm só dos pixels com label 1. Após a correção do CR-01, esses são **exclusivamente
pixels de hemorragia anotada das imagens `Bleeding`** — as do treino **e** as da validação, porque
no nnU-Net a validação vive em `imagesTr` (vazamento de estatística de intensidade da validação,
limitação já declarada e inevitável no framework). As imagens `Normal` e `Ischemia` contribuem com
zero amostra. É o nnU-Net sendo nnU-Net, compatível com a D-49, e é o número que vai para a
descrição do modelo no artigo.

## Versão invalidada (CR-01, 2026-11-17)

A versão destes artefatos versionada em `61a246b` (plano 04-02) afirmava que as estatísticas
vinham "só de pixels de hemorragia", e **era falso**: a conversão daquela época rotulava como 1 as
lesões de **171 imagens Ischemia da validação** (937.290 px, mediana de ~26 HU), que entraram no
fingerprint. Os valores antigos — `mean` 47,5168, `std` 20,0556, clipe **[9, 88] HU** — são
**inválidos para o artigo**, e a rodada de 250 épocas treinada sobre eles (04-03) está invalidada.

Onde estão os artefatos antigos, preservados sem deleção:

- git: commit `61a246b` (`plans.json`, `dataset_fingerprint.json`, `dataset.json` antigos) e
  `04-experimentos/configuracoes/nnunet/treino-invalidado-cr01/` (logs, debug, progress e summary
  da rodada de 250 épocas);
- `C:\dev\uvv\tcc-runs\nnunet\invalidado-cr01\` (results, execução de referência, preprocessed,
  logs soltos, manifesto sha256 do raw antes da reconversão, `LEIA-ME.txt`);
- `D:\tcc-runs-arquivo\nnunet-250epocas-fold0\` (cópia de segurança da mesma rodada, marcada com
  `INVALIDADO-CR01.txt`).
