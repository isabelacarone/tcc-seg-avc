# Reconstrução dos dados derivados perdidos (bloqueio do 04-03)

**Data:** 2026-11-15/16 · **Autorizada pela usuária** · Registrado como desvio da Regra 1
(instrução da usuária) no `04-03-SUMMARY.md`.

## O que foi perdido, e por quê

O conteúdo de `C:\dev\uvv\tcc-runs` foi apagado **pela própria usuária**, numa limpeza de disco.
Não foi o Defender, não foi o Storage Sense, não foi ferramenta nem agente. A causa é conhecida e
o risco de repetição é baixo — a investigação está **encerrada**, e nada aqui depende dela.

Perdidos (todos derivados e reconstruíveis, mais duas rodadas de GPU):

| Artefato | Natureza |
|---|---|
| cache de pré-processamento da Phase 2 (`preproc/v1`, 5,01 GiB) | derivado da base bruta |
| dataset nnU-Net (`raw` + `preprocessed`, inclusive os `.b2nd`) | derivado do cache |
| rodada de 1 época do 04-02 (`nnUNetTrainer_1epoch__nnUNetPlans_6GB__2d`) | evidência da medição |
| execução de referência da U-Net `unet-base-20261114-193853` | **rodada de GPU**: checkpoint, 997 predições, Dice 0,8432 |

**O que sobreviveu, e é o que importa:** `plans.json`, `dataset_fingerprint.json`,
`dataset.json`, `PROVENIENCIA.md`, `02-dados/splits/nnunet/splits_final.json` (a partição
congelada), `04-MEDICAO.md`, todo o código das Phases 1–3 e dos planos 04-01/04-02, e a **base
bruta** (1,5 GiB) em `02-dados/dataset`. A partição congelada e o plano do nnU-Net **não** foram
perdidos: nada do protocolo científico muda por causa disto.

## Reconstrução, na ordem executada

### 1. Cache da Phase 2

    uv run python 04-experimentos/preprocessamento/materializar.py \
        02-dados/dataset/Brain_Stroke_CT_Dataset

**6.830 imagens**, 5,1 GiB em `tcc-runs/preproc/v1`. Aferição de HU idêntica à do plano 02-05:
6.682 `ok`, 136 `indeterminado`, 12 `parenquima_fora_da_tolerancia`, 12 candidatas.

`04-experimentos/preprocessamento/afericao_hu.csv` foi regerado **byte a byte idêntico** ao
versionado (`md5 c76f5e77291133084924df13678d8c2d`) — o pré-processamento é reprodutível.

**Uma diferença, e ela não é do código:** em `candidatas_hu_implausivel.csv` a coluna `aprovada`
saiu **vazia**, contra `nao` no arquivo versionado. Os 12 registros e todos os valores medidos são
idênticos; `aprovada` é a **decisão humana** do checkpoint do plano 02-05 ("nenhuma das 12 foi
excluída"), que o script não tem como reproduzir — e não deve. O arquivo versionado foi
**restaurado** (`git checkout --`), porque é ele que carrega a decisão.

### 2. Dataset nnU-Net

    uv run --group nnunet python 04-experimentos/nnunet_trilha_b/conversao.py

**2.497 casos** em `imagesTr`/`labelsTr` (1.500 de treino + 997 de validação), o mesmo número do
04-02, sem `imagesTs`.

O `splits_final.json` versionado foi copiado para `$nnUNet_raw/Dataset501_AVCTC2D/` **antes** do
planejamento, como o 04-01 exige: é o `ExperimentPlanner.__init__` que o copia para
`nnUNet_preprocessed/`, e a cópia **não sobrescreve** — divergência vira `AssertionError`.

### 3. Planejamento e pré-processamento do nnU-Net

    uv run --group nnunet nnUNetv2_plan_and_preprocess -d 501 \
        -gpu_memory_target 5.5 -overwrite_plans_name nnUNetPlans_6GB \
        --verify_dataset_integrity -npfp 4 -np 4

## A conferência que decidia se o 04-02 continuava válido

> **O `plans.json` regerado é IDÊNTICO BYTE A BYTE ao versionado**
> (`md5 784c0fbbc2bf462095931025c3b4862b` nos dois lados).

Com isso, **o plano 04-02 permanece válido na íntegra e nada no artigo muda**: `patch_size
[512, 512]`, `batch_size 8`, a janela HU efetiva [9, 88] da D-58 e a medição de VRAM continuam
descrevendo exatamente a configuração que vai treinar. O planejamento do nnU-Net é reprodutível a
partir da base bruta e do código versionado — resultado que antes era suposto e agora está
medido.

As outras conferências de parada obrigatória do 04-02 também reproduzem:

| Conferência | Resultado |
|---|---|
| `dataset_fingerprint.json` vs. versionado | **idêntico** |
| `dataset.json` vs. versionado | **idêntico** |
| `splits_final.json` em `preprocessed` vs. versionado | **idêntico** (`cmp`, não a olho) |
| `nnUNetPlans.json` (default de 8 GB) existe? | **não existe**, como desenhado |
| `nnUNetPlans_6GB_2d/` | 7.491 arquivos, 345 MiB |

## Arquivamento incremental em `D:`

Revisão da combinação anterior ("arquivar só no fim", 04-02): cada artefato estável é copiado
para `D:\tcc-runs-arquivo\` **assim que existe e deixa de ser escrito**. A regra que **não** muda
é a que importava: nunca espelhar ao vivo um diretório de treino em disco externo. `D:` é o
SanDisk Extreme, 914 GiB livres, gravação verificada antes do primeiro `copy`.
