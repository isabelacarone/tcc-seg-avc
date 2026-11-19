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

## Retreino da execução de referência da U-Net (artefato da **Phase 3**, não desta fase)

Isto precisa ficar dito com todas as letras, para o registro não ficar ambíguo sobre o que foi
regenerado e quando: **a execução de referência da U-Net é artefato da Phase 3**, produzida em
14/11 e perdida na limpeza. Ela foi **retreinada em 15/11, durante a execução do plano 04-03**,
porque a tarefa 3 deste plano e o checkpoint da fase dependem dela (pareamento das 997 predições
e comparação de sanidade do Dice). A Phase 3 permanece fechada e seus critérios não foram
reavaliados; o que mudou foi **qual arquivo em disco** materializa a referência.

    uv run python 04-experimentos/treinamento/execucao.py \
        --config 04-experimentos/configuracoes/unet-base.yaml

Nova execução: **`tcc-runs/unet-base-20261115-202130/`**. O nome tem carimbo de tempo novo — toda
referência ao diretório antigo (`unet-base-20261114-193853`) está morta, inclusive a que o próprio
`04-03-PLAN.md` escreveu no behavior da tarefa 3.

### O número, comparado honestamente

| Grandeza | Execução perdida (14/11) | Execução nova (15/11) |
|---|---|---|
| Melhor Dice de validação | **0,8432** | **0,8487** |
| Época do melhor / executadas | 50 de 65 | **64 de 79** |
| Limiar calibrado (D-44) | 0,30 | **0,45** |
| Taxa de FP na validação | 0,0437 | **0,0331** |
| Predições de validação | 997 | **997** |

**Os dois números não são o mesmo, e não deviam ser.** A D-15 fixa a semente mas mantém
`cudnn.benchmark = True` e `cudnn.deterministic = False` **no treino**, deliberadamente: o
determinismo bit a bit é contratado só para a **inferência** (D-42). Logo o retreino é uma
**segunda amostra do mesmo procedimento**, não uma reprodução bit a bit, e apresentar 0,8487 como
"o mesmo 0,8432" seria falso.

A diferença é de **+0,0055 em Dice** (0,65% relativo), com a taxa de FP **melhor** (0,0331 contra
0,0437) e o mesmo formato de saída. Está dentro do que se espera da variação entre execuções de
um treino não determinístico, e **não há divergência material a sinalizar**. Para o artigo, o
número da U-Net de referência passa a ser **0,8487**, com a execução nova como procedência — não
se cita 0,8432, que agora não tem artefato em disco que o sustente.

**Ganho colateral, e é o que fecha uma pendência da Phase 3:** o limiar calibrado pousou em
**0,45**, bem dentro da grade da D-44, com taxa de FP 0,0331. A preocupação registrada no
03-07 — limiar na borda (0,95) com FP ≈ 1,0 após 2 épocas — era, como se suspeitava, efeito de um
treino interrompido cedo, e não grade estreita. Depois do treino completo o critério "se o limiar
continuar na borda E a FP perto de 1,0, a grade está estreita demais" **não dispara**. A grade da
D-44 segue como está, agora por evidência e não por adiamento.
