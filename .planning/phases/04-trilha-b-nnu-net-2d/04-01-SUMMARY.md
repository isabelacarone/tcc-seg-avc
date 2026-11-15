---
phase: 04-trilha-b-nnu-net-2d
plan: 01
subsystem: conversao-nnunet
tags: [nnunet, d-05, d-22, d-51, d-52, d-54, seg-03, conversao, splits]
requires: ["02-06", "03-01"]
provides:
  - "`nnunetv2` 2.8.1 instalado no grupo isolado, com o lock intacto"
  - "`01-ambiente/guarda_nnunet.sh` — seis variáveis do nnU-Net, falha fechada"
  - "`nnunet_trilha_b/conversao.py` — cache da Phase 2 → NIfTI 2D idempotente byte a byte"
  - "`nnunet_trilha_b/splits.py` + `02-dados/splits/nnunet/splits_final.json` versionado"
  - "fixture `dataset_nnunet_sintetico`, reusada pelos planos 04-02 e 04-03"
affects: ["04-02", "04-03", "Phase 5"]
tech-stack:
  added:
    - "nnunetv2==2.8.1 (grupo `nnunet`, D-05) e as 40 dependências que ele traz ao lock"
  patterns:
    - "guarda de ambiente que faz `source` da guarda irmã e PROPAGA a falha dela, em vez de reimplementar a resolução das raízes"
    - "`case_id` com bijetividade validada na COMPOSIÇÃO, não só na inversão — o erro aparece na conversão, não na Phase 5"
    - "fixture de dataset que compõe as funções reais de caminho e de seleção, nunca o layout à mão"
key-files:
  created:
    - 01-ambiente/guarda_nnunet.sh
    - 04-experimentos/nnunet_trilha_b/__init__.py
    - 04-experimentos/nnunet_trilha_b/caminhos.py
    - 04-experimentos/nnunet_trilha_b/conversao.py
    - 04-experimentos/nnunet_trilha_b/splits.py
    - 04-experimentos/testes/test_conversao_nnunet.py
    - 04-experimentos/testes/test_splits_nnunet.py
    - 02-dados/splits/nnunet/splits_final.json
  modified:
    - 01-ambiente/AMBIENTE.md
    - 04-experimentos/testes/conftest.py
decisions:
  - "Com uv 0.12.23 as DUAS formas (`uv run --group nnunet <cmd>` e `uv run <cmd>`) resolvem os console scripts do nnU-Net; a canônica dos planos 04-02/04-03 é a primeira, porque não depende de o uv não podar grupos não-default — comportamento que já mudou entre versões"
  - "O pacote se chama `nnunet_trilha_b` e não `nnunet`: `pythonpath = [\"04-experimentos\"]` faria um pacote nosso chamado `nnunet` sombrear o do framework v1 na sessão inteira"
  - "`selecionar_casos` é função ÚNICA, usada pela conversão e pelo `splits.py`: duas cópias da regra de seleção produziriam um `splits_final.json` que discorda do conteúdo de `imagesTr`"
  - "O `splits_final.json` versionado é gerado com `--sem-raw`, flag explícita — gravar só a cópia versionada quando `nnUNet_raw` está ausente seria degradação silenciosa"
  - "`caminhos.py` não tem constante para `imagesTs` (P6/D-22): um nome disponível no módulo é o primeiro passo para alguém materializar o teste congelado"
metrics:
  duration: ~55min
  completed: 2026-11-15
---

# Phase 04 Plan 01: Conversão do cache para o formato nnU-Net — Summary

O cache da Phase 2 vira um dataset nnU-Net v2 idempotente byte a byte, com a partição congelada
imposta por `splits_final.json` (1.500 de treino + 997 de validação, **2.497** casos em
`imagesTr`) e 21 testes novos que provam os critérios 1 e 2 do ROADMAP sem GPU e sem a base real.

## O que foi feito

### Tarefa 1 — ambiente (`8df9296`)

`uv sync --group nnunet` instalou `nnunetv2==2.8.1` e as ~40 dependências do grupo isolado
(`dynamic-network-architectures`, `batchgenerators*`, `blosc2`, `nibabel`, `scikit-learn`,
`imagecodecs`, `yacs`, `einops`, …). **O `uv.lock` não mudou** — a resolução já estava travada
desde a Phase 1, que é o que a D-05 pediu.

`01-ambiente/guarda_nnunet.sh` segue o molde exato da `guarda_ambiente.sh` (corpo em função,
`return` e nunca `exit`, sem `set -e`, falha fechada, mensagem citando o valor recebido). Ela faz
`source` da guarda irmã resolvida por `BASH_SOURCE` — nunca pelo `cwd` — e propaga a falha dela,
e então exporta seis variáveis: as três raízes sob `$TCC_RAIZ_SAIDA/nnunet/` (D-12),
`TCC_EXECUCAO_NNUNET` de **nome fixo** (sem ele os testes de artefato do 04-03 pulariam sempre e
a suíte ficaria verde sem ter verificado nada) e `nnUNet_n_proc_DA`/`nnUNet_def_n_proc` em 4 —
guarda, não afinação: `get_allowed_n_proc_DA()` é uma tabela de hostnames do DKFZ e qualquer
máquina fora do cluster cai em 12 workers `spawn`.

O diretório da execução de referência **não** é criado pela guarda, de propósito: é a existência
dele que distingue "ainda não treinou" de "treinou e os testes pularam mesmo assim".

### Tarefa 2 — conversor (`9a03511` RED, `5efaa6f` GREEN)

`conversao.py` lê os registros **só** por `carregar_split` (a guarda da D-22 mora nela), monta
todo caminho com `resolver_contido` (T-04-01), seleciona os casos por `classe` e nunca por
`alvo_trilha_b` (D-35), grava `int16` com a HU intocada (D-49) e `uint8` em {0,1}, em `sitk.Image`
**2D de verdade** com spacing (1,0; 1,0) (D-54). O `dataset.json` é espelho validado por teste:
`channel_names == {"0": "CT"}` é o que seleciona `CTNormalization` — um `"CT scan"` cairia em
z-score por imagem sem erro algum. `conversao.csv` guarda o `spacing_efetivo_*` real, que é de
onde saem as métricas em mm da Phase 5.

Idempotência confirmada empiricamente antes de ser prometida: o escritor NIfTI do SimpleITK não
embute carimbo de tempo no gzip, então duas conversões da mesma entrada dão o mesmo sha256.

### Tarefa 3 — splits (`9acf23d` RED, `824b0fc` GREEN)

`splits.py` gera a lista de **uma única entrada** e a grava nas duas posições; a CLI foi rodada e
`02-dados/splits/nnunet/splits_final.json` está commitado, com `train=1500` e `val=997`. A
docstring declara em voz alta o que esta camada **não** prova (F1/F2/F3 da pesquisa), para que a
conferência do log pós-treino do plano 04-03 não pareça redundante lá.

## Verificação

- `uv run pytest`: **349 passed**, 0 falhas (308 ao fim da Phase 3 + 41 novos deste plano).
- `source 01-ambiente/guarda_nnunet.sh` exporta as seis variáveis e não cria `execucao-referencia`.
- Guarda falha fechado com raiz inválida (`ret=1`, mensagem citando o valor).
- `conversao.py --help` e `splits.py --sem-raw` respondem; a segunda gera o mesmo arquivo (md5
  idêntico) em duas execuções.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] A verificação `TCC_RAIZ_SAIDA="" bash guarda_nnunet.sh` não falha, por contrato**
- **Encontrado em:** Tarefa 1
- **Problema:** a `guarda_ambiente.sh` tem precedência de leitura declarada — variável vazia **no
  processo** faz ela consultar o escopo `User` do Windows, onde `TCC_RAIZ_SAIDA` está definida.
  O comando de verificação do plano, portanto, teria saído 0 sem que isso indicasse defeito.
- **Correção:** a falha fechada foi verificada pelo caminho que a guarda de base de fato recusa —
  `TCC_RAIZ_SAIDA` apontando para dentro do OneDrive —, que exercita a mesma propagação de falha
  (`ret=1`, nada exportado). Nenhuma mudança de código foi necessária.

**2. [Rule 2 - Crítico] Guardas de pré-condição não pedidas no conversor**
- **Encontrado em:** Tarefa 2
- **Acrescentado:** forma de imagem ≠ forma da máscara e máscara não binária param a conversão
  citando o `case_id`; `selecionar_casos` recusa treino sem positivas e validação vazia. Sem elas,
  um cache corrompido viraria um dataset silenciosamente errado — o modo de falha que a
  idempotência não cobre.
- **Commit:** `5efaa6f`

### Fora do plano, feito

`splits.py` ganhou `construir_parser`/`principal` (não listados nos exports do plano): sem CLI o
artefato versionado do critério 2 teria de ser produzido por um script ad-hoc, e a cópia
commitada não teria procedência reprodutível.

### `pyproject.toml` não foi tocado

Estava em `files_modified`, mas nada precisou mudar: o grupo `nnunet` já estava declarado desde a
Phase 1 e `pythonpath = ["04-experimentos"]` já alcança o pacote novo.

## Pontos a observar nos planos seguintes

- A forma canônica é `source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet nnUNetv2_<cmd>`.
- **Ação da usuária antes da rodada longa:** excluir `C:\dev\uvv\tcc-runs` do Microsoft Defender
  (cobrada no checkpoint do 04-02). Registrada em `AMBIENTE.md`.
- O `splits_final.json` precisa estar em `$nnUNet_raw/Dataset501_AVCTC2D/` **antes** do
  `nnUNetv2_plan_and_preprocess`: é o `ExperimentPlanner.__init__` que o copia para
  `nnUNet_preprocessed/`, e a cópia não sobrescreve — divergência vira `AssertionError`.

## Known Stubs

Nenhum.

## Threat Flags

Nenhuma superfície nova além da registrada no `<threat_model>` do plano.

## Self-Check: PASSED

Todos os arquivos declarados existem no disco e os cinco commits de tarefa existem no histórico.
