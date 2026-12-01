---
phase: 05-avalia-o-de-segmenta-o
plan: 01
subsystem: avaliacao-inferencia-teste
tags: [avaliacao, seg-04b, teste-congelado, d-13, d-22, d-68, d-69, nnunet, unet, tdd]
requires:
  - "avaliacao/dados_avaliacao.py: carregar_split_de_avaliacao, único caminho ao split congelado (D-22)"
  - "treinamento/inferencia.py: inferir, exigir_predicoes_ausentes, deve_gravar_probabilidade, CHAVES_PREDICOES_JSON"
  - "U-Net de referência: tcc-runs/unet-base-20261115-202130/melhor.pth (época 64, limiar 0,45)"
  - "nnU-Net 2D: fold_0/checkpoint_final.pth de nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d (04-03)"
provides:
  - "avaliacao/inferir_teste.py: CLI única de leitura do teste congelado pela U-Net, sem --forcar, sem probabilidade, recusando árvore suja"
  - "avaliacao/converter_teste_nnunet.py: imagens do teste no formato do nnU-Net, fora de nnUNet_raw, com índice conversao_teste.csv"
  - "nnunet_trilha_b/exportar_predicoes.py parametrizado por split (validacao | teste)"
  - "Máscaras do teste congelado em disco para os dois modelos: 994 + 994, pareadas por (grupo, id)"
affects:
  - "05-03 (avaliar.py lê predicoes/teste/ dos dois modelos)"
tech-stack:
  added: []
  patterns:
    - "trava de execução única por artefato em disco, conferida antes de qualquer leitura do split"
    - "guarda de árvore git limpa (D-13) antes de ler o teste congelado"
    - "ponte para o teste construída do lado que tem permissão (avaliacao/), nnunet_trilha_b/ continua sem acesso"
key-files:
  created:
    - 04-experimentos/avaliacao/inferir_teste.py
    - 04-experimentos/avaliacao/converter_teste_nnunet.py
    - 04-experimentos/testes/test_inferir_teste.py
    - 04-experimentos/testes/test_converter_teste_nnunet.py
  modified:
    - 04-experimentos/nnunet_trilha_b/exportar_predicoes.py
    - 04-experimentos/testes/test_exportar_predicoes_nnunet.py
    - 04-experimentos/treinamento/dados.py
decisions:
  - "D-68: as 168 imagens Ischemia do teste entram como terceira linha DESCRITIVA da tabela de falsos positivos; o denominador da AVAL-02 continua sendo as 664 Normal"
  - "D-69: os ICs individuais de HD95/ASSD usam o subconjunto avaliável de CADA modelo; o relatório declara os três N (U-Net, nnU-Net e o comum do IC pareado)"
  - "Teste congelado lido uma única vez por modelo em 2026-12-01, com git status --porcelain vazio antes de cada passo"
  - "Exportação do teste do nnU-Net em tcc-runs/nnunet/execucao-referencia (= $TCC_EXECUCAO_NNUNET, mesma raiz da validação), no lugar do caminho do texto do plano; autorizado pela pesquisadora"
  - "Jobs curtos de GPU (inferência) podem rodar de dia; só jobs de GPU acima de 1h (treino) ficam restritos à janela 18:30-08:00. Refinamento da regra feito pela pesquisadora em 2026-12-01"
metrics:
  duration: "Tasks 1-3 em 2026-11-30; Task 5 em ~30min (09:53-10:20, 2026-12-01, incluindo a suíte)"
  completed: 2026-12-01
  tasks: 5
  files: 7
---

# Phase 5 Plan 01: Inferência única no teste congelado para U-Net e nnU-Net Summary

As 994 máscaras do teste congelado existem em disco para a U-Net de referência e para o nnU-Net 2D,
geradas pelo único ponto de entrada autorizado (`avaliacao/`), com o teste lido uma vez por modelo,
a árvore git limpa em cada leitura, nenhum mapa de probabilidade gravado e o pareamento
`(grupo, id)` entre os dois modelos provado por igualdade de conjuntos (SEG-04b).

## Tarefas

| Tarefa | Nome | Commits | Arquivos |
|--------|------|---------|----------|
| 1 | CLI de inferência no teste congelado em `avaliacao/` | `fc5f16c` (RED), `59be2c4` (GREEN) | `inferir_teste.py`, `test_inferir_teste.py` |
| 2 | Exportador do nnU-Net parametrizado por split | `fbbcfc9` (RED), `7310f99` (GREEN) | `exportar_predicoes.py`, `test_exportar_predicoes_nnunet.py`, `treinamento/dados.py` |
| 3 | Conversão do teste para a entrada do nnU-Net, por `avaliacao/` | `d989f8a` (RED), `46ac479` (GREEN) | `converter_teste_nnunet.py`, `test_converter_teste_nnunet.py` |
| (estado) | Início da Phase 05 no STATE.md | `919f009` | `STATE.md` |
| 4 | Checkpoint: autorização da leitura única e D-68/D-69 | — (respondido) | — |
| 5 | Inferência no teste para os dois modelos | — (artefatos em `tcc-runs`, fora do git) | ver "Execução da Task 5" |

Entre a Task 4 e a Task 5 rodou o plano 05-02 na mesma branch (`a22530e`..`3d6cd68`), e o
orquestrador registrou a D-70 (`c42f48d`).

## Task 4: resposta da pesquisadora

- **Leitura autorizada**, uma vez por modelo.
- **D-68 (reconfirmada):** as 168 `Ischemia` do teste viram terceira linha **descritiva** da
  tabela de falsos positivos; o denominador da AVAL-02 continua sendo as 664 `Normal`.
- **D-69 (reconfirmada):** ICs individuais de HD95/ASSD no subconjunto avaliável **de cada
  modelo**; o relatório declara os três N diferentes.
- A combinação "Ischemia sim + subconjunto próprio" não correspondia a nenhuma das duas opções
  prontas do checkpoint; ficou registrada como resposta livre.
- **Pré-condição 1, checkpoint do nnU-Net:**
  `C:\dev\uvv\tcc-runs\nnunet\results\Dataset501_AVCTC2D\nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d\fold_0\checkpoint_final.pth`,
  370.835.391 bytes, gravado em 2026-11-18 04:29:08, log até `Epoch 249`, `validation/` com 997.
- **Pré-condição 2, árvore limpa:** `git status --porcelain` **vazio** na autorização (docx
  commitado na master em `bad39b8`, CLAUDE.md restaurado, `cc_token_audit.py` ignorado só
  localmente por `.git/info/exclude`). Vazio de novo às 09:53, e conferido vazio imediatamente
  antes de cada um dos quatro passos da Task 5.
- **Contexto para o 05-03 (D-70, `c42f48d`):** nenhuma métrica mascara a região de pad.

## Execução da Task 5 (2026-12-01)

Cada comando rodou **uma única vez**. Nenhuma leitura do teste foi repetida.

| Passo | Comando | Início | Duração | Saída |
|-------|---------|--------|---------|-------|
| 1 | `avaliacao/inferir_teste.py --checkpoint ...\melhor.pth --config unet-base.yaml` | 09:54:10 | 123 s | 994 máscaras, sem probabilidade |
| 2 | `avaliacao/converter_teste_nnunet.py --config unet-base.yaml` | ~09:56 | 29 s | 994 `_0000.nii.gz` + `conversao_teste.csv` em `tcc-runs\nnunet\entrada-teste\` |
| 3 | `nnUNetv2_predict -i <entrada-teste> -o <base>\fold_0\predicao_teste -d 501 -c 2d -f 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB -chk checkpoint_final.pth` | 09:57:05 | 335 s | 994 `.nii.gz`, zero `.npz`, `save_probabilities: false`, TTA por espelhamento padrão |
| 4 | `nnunet_trilha_b/exportar_predicoes.py --split teste --raiz-predicoes <base>\fold_0\predicao_teste --conversao-csv <entrada-teste>\conversao_teste.csv --destino $TCC_EXECUCAO_NNUNET` | ~10:03 | 25 s | 994 casos de `teste` |

Nenhum passo de GPU passou de 6 min, bem abaixo do limite de 1h da regra refinada.

### Proveniência por modelo

| Campo | U-Net de referência | nnU-Net 2D |
|-------|---------------------|------------|
| Predições | `tcc-runs\unet-base-20261115-202130\predicoes\teste\` | `tcc-runs\nnunet\execucao-referencia\predicoes\teste\` |
| Checkpoint | `D:\tcc-runs\unet-base-20261115-202130\melhor.pth` | `...\nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d\fold_0\checkpoint_final.pth` |
| Época | 64 | 250 (log até `Epoch 249`, contando do zero) |
| Decisão | limiar 0,45 (calibrado na validação) | `limiar: null`, `metodo_de_decisao: argmax`, `limiar_calibrado: false` |
| Device | `cuda` | `cuda:0` |
| Determinismo | `true` (cudnn determinístico, sem benchmark, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) | `false` (`cudnn_benchmark: true`, padrão do nnU-Net) |
| `commit_git` | `f80435f` (commit do treino, gravado no checkpoint) | `c42f48d` (commit da exportação) |
| Commit da inferência | `commit_git_inferencia: c42f48d`, `arvore_suja_inferencia: false` | `c42f48d`, árvore limpa conferida antes da predição e da exportação |
| torch | 2.14.1+cu130 | 2.14.1+cu130, nnunetv2 2.8.1 |
| Outros | — | `patch_size [512, 512]`, `batch_size 8`, `pos_processamento: false`, `tta_espelhamento: true` |
| `n_imagens` / `split` / `probabilidade_gravada` | 994 / `teste` / `false` | 994 / `teste` / `false` |

**Nota:** `C:\dev\uvv\tcc-runs` é uma junção para `D:\tcc-runs` desde 2026-11-30. Por isso o
`predicoes.json` da U-Net grava o caminho resolvido em `D:`. É o mesmo arquivo.

### Verificações

- `predicoes.csv` com 994 linhas de dados para cada modelo; 994 `.npy` em `mascara/` para cada um,
  todos `uint8`, `(512, 512)`, binários, com `area_predita_px` igual à soma da máscara em toda linha.
- **Pareamento:** o conjunto de `(grupo, id)` da U-Net é **idêntico** ao do nnU-Net, e os dois são
  iguais ao conjunto das 994 linhas `teste` de `split_interno.csv` (`pares_identicos_entre_modelos True`,
  `pares_iguais_ao_split_teste True 994`).
- **Nenhum mapa de probabilidade do teste em disco:** `predicoes/teste/probabilidade/` não existe
  para nenhum dos dois; zero `.npz`/`.pkl`/`*probab*` nas duas pastas de predição e em
  `fold_0/predicao_teste/`; `caminho_probabilidade` vazio em toda linha.
- Contagem de controle (não é métrica): imagens com alguma predição positiva, 213 na U-Net e
  186 no nnU-Net.
- **Segunda invocação:** o critério de aceite pedia rodar a CLI de novo no mesmo destino. **Não
  rodei.** A instrução era executar cada comando uma única vez, e o classificador de permissões
  barrou a reexecução. A trava está provada de outro jeito: `test_segunda_execucao_e_barrada`
  (verde) e a ordem do código, em que `exigir_predicoes_ausentes` (linha 179 de
  `inferir_teste.py`) roda antes de `carregar_split_de_avaliacao` (linha 192). Uma segunda
  chamada morreria antes de ler o teste.
- `git status --porcelain` vazio ao fim de todos os passos.

### Arquivamento

Cópia aditiva (`cp -rn`, sem sobrescrever) para `D:\tcc-runs-arquivo\`:
`unet-base-20261115-202130\predicoes\teste\`,
`nnunet-250epocas-fold0-pos-cr01\execucao-referencia\predicoes\teste\` e
`nnunet-250epocas-fold0-pos-cr01\predicao_teste\` (as 994 `.nii.gz` brutas + `conversao_teste.csv`).
São 1.988 `.npy` no arquivo. `entrada-teste\` (206 MiB) não foi arquivada porque é regerável
deterministicamente a partir do cache; o índice dela foi copiado.

## Deviations from Plan

### Auto-fixed Issues (Tasks 1-3)

**1. [Regra 3 - Bloqueio] Constante `SPLIT_TESTE = "teste"` em `treinamento/dados.py`**
- **Encontrado na:** Task 2
- **Problema:** o exportador precisa validar `{"validacao", "teste"}`, mas a guarda da Task 3 exige zero literais `"teste"` em `nnunet_trilha_b/`.
- **Correção:** a constante mora em `treinamento/dados.py` e o exportador a importa.
- **Commit:** `7310f99`

**2. [Regra 2 - Crítico] Guarda de árvore limpa também no conversor do nnU-Net**
- **Encontrado na:** Task 3
- **Problema:** a D-13 só cobria a CLI da U-Net; o caminho do nnU-Net lia o teste sem a guarda.
- **Correção:** `exigir_arvore_limpa` exposta como função pública de `inferir_teste.py`, chamada pelo conversor e coberta por teste.
- **Commit:** `46ac479`

**3. [Regra 2 - Crítico] Exportador recusa `forcar=True` com `split=teste` (T-05-02)**
- **Encontrado na:** Task 2
- **Correção:** `ValueError` explicativo, com teste.
- **Commit:** `7310f99`

**4. Decisão da ressalva de `_pasta_execucao` (Task 2)**
- A função ficou inalterada: o chamador entrega `<base>/fold_0/<pasta>` e diretórios fora desse layout são recusados. Na Task 5, `<pasta>` = `predicao_teste`.

**5. Chaves extras no `predicoes.json` do teste da U-Net**
- `commit_git_inferencia` e `arvore_suja_inferencia`, gravadas **depois** das 14 chaves do contrato, que ficam intactas e na ordem.

### Desvios autorizados pela pesquisadora (Task 5)

**6. Destino da exportação do teste do nnU-Net**
- O texto do plano apontava `results/.../predicoes/teste/`. A exportação foi para
  `C:\dev\uvv\tcc-runs\nnunet\execucao-referencia\` (= `$TCC_EXECUCAO_NNUNET`), mesma raiz da
  validação do 04-03, para o 05-03 achar os dois splits no mesmo lugar.

**7. Execução fora da janela 18:30-08:00, com autorização (2026-12-01 ~09:50)**
- A pesquisadora refinou a regra: só jobs de GPU acima de 1h (treino) ficam restritos à janela
  noturna; jobs curtos como esta inferência podem rodar de dia. O maior passo de GPU levou 335 s.

**Total:** 5 desvios automáticos nas Tasks 1-3, 2 desvios autorizados na Task 5. Nenhum muda o
protocolo: o teste continua lido uma vez, por `avaliacao/`, sem probabilidade.

## Suíte

`uv run pytest -q` após a Task 5, com `source 01-ambiente/guarda_nnunet.sh`: **487 testes, 486
passed, 1 skipped, 0 falhas** (junit: `errors="0" failures="0" skipped="1" tests="487"`). A base
de referência era 473 passed / 14 skipped com `guarda_ambiente.sh`. O total é o mesmo (487). A
diferença nos skips vem da guarda usada: a `guarda_nnunet.sh` exporta `$TCC_EXECUCAO_NNUNET`, então
os testes de artefato reais do nnU-Net rodaram em vez de pular. O único skip é
`test_pareamento_exato_com_as_predicoes_da_unet`, que precisa de `TCC_EXECUCAO_UNET` (não exportada).

## Self-Check: PASSED

- FOUND: `04-experimentos/avaliacao/inferir_teste.py`, `04-experimentos/avaliacao/converter_teste_nnunet.py`, `04-experimentos/testes/test_inferir_teste.py`, `04-experimentos/testes/test_converter_teste_nnunet.py`
- FOUND: commits `fc5f16c`, `59be2c4`, `fbbcfc9`, `7310f99`, `d989f8a`, `46ac479`, `919f009`
- FOUND: `predicoes/teste/predicoes.csv` + `predicoes.json` para os dois modelos, 994 linhas cada, sem `probabilidade/`
