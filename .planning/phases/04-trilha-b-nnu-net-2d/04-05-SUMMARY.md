---
phase: 04-trilha-b-nnu-net-2d
plan: 05
subsystem: nnunet-exportacao
tags: [nnunet, exportacao, predicoes, proveniencia, wr-03, wr-04, wr-05, wr-06, in-01, in-02, in-03, gap-closure, tdd]
requires:
  - "04-03: exportar_predicoes.py e test_exportar_predicoes_nnunet.py"
provides:
  - "_epoca_do_checkpoint com o maior Epoch de TODOS os training_log (WR-03); _device_do_treino sem depender da ordem dos nomes"
  - "exportar() que recusa caso de split != validacao e validação incompleta/sobrando, antes de gravar qualquer arquivo (WR-04)"
  - "_exigir_checkpoint: checkpoint_final.pth obrigatório e gravado com caminho completo (WR-05)"
  - "_torch_da_rodada: versao_torch do debug.json da rodada (IN-01)"
  - "_exigir_coerencia: máscara == probabilidade > 0,5, salvo empate exato (IN-02)"
affects:
  - "04-09 (reexportação das 997 predições da rodada corrigida, inclusive com retomada noturna)"
tech-stack:
  added: []
  patterns:
    - "conferência fechada antes do laço de escrita: nenhum .npy, CSV ou JSON gravado em divergência de split/completude/checkpoint/torch"
    - "fixture com debug.json DIVERGENTE do log, para que o teste distinga a fonte da época"
key-files:
  created: []
  modified:
    - 04-experimentos/nnunet_trilha_b/exportar_predicoes.py
    - 04-experimentos/testes/test_exportar_predicoes_nnunet.py
    - 04-experimentos/testes/test_artefatos_treino_nnunet.py
decisions:
  - "Dados do teste de retomada invertidos em relação ao texto do plano: o log ..._11_9_... (que ordena por último) tem Epoch 0..184 e o ..._11_16_... tem 150..249. Com os dados do plano o código antigo também dava 250 e o RED não falharia"
  - "Conferência de split e completude feita ANTES do laço (não ao fim): além de CSV/JSON, nem os .npy são gravados quando a validação está incompleta"
  - "_device_do_treino com devices diferentes entre logs é erro (o artefato só tem lugar para um)"
  - "import torch removido do exportador (só servia a torch.__version__)"
metrics:
  duration: "~25min"
  completed: 2026-11-17
  tasks: 2
  files: 3
---

# Phase 4 Plan 05: Exportador nnU-Net endurecido em falha fechada Summary

Época lida do maior `Epoch` de todos os `training_log` (imune a nomes com mês/dia sem zero à esquerda e a retomadas com `--c`), exportação que recusa caso de treino e validação incompleta antes de gravar qualquer arquivo, `checkpoint_final.pth` exigido e gravado com caminho completo, `versao_torch` lida do `debug.json` da rodada e checagem de que a máscara é `probabilidade > 0,5`.

## Tarefas

| Tarefa | Nome | Commits | Arquivos |
|--------|------|---------|----------|
| 1 | Época de todos os logs (WR-03) e teste que distingue log de debug.json (WR-06) | `14b83b6` (RED), `5acf329` (GREEN) | exportar_predicoes.py, test_exportar_predicoes_nnunet.py |
| 2 | Split e completude (WR-04), checkpoint (WR-05), torch da rodada (IN-01), coerência (IN-02), limpeza IN-03 | `f9d62b5` (RED), `f4a9d7c` (GREEN) | exportar_predicoes.py, test_exportar_predicoes_nnunet.py, test_artefatos_treino_nnunet.py |

## O que mudou

**exportar_predicoes.py**
- `_epoca_do_checkpoint`: varre todos os `fold.glob(PADRAO_LOG_TREINO)` com a mesma regex `Epoch (\d+)\s*$`; `max + 1`. Só sem nenhum número em nenhum log cai no `debug.json`. Docstring explica o motivo (nomes sem zero à esquerda, quatro logs na rodada do 04-03).
- `_device_do_treino`: lê todos os logs; dois devices diferentes → `ValueError`.
- `exportar`: antes do laço, `_exigir_checkpoint` (FileNotFoundError citando o caminho e a D-56) e `_torch_da_rodada`; depois, primeira passada sobre os `.nii.gz` exige `registro["split"] == "validacao"` e compara o conjunto com o de validação do índice (faltam/sobram com contagens e até 5 exemplos). Só então grava. No laço, `_exigir_coerencia` por caso.
- `_metadados`: `"checkpoint": str(fold / "checkpoint_final.pth")`; `"versao_torch": _torch_da_rodada(fold)`.
- Docstring do módulo: a lista da falha fechada (D-18) passa a citar as novas recusas.

**Testes**
- Fixture: `debug.json` com `"num_epochs": 1000` e `torch_version` `2.14.1+cu130`; `checkpoint_final.pth` falso; helpers `_escrever_debug` / `_escrever_log`.
- Novos: `test_epoca_le_o_log_e_nao_o_debug`, `test_epoca_so_com_debug_json`, `test_epoca_com_logs_de_retomada`, `test_epoca_ignora_log_sem_linhas_epoch`, `test_epoca_sem_fonte_falha`, `test_caso_de_treino_na_validacao_falha`, `test_validacao_incompleta_falha`, `test_checkpoint_ausente_falha`, `test_checkpoint_e_caminho_completo`, `test_versao_torch_vem_do_debug` (também com uma versão que nenhum processo local tem), `test_versao_torch_ausente_falha`, `test_probabilidade_incoerente_com_mascara_falha`, `test_empate_exato_em_meio_e_tolerado`.
- `test_artefatos_treino_nnunet.py`: sem `TCC_PYTEST_FILHO`; `timeout=300` no subprocesso (IN-03).

## Verificação

- RED da Tarefa 1: falharam `test_epoca_com_logs_de_retomada` (185/1000 em vez de 250) e `test_epoca_ignora_log_sem_linhas_epoch` (1000).
- RED da Tarefa 2: falharam os sete testes de split, completude, checkpoint (2), torch (2) e coerência.
- GREEN: `test_exportar_predicoes_nnunet.py` + `test_artefatos_treino_nnunet.py` verdes (9 skips do teste de artefato sem `nnUNet_results`, como esperado).
- Suíte completa (`uv run pytest`, sem a guarda nnU-Net): **390 passed, 14 skipped, 0 falhas** (351 s).
- GPU não usada; dataset e runs reais não tocados.

## Deviations from Plan

**1. [Rule 1 - Bug no teste do plano] Dados do teste de retomada invertidos**
- **Found during:** Tarefa 1 (RED)
- **Issue:** com `..._11_16_...` = Epoch 0..184 e `..._11_9_...` = 150..249, o último log por nome é justamente o que tem a época 249, e o código antigo já devolvia 250 — o teste não pegaria o WR-03.
- **Fix:** o log que ordena por último (`..._11_9_...`) tem a parte interrompida (0..184) e o outro, a retomada (150..249); o teste também afirma qual log ordena por último.
- **Commit:** `14b83b6`

**2. Conferência de split/completude antes do laço, não ao fim.** Mais estrito que o plano: nenhum `.npy` é gravado numa exportação recusada. A coerência máscara/probabilidade (IN-02) continua dentro do laço; uma recusa ali deixa `.npy` parciais, mas nunca CSV/JSON.

**3. IN-03 no commit de teste da Tarefa 2.** A limpeza de `test_artefatos_treino_nnunet.py` foi junto com os testes RED (mesmo tipo `test`), não em commit próprio.

## Notas para o 04-09

- Uma recusa por incoerência (IN-02) deixa `.npy` parciais sem `predicoes.csv`; `exigir_predicoes_ausentes` só olha o índice e não bloquearia a nova tentativa, mas reexportar com `--forcar` apaga o diretório inteiro e evita mistura.
- O `debug.json` real tem `torch_version`; sem ele a exportação é recusada.

## Self-Check: PASSED

- Arquivos: exportar_predicoes.py, test_exportar_predicoes_nnunet.py, test_artefatos_treino_nnunet.py e 04-05-SUMMARY.md presentes.
- Commits: 14b83b6, 5acf329, f9d62b5, f4a9d7c presentes.
- `TCC_PYTEST_FILHO` e `"checkpoint": NOME_CHECKPOINT` ausentes; `[-1]` fora de `_epoca_do_checkpoint`.
