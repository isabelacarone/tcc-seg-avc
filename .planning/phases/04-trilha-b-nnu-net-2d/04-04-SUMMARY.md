---
phase: 04-trilha-b-nnu-net-2d
plan: 04
subsystem: nnunet-conversao
tags: [nnunet, conversao, splits, cr-01, wr-01, wr-02, in-04, gap-closure, tdd]
requires:
  - "04-01: conversao.py, splits.py, caminhos.py, fixtures dataset_nnunet_sintetico/exigir_execucao"
provides:
  - "conversao.converter com label todo zero para classe != Bleeding (CR-01) e limpeza de imagesTr/labelsTr sob --forcar (WR-02)"
  - "splits.py com --config/--set (semente e CSV da configuração) e conferência fechada contra conversao.csv (WR-01)"
  - "guarda de AST contra ler_registros nos módulos de nnunet_trilha_b (IN-04)"
  - "test_artefatos_conversao_nnunet.py: teste de artefato do CR-01 sobre $nnUNet_raw real, exigível com --exigir-execucao"
affects:
  - "04-07 (reconversão: usa --forcar e exige test_artefatos_conversao_nnunet.py por -k raw / -k preprocessed)"
tech-stack:
  added: []
  patterns:
    - "label definido pela classe, não pelo split: np.zeros_like para classe != CLASSE_POSITIVA"
    - "rmtree sob --forcar só depois da seleção, no molde de inferencia.exigir_predicoes_ausentes"
    - "conferência fechada antes do laço de escrita (nada gravado em divergência)"
key-files:
  created:
    - 04-experimentos/testes/test_artefatos_conversao_nnunet.py
  modified:
    - 04-experimentos/nnunet_trilha_b/conversao.py
    - 04-experimentos/nnunet_trilha_b/splits.py
    - 04-experimentos/testes/test_conversao_nnunet.py
    - 04-experimentos/testes/test_splits_nnunet.py
decisions:
  - "IN-06 (RNG global em selecionar_casos) NÃO aplicado de propósito: trocar fixar_sementes por gerador local mudaria as 750 Normal sorteadas (D-51). Mantido o sorteio, a reconversão do 04-07 muda SÓ o label dos não-Bleeding e o splits_final.json versionado fica byte a byte igual — a diferença entre a rodada invalidada e a nova tem uma única causa"
  - "Validação continua inteira (997 casos, todas as classes) para preservar o pareamento por (grupo, id) com a U-Net; o CR-01 é corrigido zerando o label, não filtrando a validação (opção (b) do REVIEW, recusada pela pesquisadora)"
  - "No modo --sem-raw o splits.py não confere contra o conversao.csv: é o uso do 04-01, em que o dataset pode ainda não existir"
metrics:
  duration: "~15min"
  completed: 2026-11-17
  tasks: 3
  files: 5
---

# Phase 4 Plan 04: Correção do CR-01 na conversão e travas por teste Summary

Label todo zero para toda imagem com classe != Bleeding na conversão nnU-Net (validação continua inteira), `--forcar` que apaga `imagesTr`/`labelsTr` antes de reconverter, `splits.py` amarrado à semente/CSV da configuração com conferência fechada contra o `conversao.csv`, e um teste de artefato sobre o dataset real que, rodado só leitura contra a base atual, falha citando exatamente as 171 `Ischemia`.

## Tarefas

| Tarefa | Nome | Commits | Arquivos |
|--------|------|---------|----------|
| 1 | Label zero para não-Bleeding (CR-01) e limpeza sob --forcar (WR-02) | `473c692` (RED), `ded9fec` (GREEN) | conversao.py, test_conversao_nnunet.py |
| 2 | splits.py com semente/CSV da configuração e conferência contra conversao.csv (WR-01, IN-04) | `a242f6b` (RED), `adf5557` (GREEN) | splits.py, test_splits_nnunet.py |
| 3 | Teste de artefato do CR-01 sobre o dataset real, modo estrito | `35403e3` | test_artefatos_conversao_nnunet.py |

## O que mudou

**conversao.py**
- Depois da validação de binariedade, `if registro.classe != CLASSE_POSITIVA: mascara = np.zeros_like(mascara)` — vale para treino e validação; comentário cita CR-01/D-35.
- Sob `forcar`, `shutil.rmtree` de `imagesTr/` e `labelsTr/` **depois** de `selecionar_casos` (CSV inválido não esvazia o dataset), sem `ignore_errors`. `dataset.json`, `conversao.csv` são reescritos; `splits_final.json` não é tocado. Sem `forcar`, `_exigir_dataset_ausente` continua levantando antes de qualquer escrita ou remoção.
- Docstring do módulo: seção "QUAIS CASOS ENTRAM" reescrita (validação inteira, label zero para não-Bleeding, CR-01 em 2026-11-17, fingerprint passa a ver só hemorragia). Docstring de `converter` documenta o `--forcar`.

**splits.py**
- `--config` (default `unet-base.yaml`, o mesmo `CONFIGURACAO_PADRAO` da conversão) e `--set`; `--csv` default `None` → `config.preprocessamento.caminho_split_interno`; `selecionar_casos(..., semente=config.semente)`.
- Nova `conferir_contra_conversao(pasta, splits)`: no modo raw, lê `ARQUIVO_INDICE_CONVERSAO`; ausente → `ValueError` com o caminho; divergência → `ValueError` com a contagem e até 3 exemplos. Roda antes do laço de escrita.
- Conferido: `splits.py --sem-raw` regerou `02-dados/splits/nnunet/splits_final.json` **sem diff** (train=1500, val=997).

**Testes novos**
- `test_conversao_nnunet.py`: `test_label_de_nao_bleeding_e_todo_zero`, `test_label_de_bleeding_e_a_mascara_do_cache`, `test_validacao_inteira_continua_no_dataset` (variante do CSV com a 90004 Ischemia na validação, montada no teste — `conftest.py` intocado), `test_forcar_remove_orfaos`, `test_sem_forcar_nao_apaga_nada`.
- `test_splits_nnunet.py`: `test_splits_usa_a_semente_da_configuracao` (CSV com 10 Normal extras, senão 2-de-2 não distingue sementes), `test_splits_recusa_divergencia_com_o_conversao_csv`, `test_splits_exige_conversao_csv_no_modo_raw`, `test_splits_bate_com_o_conversao_csv`; fixture `versionado_desviado` em todo teste que chama `principal()`; guarda de AST estendida a import e chamada de `ler_registros`.
- `test_artefatos_conversao_nnunet.py`: 3 `test_raw_*`, 2 `test_preprocessed_*` e `test_exigir_execucao_vale_para_a_conversao` (subprocesso, `timeout=300`). Contagens derivadas do CSV congelado; nenhuma constante 1500/997/171 na AST; identificador do plano lido de `plans.json` versionado (`plans_name`).

## Verificação

- RED confirmado nas duas tarefas TDD: na Tarefa 1 falharam exatamente `test_label_de_nao_bleeding_e_todo_zero` e `test_forcar_remove_orfaos`; na Tarefa 2, os três testes que exercitam `--config`/conferência.
- `test_conversao_nnunet.py` e `test_splits_nnunet.py` verdes após o GREEN.
- `test_artefatos_conversao_nnunet.py` sem a guarda nnU-Net: 5 skips citando `nnUNet_raw`, controle negativo passa.
- **Controle negativo real, só leitura** (com `guarda_nnunet.sh`, `-k "raw or preprocessed" --exigir-execucao`, contra o dataset atual do 04-02): `test_raw_nenhum_nao_bleeding_tem_pixel_de_hemorragia` **falha citando 171 casos** (`Ischemia_10003`, `Ischemia_10024`, ...); os outros 4 passam — Bleeding preservam a máscara, disco == índice, `gt_segmentations` == `labelsTr`, cópias versionadas idênticas. Nada foi escrito no dataset real e a GPU não foi usada.
- Suíte completa (`uv run pytest`, sem a guarda nnU-Net): **377 passed, 14 skipped, 0 falhas** (205,8 s).

## Deviations from Plan

None - plan executed exactly as written. (Rodar o teste de artefato contra o dataset real não era exigido neste plano; foi feito só leitura como evidência antecipada de que o teste pega o CR-01.)

## Decisões

- IN-06 deliberadamente não aplicado (ver frontmatter `decisions`): a reconversão do 04-07 deve mudar só o label dos não-Bleeding.

## Notas para o 04-07

- O teste de artefato é selecionável por `-k raw` e `-k preprocessed`; contra o dataset antigo, o controle negativo já foi observado (171).
- `test_preprocessed_gt_segmentations_bate_com_labelsTr` é o que detecta o `copy_file` do nnU-Net não sobrescrevendo `gt_segmentations` antigos após a reconversão — o preprocessed precisa ser regerado limpo.
- `test_preprocessed_copias_versionadas_batem` exige que `plans.json`, `dataset_fingerprint.json` e `dataset.json` versionados sejam atualizados depois do novo planejamento.

## Self-Check: PASSED

- Arquivos: test_artefatos_conversao_nnunet.py e 04-04-SUMMARY.md presentes.
- Commits: 473c692, ded9fec, a242f6b, adf5557, 35403e3 presentes.
- conftest.py intocado.
