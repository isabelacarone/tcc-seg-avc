---
status: complete
phase: 04-trilha-b-nnu-net-2d
source: [04-01-SUMMARY.md, 04-02-SUMMARY.md, 04-03-SUMMARY.md, 04-04-SUMMARY.md, 04-05-SUMMARY.md, 04-06-SUMMARY.md, 04-07-SUMMARY.md, 04-08-SUMMARY.md, 04-09-SUMMARY.md]
started: 2026-11-18T23:00:00-03:00
updated: 2026-11-18T23:20:00-03:00
---

## Current Test

[testing complete]

## Tests

### 1. Conversão auditável sem CR-01 (ROADMAP SC-1)
expected: labelsTr com label 1 só em Bleeding; PROVENIENCIA.md corrigida; figura com isquêmicas de GT vazio
evidence: test_artefatos_conversao_nnunet.py passa em modo estrito sobre a base real (após o fix 109af3e de fim de linha)
result: pass

### 2. Splits 1:1 com os CSVs congelados (ROADMAP SC-2)
expected: training_log da rodada pós-CR-01 traz "This split has 1500 training and 997 validation cases." e "Using splits from existing split file", sem split próprio do nnU-Net
evidence: test_splits_nnunet.py e test_artefatos_treino_nnunet.py passam com --exigir-execucao
result: pass

### 3. Treino completo na GPU local e predições exportadas no formato da avaliação (ROADMAP SC-3)
expected: 250 épocas em uma noite, checkpoint_final; 997 predições em execucao-referencia pareadas 1:1 por (grupo, id) com as da U-Net; rodada arquivada em D: com md5 conferido
evidence: test_exportar_predicoes_nnunet.py + test_pareamento_exato_com_as_predicoes_da_unet passam; 04-MEDICAO.md seção de arquivamento CONCLUÍDO (2003 arquivos, md5 batendo)
result: pass

## Summary

total: 3
passed: 3
issues: 0
pending: 0
skipped: 0

## Gaps

[none yet]
