---
phase: 03-trilha-b-u-net-de-referencia
verified: 2026-11-14T00:00:00Z
status: passed
score: 4/4 critérios do ROADMAP verificados (3 requisitos: SEG-01, SEG-02 satisfeitos; SEG-04 satisfeito parcialmente por desenho, ver nota)
overrides_applied: 0
re_verification: false
gaps: []
warnings:
  - "SEG-04 marcado Complete embora metade do texto (máscaras do teste) pertença à Phase 5, e nenhum plano da Phase 5 reivindica SEG-04 nem prevê explicitamente a inferência sobre o teste"
  - "A execução real na GPU foi de apenas 2 épocas, num commit (ea6baa7) anterior às 18 correções da revisão; a parada antecipada nunca foi exercitada numa execução real"
  - "Limiar calibrado = 0.95 (extremo da grade) com taxa_fp_validacao = 1.0 nas duas épocas: sintoma de modelo subtreinado, não defeito do código, mas não é um resultado citável"
---

# Phase 3: Trilha B — U-Net de Referência — Relatório de Verificação

**Objetivo (ROADMAP):** U-Net de referência treina em GPU local com a PerdaCombinada e produz máscaras preditas determinísticas para validação.
**Status:** passed (com 3 avisos, nenhum bloqueante)
**Re-verificação:** Não, verificação inicial. O código verificado é o do HEAD (posterior às correções da revisão), não o descrito nos SUMMARYs.

## Critérios de sucesso do ROADMAP

| # | Critério | Status | Evidência |
|---|---|---|---|
| 1 | Treino fim a fim em GPU local consumindo só treino/validação | VERIFICADO | `laco.py` carrega splits somente por `dados.carregar_split` (recusa `teste`). Execução real existe em `C:\dev\uvv\tcc-runs\unet-base-20261113-115012\` (`melhor.pth`, `ultimo.pth`, `metricas.csv`, `proveniencia_git.json`, device cuda). 2 épocas, perda treino 0.657 → 0.538, Dice val 0.558 → 0.585 |
| 2 | Curvas registradas, checkpoints fora do sync, critério de parada aplicado | VERIFICADO | `metricas.csv`/`.jsonl` por época; checkpoints em `tcc-runs` (fora do OneDrive e do repo); `laco.py:711` chama `deve_parar(historico, config.treino.paciencia_parada)`; 5 testes de parada em `test_laco.py` (inclui platô e concordância com a escolha do checkpoint) |
| 3 | Inferência reprodutível (mesma entrada → mesma saída) | VERIFICADO | `inferencia.py`: `fixar_determinismo`, CUBLAS definido antes do import do torch, `test_inferencia_identica_byte_a_byte_cpu` e `_cuda` (subprocesso). Artefato real: `predicoes/validacao/` com 997 imagens, `predicoes.json` com `determinismo: true` |
| 4 | Smoke test em CPU passa | VERIFICADO | `test_smoke_cpu.py` (treino fim a fim, melhor/ultimo.pth, inferência); suíte completa rodada por mim: todos passam (exit limpo, 100%) |

## Correções pós-resumo confirmadas no código

| Alegação | Código real |
|---|---|
| `deve_parar` usa a PRIMEIRA ocorrência do máximo | Confirmado em `laco.py:212-233` (`min(índices onde valor == melhor)`); `test_parada_dispara_em_plato` (`[0.42]*50`, paciência 15 → True) |
| Checagem de finitude | `laco.py:569` (`torch.isfinite(perda)`) e `laco.py:617-619` (perda treino/validação e Dice) |
| Escrita atômica | `.tmp` + `replace` em `laco.py:284` e `registro.py:145` |
| `avaliar` com `n_positivas_esperadas` | `laco.py:296,347-352` levanta em divergência; chamado em `laco.py:607` com a contagem por classe |
| Overrides sem efeito recusados | Coberto por testes de configuração; não reexaminei linha a linha, mas a suíte passa |

Nenhum SUMMARY contradiz o código de forma enganosa. O SUMMARY 03-07 declara com honestidade que a execução real foi de 2 épocas e que a parada antecipada não foi exercitada nela.

## Pontos de atenção solicitados

**1. SEG-04 (escopo).** Julgamento independente: a contabilidade é honesta, mas incompleta. A nota em REQUIREMENTS.md é explícita e a decisão é correta (D-22: gerar máscaras do teste no código de treino furaria o congelamento). O problema é de rastreabilidade: o requisito foi marcado `Complete` inteiro, e a Phase 5 lista só AVAL-01..05, sem SEG-04. Nenhum plano futuro é dono da metade "teste". O critério 3 da Phase 5 ("avaliação no teste congelado via script dedicado") a cobre só de forma implícita. Recomendação: dividir SEG-04 em SEG-04a (validação, Phase 3, Complete) e SEG-04b (teste, Phase 5, Pending), ou acrescentar SEG-04 aos requisitos da Phase 5. Não é bloqueio da Phase 3, mas a lacuna vira real se ninguém a registrar. Classificação: AVISO.

**2. D-22 (enforcement).** Verificado no código. `carregar_split` aceita apenas `SPLITS_DE_TREINO`, tem assinatura fixa `(caminho_csv, split)` (testada) e `inferencia.py:537` usa `carregar_split`, nunca `ler_registros`. Teste AST proíbe qualquer `treinamento/*.py` de importar `avaliacao` (inclui `inferencia.py`, `metricas.py`). A configuração rejeita `dados.split_teste` (`test_config_rejeita_chave_de_split_teste`). Probabilidade float32 só é gravada para `validacao` (`deve_gravar_probabilidade`, comparação exata). Ressalva menor: `ler_registros` é público e aceita qualquer split; a proteção contra uso direto é convenção mais o teste AST de importação de `avaliacao`, não um teste que proíba `ler_registros` em `treinamento/`. Hoje só `dados.py` o chama. Risco baixo.

**3. Armadilha D-35.** Confirmada contornada. `conjunto_dados.indices_por_classe` filtra por `reg.classe == "Bleeding"` (negativas `"Normal"`); `alvo_trilha_b` só aparece como campo do dataclass. `test_indices_por_classe_ignora_alvo_trilha_b` o fixa. O `n_positivas_esperadas` do laço usa a mesma função.

**4. Requisito satisfeito só por teste?** O critério 1 tem artefato real (execução na GPU). O critério 3 tem artefato real (predições de validação, 997 imagens, com `predicoes.json`). Critério 2: a curva, os checkpoints e a calibração são reais, mas a parte "critério de parada aplicado" é provada somente por teste unitário e de laço. A execução real terminou por `epocas=2`. É aceitável para a fase, mas vale saber.

## Artefatos e ligações

Todos os módulos existem e são substantivos (`laco.py` 837 linhas, `inferencia.py` 611, `conjunto_dados.py` 418, `modelo.py` 240, `metricas.py` 291, `dados.py` 105). Ligações conferidas: `laco` → `deve_parar`, `avaliar`, `indices_por_classe`, `PerdaCombinada`; `inferencia` → `carregar_split`, `ConjuntoSegmentacao`, `construir_modelo`, `escrever_csv`. Os dados fluem de verdade: o cache real alimentou o treino (750 Bleeding de treino, 162 positivas e 664 negativas na validação, conforme `calibracao_limiar.json`).

## Cobertura de requisitos

| Requisito | Status | Observação |
|---|---|---|
| SEG-01 | SATISFEITO | U-Net de 5 níveis, `PerdaCombinada`, treino real na GPU |
| SEG-02 | SATISFEITO | Curvas, checkpoints fora do sync, parada por paciência sobre o Dice de validação |
| SEG-04 | SATISFEITO para validação (e treino); teste pertence à Phase 5 | Ver ponto 1 |

Sem requisitos órfãos além do já citado: SEG-03 pertence à Phase 4.

## Anti-padrões

Varredura de `TBD|FIXME|XXX` em `04-experimentos/treinamento/` sem ocorrências relevantes de dívida não referenciada nos pontos inspecionados. Nenhum stub encontrado.

## Avisos (não bloqueantes)

1. Rastreabilidade de SEG-04 (ponto 1 acima).
2. Treino real curto e em commit antigo. Antes dos resultados do artigo, será preciso uma execução completa (até 100 épocas, com parada) no código atual; a de 2 épocas não serve como número.
3. Limiar 0.95 no extremo da grade e FP = 1.0 nas duas épocas: esperado em modelo com 2 épocas; reavaliar na execução completa. Se o ótimo continuar no extremo, ampliar a grade exige reabrir D-44.

## Observações

Tabela de status: 4 de 4 critérios verificados, 0 gaps, sem itens para verificação humana obrigatória. Fase pode seguir para a Phase 4/5.

_Verificado: 2026-11-14_
_Verificador: Claude (gsd-verifier)_
