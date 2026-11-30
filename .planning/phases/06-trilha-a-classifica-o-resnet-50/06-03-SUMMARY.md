---
phase: 06-trilha-a-classifica-o-resnet-50
plan: 03
subsystem: treinamento (Trilha A)
tags: [resnet50, classificacao, treino-gpu, auc, youden]
requires: [06-01, 06-02]
provides:
  - "três YAMLs versionados: resnet50-binaria.yaml, resnet50-ternaria.yaml, resnet50-subtipo.yaml"
  - "três checkpoints treinados (melhor.pth com limiar calibrado na validação nas tarefas de 2 classes)"
  - "métricas por época e os quatro artefatos da D-13 em cada execução de tcc-runs"
affects: [06-04]
key-files:
  created:
    - 04-experimentos/configuracoes/resnet50-binaria.yaml
    - 04-experimentos/configuracoes/resnet50-ternaria.yaml
    - 04-experimentos/configuracoes/resnet50-subtipo.yaml
    - 04-experimentos/testes/test_configuracoes_resnet50.py
  modified: []
decisions:
  - "Rodada de 18-19/11 aceita com a árvore suja: o único arquivo sujo era o .docx do artigo, e o código das três execuções é idêntico"
  - "A acurácia do metricas.csv é por argmax (limiar 0,5); a acurácia no limiar calibrado é registrada à parte"
requirements: [CLS-01, CLS-02, CLS-03]
metrics:
  started: 2026-11-18
  completed: 2026-11-30
  tasks: 3
---

# Phase 6 Plan 03: três configurações versionadas e os três treinos da Trilha A

As três ResNet-50 (binária, ternária e subtipo) treinaram numa noite na RTX 2060, com
descongelamento progressivo, parada por paciência sobre a AUC de validação e limiar calibrado na
validação. Uma conferência independente reproduziu todos os números a partir dos artefatos e dos
checkpoints, e a pesquisadora aprovou as três execuções. Nenhum número de teste foi produzido.

## Tarefas

| Tarefa | Commits | Resultado |
|---|---|---|
| T1 três YAMLs | 15f2819 (test), b93eed8 (feat) | YAMLs citáveis das três tarefas; `test_configuracoes_resnet50.py` trava a coerência entre eles |
| T2 treinos na GPU | — (saídas em `tcc-runs`, fora do git); 5f8e14d registrou a rodada no STATE | Três execuções completas na noite de 18-19/11 |
| T3 checkpoint humano | — | Aprovado em 2026-11-30, com base na conferência independente |

## Resultados da rodada (só validação)

Rodada noturna agendada (`TCC-TrilhaA-rodada`, `--prazo 08:05`), as três em sequência, todas com
código de saída 0. O prazo não foi acionado: as três pararam por paciência (12 épocas sem melhorar
a AUC; máximo de 50). `batch_size` 12 coube sem nenhum degrau de recuo de VRAM.

| Tarefa | Diretório em `tcc-runs` | Commit | Melhor época | AUC val. | Limiar | Parada | Pico de VRAM (aloc./reserv.) | Tempo |
|---|---|---|---|---|---|---|---|---|
| binária | `resnet50-binaria-20261118-224933` | b93eed8 | 32 | 0,99318 | 0,14 (Youden) | época 44 | 4,67 / 4,80 GiB | 22:49 → 00:34 (1h45; ~142 s/época) |
| ternária | `resnet50-ternaria-20261119-003437` | 5f8e14d | 29 | 0,99377 (OvR macro) | — (argmax) | época 41 | 4,67 / 4,83 GiB | 00:34 → 02:11 (1h37; ~140 s/época) |
| subtipo | `resnet50-subtipo-20261119-021120` | 5f8e14d | 36 | 0,99794 | 0,70 (Youden) | época 48 | 4,65 / 4,78 GiB | 02:11 → 03:23 (1h12; ~89 s/época) |

Calibração do limiar, na validação, sobre o `melhor.pth`:
- **binária** (positiva AVC, 333 de 997 = 33,4%): sensibilidade 0,964 (321/333), especificidade
  0,980 (651/664).
- **subtipo** (positiva Bleeding, 162 de 333): sensibilidade 0,969 (157/162), especificidade
  0,994 (170/171). Seis limiares empatam no máximo de Youden; o desempate escolheu o menor (0,70).

**Acurácia: duas regras, dois números.** A coluna `acuracia_validacao` do `metricas.csv` é por
argmax (equivale ao limiar 0,5): binária 0,9739 e subtipo 0,9790. No limiar calibrado: binária
0,9749 (0,14) e subtipo 0,9820 (0,70). A ternária decide por argmax: 0,9629.

## Conferência independente

Feita em 2026-11-30 numa sessão separada, sem tocar o teste nem as pastas de execução:
- melhor época, AUC, acurácia, última época e parada recalculadas do `metricas.csv` batem com o
  relatado; `metricas.csv` e `metricas.jsonl` são idênticos bit a bit nos campos comuns;
- época e AUC gravadas em cada `melhor.pth` batem com o CSV;
- reinferência dos três `melhor.pth` na validação, em CPU/FP32: AUC a menos de 1×10⁻⁵ do CSV;
  acurácia idêntica na binária e no subtipo e +1 imagem (961 contra 960) na ternária, efeito de
  AMP/GPU contra FP32;
- sensibilidade e especificidade no limiar gravado reproduzidas exatamente.

## Checkpoint humano (Task 3)

Aprovado pela pesquisadora em 2026-11-30, com estes registros:

1. A conferência independente bateu todos os números: binária época 32, AUC 0,9932, parada na 44;
   ternária época 29, AUC 0,9938, parada na 41; subtipo época 36, AUC 0,9979, parada na 48; as
   três por paciência e com código 0.
2. A binária rodou em `b93eed8` e as outras em `5f8e14d`; a diferença é só o
   `.planning/STATE.md`, então o código é idêntico.
3. A árvore estava suja só com o `.docx` do artigo, e isso foi aceito.
4. A acurácia do CSV é por argmax: binária 0,9739 (0,9749 no limiar 0,14) e subtipo 0,9790
   (0,9820 no limiar 0,70).
5. **Salto de perda no descongelamento:** não há salto nas épocas 6 e 11 que indique otimizador
   reconstruído, e o otimizador é construído uma única vez (`laco_classificacao.py`, antes da
   primeira época). Os picos de perda de validação nas épocas 9 e 12 são transitórios, com a AUC
   estável, e acompanham a ordem de lotes que binária e ternária compartilham (correlação das
   variações época a época 0,85 a partir da época 11; contra o subtipo, −0,08).
6. **Sobreajuste no subtipo:** a parada não deixou passar nada: a melhor AUC (época 36) coincide
   com a menor perda de validação. Depois dela a perda de validação sobe com a AUC estável, o que
   é excesso de confiança e não perda de discriminação.
7. Nenhum número de teste foi produzido.

## Desvios em relação ao plano

**1. Árvore suja nas três execuções (D-13).** O único arquivo sujo era
`03-escrita/artigo-cbis2026-projeto/artigo-cbis2026-projeto-avc-revisado.docx`, e o
`rodada_trilha_a.sh` não passava `--exigir-arvore-limpa`. Os artefatos carregam o aviso da D-13.
Aceito pela pesquisadora; a prevenção para a leitura do teste está na pendência abaixo.

**2. Dois commits na mesma rodada.** O `5f8e14d` (22:57, durante a binária) só alterou o
`.planning/STATE.md`. Nada em `04-experimentos/`, `02-dados/`, `pyproject.toml` ou `uv.lock`
mudou entre os dois commits nem até o fechamento deste plano.

## Pendências abertas pela conferência

- `.planning/todos/pending/2026-11-30-calibra-o-da-trilha-a-declara-split-precis-o-e-acur-cias.md`:
  o `calibracao_limiar.json` passa a declarar o split, a precisão (AMP/device) e as duas
  acurácias. Vale para execuções futuras; os artefatos desta rodada não são reescritos.
- `.planning/todos/pending/2026-11-30-avalia-o-no-teste-congelado-exige-rvore-limpa-e-precis-o-da.md`:
  revisar o 06-04 (e o 05-01, só na parte da árvore limpa) antes de ler o teste. O limiar da
  binária está num platô de Youden e muda de 0,14 para 0,17 em FP32, então a avaliação precisa
  usar a mesma precisão da calibração.

## Verificação

- `uv run pytest`: 468 passaram, 14 pulados, 0 falhas (5 min, 2026-11-30).
- Nenhum checkpoint entrou no git (`*.pth` no `.gitignore`).
- Nenhuma métrica de teste neste SUMMARY: o teste continua congelado.

Os requisitos CLS-01 a CLS-03 ficam marcados no fechamento da fase, porque a CLS-01 também
depende do 06-04.

Próximo: 06-04, que espera o 05-02 (bootstrap) e a revisão do PLAN pedida na pendência acima.

## Self-Check: PASSED
