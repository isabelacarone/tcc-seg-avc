# Roadmap: Pipeline AVC-TC (Brain Stroke CT Dataset v3)

## Overview

Do repositório auditado até os resultados do artigo: primeiro a fundação reprodutível (ambiente pinado, manifesto, infra de experimentos), depois o pré-processamento com splits congelados — o ponto de não retorno do protocolo —, então as duas trilhas de modelagem (segmentação U-Net/nnU-Net como eixo principal, classificação ResNet-50 como secundária), a avaliação rigorosa com bootstrap e, por fim, as análises exploratórias que fecham o protocolo.

## Phases

**Phase Numbering:**

- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

- [x] **Phase 1: Fundação e Reprodutibilidade** - Ambiente pinado, manifesto de integridade e infra de experimentos (seeds, configs, checkpoints fora do sync) (completed 2026-11-11)
- [x] **Phase 2: Pré-processamento e Splits Congelados** - DICOM→HU, janelas, dedup por hash, máscaras derivadas e CSVs de split versionados com teste congelado (completed 2026-11-12)
- [x] **Phase 3: Trilha B — U-Net de Referência** - Dataset/dataloader, treino com PerdaCombinada e inferência determinística (completed 2026-11-13)
- [x] **Phase 4: Trilha B — nnU-Net 2D** - Conversão para o formato nnU-Net (nnunetv2) com os mesmos splits, treino e inferência (9/9 planos; concluída em 2026-11-19, com UAT 3/3 e arquivamento em D:)
 (completed 2026-11-19)

- [x] **Phase 5: Avaliação de Segmentação** - Dice, FP em negativas, erro de área, HD95, ASSD, ICs por bootstrap e relatório com limitações (completed 2026-12-01)
- [x] **Phase 6: Trilha A — Classificação ResNet-50** - Detecção binária, ternária e subtipos, com avaliação e ICs (completed 2026-12-01)
- [x] **Phase 06.1: Protocolo v2 — split agrupado por pseudo-paciente** (INSERTED) - Gate D-71 aprovado (caminho B), split v2 congelado em dea9620, 5 modelos retreinados, teste v2 lido uma vez e tabelas v2 das duas trilhas (completed 2026-12-08)
- [ ] **Phase 7: Análises Exploratórias** - Isquemia e posição da lesão, documentadas conforme o protocolo

## Phase Details

### Phase 1: Fundação e Reprodutibilidade

**Goal**: Qualquer experimento futuro roda em ambiente pinado, com sementes e configuração registradas, e a integridade da base é auditável por manifesto commitado
**Depends on**: Nothing (first phase)
**Requirements**: [REPRO-01, REPRO-02, REPRO-03]
**Success Criteria** (what must be TRUE):

  1. `pyproject.toml` + `uv.lock` commitados fixam Python 3.12 e versões exatas das dependências; `uv sync` reproduz o ambiente
  2. Manifesto CSV de tamanhos/SHA-256 da base está commitado e um script o verifica contra `02-dados/dataset/`
  3. Módulo de experimento fixa sementes (random/numpy/torch) e grava, por execução, a configuração efetiva, o commit git, as versões de ambiente e as métricas
  4. Checkpoints e saídas pesadas vão para pasta gitignored fora do sync do OneDrive

**Plans**: 2 plans

Plans:

- [x] 01-01-PLAN.md — Ambiente pinado com uv (pyproject/uv.lock/requirements.txt), raízes fora do OneDrive, pytest e manifesto de integridade da base
- [x] 01-02-PLAN.md — Infra de experimentos: sementes, configuração YAML, proveniência por execução e registro de métricas

### Phase 2: Pré-processamento e Splits Congelados

**Goal**: A base está deduplicada, convertida para HU com as janelas do protocolo, com máscaras de treino derivadas e splits 70/15/15 (semente 42) materializados em CSVs versionados — o teste fica congelado daqui em diante
**Depends on**: Phase 1
**Requirements**: [PREP-01, PREP-02, PREP-03, PREP-04, PREP-05, PREP-06]
**Success Criteria** (what must be TRUE):

  1. Pipeline converte qualquer DICOM da base para HU via RescaleSlope/Intercept e aplica as janelas 40/80 e 80/200
  2. Lista de exclusão de duplicatas (hash de PixelData) está versionada e aplicada antes do split
  3. Máscaras OVERLAY−PNG são geradas para Ischemia/Bleeding, com overlays atípicos tratados e resize consistente imagem+máscara quando ≠ 512×512
  4. CSVs de split treino/val/teste estratificados (semente 42) estão commitados e um script valida estratificação e ausência de duplicatas entre splits
  5. Código de carga de dados de treino recusa o split de teste por construção

**Plans**: 6 plans

> Repartido de 3 para 6 no planejamento (2026-11-12). A pesquisa achou um bloqueador que os 3
> planos originais pressupunham resolvido — a base é 100% comprimida e 15 DICOMs não
> decodificam sem plugins novos (D-29) — e a materialização do cache HU, decidida com números
> medidos, é trabalho próprio que não cabia dentro de "conversão e janelamento".

Plans:

- [x] 02-01: Plugins de decodificação, infraestrutura de teste e aferição inicial (PREP-01)
- [x] 02-02: Conversão DICOM→HU com clamp e janelamento operacional (PREP-01, PREP-02)
- [x] 02-03: Geometria isotrópica e derivação das máscaras OVERLAY−PNG (PREP-04)
- [x] 02-04: Configuração de pré-processamento e deduplicação por hash (PREP-03, PREP-06)
- [x] 02-05: Materialização do cache HU e aferição de 100% da base (PREP-01, PREP-02)
- [x] 02-06: Geração dos CSVs de split e guarda do teste congelado (PREP-05, PREP-06)

### Phase 3: Trilha B — U-Net de Referência

**Goal**: U-Net de referência treina em GPU local com a PerdaCombinada e produz máscaras preditas determinísticas para validação
**Depends on**: Phase 2
**Requirements**: [SEG-01, SEG-02, SEG-04]
**Success Criteria** (what must be TRUE):

  1. Treino da U-Net roda fim a fim em GPU local consumindo apenas os splits de treino/validação
  2. Curvas de perda/métricas são registradas e checkpoints salvos em pasta fora do sync, com critério de parada aplicado
  3. Script de inferência gera máscaras preditas reprodutíveis (mesma entrada → mesma saída) para um split dado
  4. Smoke test em CPU (subset pequeno) passa, provando que o pipeline não depende de ambiente específico

**Plans**: 7 plans

Plans:

- [x] 03-01-PLAN.md — Wave 0 de teste: marcadores smoke/gpu/cache e fixture `cache_sintetico`
- [x] 03-02-PLAN.md — Correção do YAML citável (D-32, D-47) e schema tipado dos blocos novos
- [x] 03-03-PLAN.md — Dataset sobre o cache, amostrador 1:1 por época e augmentação do par
- [x] 03-04-PLAN.md — U-Net de referência e módulo de métricas compartilhado com a Phase 5
- [x] 03-05-PLAN.md — Laço de treino com AMP, curvas, parada antecipada, checkpoints e calibração
- [x] 03-06-PLAN.md — Inferência determinística e prova byte a byte por subprocesso
- [x] 03-07-PLAN.md — Smoke test de CPU fim a fim, execução real na GPU e rastreabilidade

### Phase 4: Trilha B — nnU-Net 2D

**Goal**: nnU-Net 2D (nnunetv2 oficial) treina sobre exatamente os mesmos splits versionados e produz predições comparáveis às da U-Net
**Depends on**: Phase 2
**Requirements**: [SEG-03]
**Success Criteria** (what must be TRUE):

  1. Base convertida para o formato nnU-Net com script versionado e auditável
  2. Splits do nnU-Net correspondem 1:1 aos CSVs versionados (sem re-split interno)
  3. Treino nnunetv2 completa em GPU local e as predições de validação são exportadas no mesmo formato usado pela avaliação

**Plans**: 9 plans (3 originais + 6 de fechamento da lacuna CR-01)

Plans:
**Wave 1**

- [x] 04-01-PLAN.md — Ambiente nnU-Net, conversor idempotente para NIfTI 2D e imposição dos splits congelados (wave 1)
- [x] 04-04-PLAN.md — [lacuna] Label zero para não-Bleeding (CR-01), --forcar com limpeza (WR-02), splits amarrados à conversão (WR-01) e teste de artefato do CR-01 (wave 1)
- [x] 04-05-PLAN.md — [lacuna] Exportador endurecido: época de todos os logs, split/completude, checkpoint verificado, torch da rodada, coerência máscara/probabilidade (wave 1)
- [x] 04-06-PLAN.md — [lacuna] Lançador e agendamento one-shot da rodada noturna (janela 18:30–08:00) com parada às 08:00 (wave 1)

**Wave 2** *(blocked on Wave 1 completion)*

- [x] 04-02-PLAN.md — Conversão da base real, planejamento sob 5,5 GB, artefatos citáveis e medição de 1 época (wave 2)
- [x] 04-07-PLAN.md — [lacuna] Quarentena da rodada contaminada, reconversão, replanejamento com equivalência provada e proveniência/D-58 corrigidas (wave 2)

**Wave 3** *(blocked on Wave 2 completion)*

- [x] 04-03-PLAN.md — Exportador para o contrato da Phase 5, rodada de 250 épocas e prova por artefato (wave 3)
- [x] 04-08-PLAN.md — [lacuna] Pré-voo, aprovação da noite de GPU e agendamento (wave 3)

**Wave 4** *(blocked on Wave 3 completion)*

- [x] 04-09-PLAN.md — [lacuna] Desfecho da noite/retomada, reexportação das 997, testes estritos, arquivamento em D: e conferência humana (wave 4)

### Phase 5: Avaliação de Segmentação

**Goal**: Métricas do protocolo calculadas sobre o teste congelado para U-Net e nnU-Net, com ICs por bootstrap e relatório que declara as limitações
**Depends on**: Phase 3, Phase 4
**Requirements**: [SEG-04b, AVAL-01, AVAL-02, AVAL-03, AVAL-04, AVAL-05]
**Success Criteria** (what must be TRUE):

  1. Módulo de métricas calcula Dice por imagem positiva, FP em negativas, erro de área, HD95 e ASSD sobre pares máscara real/predita
  2. ICs por bootstrap são gerados para todas as métricas principais
  3. Avaliação no teste congelado roda uma única vez por modelo, via script dedicado, e os resultados ficam registrados em arquivo versionado
  4. Relatório consolidado compara U-Net vs. nnU-Net e declara explicitamente a ausência de IDs de pacientes

**Plans**: 3 plans

Plans:

- [x] 05-01-PLAN.md — Inferência no teste congelado pelo ponto de entrada `avaliacao/` (SEG-04b), com execução única garantida por artefato
- [x] 05-02-PLAN.md — HD95, ASSD e bootstrap (AVAL-03, AVAL-04): módulos puros provados contra casos analíticos
- [x] 05-03-PLAN.md — Avaliação dos dois modelos e relatório consolidado (AVAL-01, AVAL-02, AVAL-05)

### Phase 6: Trilha A — Classificação ResNet-50

**Goal**: ResNet-50 ajustada cobre detecção binária, classificação ternária e subtipos, avaliada com ICs no teste congelado
**Depends on**: Phase 2
**Requirements**: [CLS-01, CLS-02, CLS-03, CLS-04]
**Success Criteria** (what must be TRUE):

  1. ResNet-50 com fine-tuning treina para a tarefa binária (AVC vs. normal) usando os mesmos splits versionados
  2. Variantes ternária e de subtipos treinam reutilizando a mesma infra de treino
  3. Sensibilidade, especificidade e AUC com ICs por bootstrap são reportadas no teste congelado para as três tarefas

**Plans**: 4 plans

Plans:

- [x] 06-01: Fundações — terceira janela no YAML tipado, PENDENTE-06A e VRAM medida
- [x] 06-02: Infra de classificação — modelo, rótulos por tarefa, métricas e laço irmão
- [x] 06-03: Três configurações versionadas e os três treinos (binária, ternária, subtipo)
- [x] 06-04: Avaliação das três tarefas com ICs no teste congelado e externo da binária

### Phase 06.1: Protocolo v2 — split agrupado por pseudo-paciente (INSERTED)

**Goal:** Medir e fechar o vazamento entre pacientes: calibrar pseudo-pacientes só em treino/val e decidir o gate D-71. Se passar, split v2 agrupado, 5 modelos retreinados com os mesmos hiperparâmetros, teste v2 lido uma vez e tabelas v2 das duas trilhas; se falhar, caminho A documentado.
**Requirements**: re-satisfaz no split v2: PREP-03, PREP-05, PREP-06, SEG-01, SEG-02, SEG-03, SEG-04a, SEG-04b, AVAL-01, AVAL-02, AVAL-03, AVAL-04, AVAL-05, CLS-01, CLS-02, CLS-03, CLS-04, REPRO-03
**Depends on:** Phase 6
**Success Criteria** (what must be TRUE):

  1. Gate D-71 decidido pela auditoria às cegas registrada (planilha, τ pela regra D-83) antes de qualquer uso de τ
  2. Split v2 em `02-dados/splits/v2/` passa o aceite D-75 (zero gêmeos r ≥ τ entre treino e val/teste) e o v1 fica intacto (hash conferido)
  3. Os 5 modelos retreinados com `*-v2.yaml` que só diferem no split; teste v2 lido uma vez sob o registro global (D-80)
  4. Tabelas v2 das duas trilhas (IC por imagem e por grupo); v1 como secundário, com a sensibilidade e o diagnóstico da Trilha B (D-86)

**Plans:** 17/18 plans executed (06.1-10 não aplicável — caminho B)

Plans:
**Wave 1**

- [x] 06.1-01-PLAN.md — Pseudo-pacientes: assinatura DICOM, representação 64x64, arestas e componentes; assinaturas.csv e arestas.csv (D-84)
- [x] 06.1-02-PLAN.md — Registro global de leituras (D-80/D-91), guarda de split do checkpoint (D-92) e semeadura retroativa do v1
- [x] 06.1-03-PLAN.md — grupos= no único bootstrap.py, estratificado pela classe do grupo (D-79)

**Wave 2**

- [x] 06.1-04-PLAN.md — Registro e guarda D-92 nas quatro CLIs de leitura do teste; --config obrigatório
- [x] 06.1-05-PLAN.md — Auditoria às cegas: regras D-71/D-83/D-89 em código, 60 pares e commit de pré-registro

**Wave 3**

- [x] 06.1-06-PLAN.md — Julgamento dos 60 pares, calibração de τ e aprovação do gate (decide o ramo)

**Wave 4**

- [x] 06.1-07-PLAN.md — Diagnóstico do vazamento na Trilha B v1, sem modelo (D-86)
- [x] 06.1-08-PLAN.md — Externo contra o pool inteiro; exclusões paciente_externo (D-85) ou relatório a r fixo (D-90)
- [x] 06.1-09-PLAN.md — [ramo B] Gerador do split v2 por grupos e validador de aceite D-75

**Wave 5**

- [x] 06.1-10-PLAN.md — NÃO APLICÁVEL (caminho B; o gate D-71 passou no 06.1-06) — [ramo A] Fechamento pelo caminho A: relatório de sensibilidade e documentos
- [x] 06.1-11-PLAN.md — [ramo B] Gerar, validar, aprovar e congelar o split v2

**Wave 6**

- [x] 06.1-12-PLAN.md — [ramo B] Quatro YAMLs *-v2 com teste das três chaves (D-77/D-87)
- [x] 06.1-13-PLAN.md — [ramo B] IC por pseudo-paciente em avaliar.py e avaliar_classificacao.py
- [x] 06.1-18-PLAN.md — [ramo B] nnU-Net parametrizado para o Dataset502 (splits.py, caminhos.py, lançador, agendador) e --config obrigatório no exportar_predicoes.py (D-92)

**Wave 7**

- [x] 06.1-14-PLAN.md — [ramo B] Dataset502 convertido e replanejado; lançadores e agendamento das noites de GPU

**Wave 8**

- [x] 06.1-15-PLAN.md — [ramo B] Noites de GPU (U-Net + 3 ResNets; nnU-Net 502) e conferência dos 5 retreinos

**Wave 9**

- [x] 06.1-16-PLAN.md — [ramo B] Leitura única do teste v2 sob o registro e tabelas v2 das duas trilhas

**Wave 10**

- [x] 06.1-17-PLAN.md — [ramo B] Relatório v2, revisão do protocolo com v1 secundário (D-78), fechamento e arquivamento

### Phase 7: Análises Exploratórias

**Goal**: Análises exploratórias de isquemia e posição da lesão executadas e documentadas, fechando o protocolo
**Depends on**: Phase 5, Phase 6, Phase 06.1
**Requirements**: [EXP-01, EXP-02]
**Nota (06.1-17):** EXP-01 e EXP-02 usam o split v2 e as predições do teste v2 gravadas no 06.1-16, sem nova inferência; a releitura da referência do teste só acontece pela etapa `exploratoria` do registro, uma por checkpoint (07-04).
**Success Criteria** (what must be TRUE):

  1. Análise exploratória de isquemia executada e documentada em arquivo versionado
  2. Análise de posição da lesão executada e documentada em arquivo versionado
  3. Resultados exploratórios integrados ao relatório consolidado com rótulo explícito de "exploratório"

**Plans**: 5 plans

Plans:

**Wave 1**

- [x] 07-01-PLAN.md — Pré-registro da definição de posição e das tabelas (commit próprio, aprovado), funções puras de posição e leitura guardada de treino+validação v2 (D-96, D-97)

**Wave 2** *(blocked on Wave 1 completion)*

- [ ] 07-02-PLAN.md — Parte descritiva de posição e isquemia em treino+validação v2 (tabelas, mapas, ANALISE-POSICAO.md e ANALISE-ISQUEMIA.md)

**Wave 3** *(blocked on Wave 2 completion)*

- [ ] 07-03-PLAN.md — CLI de desempenho por estrato sobre as predições gravadas, com etapa `exploratoria` no registro de leituras (código e testes sintéticos)

**Wave 4** *(blocked on Wave 3 completion)*

- [ ] 07-04-PLAN.md — Leituras exploratórias do teste v2 autorizadas (depende do 06.1-16 e do 06.1-17, com a 06.1 já mergeada) e tabelas de desempenho por posição e tamanho

**Wave 5** *(blocked on Wave 4 completion)*

- [ ] 07-05-PLAN.md — Documentos completos e integração ao relatório consolidado com rótulo EXPLORATÓRIO (depende do 06.1-17)

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4 → 5 → 6 → 06.1 → 7 (4 e 6 podem rodar em paralelo a 3/5 após a Phase 2)

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Fundação e Reprodutibilidade | 2/2 | Complete   | 2026-11-11 |
| 2. Pré-processamento e Splits Congelados | 6/6 | Complete   | 2026-11-12 |
| 3. Trilha B — U-Net de Referência | 7/7 | Complete   | 2026-11-13 |
| 4. Trilha B — nnU-Net 2D | 9/9 | Complete    | 2026-11-19 |
| 5. Avaliação de Segmentação | 3/3 | Complete | 2026-12-01 |
| 6. Trilha A — Classificação ResNet-50 | 4/4 | Complete   | 2026-12-01 |
| 06.1. Protocolo v2 — split agrupado por pseudo-paciente | 17/18 (06.1-10 não aplicável) | Complete | 2026-12-08 |
| 7. Análises Exploratórias | 1/5 | In Progress|  |
