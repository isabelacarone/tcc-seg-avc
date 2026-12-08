# Requirements: Pipeline AVC-TC (Brain Stroke CT Dataset v3)

**Defined:** 2026-11-10
**Core Value:** Resultados de segmentação de hemorragia (Dice, HD95, ASSD, ICs por bootstrap) produzidos por um pipeline reprodutível com teste estritamente congelado

## v1 Requirements

### Pré-processamento e Dados (PREP)

- [x] **PREP-01**: Pipeline lê DICOMs da base e converte valores para Unidades Hounsfield via RescaleSlope/RescaleIntercept
- [x] **PREP-02**: Pipeline aplica as janelas operacionais do protocolo (parênquima WL 40/WW 80 e ampla WL 80/WW 200) gerando entradas normalizadas para os modelos
- [x] **PREP-03**: Base é deduplicada por hash de PixelData antes de qualquer split, com lista de exclusão versionada no repositório
- [x] **PREP-04**: Máscaras de treino de Ischemia/Bleeding são derivadas de OVERLAY−PNG, com tratamento dos overlays de cor atípica e resize consistente aplicado a imagem E máscara quando ≠ 512×512
- [x] **PREP-05**: Splits estratificados 70/15/15 (semente 42) materializados em CSVs versionados, gerados uma única vez
- [x] **PREP-06**: Código de treino aceita apenas os splits de treino/validação; o teste congelado só é lido pelo script de avaliação final

### Trilha B — Segmentação de Hemorragia (SEG)

- [x] **SEG-01**: U-Net de referência treina na tarefa de segmentação de hemorragia usando a PerdaCombinada (CE ponderada + Dice suavizado) já implementada
- [x] **SEG-02**: Loop de treino registra curvas de perda/métricas, salva checkpoints em pasta fora do sync do OneDrive e aplica critério de parada definido no plano
- [x] **SEG-03**: nnU-Net 2D treina via framework oficial (nnunetv2) com a base convertida para o formato nnU-Net, respeitando exatamente os mesmos splits versionados
- [x] **SEG-04a**: Inferência determinística gera máscaras preditas para o conjunto de **validação** (e para o de treino), prontas para o módulo de avaliação
- [x] **SEG-04b**: A mesma inferência gera as máscaras preditas do **teste congelado**, pelo ponto de entrada separado `avaliacao/` (D-22) — a Phase 3 não poderia produzi-las sem furar o congelamento da partição de `6c8aa4b`

> **Sobre a divisão de SEG-04.** O requisito original pedia máscaras "para os conjuntos de
> validação e teste" numa linha só. A Phase 3 entregou a metade da validação e, por D-22,
> não podia entregar a outra. Marcar a linha inteira como completa com uma nota explicativa
> — como esteve até 2026-11-14 — fazia a metade não construída desaparecer da
> rastreabilidade: a Phase 5 lista apenas AVAL-01..AVAL-05, então ninguém era dono das
> máscaras do teste. A divisão dá dono a cada metade. O frontmatter dos planos `03-01` a
> `03-07` cita `SEG-04`, que corresponde a **SEG-04a**.

### Trilha A — Classificação (CLS)

- [x] **CLS-01**: ResNet-50 ajustada (fine-tuning) realiza detecção binária AVC vs. normal
- [x] **CLS-02**: ResNet-50 realiza classificação ternária (normal / isquemia / hemorragia)
- [x] **CLS-03**: ResNet-50 realiza classificação de subtipos conforme o protocolo
- [x] **CLS-04**: Classificadores são avaliados com métricas apropriadas (sensibilidade, especificidade, AUC) e ICs por bootstrap no teste congelado

### Análises Exploratórias (EXP)

- [x] **EXP-01**: Análise exploratória de isquemia executada e documentada conforme o protocolo
- [x] **EXP-02**: Análise de posição da lesão executada e documentada

### Avaliação de Segmentação (AVAL)

- [x] **AVAL-01**: Dice médio por imagem positiva calculado para cada modelo de segmentação
- [x] **AVAL-02**: Falsos positivos em imagens negativas e erro de área reportados
- [x] **AVAL-03**: HD95 e distância média simétrica de contorno (ASSD) calculadas sobre as máscaras preditas
- [x] **AVAL-04**: Intervalos de confiança por bootstrap para todas as métricas principais
- [x] **AVAL-05**: Relatório consolidado de resultados declara explicitamente a limitação de ausência de IDs de pacientes nos metadados DICOM; no protocolo v2 (Phase 06.1) as imagens são agrupadas por pseudo-paciente (assinatura de aquisição + r >= τ = 0,90) e o relatório declara o vazamento residual abaixo de τ

### Reprodutibilidade (REPRO)

- [x] **REPRO-01**: Dependências pinadas com versões exatas e ambiente virtual documentado. O contrato efetivo é `pyproject.toml` + `uv.lock` (reproduzido por `uv sync --frozen`); o `requirements.txt` existe como exportação do lock, para leitores sem `uv`
- [x] **REPRO-02**: Manifesto de integridade da base (tamanhos/hashes) commitado no repositório
- [x] **REPRO-03**: Sementes fixas e configuração de cada experimento registradas (aderência ao checklist CLAIM 2024)

## v2 Requirements

(Nenhum — escopo fechado pelo protocolo do artigo; extensões entram só por revisão do protocolo.)

## Out of Scope

| Feature | Reason |
|---------|--------|
| Split por paciente | DICOMs anonimizados sem PatientID/StudyInstanceUID; declarado como limitação |
| Segmentação de isquemia como eixo principal | Protocolo define Ischemia apenas nas exploratórias |
| Base INSTANCE2022 | Diretório vazio sem decisão registrada; fora até o protocolo pedir |
| Submissão ao CBIS | Template usado só como formato; artigo de resultados em 2027/1 |
| Modelos 3D / volumes | Base é de cortes axiais isolados; unidade de análise é a imagem |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| REPRO-01 | Phase 1 | Complete |
| REPRO-02 | Phase 1 | Complete |
| REPRO-03 | Phase 1| Complete · v2: Phase 06.1, configuracao_efetiva.yaml v2 e sha256 (06.1-15) |
| PREP-01 | Phase 2 | Complete (02-02) |
| PREP-02 | Phase 2 | Complete (02-02) |
| PREP-03 | Phase 2| Complete (02-04) · v2: Phase 06.1, exclusões v2 em 02-dados/splits/v2/ (06.1-08) |
| PREP-04 | Phase 2 | Complete (02-03) |
| PREP-05 | Phase 2| Complete (02-06: particao congelada em 6c8aa4b) · v2: Phase 06.1, split v2 por pseudo-paciente congelado em dea9620 (06.1-11) |
| PREP-06 | Phase 2| Complete (02-04: guarda declarativa; 02-06: carregador recusa o teste + teste AST) · v2: Phase 06.1, registro global de leituras e guarda D-92 (06.1-02/04) |
| SEG-01 | Phase 3| Complete (03-03: dataset + amostrador balanceado; 03-04: U-Net de 5 níveis com 20,61 M parâmetros; 03-05: o laço treina com a `PerdaCombinada` — CE ponderada + Dice suavizado) · v2: Phase 06.1, U-Net retreinada no v2 (06.1-14/15) |
| SEG-02 | Phase 3| Complete (03-05: `metricas.csv` + `metricas.jsonl` por época, `melhor.pth`/`ultimo.pth` gravados em `<raiz_saida>` fora do sync do OneDrive por D-12, parada antecipada por paciência sobre o Dice de validação por D-38) · v2: Phase 06.1, curvas e checkpoints v2 conferidos (06.1-15) |
| SEG-04a | Phase 3| Complete (03-06: 997 máscaras `uint8` de validação + mapas de probabilidade `float32` só na validação; limiar vindo do checkpoint, sem `--limiar` na CLI) · v2: Phase 06.1, validação v2 (06.1-14) |
| SEG-04b | Phase 5| Complete (05-01: 994 máscaras `uint8` do teste congelado para U-Net e nnU-Net, lidas uma vez por modelo por `avaliacao/`, sem probabilidade; pareamento (grupo, id) provado) · v2: Phase 06.1, teste v2 lido uma vez (06.1-16) |
| SEG-03 | Phase 4| Complete (2026-11-19: rodada pós-CR-01, 250 épocas, 997 predições pareadas com a U-Net; UAT 3/3) · v2: Phase 06.1, nnU-Net Dataset502 (06.1-14/15) |
| AVAL-01 | Phase 5| Complete (05-03: Dice médio por imagem nas 162 `Bleeding` do teste, U-Net 0,8313 e nnU-Net 0,8303, com IC por bootstrap; `resultados.json`) · v2: Phase 06.1, resultados-v2/ (06.1-16/17) |
| AVAL-02 | Phase 5| Complete (05-03: taxa de FP nas 664 `Normal`, linha descritiva `Ischemia` (D-68), erro de área com sinal e absoluto, com ICs) · v2: Phase 06.1, resultados-v2/ (06.1-16/17) |
| AVAL-03 | Phase 5| Complete · v2: Phase 06.1, resultados-v2/ (06.1-16/17) |
| AVAL-04 | Phase 5| Complete · v2: Phase 06.1, IC por imagem e por pseudo-paciente (06.1-03/13/16) |
| AVAL-05 | Phase 5| Complete (05-03: `RELATORIO-SEGMENTACAO.md` declara a ausência de PatientID e o efeito na largura do IC; conferido pela pesquisadora em 2026-12-01) · v2: Phase 06.1, RELATORIO-SEGMENTACAO v2 e REVISAO-PROTOCOLO-V2 (06.1-17) |
| CLS-01 | Phase 6| Complete · v2: Phase 06.1, classificacao-v2/ (06.1-16) |
| CLS-02 | Phase 6| Complete (06-03/06-04) · v2: Phase 06.1, classificacao-v2/ternaria-teste (06.1-16) |
| CLS-03 | Phase 6| Complete (06-03/06-04) · v2: Phase 06.1, classificacao-v2/subtipo-teste (06.1-16) |
| CLS-04 | Phase 6| Complete · v2: Phase 06.1, classificacao-v2/ com IC por pseudo-paciente (06.1-16) |
| EXP-01 | Phase 7 | Complete |
| EXP-02 | Phase 7 | Complete |

**Coverage:**

- v1 requirements: 25 total (SEG-04 dividido em SEG-04a/SEG-04b em 2026-11-14)
- Mapped to phases: 25
- Unmapped: 0 ✓

---
*Requirements defined: 2026-11-10*
*Last updated: 2026-12-08 — Phase 06.1 fechada pela via B: requisitos re-satisfeitos no split v2 por pseudo-paciente*
