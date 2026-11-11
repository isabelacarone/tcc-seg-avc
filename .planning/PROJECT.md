# Pipeline AVC-TC (Brain Stroke CT Dataset v3)

## What This Is

Pipeline computacional completo e reprodutível do protocolo experimental do TCC: segmentação de hemorragias (Trilha B, eixo principal) e classificação de AVC (Trilha A, secundária) em tomografias de crânio do Brain Stroke CT Dataset v3. O código serve ao artigo científico — os números produzidos aqui alimentam o artigo de resultados previsto para 2027/1.

## Core Value

Resultados de segmentação de hemorragia (Dice, HD95, ASSD, ICs por bootstrap) produzidos por um pipeline reprodutível com teste estritamente congelado — se tudo o mais falhar, a Trilha B com U-Net de referência precisa gerar métricas defensáveis.

## Requirements

### Validated

- ✓ Auditoria completa da base (metadados, duplicatas por hash de PixelData, labels, máscaras) — `auditar_base.py`, resultados commitados
- ✓ Derivação de máscaras OVERLAY−PNG validada contra MASKS do External_Test (Dice mediano 1,0) — `validar_mascaras.py`
- ✓ Paridade byte a byte da base local com a v3 do Kaggle — `comparar_kaggle.py` (2026-11-06)
- ✓ Perda combinada (CE ponderada + Dice suavizado) implementada — `04-experimentos/treinamento/perdas.py`

### Active

- [ ] Pré-processamento: DICOM → HU (RescaleSlope/Intercept) → janelas operacionais (parênquima 40/80 e ampla 80/200)
- [ ] Deduplicação por hash de PixelData antes do split, com lista de exclusão versionada (trata CONCERNS.md)
- [ ] Manifesto de splits fixos estratificados 70/15/15 (semente 42) em CSVs versionados; teste congelado
- [ ] Trilha B: treino e avaliação de segmentação de hemorragia com U-Net de referência
- [ ] Trilha B: treino e avaliação com nnU-Net 2D (framework oficial nnunetv2)
- [ ] Trilha A: ResNet-50 ajustada para detecção binária, classificação ternária e subtipos
- [ ] Análises exploratórias: isquemia e posição da lesão
- [ ] Avaliação rigorosa: Dice médio por imagem positiva, FP em imagens negativas, erro de área, HD95, distância média simétrica de contorno, ICs por bootstrap
- [ ] Reprodutibilidade: dependências pinadas (requirements.txt/venv), sementes fixas, manifesto de integridade da base

### Out of Scope

- Split por paciente — impossível: DICOMs anonimizados sem PatientID/StudyInstanceUID; declarado como limitação em todo relatório
- Segmentação de isquemia como eixo principal — Ischemia entra só nas análises exploratórias, conforme protocolo
- Uso da base INSTANCE2022 — diretório existe vazio; sem decisão registrada, fica fora até o protocolo pedir
- Submissão do artigo ao CBIS — template usado só como formato; artigo de resultados fica para 2027/1
- Modelos 3D / volumes completos — a base é de cortes axiais isolados; unidade de análise é a imagem

## Context

- Repositório de pesquisa (TCC), não aplicação: pastas numeradas por estágio (referências → dados → escrita → experimentos → correções), scripts Python autônomos com caminhos via `sys.argv`, resultados em arquivos de texto commitados.
- Codebase mapeado em `.planning/codebase/` (ARCHITECTURE, STACK, CONCERNS etc.).
- Base em `02-dados/dataset/` (gitignored): grupos Normal/Ischemia/Bleeding/External_Test com DICOM/PNG e OVERLAY quando há lesão; MASKS só no External_Test.
- Riscos metodológicos já levantados (CONCERNS.md): 20 grupos de duplicatas exatas (40 imagens); ~3/200 overlays com assinatura de cor atípica; imagens ≠ 512×512 (13 valores distintos de Rows) exigem resize consistente em imagem E máscara; qualquer uso do teste em escolha de limiar/hiperparâmetro invalida o protocolo.
- Projeto movido para `C:\tcc` em 2026-11-11, fora de qualquer pasta sincronizada (antes vivia em `OneDrive\Desktop\tcc`). Consequência a não esquecer: o backup off-machine passa a ser **exclusivamente** o remoto git (`github.com/isabelacarone/tcc-seg-avc`), onde os `.docx` do artigo também estão versionados — commitar e enviar com regularidade é a única proteção contra perda de máquina.
- Raízes externas ao repositório, por tamanho: `C:\tcc-venv` (ambiente uv, ~3,4 GB) e `C:\tcc-runs` (saídas e checkpoints). A guarda `01-ambiente/guarda_ambiente.sh` continua válida e segue recusando raiz de saída dentro de pasta sincronizada.
- Hardware de treino verificado: **RTX 2060, 6 GB de VRAM** (driver 610.88, Turing sm_75) — restrição dura para as Phases 3 e 4.

## Constraints

- **Hardware**: Treino em GPU local (NVIDIA) — pipeline deve rodar fim a fim na máquina da usuária; smoke tests em CPU permitidos
- **Protocolo científico**: Teste congelado desde o split; semente 42; métricas e janelas fixadas pelo protocolo do artigo — não são escolhas de implementação
- **Reprodutibilidade**: CLAIM 2024 pede versões declaradas — dependências pinadas obrigatórias antes dos resultados finais
- **Dados**: Base gitignored pelo tamanho; integridade garantida por manifesto de hashes versionado
- **Timeline**: Execução dos experimentos e artigo de resultados em 2027/1 — o pipeline precisa estar pronto e validado antes

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| nnU-Net via framework oficial (nnunetv2) | Padrão da literatura, auto-configuração, resultados comparáveis e citáveis | — Pending |
| Treino em GPU local | Usuária tem/terá GPU NVIDIA local; evita dependência de nuvem | — Pending |
| Deduplicação por hash antes do split | Duplicata dividida entre treino e teste é vazamento direto (CONCERNS.md) | — Pending |
| Splits materializados em CSVs versionados | Teste congelado auditável; código de treino aceita só treino/validação | — Pending |
| Máscaras de treino derivadas de OVERLAY−PNG | Ischemia/Bleeding não têm MASKS; derivação validada com Dice mediano 1,0 no External_Test | ✓ Good |
| Unidade de análise = imagem axial | Sem PatientID nos metadados; declarado como limitação | ✓ Good |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd:complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-11-10 after initialization*
