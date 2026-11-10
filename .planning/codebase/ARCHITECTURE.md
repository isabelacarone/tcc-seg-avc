# Architecture

**Analysis Date:** 2026-11-10

## Pattern Overview

**Overall:** Repositório de pesquisa (TCC) — escrita científica + dados + scripts de experimento independentes. Não é uma aplicação; não há entry point único.

**Key Characteristics:**
- Pastas numeradas por estágio do trabalho (referências → dados → escrita → experimentos → correções)
- Scripts Python autônomos, executados manualmente com caminhos via `sys.argv`
- Saída dos experimentos registrada em arquivos de texto commitados (ex.: `resultado_auditoria.txt`)
- Documentos Word são os artefatos principais da escrita; o código serve ao protocolo experimental

## Layers

**Escrita (03-escrita/, 05-correcao-orientador/, 00-referencias/):**
- Purpose: artigo CBIS2026, proposta, template e rodadas de revisão do orientador
- Contains: `.docx`
- Depends on: resultados dos experimentos (números citados no artigo)

**Dados (02-dados/):**
- Purpose: base bruta local (gitignored)
- Contains: DICOM/PNG/OVERLAY/MASKS do Brain Stroke CT Dataset v3; `INSTANCE2022/` vazio
- Used by: scripts de auditoria e, futuramente, pipeline de treino

**Experimentos (04-experimentos/):**
- Purpose: código do protocolo
- Contains: `auditoria-base/` (3 scripts de verificação da base) e `treinamento/` (módulo `perdas.py`)
- Depends on: Dados; pydicom/numpy/PIL/torch

## Data Flow

**Auditoria da base (fluxo existente):**
1. Usuário roda `python auditar_base.py <raiz_do_dataset>`
2. Script varre DICOM por grupo, agrega metadados, hashes de PixelData, labels e máscaras
3. Saída em stdout → redirecionada/compilada em `04-experimentos/auditoria-base/resultado_auditoria.txt`
4. Números alimentam o artigo em `03-escrita/`

**Treinamento (fluxo planejado, Trilha B):**
1. Pré-processamento: DICOM → HU (RescaleSlope/Intercept) → janelamento (40/80 e 80/200)
2. Máscaras de treino derivadas de OVERLAY−PNG (derivação validada: Dice 1,0 contra MASKS do External_Test)
3. Split estratificado 70/15/15, semente 42, por imagem axial; teste congelado
4. Treino U-Net/nnU-Net com `PerdaCombinada` de `04-experimentos/treinamento/perdas.py`
5. Avaliação: Dice por imagem positiva, FP em negativas, HD95, ASSD, bootstrap

**State Management:**
- Sem estado em runtime. Estado do projeto em git + `.planning/` (GSD).

## Key Abstractions

**Grupo (Normal/Ischemia/Bleeding/External_Test):**
- Unidade de organização da base; cada grupo tem DICOM/PNG e, quando há lesão, OVERLAY.

**Imagem axial como unidade de análise:**
- Restrição do protocolo: não há PatientID nos metadados (base anonimizada), então split e métricas são por imagem, nunca por paciente.

**PerdaCombinada (`04-experimentos/treinamento/perdas.py`):**
- 0,5 × entropia cruzada ponderada (fundo=1, hemorragia=razão clampada em [1,20]) + 0,5 × Dice suavizado (eps=1e-6).

## Entry Points

- `04-experimentos/auditoria-base/auditar_base.py <raiz>` — auditoria completa de metadados/duplicatas/máscaras
- `04-experimentos/auditoria-base/validar_mascaras.py <raiz>` — valida derivação de máscaras OVERLAY−PNG
- `04-experimentos/auditoria-base/comparar_kaggle.py <raiz> <saida.json>` — confere base local vs. Kaggle
- `04-experimentos/treinamento/perdas.py` — módulo importável (sem main)
