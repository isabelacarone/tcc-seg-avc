# External Integrations

**Analysis Date:** 2026-11-10

## APIs & External Services

**Kaggle (API pública de datasets):**
- Uso: conferência de integridade da base local contra a versão publicada
- Integração: REST via `urllib.request` em `04-experimentos/auditoria-base/comparar_kaggle.py` (endpoint `datasets/list/ozguraslank/brain-stroke-ct-dataset`, paginado)
- Auth: nenhuma — endpoint público, sem `kaggle.json` (o `.gitignore` já prevê o arquivo caso venha a ser usado)
- Resultado da última execução (2026-11-06): local idêntico ao remoto — 16.324 arquivos, 1.530.251.813 bytes, versão 3 do dataset

## Data Storage

**Dataset local (não versionado):**
- `02-dados/dataset/Brain_Stroke_CT_Dataset/` — Brain Stroke CT Dataset v3 (Kaggle / TEKNOFEST-2021), ~1,5 GB
  - Grupos: `Normal` (4.427 DICOM), `Ischemia` (1.130), `Bleeding` (1.093), `External_Test` (200 + `labels.csv` + `MASKS/`)
  - Subpastas por grupo: `DICOM/`, `PNG/`, `OVERLAY/` (Normal não tem OVERLAY; só External_Test tem MASKS)
- `02-dados/dataset/INSTANCE2022/` — diretório vazio (reservado; base ainda não baixada)
- Excluído do git por `.gitignore` — reprodutibilidade depende do download da v3 no Kaggle

**Databases / Caching / File storage em nuvem:**
- Nenhum. Tudo é arquivo local. OneDrive faz o backup da pasta como um todo.

## Authentication & Identity

- Não se aplica — não há aplicação com usuários.

## Observações

- A licença do dataset é "Other (specified in description)" no Kaggle — citar conforme regras da TEKNOFEST-2021 no artigo.
- Nenhum segredo ou credencial presente no repositório.
