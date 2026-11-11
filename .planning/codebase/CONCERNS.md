# Codebase Concerns

**Analysis Date:** 2026-11-10

## Riscos metodológicos (afetam o desenho do pipeline)

**Duplicatas exatas de PixelData na base:**
- Issue: a auditoria achou 20 grupos de duplicatas exatas (40 imagens), 1 par cruzando pastas — ex.: `Bleeding/10039.dcm` ≡ `Bleeding/11123.dcm` (lista completa em `04-experimentos/auditoria-base/resultado_auditoria.txt`)
- Impact: duplicata dividida entre treino e teste é vazamento direto
- Fix approach: deduplicar por hash de PixelData **antes** do split 70/15/15; manter a lista de exclusão versionada

**Sem agrupamento por paciente:**
- Issue: DICOM anonimizados — PatientID/StudyInstanceUID ausentes; só PixelSpacing/RescaleSlope/RescaleIntercept presentes
- Impact: cortes do mesmo exame podem cair em splits diferentes; métricas de teste interno otimistas
- Fix approach: impossível resolver com os metadados; declarar como limitação (o protocolo já exige) em todo relatório

**Máscaras de treino são derivadas, não fornecidas:**
- Issue: Ischemia/Bleeding não têm MASKS; a máscara vem do diff OVERLAY−PNG
- Current mitigation: derivação validada no External_Test (Dice mediano 1,0 vs. MASKS; 63 não vazias, 137 vazias ambas) — `validar_mascaras.py`
- Watch out: ~3/200 overlays por grupo têm assinatura de cor atípica; imagens com tamanho ≠ 512×512 (Rows com 13 valores distintos) precisam de tratamento consistente no resize de imagem E máscara

**Teste congelado:**
- Risk: qualquer uso do split de teste em escolha de limiar/hiperparâmetro invalida o protocolo
- Recommendation: materializar os splits em CSVs versionados logo no início e fazer o código de treino aceitar apenas treino/validação

## Tech Debt

**~~Dependências não pinadas~~ — RESOLVIDO na Phase 1 (2026-11-11):**
- `pyproject.toml` + `uv.lock` fixam Python 3.12 e versões exatas; `requirements.txt` exportado do lock para satisfazer REPRO-01 literalmente. Ambiente em `C:\tcc-venv`.

**~~Dataset fora do versionamento~~ — RESOLVIDO na Phase 1 (2026-11-11):**
- `02-dados/manifesto_integridade.csv` commitado: caminho relativo, tamanho e SHA-256 dos 16.324 arquivos. `verificar_integridade.py` confere a base sob demanda em ~9 s e distingue faltando / sobrando / divergente.
- Já provou seu valor: validou a cópia integral da base na mudança para `C:\tcc` (zero divergências).

**~~Projeto em pasta OneDrive~~ — RESOLVIDO em 2026-11-11:**
- O projeto foi movido para `C:\tcc`, fora de qualquer pasta sincronizada. O risco de conflito entre sync e escrita de checkpoints deixou de existir.
- **Novo risco em troca:** sem o OneDrive, o único backup off-machine é o remoto git (`github.com/isabelacarone/tcc-seg-avc`). Os `.docx` do artigo estão versionados, então a escrita está coberta — desde que os commits sejam enviados. A base de 1,5 GB não está no git, mas é redownloadável do Kaggle e verificável pelo manifesto.

## Known Bugs

- Nenhum conhecido no código commitado.

## Menores

- `CLAUDE.md` do projeto está vazio (não documenta nada)
- `02-dados/dataset/INSTANCE2022/` é um diretório vazio — intenção não registrada em lugar nenhum
- Numeração de pastas pula o `01-` (sem efeito prático; apenas convenção inconsistente)
