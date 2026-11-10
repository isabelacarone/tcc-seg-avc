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

**Dependências não pinadas:**
- Issue: sem `requirements.txt`/venv; torch (CPU) instalado globalmente em 2026-11-10
- Impact: reprodutibilidade fraca — CLAIM 2024 pede versões declaradas
- Fix approach: criar `requirements.txt` com versões exatas (pydicom, numpy, Pillow, torch) quando o pipeline estabilizar

**Dataset fora do versionamento:**
- Issue: `02-dados/dataset/` gitignored (correto pelo tamanho), sem manifesto de hashes commitado
- Current mitigation: `comparar_kaggle.py` confirmou paridade byte a byte com a v3 do Kaggle em 2026-11-06
- Fix approach: commitar o JSON de tamanhos/hashes gerado pelo script como manifesto de integridade

**Projeto em pasta OneDrive:**
- Risk: sincronização pode conflitar com escrita intensa de checkpoints durante treino
- Recommendation: gravar checkpoints em pasta já ignorada e, se houver treino longo, considerar excluir a subpasta da sincronização

## Known Bugs

- Nenhum conhecido no código commitado.

## Menores

- `CLAUDE.md` do projeto está vazio (não documenta nada)
- `02-dados/dataset/INSTANCE2022/` é um diretório vazio — intenção não registrada em lugar nenhum
- Numeração de pastas pula o `01-` (sem efeito prático; apenas convenção inconsistente)
