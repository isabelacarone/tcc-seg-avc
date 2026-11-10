# Testing Patterns

**Analysis Date:** 2026-11-10

## Test Framework

**Runner:**
- Nenhum. Não há pytest/unittest configurado, nem pasta de testes, nem CI.

**Validação praticada hoje:**
- Scripts de sanidade ad-hoc com `assert` e `print`, rodados manualmente (ex.: validação da `PerdaCombinada` feita em script temporário fora do repositório, com semente 42)
- Scripts de auditoria da base funcionam como "testes dos dados": `auditar_base.py`, `validar_mascaras.py`, `comparar_kaggle.py` em `04-experimentos/auditoria-base/`, com saída consolidada commitada em `resultado_auditoria.txt`

## Test File Organization

- Inexistente. Se testes forem adicionados, não há padrão prévio a respeitar.

## Recomendação para código novo do pipeline

Dado o rigor metodológico exigido pelo protocolo (CLAIM 2024, teste congelado, semente fixa):

- Adotar `pytest` com pasta `04-experimentos/tests/` quando o pipeline crescer
- Prioridades de teste (ordem de valor):
  1. Conversão DICOM→HU e janelamento (valores conhecidos de RescaleSlope/Intercept)
  2. Derivação de máscara OVERLAY−PNG (casos com máscara vazia e não vazia)
  3. Determinismo do split 70/15/15 com semente 42 (mesma entrada → mesmas listas)
  4. Isolamento do teste: assert de interseção vazia entre splits e exclusão de duplicatas de PixelData
  5. Métricas de avaliação (Dice por imagem, HD95, ASSD) contra valores calculados à mão em exemplos pequenos
- Fixar `torch.manual_seed(42)` em qualquer teste estocástico

## Run Commands

```bash
# Auditorias (unico "teste" existente hoje)
python 04-experimentos/auditoria-base/auditar_base.py 02-dados/dataset/Brain_Stroke_CT_Dataset
python 04-experimentos/auditoria-base/validar_mascaras.py 02-dados/dataset/Brain_Stroke_CT_Dataset
```

## Coverage

- Não medida; não aplicável no estágio atual.
