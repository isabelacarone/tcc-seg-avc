# Coding Conventions

**Analysis Date:** 2026-11-10

## Naming Patterns

**Files:**
- Scripts e módulos Python: snake_case em **português** (`auditar_base.py`, `validar_mascaras.py`, `perdas.py`)
- Pastas: `NN-nome-em-kebab` para estágios; subpastas temáticas em kebab-case (`auditoria-base`)

**Functions/Classes:**
- Nomes em português: `calcular_peso_hemorragia`, `PerdaCombinada`, `DiceLossSuave`, `EntropiaCruzadaPonderada`
- Constantes em UPPER_SNAKE_CASE: `PESO_HEMORRAGIA_MAX`, `EPSILON_DICE`

**Variables:**
- Em português, curtas nos scripts de auditoria (`rep`, `ids`, `uids`), descritivas no código de pipeline (`prob_hemorragia`, `soma_volumes`)

## Code Style

Há **dois estilos coexistentes**, por finalidade:

**Scripts de auditoria (`04-experimentos/auditoria-base/`):**
- Extremamente compactos: múltiplos statements por linha, imports agrupados (`import os,hashlib,json`), sem funções além do essencial
- Saída via `print` direto, muitas vezes com estruturas `Counter`/JSON cruas
- São ferramentas descartáveis de verificação — não imitar esse estilo em código de pipeline

**Código de pipeline (`04-experimentos/treinamento/perdas.py`):**
- Docstrings detalhadas em português citando a seção do protocolo que o código implementa
- Type hints (`from __future__ import annotations`), validação de formas de tensores com `ValueError` explicativo
- Comentários apenas para restrições que o código não mostra (regras do protocolo, casos-limite)
- **Este é o estilo a seguir em código novo de treino/avaliação.**

**Formatting:**
- Sem formatter ou linter configurado. Indentação de 4 espaços, aspas duplas no código novo.

## Import Organization

- Código de pipeline: stdlib → terceiros (`torch`, `numpy`) → locais, com linha em branco entre grupos
- Scripts de auditoria: imports condensados no topo (não seguir)

## Error Handling

- Scripts de auditoria: `try/except` largo acumulando erros em lista para reportar no final (tolerante a arquivo ruim)
- Pipeline: validação de pré-condições com exceções específicas e mensagem com o valor recebido

## Comments & Documentation

- Idioma: **português** em tudo (código, comentários, commits, docs)
- Docstrings referenciam o protocolo de pesquisa (ex.: "Seção 2.7") — manter essa rastreabilidade

## Git Conventions

- Conventional Commits em português com escopo: `docs(artigo):`, `chore(dados):`
- Mensagens dizem o **porquê** da mudança; um commit por tarefa (regra GSD)
- Co-Authored-By de modelo Claude quando aplicável
