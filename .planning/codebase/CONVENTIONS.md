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
- **Um commit, uma preocupação.** Não misturar tipos (`feat` com `test` com `docs`) no mesmo
  commit. Sinal de que passou do ponto: a mensagem precisa de "e" para descrever o que mudou.

### Branches (gitflow simplificado, adotado em 2026-11-12)

- **`master` é a linha estável** e **não recebe commit direto** de trabalho substancial. O nome
  `master` foi mantido deliberadamente, em vez de `main`: o que importa no gitflow é a branch
  ser a linha estável que só recebe merge, não como ela se chama.
- **Não há `develop`.** A camada de integração só ganha sentido quando várias features precisam
  conviver antes de um deploy; aqui há uma contribuidora e nenhuma produção. Features entram
  direto na `master` por PR.
- **Todo desenvolvimento vive numa `feature/*`**, uma por unidade de trabalho coesa:
  - fase do GSD → `feature/fase-{N}-{slug}` (o GSD cria sozinho; `git.branching_strategy` está
    em `phase`)
  - tarefa avulsa (`/gsd-quick`) → `feature/{slug}`
- **Exceção aceitável a commit direto na `master`:** mudança trivial e isolada que não compete
  com nenhum trabalho em andamento — corrigir um typo, ajustar o `.gitignore`. Na dúvida, abrir
  uma `feature/*`.

### Sincronizar antes de criar branch, commitar ou mergear

Obrigatório, e não é formalidade neste repositório: várias sessões e agentes escrevem aqui, e
já houve `master` local à frente do remoto no meio de uma fase.

```bash
git fetch origin
git rev-list --left-right --count <branch>...origin/<branch>
```

Remoto à frente → atualizar antes de continuar, nunca construir sobre base desatualizada.
Repetir a checagem imediatamente antes de qualquer merge ou push, não só no início.

### Antes de mergear

1. Rodar a suíte completa localmente (`uv run pytest`) — nunca mergear código não testado.
2. Sincronizar de novo.
3. Nunca `push --force` na `master` sem pedido explícito.
