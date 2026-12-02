---
created: 2026-11-30T19:34:44.550Z
title: Reduzir o custo do /gsd-capture
area: tooling
origem: /usage de 2026-11-30 — a skill /gsd-capture apareceu com 24% do uso
files:
  - C:/Users/isabela carone/.claude/skills/gsd-capture/SKILL.md
  - C:/Users/isabela carone/.claude-pessoal/skills/gsd-capture/SKILL.md
  - C:/Users/isabela carone/.claude-gsd/sync-gsd.ps1
---

## Problem

Não é tarefa do TCC: é configuração global do GSD nas duas contas. Ficou registrada aqui porque o
`/gsd-capture` foi chamado neste repositório.

A skill não usa subagentes nem fixa modelo. O custo fixo vem de leituras:
- O SKILL.md lista seis arquivos em `execution_context` (30 KB, ~7,5 mil tokens), e o workflow
  manda ler todos, mas cada modo usa um só. O que é lido fica no contexto até o fim da sessão.
- O modo padrão (`add-todo`) atualiza `### Pending Todos` no STATE.md, o que obriga a ler o
  arquivo inteiro: 28,5 KB (~7 mil tokens) no TCC.

Restrições:
- As duas contas têm cópias (`.claude` e `.claude-pessoal`); o GSD tem de ficar idêntico nas duas.
- O manifesto do GSD cobre esse SKILL.md: o próximo `sync-gsd.ps1` reverte qualquer edição e
  guarda a versão editada em `gsd-local-patches/`.

## Solution

Quatro mudanças propostas em 2026-11-30, **nenhuma aplicada**; a usuária ainda não escolheu.
Recomendação: 1, 2 e 4 (cortam ~13 mil tokens fixos por captura sem perda de qualidade).

1. **Ler só o workflow do modo.** Trocar as seis linhas `@$HOME/...` do `execution_context` por:
   "Workflows live in ../../get-shit-done/workflows/ relative to this skill's base directory.
   Read ONLY the file for the chosen mode; do not read the other workflows or
   references/ui-brand.md." O caminho relativo deixa as duas cópias byte a byte iguais.
2. **Menos passos no modo padrão.** No `add-todo`, pular `update_state` e `confirm` e commitar só
   o todo. Junto: trocar a lista de `### Pending Todos` no STATE.md do TCC por uma referência a
   `.planning/todos/pending/` (`/gsd-capture --list`), para não ficar velha.
3. **`model: haiku` no frontmatter (não recomendada).** O cache é separado por modelo, então o
   Haiku reprocessa a conversa inteira uma vez. Estimativa por captura (preços da API, cache de
   1 h): conversa de 60 mil tokens ~$0,13 (Opus 5.5) contra ~$0,02 (Haiku 5.5); conversa de 150
   mil ~$0,24 contra ~$0,20, porque acima de 100 mil o Haiku custa 5×. Riscos: o texto do todo é
   escrito pelo Haiku, e no `--list` a opção "Work on it now" executaria o trabalho no Haiku.
4. **Durabilidade.** Guardar a versão nova em
   `C:\Users\isabela carone\.claude-gsd\patches\skills\gsd-capture\SKILL.md` e acrescentar ao
   `sync-gsd.ps1` uma função `Apply-PatchesLocais`, chamada logo depois de `Install-Gsd`, que
   copia cada arquivo de `patches\` para o mesmo caminho relativo em cada conta. O instalador vai
   continuar avisando "1 arquivo modificado localmente" a cada sync; é esperado.

Mostrar cada diff à usuária antes de aplicar.

## Resolução

Aplicadas em 2026-11-30 as mudanças 1, 2 e 4; a 3 (Haiku) ficou de fora, como recomendado. O SKILL.md novo é idêntico nas duas contas e em `.claude-gsd\patches\skills\gsd-capture\SKILL.md`; o `sync-gsd.ps1` ganhou `Apply-PatchesLocais`, testada isoladamente (aplica no alvo existente, avisa e não cria alvo ausente). Originais guardados no scratchpad da sessão. Fora de git: `.claude-gsd` não é repositório.
