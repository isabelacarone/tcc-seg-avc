---
criado: 2026-11-14
origem: 03-REVIEW.md (WR-05), revisão de código da Phase 3
resolves_phase:
---

# Aplicar a guarda de chave declarativa às constantes do preprocessamento

`treino.grade_limiares` ganhou `exigir_grade_declarada` na Phase 3 (commit `206d98c`): a
chave é declarativa — existe no YAML para ser citável (CLAIM item 25) e tem teste de
espelho contra `metricas.GRADE_LIMIARES_PADRAO` —, então um `--set` sobre ela passava em
silêncio, sem efeito, e ainda era gravado na proveniência como se tivesse valido.

**O mesmo padrão existe, sem guarda, em `preprocessamento.limiar_diferenca`,
`preprocessamento.hu_minimo` e `preprocessamento.hu_maximo`** — as três constantes
declarativas estabelecidas no plano 02-04, com o mesmo arranjo de espelho validado.

Ficou fora da Phase 3 de propósito: é código da Phase 2, e o fixer manteve um commit por
preocupação em vez de alargar o escopo. Merece a mesma decisão de uma vez só, não três
consertos avulsos.

**Por que importa:** um override silencioso numa constante de preprocessamento é pior que
na grade de limiares — ele mudaria a derivação de máscara ou a conversão HU sem aparecer
em lugar nenhum, e a proveniência do artigo registraria um valor que não foi usado.

## Resolução

Resolvida em 2026-11-30 na branch `feature/guarda-declarativa-preprocessamento`: `ef48232` (teste) e `fbdf8be` (guarda em `ConfiguracaoPreprocessamento.__post_init__`). A recusa vale para qualquer caminho de construção da configuração, não só para o `--set`.
