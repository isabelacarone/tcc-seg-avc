# Phase 6: Trilha A — Classificação ResNet-50 - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-16
**Phase:** 6-Trilha A — Classificação ResNet-50
**Areas discussed:** CLS-03 (subtipos), canais de entrada, teste externo, estratégia de fine-tuning

**Nota de condução:** a discussão foi comprimida numa única rodada de 4 perguntas, à noite, a
pedido da usuária, que autorizou o planejamento da fase durante a madrugada enquanto a rodada
do nnU-Net da Phase 4 terminava. As 4 perguntas foram as que mudariam o plano; as demais
ambiguidades ficaram sob discrição do Claude, registradas no CONTEXT.md.

---

## CLS-03 (subtipos)

**Achado que motivou a pergunta:** o requisito pede "classificação de subtipos conforme o
protocolo", mas a base não tem rótulo de subtipo. Verificado em `02-dados/splits/split_interno.csv`:
três classes (`Bleeding` 1.074, `Ischemia` 1.130, `Normal` 4.426) e nenhuma coluna de subtipo.

| Option | Description | Selected |
|--------|-------------|----------|
| Subtipo = Ischemia vs Bleeding | 2 classes só entre as 2.204 positivas, sem Normal. Distinta da ternária e com rótulos que existem | ✓ |
| Remover CLS-03 do escopo | Entrega binária + ternária e declara a limitação no artigo | |
| Subtipos de hemorragia de verdade | EDH/SDH/IPH/SAH — exigiria anotação nova ou outra base | |

**User's choice:** Subtipo = Ischemia vs Bleeding
**Notes:** Virou a D-60. Gera uma obrigação de escrita: o texto da CLS-03 no artigo precisa
dizer *qual* subtipo, e as limitações precisam declarar que a base não permite subtipos de
hemorragia.

---

## Canais de entrada

**Contexto:** a D-32 da Phase 3 deixou esta lacuna nominalmente para a Phase 6, e o docstring
de `imagem.montar_canais` repete a pendência no código.

| Option | Description | Selected |
|--------|-------------|----------|
| 3 janelas do protocolo | Parênquima, ampla e uma terceira janela clínica; cada canal com significado radiológico | ✓ |
| Duplicar as 2 janelas da Trilha B | Comparabilidade máxima; 3º canal redundante | |
| 2 canais adaptando a 1ª conv | Fiel à Trilha B, mas adultera os pesos pré-treinados | |

**User's choice:** 3 janelas do protocolo
**Notes:** Virou a D-62 e a D-63. Antes de registrar, foi verificado em disco que o cache da
Phase 2 guarda **HU**, não os canais janelados (`materializar.py`) — então a terceira janela
não obriga a reconstruir o cache. **Qual** é a terceira janela ficou em aberto como
PENDENTE-06A: é mudança de protocolo e a escolha é da usuária, com citação a ser levantada
pelo researcher.

---

## Teste externo

| Option | Description | Selected |
|--------|-------------|----------|
| Sim, só na tarefa binária | Reportado à parte como validação externa; a External_Test é binária | ✓ |
| Não, só o teste interno congelado | Fica estritamente no que a CLS-04 pede | |

**User's choice:** Sim, só na tarefa binária
**Notes:** Virou a D-61. Consistente com o que o STATE.md já registrava desde a Phase 2 (linha
184): a External_Test não tem subtipo, verificado em disco em 2026-11-12.

---

## Estratégia de fine-tuning

| Option | Description | Selected |
|--------|-------------|----------|
| Descongelamento progressivo | Cabeça primeiro, depois os blocos finais; mais estável com 6 GB | ✓ |
| Fine-tuning completo desde o início | Mais simples de descrever, mais sensível a instabilidade | |
| Só a cabeça (feature extraction) | Barato e reprodutível, mas perde desempenho em imagem médica | |

**User's choice:** Descongelamento progressivo
**Notes:** Virou a D-64. O cronograma de descongelamento é hiperparâmetro do YAML versionado,
não constante no código — mesma regra da D-36.

---

## Claude's Discretion

- Estrutura interna dos módulos, nomes de funções e organização dos testes.
- Se as três tarefas viram uma execução parametrizada ou três pontos de entrada.
- Composição dos lotes para a ternária e para o subtipo (a D-36 não transfere: lá o problema
  era segmentação com 0,7% de área positiva).

## Deferred Ideas

- Subtipos de hemorragia de verdade (EDH/SDH/IPH/SAH/IVH) — exige base e protocolo próprios.
- Validação externa das tarefas ternária e de subtipo — impossível com a External_Test binária.
- Comparação formal Trilha A vs. Trilha B como detector — análise de resultados, Phase 7 ou artigo.
