# Phase 5: Avaliação de Segmentação - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-16
**Phase:** 5-Avaliação de Segmentação
**Areas discussed:** casos degenerados de HD95/ASSD, pareamento da comparação, configuração do bootstrap

**Nota de condução:** discussão comprimida numa única rodada de 3 perguntas, à noite. A fase
entrou na fila por pergunta da usuária ("E a fase 5, ela não vai ser feita?") — ela é a próxima
na ordem do roadmap, e a Fase 6 só tinha sido escolhida antes porque é a única que poderia
*executar* sem o checkpoint humano da Fase 4. Planejar as duas na mesma madrugada não conflita.

---

## Casos degenerados de HD95 e ASSD

**Achado que motivou a pergunta:** HD95 e ASSD são distâncias entre contornos e ficam
indefinidas quando a predição sai vazia ou quando não há lesão de referência. Sem convenção
declarada, o número do artigo dependeria de um detalhe de implementação.

| Option | Description | Selected |
|--------|-------------|----------|
| Excluir e reportar a contagem | Calcula só nos casos não vazios dos dois lados e reporta o N excluído junto da métrica | ✓ |
| Penalizar com a diagonal da imagem | Caso vazio recebe ~724 px; pune a omissão, valor arbitrário domina a média | |
| Excluir sem reportar o N | Só a métrica nos casos válidos; esconde o viés | |

**User's choice:** Excluir e reportar a contagem
**Notes:** Virou a D-65. Foi apresentado explicitamente o risco da opção escolhida — um modelo
que prediz vazio com frequência é avaliado em menos casos e tende a parecer melhor em distância
— e a mitigação é o N efetivo obrigatório ao lado de toda métrica de distância. Coerente com o
que `metricas.py` já faz para o Dice, que resolve o degenerado por valor declarado
(`vazio_vazio`) e não por aritmética.

---

## Pareamento da comparação U-Net vs nnU-Net

| Option | Description | Selected |
|--------|-------------|----------|
| Bootstrap pareado na diferença | Mesmas imagens para os dois modelos, IC sobre a diferença | ✓ |
| ICs separados, sem teste de diferença | Comparação apenas descritiva, mais conservadora | |

**User's choice:** Bootstrap pareado na diferença
**Notes:** Virou a D-66. Registrado no CONTEXT.md o limite de interpretação: o IC da diferença
fala sobre reamostragem **deste** teste, com um único split e sem IDs de paciente — não é
evidência de superioridade geral de arquitetura. Isso preserva a regra P5 do 04-VALIDATION
("a pergunta é 'está na faixa?', não 'qual ganhou?'") sem desperdiçar o pareamento.

---

## Configuração do bootstrap

| Option | Description | Selected |
|--------|-------------|----------|
| 2.000 reamostragens, percentil, por imagem | Unidade = imagem porque a base não tem PatientID; estabiliza IC de 95% | ✓ |
| 10.000 reamostragens, percentil | Ganho na terceira casa decimal | |
| 2.000 com BCa | Corrige viés e assimetria do Dice perto de 1; mais código e explicação | |

**User's choice:** 2.000 reamostragens, percentil, por imagem
**Notes:** Virou a D-67. A unidade de reamostragem **é** a limitação da AVAL-05: sem PatientID,
fatias do mesmo paciente podem cair juntas na mesma reamostragem, o que subestima a largura do
IC. Não é corrigível com estes metadados — é declarável, e a declaração ficou obrigatória no
relatório. BCa e 10.000 ficaram como reconsideração condicionada: só se algum IC cair na
fronteira de uma afirmação do artigo.

---

## Claude's Discretion

- Organização dos módulos de `avaliacao/`, nomes e formato dos arquivos de saída.
- Forma da guarda de execução única por modelo — com a exigência de ser **estrutural**, não uma
  instrução no README.
- Formato do relatório consolidado.
- Escolha dos casos sintéticos, com a exigência de que HD95/ASSD e o bootstrap pareado tenham
  caso com resultado conhecido analiticamente.

## Deferred Ideas

- BCa para o IC do Dice — condicionado a IC na fronteira de uma conclusão.
- 10.000 reamostragens — mesma condição.
- Avaliação externa de segmentação — a External_Test é binária e sem máscara.
- Correção de IC por agrupamento de paciente — impossível sem PatientID; é limitação, não tarefa.
