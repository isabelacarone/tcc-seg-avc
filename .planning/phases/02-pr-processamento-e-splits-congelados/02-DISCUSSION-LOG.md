# Phase 2: Pré-processamento e Splits Congelados - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-11
**Phase:** 02-pr-processamento-e-splits-congelados
**Areas discussed:** O que é o teste congelado, Duplicatas, Máscaras atípicas e vazias, Resize de imagens não-512

---

## O que é o teste congelado

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Os dois, com papéis distintos | 15% interno = teste primário (~334 com lesão); External_Test = validação externa em tabela separada | ✓ |
| Só os 15% internos | External_Test vai para o pool de treino (+200 imagens, 63 máscaras de referência) | |
| External_Test é o único teste | Split interno vira 85/15; teste = 200 externas, só 63 com lesão | |

**Notas:** Decidido com os números da base na mesa (Normal 4.427, Ischemia 1.130, Bleeding
1.093, External_Test 200). O argumento decisivo contra usar só a External_Test foi a largura
dos ICs de Dice por bootstrap com 63 imagens.

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Um split único compartilhado | Uma partição serve às duas trilhas; B avalia FP nas Normal do mesmo teste | ✓ |
| Splits separados por trilha | Cada trilha com sua partição | |

**Notas:** Recusa motivada por vazamento cruzado — imagem ser treino na Trilha A e teste na
Trilha B.

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Classe + faixa de tamanho da lesão | Estratifica por 3 classes e por tercil de área nas classes com lesão | ✓ |
| Só a classe | Apenas Normal/Ischemia/Bleeding, como o protocolo literalmente exige | |
| Você decide | Deixar a pesquisa medir se o desbalanceamento é material | |

**Notas:** Área mediana medida de 1,5% (Ischemia) e 0,7% (Bleeding) motivou estratificar
também por tamanho.

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Carregador recusa por construção | Aceita só `treino`/`validacao`; erro ao receber `teste` | ✓ |
| Construção + hash dos CSVs por execução | Idem, mais SHA-256 dos splits na proveniência | |
| Você decide | Deixar para o planejamento | |

**Notas:** A opção com hash foi registrada como ideia diferida — detecta alteração do arquivo
de split após o congelamento, que a guarda de leitura não pega.

---

## Duplicatas: qual cópia fica

**Dado levantado durante a discussão (não estava na auditoria original):** o par que atravessa
pastas é `Bleeding/12002.dcm` ≡ `External_Test/15325.dcm`, calculado por hash SHA-256 do
`PixelData` dos 6.850 DICOMs. Os outros 19 pares são internos (18 em Bleeding, 1 em Normal).

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Sai do pool de treino | Exclui Bleeding/12002; External_Test fica com 200 não vistas | ✓ |
| Sai da External_Test | Exclui External_Test/15325; externa cai para 199 | |
| Sai dos dois lados | Exclui as duas cópias | |

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Menor ID, deterministicamente | Ordena IDs e mantém o primeiro | ✓ |
| A de OVERLAY com lesão maior | Mantém a de anotação mais completa | |
| Você decide | Verificar primeiro se as máscaras das cópias diferem | |

**Notas:** A terceira opção virou ideia diferida — a pesquisa pode checar de passagem se as
máscaras duplicadas diferem materialmente.

---

## Máscaras atípicas e vazias

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Qualquer pixel que difere, sem olhar cor | Máscara = OVERLAY ≠ PNG; resolve `RB` e `outro` sem regra especial | ✓ |
| Casar vermelho com lista de exceções | Procura o canal vermelho e trata os 6 atípicos por lista versionada | |

**Notas:** Decidido com o dado de que a derivação sem olhar cor é a que produziu Dice 1,0
contra as MASKS fornecidas pelos autores (n=63).

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Fora da Trilha B, dentro da Trilha A | Excluir da segmentação, manter na classificação, lista com motivo | ✓ |
| Tratar como negativo nas duas trilhas | Reclassificar as 12 como Normal | |
| Excluir das duas trilhas | Remover inteiramente | |

**Notas:** A opção "tratar como negativo" foi recusada por contradizer o rótulo da base — se
a anotação faltou, ensinaria o modelo que hemorragia é normal.

---

## Resize de imagens não-512

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Escala isotrópica + preenchimento | Maior lado para 512 mantendo proporção, resto preenchido; vizinho mais próximo na máscara | ✓ |
| Esticar para 512×512 | Cada eixo independente; preserva campo de visão, distorce proporção | |
| Excluir as não-512 | Mantém só a geometria nativa dominante (~3-4% da base perdida) | |

**Notas:** Critério decisivo apresentado: HD95 e ASSD são métricas em milímetros e a base tem
114 valores distintos de `PixelSpacing`; esticar tornaria o espaçamento anisotrópico de forma
específica de cada arquivo.

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Canais do mesmo tensor | As duas janelas como canais; encaixa no ResNet-50 de 3 canais | ✓ |
| Um experimento por janela | Treinos separados por janela, permite comparar | |
| Você decide | Deixar a pesquisa consultar a literatura de multi-janela | |

**Notas:** Recusa da segunda opção motivada pelo custo de dobrar treinos numa RTX 2060 de
6 GB. Virou ideia diferida para a Phase 7.

---

## Área oferecida e delegada

**Conversão para Unidades Hounsfield (PREP-01).** Apresentada com a evidência da auditoria
(4 valores de `RescaleIntercept`, incluindo −8192 em 393 imagens; `RescaleType` misturando
`US`/`HU`/`H`).

| Opção | Descrição | Selecionada |
|--------|-------------|----------|
| Discutir agora | Travar validação da conversão e tratamento do intercept −8192 | |
| Deixar para a pesquisa técnica | Registrar como ponto de atenção no CONTEXT.md | ✓ |
| Estou pronta para o CONTEXT.md | Fechar sem decisão sobre HU | |

**Notas:** Registrado em "Claude's Discretion" com os números concretos e a instrução de
propor validação (ar ≈ −1000 HU, água ≈ 0 HU) como teste pytest.

---

*Areas discussed: 4 selecionadas de 4 oferecidas, mais 1 área adicional oferecida e delegada*
*Decisions captured: D-19 a D-28 (10), 1 delegação explícita, 3 ideias diferidas*
