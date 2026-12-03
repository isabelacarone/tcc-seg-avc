# Diagnóstico do vazamento na Trilha B v1 (D-86)

> **Análise secundária do protocolo v1, feita depois de ver o teste; não seleciona nada do v2 — D-78, D-86.**
> O número principal do v1 continua sendo o de `../RELATORIO-SEGMENTACAO.md` (`resultados.json`, intocado).

## O que foi medido

Dice por imagem das 162 positivas (`Bleeding`) do teste v1, separado em **com gêmeo no treino v1** e **sem gêmeo**,
para a U-Net e para o nnU-Net, nos limiares de correlação r >= 0,95 e r >= 0,98. Recalculado das máscaras de teste
já gravadas no 05-01 e da referência do cache; nenhum modelo foi executado e a leitura não passou pelo registro D-80.
Gerado por `04-experimentos/avaliacao/diagnostico_vazamento_v1.py`, só depois de `calibracao_tau.json` aprovado
(τ não foi escolhido olhando o teste v1).

**Definição de gêmeo.** Imagem do teste v1 com aresta de `02-dados/splits/v2/arestas.csv` (mesma assinatura de
aquisição e r >= limiar) para alguma imagem do **treino** v1. Vizinho em validação, em outra imagem de teste ou na
`External_Test` não conta. Isto difere da sensibilidade da Trilha A do 06-04, que não exigia a assinatura: os dois
números não são intercambiáveis. No teste inteiro (994 imagens) há 193 gêmeos a 0,95 e 72 a 0,98.

**Reprodução do número do 05-03.** Juntando os dois lados, o Dice médio por imagem das 162 positivas é 0,8313 (U-Net)
e 0,8303 (nnU-Net), iguais aos do `resultados.json` v1 até a 4ª casa; o Dice agregado também (0,8840 e 0,8861).

## Resultado

Dice médio por imagem das positivas, com IC 95% percentil por imagem (2.000 reamostragens, semente 42).

| Modelo | r >= | n com gêmeo | Dice com gêmeo (IC) | n sem gêmeo | Dice sem gêmeo (IC) | Diferença (com - sem) |
|---|---|---|---|---|---|---|
| U-Net | 0,95 | 65 | 0,8684 (0,8290; 0,8992) | 97 | 0,8065 (0,7636; 0,8461) | +0,0619 |
| U-Net | 0,98 | 28 | 0,8705 (0,7924; 0,9233) | 134 | 0,8231 (0,7907; 0,8526) | +0,0474 |
| nnU-Net | 0,95 | 65 | 0,8718 (0,8336; 0,9023) | 97 | 0,8025 (0,7570; 0,8448) | +0,0693 |
| nnU-Net | 0,98 | 28 | 0,8647 (0,7852; 0,9217) | 134 | 0,8232 (0,7903; 0,8547) | +0,0416 |

O Dice agregado de cada lado, o conjunto de ids e a proveniência (sha256 do split, das arestas, das predições e
commit) estão em `diagnostico.json`.

## Como ler

- Nos dois modelos e nos dois limiares, as positivas com gêmeo no treino têm Dice médio mais alto (de 0,04 a 0,07)
  que as sem gêmeo. É a direção esperada de um vazamento, mas **não é a medida isolada do efeito**: imagens com
  gêmeo não são uma amostra aleatória do teste (podem diferir em lesão, anatomia e qualidade), e a diferença não vem
  com IC próprio nem teste de hipótese.
- Os ICs de cada lado se sobrepõem em boa parte, em especial no limiar 0,98, com apenas 28 imagens com gêmeo.
- O IC é **por imagem** (D-67): fatias vizinhas são tratadas como independentes, então os ICs são otimistas. A base
  não tem PatientID; a unidade possível é a imagem.
- Efeito nos dois modelos tem a mesma ordem de grandeza, o que é compatível com o vazamento vir dos dados e não de uma
  arquitetura. Nada aqui compara os modelos entre si.
- Não decide nada do v2: o v2 tem o split agrupado por pseudo-paciente e seus próprios resultados.
