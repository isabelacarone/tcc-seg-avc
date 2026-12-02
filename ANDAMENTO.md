# Andamento dos treinos e experimentos

Registro, por reunião de retorno, de como os treinos e as avaliações evoluíram. Cada retorno
segue a mesma pauta: **o que foi feito**, **números**, **problemas e como foram resolvidos**,
**decisões tomadas** e **pendências para o próximo retorno**.

O detalhe técnico de cada passo fica em [.planning/](.planning/) (um `SUMMARY.md` por plano). Este
arquivo é o resumo para acompanhar o projeto.

> **Leitura dos números.** "Validação" é o conjunto usado para escolher época e limiar. "Teste" é
> o conjunto congelado desde o split, lido uma única vez por modelo. Os números de teste abaixo vêm
> do **split v1 (por imagem)**. A auditoria de 01/12 mostrou que eles são otimistas (ver Retorno 6).

---

## Próximo retorno: pauta

1. **PR da Fase 6 para a `master`.** Inclui o planejamento da 06.1. Depois do merge, criar a
   `feature/fase-06.1-*`.
2. **Auditoria às cegas.** A pesquisadora julga 60 pares de imagens ("mesmo paciente:
   sim / não / não sei") sem ver a correlação. As regras de decisão ficam pré-registradas antes
   do julgamento.
3. **Decisão do gate (D-71).** Se o critério de pseudo-paciente for confiável, a 06.1 segue no
   caminho B (split v2 e retreino). Se não for, segue no caminho A (manter v1 e declarar a
   sensibilidade).
4. **Caminho B: agenda das duas noites de GPU.**
   - Noite 1: U-Net e as três ResNets, cerca de 8h a 9h.
   - Noite 2: nnU-Net, cerca de 10h a 11h.
   - Janela: das 18:30 às 08:00.
5. **Com o orientador:** apresentar o achado de vazamento e a revisão do protocolo (v2 como
   resultado principal, v1 como análise secundária).

---

## Retorno 1 (13/11/2026): primeira execução real da U-Net

**Feito**
- Fases 1 e 2 fechadas:
  - ambiente pinado (Python 3.12, PyTorch 2.14.1 + CUDA 13.0);
  - manifesto de integridade da base;
  - cache em HU;
  - deduplicação (20 grupos de duplicatas exatas);
  - split 70/15/15 congelado, com semente 42.
- Fase 3: o pipeline da U-Net de referência ficou pronto (treino, parada antecipada, calibração
  do limiar, inferência determinística e smoke test em CPU).

**Números**
- Execução curta de 2 épocas na RTX 2060: Dice de validação 0,5846.
- Cerca de 2,7 min por época, o que dá cerca de 4h30 para 100 épocas.
- 750 imagens positivas por época, iguais às 750 `Bleeding` de treino.

**Problemas**
- O pico de VRAM não vinha do treino, e sim da validação em fp32. Isso foi medido e registrado,
  e o `batch_size` foi fixado pela medição.

**Pendências**
- Treino longo da U-Net e preparação do nnU-Net (Fase 4).

---

## Retorno 2 (15/11 a 16/11/2026): U-Net completa e primeira rodada do nnU-Net

**Feito**
- Treino completo da U-Net (`unet-base-20261115-202130`).
- Primeira rodada longa do nnU-Net 2D (250 épocas, plano `nnUNetPlans_6GB`).

**Números**
- U-Net:
  - melhor época 64 de 79 (parada antecipada);
  - Dice de validação 0,8487;
  - limiar calibrado 0,45;
  - taxa de falsos positivos 0,0331.
- nnU-Net: 162,8 s/época, ou seja, cerca de 11h20 para 250 épocas. Pico de VRAM de 4.587 MiB
  contra um teto de 5.632 MiB.

**Problemas**
- O conteúdo de `tcc-runs` se perdeu (cache, dataset do nnU-Net e execuções). Tudo foi
  reconstruído a partir do código e do manifesto.
- A rodada do nnU-Net **morreu na época 184**, sem traceback.
- Na conferência, apareceu o **CR-01**: na conversão para o nnU-Net, 171 imagens `Ischemia` da
  validação estavam rotuladas como hemorragia. A rodada foi **invalidada** e posta em quarentena,
  sem nada apagado.

**Decisões**
- Treino de GPU só **das 18:30 às 08:00**, com lançador que recusa rodar fora da janela e tarefa
  agendada do Windows.
- Arquivamento no SSD externo só no fim da rodada, nunca durante.

---

## Retorno 3 (17/11 a 18/11/2026): nnU-Net refeito e aprovado

**Feito**
- Conversão corrigida: 0 pixels de hemorragia fora de `Bleeding`, com teste que trava isso.
- Exportador endurecido para falhar fechado em caso de erro.
- Rodada de 250 épocas refeita numa única noite.

**Números**
- Treino das 18:30 às 04:29, sem retomada, a cerca de 141,7 s/época no fim.
- Dice de sanidade do nnU-Net: 0,6839. Por grupo: `Bleeding` 0,836 em 162 casos, mais 36 falsos
  positivos em imagens sem lesão. É número de **sanidade**, não resultado; a rodada invalidada
  tinha dado 0,3925.
- Rodada arquivada em `D:` (2.003 arquivos, md5 sem divergência).

**Decisões**
- Checkpoint do nnU-Net = `checkpoint_final` (época 250), decisão D-56.

---

## Retorno 4 (18/11 a 19/11/2026): Trilha A, três ResNet-50 numa noite

**Feito**
- Três tarefas treinadas em sequência:
  - binária (AVC × normal);
  - ternária (normal / isquemia / hemorragia);
  - subtipo (isquemia × hemorragia entre as positivas).

**Números (validação)**

| Tarefa | Melhor época | AUC val. | Limiar | Tempo |
|---|---|---|---|---|
| Binária | 32 | 0,9932 | 0,14 (Youden) | 1h45 |
| Ternária | 29 | 0,9938 (macro) | argmax | 1h37 |
| Subtipo | 36 | 0,9979 | 0,70 (Youden) | 1h12 |

**Problemas**
- A árvore estava suja durante a rodada, só com o `.docx` do artigo. A rodada foi aceita porque o
  código das três execuções é idêntico.

**Decisões**
- Conferência independente das três execuções, aprovada em 30/11.

---

## Retorno 5 (01/12/2026): leitura única do teste congelado (split v1)

**Feito**
- Fase 5: U-Net e nnU-Net avaliados no teste (994 imagens), com árvore limpa.
- Plano 06-04: as três ResNets avaliadas no teste, e a binária também no conjunto externo
  (200 imagens).
- Todos os ICs de 95% vêm de bootstrap percentil com 2.000 reamostragens.

**Números: segmentação (Trilha B, Dice médio nas 162 `Bleeding`)**

| Modelo | Dice [IC 95%] | FP nas 664 Normal | HD95 |
|---|---|---|---|
| U-Net | 0,8313 [0,8029; 0,8569] | 0,0286 | 7,92 mm |
| nnU-Net | 0,8303 [0,7997; 0,8587] | 0,0196 | 8,14 mm |

**Números: classificação (Trilha A)**

| Tarefa | Sensibilidade | Especificidade | AUC |
|---|---|---|---|
| Binária, teste | 0,961 | 0,980 | 0,995 |
| Ternária, teste (macro) | 0,968 | 0,984 | 0,995 |
| Subtipo, teste | 0,944 | 0,994 | 0,999 |
| Binária, externo | 0,900 | 0,938 | 0,981 |

---

## Retorno 6 (01/12 a 02/12/2026): auditoria acha vazamento entre pacientes

**Feito**
- Auditoria independente da Trilha A. Recalculou tudo a partir dos logits: **as contas estão
  certas** e o teste foi lido uma vez só.

**Problema central**
- A base não tem PatientID, então o split v1 foi feito **por imagem**. Com isso, fatias vizinhas
  do mesmo paciente caíram no treino e no teste.
  - 193 das 994 imagens de teste têm uma "gêmea" no treino (correlação ≥ 0,95).
  - Por classe: Normal 8%, Ischemia 45%, Bleeding 40%.
  - Nessas 193 imagens, o modelo **não errou nenhuma**.
  - Um classificador sem aprendizado, que só copia o rótulo da imagem de treino mais parecida,
    acerta 93% no teste.
- O conjunto externo também compartilha pacientes com o treino: 33 das 200 imagens têm gêmea no
  treino, e 3 pares do mesmo paciente foram confirmados visualmente.

**Efeito medido sem reler o teste** (mesmo modelo e mesmo limiar, só tirando as imagens com gêmea)

| Tarefa | Sensibilidade com todas | Sensibilidade sem gêmeas |
|---|---|---|
| Binária | 0,961 | 0,932 |
| Ternária, linha Ischemia | 0,958 | 0,925 |
| Subtipo | 0,944 | 0,907 |
| Binária, externo | 0,900 | 0,868 |

**Decisões**
- **Caminho B:** refazer o split agrupando as imagens por pseudo-paciente e retreinar os 5 modelos
  **com os mesmos hiperparâmetros**. Isso virou a Fase 06.1.
- O v2 vira o resultado principal do artigo. O v1 vira análise secundária, junto com a explicação
  da revisão.
- O teste v1 **não é relido** por modelo nenhum.
- O critério de agrupamento é calibrado só em treino e validação, por auditoria visual às cegas.
- O IC principal continua por imagem, e o IC por pseudo-paciente entra como análise de
  sensibilidade.
- Um registro global de leituras impede reler qualquer teste.
- Imagens internas do mesmo paciente de uma imagem externa saem do pool interno (precedente D-23).

**Planejamento da 06.1**
- 18 planos em 10 ondas, aprovados pelo verificador.
- Pontos de decisão da pesquisadora:
  - julgar os 60 pares;
  - aprovar τ e o gate;
  - decidir sobre o externo, só se as exclusões passarem de 10% das imagens com lesão;
  - congelar o split v2;
  - autorizar as duas noites de GPU;
  - aprovar as tabelas v2.
