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

1. **Autorizar as duas noites de GPU do retreino v2** (plano 06.1-14, parado nesse ponto de
   decisão). Janela das 18:30 às 08:00.
   - Noite 1: U-Net e as três ResNets, com os YAMLs `*-v2`, cerca de 8h a 9h.
   - Noite 2: nnU-Net no `Dataset502`, cerca de 10h a 11h.
2. **Depois do retreino:** leitura única do teste v2 (948 imagens) por modelo, com o registro
   global de leituras, e as tabelas v2 das duas trilhas para aprovação.
3. **Com o orientador:** apresentar o achado de vazamento e a revisão do protocolo (v2 como
   resultado principal, v1 como análise secundária).
4. **Limitações a declarar no artigo:** `Bleeding` perde 11,73% das imagens da classe por
   contaminação com o externo (ver Retorno 7), e o split v2 tem desvio de -2,70 imagens em
   `Ischemia`/treino.

---

## Quais imagens cada rede vê no treino

Nenhuma rede treina com todas as imagens da base. A base tem 6.850 DICOM: 6.650 internas e 200 do
`External_Test`. Saem 20 duplicatas exatas, e sobram 6.630 internas.

Cada conjunto tem um papel:
- **Treino:** ajusta os pesos.
- **Validação:** escolhe a melhor época e o limiar.
- **Teste:** fica congelado e é lido uma única vez por modelo.
- **Externo:** só avaliação (Trilha A).

**Tamanho dos conjuntos internos**

| Conjunto | Split v1 (por imagem) | Split v2 (por pseudo-paciente) |
|---|---|---|
| Treino | 4.639 (Normal 3.098 / Ischemia 791 / Bleeding 750) | 4.418 (2.993 / 761 / 664) |
| Validação | 997 (664 / 171 / 162) | 947 (640 / 165 / 142) |
| Teste | 994 (664 / 168 / 162) | 948 (641 / 165 / 142) |
| Total | 6.630 | 6.313 (317 saem por contaminação com o externo) |

**O que cada rede usa do treino**

| Rede | Imagens de treino (v1 → v2) | Por quê |
|---|---|---|
| U-Net | As `Bleeding` (750 → 664) e o mesmo número de `Normal` por época, sorteadas de novo a cada época entre todas as `Normal` do treino | A tarefa é segmentar hemorragia. A `Ischemia` fica de fora porque é hipodensa e a hemorragia é hiperdensa (D-35 a D-37) |
| nnU-Net | As mesmas `Bleeding` e um sorteio **fixo** do mesmo número de `Normal` (1.500 → 1.328 casos) | O nnU-Net não aceita sorteio por época, então a amostra fica fixa (D-51) |
| ResNet binária e ternária | O treino inteiro (4.639 → 4.418) | Classificam as três classes |
| ResNet subtipo | Só as positivas, `Ischemia` + `Bleeding` (1.541 → 1.425) | Distinguem isquemia de hemorragia entre os casos com AVC |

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

---

## Retorno 7 (02/12 a 03/12/2026): execução da 06.1 até o split v2, CI e testes de GPU

**Feito**
- PR #9 (Fases 5 e 6, com o planejamento da 06.1) mergeado na `master` em 02/12. A 06.1 corre na
  `feature/fase-06.1-*`.
- Execução da 06.1 até o congelamento do split v2:
  - grafo de pseudo-pacientes, registro global de leituras e IC por pseudo-paciente no bootstrap;
  - auditoria às cegas dos 60 pares, julgada pela pesquisadora com as regras pré-registradas;
  - split v2 gerado e congelado (commit `dea9620`);
  - YAMLs `*-v2` que mudam só o split, e nnU-Net parametrizado para o `Dataset502`.

**Números**
- Gate D-71 **passou**, com τ = 0,90. Caminho B confirmado.
  - Ressalvas aprovadas: a condição (a) ficou no limite (10 de 11), e a faixa [0,93; 0,95) não foi
    monotônica.
- Diagnóstico da Trilha B v1, sem modelo novo: nas positivas do teste v1 que têm gêmea no treino, o
  Dice fica 0,04 a 0,07 mais alto.
- Externo (D-85, sem escalada):
  - 84 pseudo-pacientes e 317 imagens saem do pool interno, com 165 lesões (7,49% das lesões).
  - `Bleeding` perde 11,73% da própria classe.
  - O `External_Test` continua com 200 imagens.
- Split v2: 4.293 pseudo-pacientes, e o aceite D-75 passou sem falha. Os tamanhos estão na tabela
  "Quais imagens cada rede vê no treino".
- Testes na máquina local, com a GPU e a base real:
  - testes de GPU e da base (`-m "gpu or base"`): 17 passaram;
  - suíte completa: 995 passaram, 14 pularam e nenhum falhou, em 8m43s;
  - artefatos reais do nnU-Net (`--exigir-execucao`): 16 passaram.

**Problemas**
- O CI do PR #9 falhou no runner do mini PC. O Smart App Control do Windows bloqueia binários não
  assinados do venv (`pytest.exe`, `_openjpeg.pyd`) e não aceita exceção por arquivo.
  - Solução provisória: runner Windows hospedado pelo GitHub (583 passaram, 24 pularam).
  - Solução atual: runner self-hosted no Ubuntu do WSL2 do mini PC, sem essa trava e sem gastar
    minutos do GitHub. Os 5 testes que dependem do Agendador do Windows rodam só sob demanda, com
    `workflow_dispatch` e `windows: true`.
- O CI não tem GPU nem a base. Os testes que dependem delas pulam lá e são rodados na máquina local antes
  de cada merge.
