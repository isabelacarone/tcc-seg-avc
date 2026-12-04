# 04-experimentos: modelos, arquiteturas e treino

Este documento explica quais redes o TCC usa em cada etapa, como cada uma é montada e treinada, e
onde está o código. Serve de referência para colegas e para agentes que trabalham no repositório.
Os dados que alimentam cada rede estão descritos em [02-dados/README.md](../02-dados/README.md).

## Visão geral

| Etapa | Modelo | Tarefa | Tipo de AVC | Entrada | Saída |
|---|---|---|---|---|---|
| Trilha B (eixo principal) | **U-Net de referência**, escrita no repositório | segmentação | hemorrágico | 2 canais (janelas 40/80 e 80/200), 512×512 | máscara de hemorragia (2 classes por pixel) |
| Trilha B (eixo principal) | **nnU-Net 2D** (`nnunetv2` oficial) | segmentação | hemorrágico | 1 canal (HU cru, normalização própria), 512×512 | máscara de hemorragia |
| Trilha A (secundária) | **ResNet-50** pré-treinada no ImageNet | classificação binária | AVC (isquêmico ou hemorrágico) × normal | 3 canais (40/80, 80/200 e 32/8), 512×512 | 2 classes |
| Trilha A (secundária) | ResNet-50 | classificação ternária | normal / isquêmico / hemorrágico | idem | 3 classes |
| Trilha A (secundária) | ResNet-50 | classificação de subtipo | isquêmico × hemorrágico, só imagens com AVC | idem | 2 classes |

- **A segmentação é só de hemorragia.** A U-Net e o nnU-Net competem na mesma tarefa, com os
  mesmos splits, e são comparados de forma pareada. A isquemia aparece apenas na classificação.
- **Protocolo v2 (Fase 6.1):** os cinco modelos são retreinados no split v2 com **os mesmos
  hiperparâmetros** do v1. Os YAMLs `*-v2.yaml` só mudam o split, as exclusões e o nome do
  experimento, e isso é verificado por teste.

## Entradas: janelas de HU

A tomografia está em unidades Hounsfield (HU). Uma "janela" recorta uma faixa de HU e a leva para
[0, 1], realçando um tipo de tecido. Cada janela vira um canal de entrada.

| Janela | Centro / largura | Para que serve | U-Net | ResNet-50 | nnU-Net |
|---|---|---|:-:|:-:|:-:|
| Parênquima | 40 / 80 HU | contraste do tecido cerebral; a hemorragia aguda aparece clara | canal 0 | canal 0 | não |
| Ampla | 80 / 200 HU | contexto de osso e de sangue mais denso | canal 1 | canal 1 | não |
| *Stroke window* | 32 / 8 HU | realça a pequena perda de densidade da isquemia (Lev et al., *Radiology*, 1999) | não | canal 2 | não |

O nnU-Net recebe o HU cru num canal só. A normalização dele (`CTNormalization`) recorta a
intensidade nos percentis 0,5 e 99,5 dos pixels de hemorragia, [16, 89] HU no v2, e depois
padroniza.

## U-Net de referência (Trilha B)

Código: `treinamento/modelo.py`, `perdas.py`, `laco.py`, `conjunto_dados.py`, `metricas.py` e
`inferencia.py`. Configuração: `configuracoes/unet-base-v2.yaml`.

**Arquitetura** (escrita no repositório, sem pré-treino):

```
entrada 2×512×512
 └ bloco 32 ──────────────────────────────────────────────┐
    └ ↓ bloco 64 ──────────────────────────────────────┐   │
       └ ↓ bloco 128 ───────────────────────────────┐   │   │
          └ ↓ bloco 256 ─────────────────────────┐   │   │   │
             └ ↓ bloco 512 ───────────────────┐   │   │   │   │
                └ ↓ fundo 512 (16×16)          │   │   │   │   │
                   ↑ concat → bloco 512 ───────┘   │   │   │   │
                      ↑ concat → bloco 256 ─────────┘   │   │   │
                         ↑ concat → bloco 128 ───────────┘   │   │
                            ↑ concat → bloco 64 ──────────────┘   │
                               ↑ concat → bloco 32 ────────────────┘
                                  └ conv 1×1 → 2 logits por pixel
```

- **Bloco:** [conv 3×3 → InstanceNorm → LeakyReLU(0,01)] × 2. Usa InstanceNorm em vez de BatchNorm
  porque o batch é pequeno (D-33).
- **Profundidade:** 5 reduções por max-pooling (512 → 16 pixels de lado). O fundo mantém 512
  canais.
- **Subidas:** convolução transposta 2×2.
- **Saída:** 2 classes (fundo, hemorragia), em logits. A softmax é aplicada na perda e na
  inferência.
- **Tamanho:** 20,61 milhões de parâmetros, com inicialização Kaiming.

**Treino**

| Item | Valor |
|---|---|
| Perda | 0,5 × entropia cruzada ponderada + 0,5 × Dice suave. O peso da hemorragia é a razão fundo/hemorragia do lote, limitada a [1, 20] |
| Otimizador | Adam, taxa 1e-4 |
| Redução da taxa | ReduceLROnPlateau sobre o Dice de validação, fator 0,5, paciência 7 |
| Épocas | até 100, com parada após 15 épocas sem melhora do Dice de validação |
| Batch | 4, com precisão mista (AMP) no passo de treino |
| Amostragem | toda época vê todas as `Bleeding` do treino e o mesmo número de `Normal`, sorteadas de novo a cada época (semente 42 + época) |
| Augmentação | flip horizontal, rotação de ±10° e escala de 0,9 a 1,1, cada uma com p = 0,5, aplicadas sobre o HU. Sem augmentação de intensidade |
| Melhor época | maior Dice médio por imagem nas `Bleeding` da validação, com limiar 0,5 |
| Memória de GPU | pico de 3,76 GiB no treino e 4,8 GiB na validação (FP32) |

**Calibração do limiar e inferência**
- Depois do treino, o `melhor.pth` é recarregado e o limiar que transforma probabilidade em
  máscara é escolhido numa grade de 0,05 a 0,95, com passo 0,01. O critério é o maior Dice médio
  por imagem na validação, e o empate vai para o maior limiar. O limiar fica gravado no checkpoint
  e não pode ser passado pela linha de comando.
- A inferência é determinística (mesma entrada, mesmos bytes) e não tem pós-processamento nem TTA.
- Resultado no split v2 (2026-12-04): melhor época 26, Dice de validação 0,8151 e limiar 0,87.

## nnU-Net 2D (Trilha B)

Código: `nnunet_trilha_b/` (conversão, split imposto e exportação das predições) e
`01-ambiente/rodada_noturna_nnunet.sh`. Artefatos citáveis: `configuracoes/nnunet-v2/`
(`plans.json`, `dataset.json`, `dataset_fingerprint.json`, `PROVENIENCIA.md`).

O nnU-Net configura sozinho a rede e o treino a partir dos dados. O TCC usa o framework oficial
sem mudar a arquitetura. As únicas intervenções são o plano, que cabe em 6 GB, o número de épocas
e o split imposto.

| Item | Valor |
|---|---|
| Versão | `nnunetv2` 2.8.1, configuração `2d`, dataset `Dataset502_AVCTC2D` (v2); o v1 é `Dataset501` |
| Plano | `nnUNetPlans_6GB`, gerado com alvo de 5,5 GB de GPU |
| Arquitetura | `PlainConvUNet` com 8 estágios: 32, 64, 128, 256, 512, 512, 512 e 512 canais; 2 convoluções 3×3 por estágio, InstanceNorm e LeakyReLU, sem dropout |
| Patch e batch | 512×512 (a imagem inteira), batch 8 |
| Normalização | `CTNormalization`: recorte em [16, 89] HU e padronização (média 51,07, desvio 18,89), com estatísticas dos pixels de hemorragia de treino e validação |
| Trainer | `nnUNetTrainer_250epochs`: 250 épocas × 250 iterações. A perda (Dice + entropia cruzada com supervisão profunda), o SGD e o decaimento polinomial são os padrões do framework, não configurados aqui |
| Dados de treino | 664 `Bleeding` + 664 `Normal` num sorteio fixo (semente 42) |
| Split | fold único imposto pelo `splits_final.json`, que reproduz o split v2; a validação entra inteira |
| Checkpoint usado | `checkpoint_final` (época 250), não o "melhor" |
| Inferência | janela deslizante com TTA por espelhamento; decisão por argmax, sem limiar calibrado; sem pós-processamento |
| Memória e tempo | pico de 4.587 MiB no treino; cerca de 10 h para as 250 épocas |
| Determinismo | o framework não fixa semente, e isso é declarado como limitação |

## ResNet-50 (Trilha A)

Código: `treinamento/modelo_classificacao.py`, `laco_classificacao.py`,
`metricas_classificacao.py` e `execucao_classificacao.py`. Configurações:
`configuracoes/resnet50-{binaria,ternaria,subtipo}-v2.yaml`.

**Arquitetura:** a ResNet-50 do `torchvision`, com pesos do ImageNet (`IMAGENET1K_V1`). A última
camada é trocada por uma linear de 2048 entradas para o número de classes da tarefa. As 3 janelas
de HU ocupam o lugar dos 3 canais RGB, com a normalização do ImageNet aplicada em seguida.

| Tarefa | Classes | Imagens de treino (v2) | Peso de classe | Decisão |
|---|---|---|---|---|
| Binária | Normal = 0, AVC = 1 | 4.418 | inverso à frequência | limiar de Youden calibrado na validação |
| Ternária | Normal = 0, Ischemia = 1, Bleeding = 2 | 4.418 | inverso à frequência | argmax |
| Subtipo | Ischemia = 0, Bleeding = 1 | 1.425 (só imagens com AVC) | nenhum | limiar de Youden |

A base não tem rótulo de subtipo de hemorragia. Por isso o "subtipo" é isquêmico × hemorrágico.

**Treino**

| Item | Valor |
|---|---|
| Perda | entropia cruzada, com peso de classe calculado só no treino. Sem reamostragem: toda época vê todas as imagens |
| Otimizador | Adam com taxas diferentes por bloco: 1e-5 nas camadas iniciais e na `layer3`, 1e-4 na `layer4` e 1e-3 na camada final |
| Descongelamento progressivo | época 0: só a camada final treina; época 5: libera a `layer4`; época 10: libera a `layer3`. As camadas iniciais ficam congeladas |
| Redução da taxa | ReduceLROnPlateau sobre a AUC de validação, fator 0,5, paciência 5 |
| Épocas | até 50, com parada após 12 épocas sem melhora da AUC |
| Batch | 12, com AMP no treino e na validação |
| Augmentação | a mesma da U-Net, só no treino |
| Melhor época | maior AUC de validação (one-vs-rest macro na ternária) |
| Prazo | o lançador noturno passa `--prazo`: o treino para entre épocas se a próxima não couber até 07:45 |
| Memória de GPU | cerca de 3,3 GiB reservados com batch 12 a 512 px (`medicoes/vram_resnet50_512.md`) |

## O que vale para todos

- **Hardware:** NVIDIA GeForce RTX 2060 com 6 GB. É uma restrição dura, e por isso os batches são
  pequenos e o treino usa AMP. Os treinos longos rodam de madrugada, entre 18:30 e 08:00, por
  tarefa agendada (`01-ambiente/`).
- **Versões** (pinadas no `uv.lock`):
  - Python 3.12.15;
  - PyTorch 2.14.1+cu130 e torchvision 0.29.1+cu130;
  - nnunetv2 2.8.1;
  - scikit-learn 1.9.1, NumPy 2.5.4 e SciPy 1.18.1.
- **Semente 42** em `random`, NumPy, PyTorch e nos workers do DataLoader (`treinamento/sementes.py`).
  O treino não é determinístico bit a bit, porque o autotuner do cuDNN fica ligado (D-15). A
  inferência da U-Net é determinística.
- **Proveniência:** cada execução grava em `$TCC_RAIZ_SAIDA/<experimento>-<data>/`:
  - a configuração efetiva;
  - o commit e o estado da árvore do git;
  - o ambiente;
  - as métricas por época (`metricas.csv` e `.jsonl`);
  - os checkpoints `melhor.pth` e `ultimo.pth`.

  Nas rodadas que viram resultado, `--exigir-arvore-limpa` recusa treinar com código não
  commitado.

## Avaliação (`avaliacao/`)

O teste é lido uma única vez por modelo, só por estas CLIs (ver as regras em
[02-dados/README.md](../02-dados/README.md#regras-do-conjunto-de-teste)).

| Métrica | Trilha | Módulo | Observação |
|---|---|---|---|
| Dice médio por imagem e Dice agregado | B | `treinamento/metricas.py` | Dice por imagem sobre as `Bleeding`; vazio com vazio vale 1 |
| Taxa de falso positivo | B | `treinamento/metricas.py` | fração de imagens `Normal` com algum pixel predito |
| HD95 e ASSD (mm) | B | `avaliacao/distancias.py` | com o espaçamento efetivo de cada imagem; só quando predição e referência não são vazias, e o N é reportado |
| Erro de área (mm²) | B | `treinamento/metricas.py` | com sinal |
| AUC, sensibilidade, especificidade e acurácia | A | `treinamento/metricas_classificacao.py`, `avaliacao/avaliar_classificacao.py` | AUC one-vs-rest macro e por classe na ternária |
| Intervalos de confiança | A e B | `avaliacao/bootstrap.py` | bootstrap percentil 95%, 2.000 reamostragens, semente 42, por imagem; comparação pareada entre modelos; no v2, IC por pseudo-paciente como análise de sensibilidade |

## Mapa das pastas

| Pasta | Conteúdo |
|---|---|
| `auditoria-base/` | scripts descartáveis que auditaram a base (não seguir o estilo deles) |
| `preprocessamento/` | deduplicação, cache em HU, splits v1 e v2, pseudo-pacientes e auditoria às cegas |
| `integridade/` | geração e verificação do manifesto de hashes |
| `treinamento/` | U-Net e ResNet-50: configuração, dados, modelos, perdas, laços, métricas e inferência |
| `nnunet_trilha_b/` | ponte com o nnU-Net: conversão, split imposto e exportação |
| `avaliacao/` | leitura única do teste, métricas, bootstrap, registro de leituras e tabelas (`resultados/`) |
| `configuracoes/` | um YAML por experimento (v1 e `-v2`) e os artefatos citáveis do nnU-Net |
| `medicoes/` | medições de VRAM que fixaram os batches |
| `testes/` | suíte pytest (`smoke`, `base`, `gpu`) |

**Como treinar** (exemplo da U-Net v2):

```bash
source 01-ambiente/guarda_ambiente.sh && uv run python 04-experimentos/treinamento/execucao.py \
    --config 04-experimentos/configuracoes/unet-base-v2.yaml --exigir-arvore-limpa
```

As ResNets usam `treinamento/execucao_classificacao.py` com o YAML da tarefa. O nnU-Net roda pelo
agendador noturno, descrito no [README da raiz](../README.md).
