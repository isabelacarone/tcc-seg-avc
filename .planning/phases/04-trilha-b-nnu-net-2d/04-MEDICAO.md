# Medição da rodada de 1 época — Trilha B nnU-Net 2D

Rodada de medição executada em **2026-11-15**, antes de comprometer a noite de GPU. Comando,
numa única invocação de shell:

```bash
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet nnUNetv2_train 501 2d 0 \
  -tr nnUNetTrainer_1epoch -p nnUNetPlans_6GB --npz
```

O `--npz` entra **já aqui**, e não só na rodada longa: é ele que grava os mapas de probabilidade,
e é o passo que mais pesa na validação. Medir sem ele mediria outra coisa.

Artefatos da medição (fora do git, em `C:\dev\uvv\tcc-runs\nnunet\`):

- `medicao/base_ociosa.csv` — leitura da linha de base
- `medicao/vram_1epoca.csv` — polling de 1 s, 374 amostras
- `results/Dataset501_AVCTC2D/nnUNetTrainer_1epoch__nnUNetPlans_6GB__2d/fold_0/` — log, checkpoints,
  `validation/` com 997 `.nii.gz` + 997 `.npz`

## Configuração que o nnU-Net escolheu

| Item | Valor |
|---|---|
| `patch_size` | `[512, 512]` |
| `batch_size` | `8` |
| `batch_dice` | `true` |
| arquitetura | `PlainConvUNet`, 8 estágios, `features_per_stage = (32, 64, 128, 256, 512, 512, 512, 512)` |
| normalização | `CTNormalization`, `use_mask_for_norm = [false]` |
| plano | `nnUNetPlans_6GB` (`-gpu_memory_target 5.5`) |

A grade continua 512×512 (`original_median_shape_after_transp == [1, 512, 512]`,
`median_relative_size_after_cropping == 1.0`): a reamostragem e o `crop_to_nonzero` são no-op,
como a D-49/D-54 exigem.

## VRAM — medida por polling externo de `nvidia-smi`

**`LIMITE_VRAM_MIB = 5632`** (5,5 GiB dos 6.144 MiB da RTX 2060). A regra é sobre o **pico
total** lido pelo polling, porque é ele que determina o OOM: a placa não distingue quem alocou.

| Grandeza | Valor (MiB) | Janela de carimbos | Amostras | Margem p/ 5.632 | Margem p/ 6.144 |
|---|---|---|---|---|---|
| `base_ociosa_mib` | **0** | 18:44:23 | 1 | — | — |
| `pico_treino_mib` | **4.587** | 18:44:52 – 18:47:35 (pico às 18:44:57) | 163 | **1.045** (18,6%) | 1.557 (25,3%) |
| `pico_validacao_mib` | **1.683** | 18:47:38 – 18:50:35 (pico às 18:47:39) | 177 | 3.949 (70,1%) | 4.461 |
| `pico_total_mib` | **4.587** | rodada inteira | 374 | 1.045 | 1.557 |

**Os dois picos são números diferentes, e é esse o ponto da medição.** Aqui a ordem se inverteu
em relação à Phase 3: o pico veio do **treino** (batch 8 de 512×512), não da validação. A
`perform_actual_validation` roda caso a caso, com batch efetivo 1, e custou menos de 1,7 GiB —
o que importa porque ela roda com `perform_everything_on_device=True` e **não expõe flag para
mudar**: um estouro ali aconteceria *depois* das 250 épocas, com o treino todo gasto (P8). Esse
risco está medido e descartado.

`base_ociosa_mib = 0` porque a RTX 2060 não está desenhando o desktop — logo
`pico_do_nnunet ≈ pico_total`, sem a correção que a linha de base existe para permitir.

**Reconciliação com a Phase 3, com a ressalva escrita:** a U-Net de referência marcou 4,95 GiB,
mas aquilo era `torch.cuda.max_memory_reserved()` — reserva **do nosso processo** —, e aqui é
`memory.used` da **placa inteira**. São grandezas diferentes e os números não se comparam
diretamente; entram só como ordem de grandeza. O que se herda da Phase 3 é a recomendação
**operacional**, que continua valendo: não usar a máquina durante a rodada longa.

**Limitação do método, registrada e não escondida:** o polling de 1 s **pode perder um pico
transitório** — uma alocação que dure menos que o intervalo de amostragem não aparece. Os
números acima são, portanto, um **limite inferior** do pico real, e o erro cai para o lado
perigoso. É parte do motivo de o limite ser 5.632 e não 6.000: a folga de ~500 MiB é, em
parte, orçamento para o que o polling não viu. Foram colhidas **374 amostras** (um CSV vazio
daria pico 0 e passaria verde sem ter medido nada — o `<verify>` exige `NR >= 10`).

## Tempo

| Fase | Medido |
|---|---|
| Época de treino (250 iterações) | **162,8 s** (log: `Epoch time: 162.8 s`) |
| Validação final dos 997 casos, com `--npz` | **≈ 176 s** (18:47:38 → 18:50:34) |
| Rodada inteira, incluindo partida | 6 min 13 s (18:44:23 → 18:50:36) |

### Extrapolação para 250 épocas (D-53)

```
250 × 162,8 s + 176 s = 40.876 s ≈ 11 h 21 min
```

Contra a estimativa de **~10 h** da D-53: a medição confirma a ordem de grandeza e fica ~14%
acima. A primeira época inclui aquecimento (compilação de kernels, aquecimento dos workers de
augmentação), então o valor real por época nas seguintes tende a ser igual ou menor — a
extrapolação é conservadora para cima.

## Atualizações e amostras, para o artigo

| | nnU-Net 2D (250 épocas) | U-Net de referência (Phase 3) | razão |
|---|---|---|---|
| atualizações | 250 × 250 = **62.500** | 65 × 375 = 24.375 | **2,6×** |
| amostras apresentadas | 62.500 × 8 = **500.000** | 97.500 | 5,1× |

É esse 2,6× que sustenta, no artigo, a frase "o nnU-Net não foi subtreinado em relação ao
baseline".

## RAM do sistema

| Item | Valor |
|---|---|
| RAM total da máquina | 32.530 MiB |
| RAM livre, ociosa | 13.648 MiB |
| Pico de RAM durante a rodada | **não capturado** |

O polling de RAM falhou: `wmic` **não existe** nesta instalação do Windows 11 (foi removido nas
builds 26xxx), e o CSV saiu com a segunda coluna vazia. O número não está estimado nem
inventado — está declarado como não medido. A forma que funciona aqui, para quem for remedir:

```bash
powershell -NoProfile -Command "\$o=Get-CimInstance Win32_OperatingSystem; \
  '{0},{1}' -f [int](\$o.TotalVisibleMemorySize/1024), [int](\$o.FreePhysicalMemory/1024)"
```

Evidência indireta sobre `nnUNet_n_proc_DA=4`: a rodada completa — treino **e** validação dos
997 com `--npz` — terminou com `exit=0`, sem `MemoryError`, sem queda de worker e sem swap
perceptível, numa máquina com 32 GiB e ~13,6 GiB livres. O valor 4 fica mantido; o default de
12 workers `spawn` continua sendo o que a guarda existe para impedir.

## Saúde da rodada

- `This split has 1500 training and 997 validation cases` no log, e **nenhuma** linha
  `Creating new 5-fold` / `I am now creating a random split`: o `splits_final.json` congelado
  foi o que o framework de fato usou (D-52).
- `validation/` com **997** `.nii.gz` e **997** `.npz`.
- `Mean Validation Dice: 0,1704` após **uma** época — número sem valor científico, registrado
  apenas como sinal de que o caminho inteiro executou e produziu predição não trivial.

## Decisão que estes números habilitam

O pico de treino (4.587 MiB) e o de validação (1.683 MiB) estão **ambos abaixo** de
`LIMITE_VRAM_MIB = 5632`. A condição de parada do plano não disparou: a opção
`replanejar-vram` **não é necessária**. O que resta é a escolha de orçamento de épocas, que é
da usuária — ver o checkpoint do plano 04-02.

## Autorização da usuária (checkpoint do 04-02, 2026-11-15)

Opção escolhida: **`manter-250`** — lançar a rodada longa com `nnUNetTrainer_250epochs`, como a
D-53 decidiu. Os números medidos sustentaram a escolha: pico de treino de 4.587 MiB contra o teto
de 5.632 MiB (18,6% de margem), pico de validação de apenas 1.683 MiB e 162,8 s/época →
≈ 11 h 21 min. A opção `replanejar-vram` foi explicitamente dispensada, e o orçamento de épocas
não foi reduzido: o argumento de 2,6× atualizações contra a U-Net de referência fica intacto.

**O nome do plano não mudou: `nnUNetPlans_6GB`.** É daqui que o plano 04-03 o lê, para o `-p` e
para os caminhos de `$nnUNet_results` (`<trainer>__nnUNetPlans_6GB__2d`).

Os três operacionais, confirmados pela usuária antes da noite de máquina:

1. `C:\dev\uvv\tcc-runs` **excluído do Microsoft Defender** — feito pela usuária e confirmado. É a
   mitigação do modo de queda conhecido (antivírus segurando handle num `.b2nd` durante o export
   de segmentação).
2. A máquina **não será usada** durante as ~11h20 da rodada — a recomendação operacional herdada
   da Phase 3.
3. Disco: **252 GiB livres** em `C:`, folga ampla para `nnUNet_results` mais os `.npz` dos 997.

A rodada longa **não foi lançada neste plano**: ela e seus artefatos pertencem ao plano 04-03.
