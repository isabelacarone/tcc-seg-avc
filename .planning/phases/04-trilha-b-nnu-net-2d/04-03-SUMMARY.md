---
phase: 04-trilha-b-nnu-net-2d
plan: 03
subsystem: execucao-de-referencia-nnunet
tags: [nnunet, seg-03, d-45, d-52, d-55, d-56, d-57, exportador, phase-5]
requires: ["04-01", "04-02"]
provides:
  - "execucao de referencia do nnU-Net 2D: 250 epocas sobre a particao congelada"
  - "997 predicoes de validacao em `$TCC_EXECUCAO_NNUNET`, no mesmo formato das da U-Net"
  - "`predicoes.json` superconjunto das 14 chaves da U-Net, com o contrato do limiar nulo"
  - "`test_artefatos_treino_nnunet.py` — camada 3 da D-52 e nao-existencia de pos-processamento"
  - "artefatos citaveis versionados em `04-experimentos/configuracoes/nnunet/treino/`"
affects: ["Phase 5"]
key-files:
  created:
    - 04-experimentos/nnunet_trilha_b/exportar_predicoes.py
    - 04-experimentos/testes/test_exportar_predicoes_nnunet.py
    - 04-experimentos/testes/test_artefatos_treino_nnunet.py
    - 04-experimentos/configuracoes/nnunet/treino/
  modified:
    - 04-experimentos/treinamento/inferencia.py
    - 04-experimentos/testes/conftest.py
    - 04-experimentos/testes/test_splits_nnunet.py
---

> Errata (CR-01, 2026-11-17): esta rodada foi treinada sobre a conversão do 04-02, que rotulava
> como hemorragia 171 imagens Ischemia da validação. Estão INVALIDADOS: a rodada de 250 épocas,
> o Dice de sanidade 0,3925, as 997 predições exportadas e a janela [9, 88] HU citada abaixo. Os
> artefatos foram para a quarentena (`tcc-runs/nnunet/invalidado-cr01/`, git
> `treino-invalidado-cr01/`, `D:\tcc-runs-arquivo\nnunet-250epocas-fold0\INVALIDADO-CR01.txt`).
> Ver 04-07/04-09 e `04-experimentos/configuracoes/nnunet/PROVENIENCIA.md`.

# 04-03 — Execucao de referencia do nnU-Net 2D

## O que ficou pronto

250 epocas treinadas na RTX 2060, validacao embutida sobre os 997 `val_keys` do split
congelado, e as predicoes exportadas para o contrato que a Phase 5 consome.

| Fato | Valor |
|---|---|
| Trainer / plano / configuracao | `nnUNetTrainer_250epochs` / `nnUNetPlans_6GB` / `2d`, fold 0 |
| Checkpoint publicado | `checkpoint_final.pth`, epoca 250 (D-56) |
| Tempo por epoca | 141,7 s no trecho final (medicao previa: 162,8 s — a extrapolacao era conservadora) |
| Dice do `summary.json` do nnU-Net | 0,3925 — **sanidade, nunca resultado** (P5) |
| Predicoes exportadas | 997, pareadas 1:1 com as da U-Net por `(grupo, id)` |
| Pos-processamento | nenhum artefato sob `$nnUNet_results` (D-45, provado por teste) |

## A rodada caiu duas vezes, e isso e proveniencia

| Log | Epocas | Fim | O que houve |
|---|---|---|---|
| `..._00_05_11` | 0 → 184 | 16/11 07:24 | parada deliberada para liberar a maquina |
| `..._12_01_44` | 150 → 200 | 16/11 14:08 | retomada de `checkpoint_latest` (epoca 150): **34 epocas refeitas** |
| `..._22_50_32` | 200 → 208 | 16/11 23:10 | morte silenciosa dos workers; correlaciona com o Windows Update (23:02–23:11), causa nao provada |
| `..._23_14_53` | 200 → 249 | 17/11 01:17 | retomada final, concluiu sozinha |

Todas as retomadas foram com `--c`, de `checkpoint_latest.pth`, que e gravado a cada 50 epocas —
daí o custo de 34 e de 8 epocas refeitas. Os quatro logs estao versionados inteiros: cada um
contem `"Using splits from existing split file"` e `"This split has 1500 training and 997
validation cases."`, e **nenhum** contem `"Creating new 5-fold"` ou `"I am now creating a
random"`. E a camada 3 da D-52, por artefato do proprio nnU-Net.

## Contrato de handoff para a Phase 5

As predicoes do nnU-Net tem `limiar: null`. A Phase 5 **nao pode** fazer `float(meta["limiar"])`.

```python
metodo = meta.get("metodo_de_decisao", "limiar")   # ausente => U-Net (legado)
calibrado = meta.get("limiar_calibrado", True)     # ausente => limiar calibrado
```

`limiar` so e numerico quando `calibrado` e `True`. O contrato e **de ausencia**: so o nnU-Net
grava `metodo_de_decisao` e `limiar_calibrado`; a U-Net segue com as mesmas 14 chaves de sempre,
e o artefato dela de 14/11 ja esta em disco assim. `meta["metodo_de_decisao"]` direto levanta
`KeyError` sobre o artefato da U-Net.

Pareamento: por `(grupo, id)` do `predicoes.csv`. Os dois conjuntos sao identicos (997 casos),
provado por teste e nao suposto.

## As seis assimetrias deliberadas entre as arquiteturas

Um revisor que encontre qualquer uma delas sem explicacao assume descuido.

1. **Canais de entrada (D-49):** a U-Net ve duas janelas do protocolo; o nnU-Net ve um canal
   normalizado por ele, com clipe efetivo em **[9, 88] HU** (D-58).
2. **Negativas (D-51):** fixas na U-Net, resorteadas por epoca no nnU-Net.
3. **Orcamento de iteracoes (D-53):** 62.500 contra 24.375 — razao de 2,6x.
4. **TTA por espelhamento (D-55):** ligado so no nnU-Net.
5. **Spacing uniforme (D-54):** desliga a normalizacao de resolucao do nnU-Net.
6. **Selecao de checkpoint (D-56):** `checkpoint_final` por epoca contra `melhor.pth` por Dice
   de validacao inteira.

## Limitacoes declaradas

- **Sem determinismo bit a bit (D-57).** O `nnunetv2` 2.8.1 nao chama `manual_seed` em nenhum
  ponto do caminho de treino e liga `cudnn.benchmark = True` deliberadamente. A D-42, que a
  Phase 3 provou para a U-Net, **nao tem equivalente possivel** aqui. A proveniencia desta fase
  e documental (`plans.json`, `dataset_fingerprint.json`, logs, `debug.json`), nao reprodutiva.
  Um teste de identidade byte a byte seria intermitente — pior que nao existir.
- **Vazamento da estatistica de intensidade da validacao** para o fingerprint, inevitavel no
  metodo do framework.
- **Ausencia de limiar calibrado no nnU-Net** — assimetria que desta vez favorece a U-Net.
- **"Epoca" do nnU-Net nao e uma passada pelo dataset** (sao 250 iteracoes fixas). Qualquer
  figura comparativa usa atualizacoes ou amostras no eixo x, nunca epocas.
- **O Dice 0,3925 do `summary_validacao_nnunet.json` nao e comparavel ao 0,8487 da U-Net.** Sao
  convencoes diferentes de agregacao e de caso vazio, de implementacoes diferentes. A comparacao
  legitima e trabalho da Phase 5, que le as mascaras das duas arquiteturas pelo mesmo caminho e
  aplica uma unica convencao.

## Desvio do plano

O guard de AST da D-22 (`test_splits_nnunet.py`) barrava a substring `importlib` em qualquer
modulo da fase, e a Tarefa 1 precisava de `importlib.metadata.version("nnunetv2")` — o
`nnunetv2` nao expoe `__version__`. A guarda foi **estreitada para o que ela defende**: chamadas
a `import_module`/`__import__` e imports de `importlib` que nao sejam `metadata`. Ficou mais
estrita contra a evasao real e deixou de punir leitura de metadados. Commit `cd9e5fb`.

## Arquivamento

`D:\tcc-runs-arquivo\nnunet-250epocas-fold0\` — checkpoints, logs, `debug.json`, `progress.png`
e a pasta `execucao-referencia` inteira (1.996 arquivos, 1,3 GB). Verificado por md5, caso a
caso. Os `.npz` crus da validacao ficaram fora: sao regeneraveis a partir do checkpoint.

## Checkpoint da Tarefa 4 — aprovado em 2026-11-17

A usuaria conferiu os cinco itens do `how-to-verify` e aprovou. Evidencia visual do item 3 em
`04-checkpoint-mascaras.png` (validacao, janela de sangue): as duas arquiteturas estao na mesma
grade 512×512 e casam com a referencia na maior lesao (Dice 0,971 / 0,972); nos casos pequenos
cada uma vence uma (13780 a favor da U-Net, 12512 a favor do nnU-Net) e ambas falham no 16124,
junto a base do cranio. Nada indica normalizacao errada. Tempo real de 141,7 s/epoca contra os
162,8 s medidos no 04-02, e janela efetiva do fingerprint confirmada em [9, 88] HU (D-58).
Os Dice por caso da figura sao sanidade, nao resultado (P5).
