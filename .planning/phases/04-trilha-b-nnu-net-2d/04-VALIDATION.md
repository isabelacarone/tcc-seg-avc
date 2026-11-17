---
phase: 4
slug: trilha-b-nnu-net-2d
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-11-15
---

# Phase 4 — Validation Strategy

> Contrato de validação da fase, para amostragem de feedback durante a execução.
> Derivado de `04-RESEARCH.md` §`## Validation Architecture`.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.2.0 (grupo `dev` do `pyproject.toml`) |
| **Config file** | `pyproject.toml` → `[tool.pytest.ini_options]` (`pythonpath=["04-experimentos"]`, `testpaths=["04-experimentos/testes"]`, `addopts="-q --strict-markers"`) |
| **Quick run command** | `uv run pytest -q -k nnunet` |
| **Full suite command** | `source 01-ambiente/guarda_ambiente.sh && uv run pytest` |
| **Estimated runtime** | ~80 s (308 testes herdados da Phase 3 + os desta fase) |

**Marcadores.** Os três desta família já existem e estão declarados sob `--strict-markers`:
`smoke` (CPU, auto-contido), `gpu` (pula sem CUDA) e `cache` (exige cache materializado), mais o
`base` herdado da Phase 2. **Esta fase não declara marcador novo** — declara uma *opção* de linha
de comando, `--exigir-execucao` (ver abaixo), que é coisa diferente e mora em `pytest_addoption`.

**Fixtures.** `cache_sintetico` e `flags_torch_restaurados` são herdadas. Esta fase acrescenta
`dataset_nnunet_sintetico`, derivada do `cache_sintetico` — um mini-dataset nnU-Net convertido,
composto pelas funções reais de caminho (mesma regra da `cache_sintetico`: a fixture não pode
discordar do código que ela testa).

---

## Sampling Rate

- **Após cada commit de tarefa:** `uv run pytest -q -k nnunet`
- **Ao fim de cada onda:** `source 01-ambiente/guarda_ambiente.sh && uv run pytest` (suíte completa)
- **Antes de `/gsd-verify-work`:** suíte completa verde **e**
  `uv run pytest -q -k artefatos_treino_nnunet --exigir-execucao -rs` com **zero skips**
- **Latência máxima de feedback:** ~80 s

---

## O mecanismo anti-skip — por que esta fase precisa dele

Sete dos testes desta fase leem **artefatos de uma execução real** que só existe depois de uma
noite de GPU. O padrão herdado ("pula quando a base não existe") é correto para a suíte de
desenvolvimento e **errado como prova de critério**: um arquivo inteiro de testes que pula fica
verde sem ter rodado nada, e o critério 2 do ROADMAP — que existe justamente porque o nnU-Net
tem três modos de treinar na partição errada com o `splits_final.json` intacto no disco (§2.4) —
voltaria a ser uma declaração.

Duas regras, ambas em `conftest.py`:

1. **A execução tem nome FIXO.** `TCC_EXECUCAO_NNUNET` =
   `$TCC_RAIZ_SAIDA/nnunet/execucao-referencia`, exportada pela `01-ambiente/guarda_nnunet.sh`.
   Um destino com carimbo de tempo parece proveniência e na prática é o que torna o teste
   incapaz de achar o artefato. A data verdadeira mora no `predicoes.json` e no
   `training_log_*.txt`.
2. **`--exigir-execucao` transforma skip em erro**, com mensagem citando a variável e o caminho
   procurado. Há controle negativo do próprio mecanismo
   (`test_exigir_execucao_transforma_skip_em_erro`): sem ele, o modo estrito é só intenção.

---

## Per-Task Verification Map

| Entregável | Plano | Onda | Requisito | Decisão | Test Type | Automated Command | File Exists | Status |
|---|---|---|---|---|---|---|---|---|
| Guarda `guarda_nnunet.sh` exporta as 6 variáveis e falha fechado | 04-01 T1 | 1 | SEG-03 | D-05, D-12 | shell | `source 01-ambiente/guarda_nnunet.sh && test -n "$TCC_EXECUCAO_NNUNET"` | ❌ W0 | ⬜ pending |
| Fixture `dataset_nnunet_sintetico` | 04-01 T2 | 1 | — | — | fixture | `uv run pytest -q -k conversao_nnunet` | ❌ W0 | ⬜ pending |
| Conversão idempotente byte a byte | 04-01 T2 | 1 | SEG-03 / crit. 1 | — | unit | `uv run pytest -k test_conversao_e_idempotente_byte_a_byte` | ❌ W0 | ⬜ pending |
| `case_id` bijetivo e reversível sobre o CSV real | 04-01 T2 | 1 | SEG-03 / crit. 1 | — | unit (`base`) | `uv run pytest -k test_case_id_e_bijetivo_no_csv_real` | ❌ W0 | ⬜ pending |
| `channel_names == {"0": "CT"}` (espelho validado) | 04-01 T2 | 1 | SEG-03 / crit. 1 | D-49 | unit | `uv run pytest -k test_dataset_json_declara_ct` | ❌ W0 | ⬜ pending |
| Spacing (1,0; 1,0) em todo NIfTI | 04-01 T2 | 1 | SEG-03 / crit. 1 | D-54 | unit | `uv run pytest -k test_nifti_tem_spacing_uniforme` | ❌ W0 | ⬜ pending |
| HU `int16` preservado, label `uint8` em {0,1} | 04-01 T2 | 1 | SEG-03 / crit. 1 | D-49 | unit | `uv run pytest -k "test_imagem_preserva_hu_int16 or test_label_e_uint8"` | ❌ W0 | ⬜ pending |
| Sorteio das 750 `Normal` reproduzível com semente 42 | 04-01 T2 | 1 | SEG-03 | D-51, D-15 | unit | `uv run pytest -k test_selecao_de_negativas_e_reproduzivel` | ❌ W0 | ⬜ pending |
| `splits_final.json` com uma única entrada | 04-01 T3 | 1 | SEG-03 / crit. 2 | D-52 | unit | `uv run pytest -k test_splits_tem_uma_unica_entrada` | ❌ W0 | ⬜ pending |
| `train`/`val` == IDs do CSV congelado; interseção vazia | 04-01 T3 | 1 | SEG-03 / crit. 2 | D-52 | unit (`base`) | `uv run pytest -k "test_splits_batem_com_o_csv or test_splits_sem_intersecao"` | ❌ W0 | ⬜ pending |
| Zero IDs do split `teste`; `imagesTs` inexistente | 04-01 T2+T3 | 1 | PREP-06 | D-22 | unit (`base`) | `uv run pytest -k "test_nenhum_id_de_teste_nos_artefatos or test_imagesTs_nao_e_criado"` | ❌ W0 | ⬜ pending |
| Nenhum import de `avaliacao.dados_avaliacao` (AST) | 04-01 T3 | 1 | PREP-06 | D-22 | unit (AST) | `uv run pytest -k test_modulos_da_fase_nao_importam_a_avaliacao` | ❌ W0 | ⬜ pending |
| Grade preservada: `original_median_shape_after_transp == [1,512,512]` | 04-02 T1 | 2 | SEG-03 / crit. 1 | D-49, D-54 | artefato | `<verify>` da Tarefa 1 (assert em `nnUNetPlans_6GB.json`) | ❌ W0 | ⬜ pending |
| Plano default de 8 GB **não** existe | 04-02 T1 | 2 | SEG-03 | — | artefato | `test ! -e "$nnUNet_preprocessed/.../nnUNetPlans.json"` | ❌ W0 | ⬜ pending |
| `splits_final.json` propagado byte a byte (raw → preprocessed → git) | 04-02 T1 | 2 | SEG-03 / crit. 2 | D-52 | artefato | `cmp` triplo no `<verify>` da Tarefa 1 | ❌ W0 | ⬜ pending |
| Janela HU efetiva lida do fingerprint, em HU | 04-02 T1 | 2 | SEG-03 | D-58 | artefato | leitura registrada em `PROVENIENCIA.md` + checkpoint | ❌ W0 | ⬜ pending |
| Pico de VRAM (treino e validação) sob 5.632 MiB | 04-02 T2 | 2 | SEG-03 / crit. 3 | — | medição | `awk` sobre `vram_1epoca.csv` com `exit 1` acima do limite | ❌ W0 | ⬜ pending |
| `04-MEDICAO.md` com base ociosa e os dois picos separados | 04-02 T2 | 2 | SEG-03 / crit. 3 | — | artefato | `grep` por `base_ociosa_mib`/`pico_treino_mib`/`pico_validacao_mib` | ❌ W0 | ⬜ pending |
| `predicoes.csv` com `COLUNAS_PREDICOES` na ordem exata | 04-03 T1 | 3 | SEG-03 / crit. 3 | — | unit | `uv run pytest -k test_colunas_na_ordem_exata` | ❌ W0 | ⬜ pending |
| Caminhos relativos com `/` literal; coluna de probabilidade sempre presente | 04-03 T1 | 3 | SEG-03 / crit. 3 | — | unit | `uv run pytest -k "test_caminhos_relativos_com_barra_literal or test_coluna_de_probabilidade_sempre_existe"` | ❌ W0 | ⬜ pending |
| Máscara `uint8` ⊂ {0,1}, 512×512; probabilidade `float32` | 04-03 T1 | 3 | SEG-03 / crit. 3 | — | unit | `uv run pytest -k "test_mascara_e_uint8_em_zero_um or test_probabilidade_e_float32"` | ❌ W0 | ⬜ pending |
| `predicoes.json` ⊇ as 14 chaves da U-Net (asserção estrutural) | 04-03 T1 | 3 | SEG-03 / crit. 3 | — | unit | `uv run pytest -k test_predicoes_json_e_superconjunto_do_da_unet` | ❌ W0 | ⬜ pending |
| `limiar: null` + `limiar_calibrado: false` + `metodo_de_decisao: "argmax"` (contrato por **ausência**: a U-Net segue com 14 chaves) | 04-03 T1 | 3 | SEG-03 / crit. 3 | D-44 (não se aplica) | unit | `uv run pytest -k test_predicoes_json_diz_a_phase_5_como_tratar_o_limiar_nulo` | ❌ W0 | ⬜ pending |
| `pos_processamento: false`, `tta_espelhamento: true`, `checkpoint_final` | 04-03 T1 | 3 | SEG-03 | D-45, D-55, D-56 | unit | `uv run pytest -k test_predicoes_json_declara_as_assimetrias` | ❌ W0 | ⬜ pending |
| Exportador exercitado sobre a saída REAL de 1 época (997 linhas) | 04-03 T1 | 3 | SEG-03 / crit. 3 | — | integração | 3º `<automated>` da Tarefa 1 | ❌ W0 | ⬜ pending |
| Log pós-treino prova 1500/997 e ausência de split próprio | 04-03 T3 | 3 | SEG-03 / crit. 2 | D-52 | artefato (estrito) | `uv run pytest -k artefatos_treino_nnunet --exigir-execucao -rs` | ❌ W0 | ⬜ pending |
| `validation/` com 997 `.nii.gz` e 997 `.npz` | 04-03 T2+T3 | 3 | SEG-03 / crit. 3 | — | artefato (estrito) | mesmo comando | ❌ W0 | ⬜ pending |
| Nenhum artefato de pós-processamento sob `$nnUNet_results` | 04-03 T3 | 3 | SEG-03 | D-45 | artefato (estrito) | `uv run pytest -k test_sem_artefato_de_pos_processamento --exigir-execucao` | ❌ W0 | ⬜ pending |
| Pareamento `(grupo, id)` idêntico ao da U-Net | 04-03 T3 | 3 | SEG-03 / crit. 3 | — | artefato (estrito) | `uv run pytest -k test_pareamento_exato_com_as_predicoes_da_unet --exigir-execucao` | ❌ W0 | ⬜ pending |
| Controle negativo do modo estrito (por **subprocesso**: a flag é de sessão) | 04-03 T3 | 3 | — | — | unit | `uv run pytest -k test_exigir_execucao_transforma_skip_em_erro` | ❌ W0 | ⬜ pending |
| Guarda do teste congelado (herdada) | — | — | PREP-06 | D-22 | unit | `uv run pytest -k "recusa_split_teste or importa_avaliacao"` | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Mapa dos critérios do ROADMAP

| # | Critério | Como é provado | Precisa GPU? | Precisa base? |
|---|---|---|---|---|
| 1 | Base convertida com script versionado e auditável | Idempotência byte a byte + espelho do `dataset.json` + `conversao.csv` reversível, tudo sobre `cache_sintetico`; conferido sobre a base real no `<verify>` do 04-02 T1 | **não** (os testes) | **não** (os testes) |
| 2 | Splits 1:1, sem re-split interno | **Três camadas.** (1) testes unitários contra o CSV congelado; (2) o `assert` nativo de `_maybe_copy_splits_file`, obtido de graça por gravar o arquivo em `nnUNet_raw`; (3) `grep` no `training_log_*.txt` por `"This split has 1500 training and 997 validation cases."` e ausência de `"Creating new 5-fold"`/`"I am now creating a random"` | só a camada 3 | só a camada 3 |
| 3 | Treino completa em GPU local e predições saem no formato da avaliação | Contrato do exportador provado em unit sobre resultado sintético, **exercitado sobre a saída real da rodada de 1 época** antes da rodada longa, e fechado pelos testes de artefato em modo estrito | parcial | parcial |

**Por que a camada 3 não é redundante com a 1.** Os três modos de falha da §2.4 produzem um
`splits_final.json` perfeito no disco e um treino em outra partição: arquivo ausente no momento
do treino (gera 5 folds próprios), `fold >= len(splits)` (faz um 80:20 aleatório e **não é
erro**) e `fold == "all"` (`val_keys = tr_keys`). Nenhum deles é detectável inspecionando o
arquivo. Só o log do próprio trainer sabe o que ele fez.

**Por que não há teste de determinismo byte a byte.** O `nnunetv2` 2.8.1 não chama
`manual_seed`/`np.random.seed` em nenhum ponto do caminho de treino e liga `cudnn.benchmark=True`
/ `deterministic=False` deliberadamente (`run_training.py:195-197`). A D-42, provada na Phase 3
para a U-Net, **não tem equivalente possível** aqui (D-57); o teste seria intermitente, e um
teste intermitente é pior que a ausência registrada. A proveniência desta fase é **documental**
(`plans.json`, `dataset_fingerprint.json`, `training_log`, `debug.json`), não reprodutiva. A
ausência está escrita na docstring do módulo de teste e vira linha de limitação no SUMMARY.

---

## Wave 0 Requirements

- [ ] `01-ambiente/guarda_nnunet.sh` com `TCC_EXECUCAO_NNUNET` de nome fixo (04-01 T1)
- [ ] Fixture `dataset_nnunet_sintetico` em `04-experimentos/testes/conftest.py`
- [ ] `pytest_addoption("--exigir-execucao")` + fixture que converte skip em erro, em `conftest.py`
- [ ] Constante `CHAVES_PREDICOES_JSON` extraída em `04-experimentos/treinamento/inferencia.py`
      (hoje o dicionário é literal inline, ~569-594) — pré-requisito da asserção estrutural.
      **O literal fica intocado**; a invariante `list(metadados) == list(CHAVES_PREDICOES_JSON)`
      é provada de fora, pelo smoke existente, e o `git diff` do arquivo deve mostrar **apenas**
      a constante nova
- [ ] `04-experimentos/testes/test_conversao_nnunet.py`
- [ ] `04-experimentos/testes/test_splits_nnunet.py`
- [ ] `04-experimentos/testes/test_exportar_predicoes_nnunet.py`
- [ ] `04-experimentos/testes/test_artefatos_treino_nnunet.py`

Nenhuma instalação de framework é necessária — pytest 9.2.0 já está no grupo `dev`. O
`uv sync --group nnunet` é dependência da fase, não da infraestrutura de teste: **nenhum teste
desta fase importa `nnunetv2`**.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|---|---|---|---|
| Curva de treino plausível | SEG-03 | Julgamento visual; uma curva que não sai do chão é sinal de normalização errada (typo em `channel_names` caindo em z-score) | Abrir `progress.png` da execução de referência (checkpoint do 04-03) |
| Dice do nnU-Net na faixa do da U-Net | SEG-03 | **Sanidade, nunca resultado** (P5): os números do artigo saem todos da Phase 5 | Comparar `summary_validacao_nnunet.json` com o 0,8487 de `tcc-runs/unet-base-20261115-202130/` |
| Máscaras das duas arquiteturas na mesma grade | SEG-03 | Inspeção visual lado a lado | Abrir 3-4 `.npy` de `predicoes/validacao/mascara/Bleeding/` das duas execuções |
| `C:\dev\uvv\tcc-runs` excluído do Defender | — | Ação da usuária no SO; antivírus segurando handle num `.b2nd` é modo conhecido de queda (§8.5) | Cobrado no `checkpoint:decision` do 04-02 |
| Orçamento de épocas à luz do tempo medido | SEG-03 / D-53 | Decisão de protocolo (muda uma frase do artigo), não de implementação | `checkpoint:decision` do 04-02, com a extrapolação na mão |

---

## Validation Sign-Off

- [x] Todo entregável tem verificação automatizada ou dependência declarada de Wave 0
- [x] Continuidade de amostragem: não há 3 entregáveis consecutivos sem verificação automatizada
- [x] Wave 0 cobre todas as referências MISSING
- [x] Nenhuma flag de watch mode
- [x] Latência de feedback < 80 s
- [x] Nenhum `<verify>` de artefato pode passar vacuamente: `--exigir-execucao` + `-rs`
- [x] `nyquist_compliant: true` na frontmatter

**Approval:** pending
