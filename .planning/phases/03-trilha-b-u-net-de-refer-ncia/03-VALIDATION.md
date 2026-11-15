---
phase: 3
slug: trilha-b-u-net-de-refer-ncia
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-11-13
---

# Phase 3 — Validation Strategy

> Contrato de validação da fase, para amostragem de feedback durante a execução.
> Derivado de `03-RESEARCH.md` §`## Validation Architecture`.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.2.0 (grupo `dev` do `pyproject.toml`) |
| **Config file** | `pyproject.toml` → `[tool.pytest.ini_options]` (`pythonpath=["04-experimentos"]`, `testpaths=["04-experimentos/testes"]`, `addopts="-q --strict-markers"`) |
| **Quick run command** | `uv run pytest -m "not gpu and not cache"` |
| **Full suite command** | `uv run pytest` |
| **Estimated runtime** | ~75 s (184 testes herdados + os desta fase; o smoke de CPU roda em segundos) |

**Marcadores.** Existe `base` (testes que leem a base real e pulam quando ausente). Esta fase
declara três novos em `pyproject.toml`: `smoke` (CPU, auto-contido), `gpu` (pula sem CUDA) e
`cache` (exige o cache materializado). **`--strict-markers` derruba a coleta inteira se um
marcador for usado sem ser declarado** — declarar antes de usar é tarefa de Wave 0, não de
limpeza posterior.

---

## Sampling Rate

- **Após cada commit de tarefa:** `uv run pytest -m "not gpu and not cache"`
- **Ao fim de cada onda:** `uv run pytest` (suíte completa)
- **Antes de `/gsd-verify-work`:** suíte completa verde, incluindo os marcados `gpu` na máquina
  com a RTX 2060
- **Latência máxima de feedback:** ~75 s

---

## Per-Task Verification Map

Os IDs de tarefa só existem depois que os PLAN.md forem escritos. O mapa abaixo é por
**entregável**, e o planner deve ancorar cada tarefa em uma destas linhas.

| Entregável | Plano | Onda | Requisito | Decisão | Test Type | Automated Command | File Exists | Status |
|---|---|---|---|---|---|---|---|---|
| Marcadores `smoke`/`gpu`/`cache` declarados | 03-01 | 0 | — | — | config | `uv run pytest --markers` | ❌ W0 | ⬜ pending |
| Fixture `cache_sintetico` (8 pares 64×64 + CSV sintético) | 03-01 | 0 | — | D-46 | fixture | `uv run pytest -m smoke` | ❌ W0 | ⬜ pending |
| Correção do YAML: chave única de split | 03-01 | 1 | PREP-06 | D-47 | unit | `uv run pytest -k config_split` | ❌ W0 | ⬜ pending |
| `canais_entrada == 2` no YAML | 03-01 | 1 | PREP-02 | D-32 | unit | `uv run pytest -k test_config_modelo_canais_entrada_igual_2` | ❌ W0 | ⬜ pending |
| `Dataset` sobre o cache + `montar_canais` | 03-01 | 1 | SEG-01 | D-32 | unit | `uv run pytest -k conjunto_dados` | ❌ W0 | ⬜ pending |
| `Sampler` 1:1, só `Bleeding` como positiva | 03-01 | 1 | SEG-01 | D-35, D-36, D-48 | unit | `uv run pytest -k test_sampler_usa_apenas_classe_bleeding_como_positiva` | ❌ W0 | ⬜ pending |
| `Sampler` resorteia entre épocas e repete a mesma época | 03-01 | 1 | SEG-01 | D-37 | unit | `uv run pytest -k test_sampler_resorteia_entre_epocas_e_repete_a_mesma_epoca` | ❌ W0 | ⬜ pending |
| Augmentação: mesma transformação ao par | 03-01 | 1 | PREP-04 | D-39, D-28 | unit | `uv run pytest -k test_augmentacao_aplica_a_mesma_transformacao_ao_par` | ❌ W0 | ⬜ pending |
| Augmentação: pad em `HU_MINIMO` | 03-01 | 1 | PREP-01 | D-39 | unit | `uv run pytest -k test_augmentacao_preenche_com_hu_minimo` | ❌ W0 | ⬜ pending |
| U-Net: shapes, nº de parâmetros, `bias=False`, `affine=True` | 03-02 | 2 | SEG-01 | D-31, D-33, D-34 | unit | `uv run pytest -k modelo` | ❌ W0 | ⬜ pending |
| `metricas.py`: Dice médio por imagem positiva | 03-02 | 2 | SEG-02 | D-37 | unit | `uv run pytest -k test_metricas_dice_por_imagem_valores_conhecidos` | ❌ W0 | ⬜ pending |
| `metricas.py`: taxa de FP em negativas (≥1 px predito) | 03-02 | 2 | SEG-02 | D-37, D-45 | unit | `uv run pytest -k metricas_fp` | ❌ W0 | ⬜ pending |
| `COLUNAS_METRICAS` cobre FP e termos separados | 03-02 | 2 | SEG-02 | D-37 | unit | `uv run pytest -k test_colunas_metricas_cobrem_fp_e_termos_separados` | ❌ W0 | ⬜ pending |
| Parada antecipada dispara após a paciência | 03-02 | 2 | SEG-02 | D-40 | unit | `uv run pytest -k test_parada_antecipada_dispara_apos_paciencia` | ❌ W0 | ⬜ pending |
| Raiz de saída fora do repositório | 03-02 | 2 | SEG-02 | D-12 | unit | `uv run pytest -k raiz_saida` | ✅ | ⬜ pending |
| Dice sob AMP == fp32 para lesão mínima | 03-02 | 2 | SEG-01 | D-31 | unit (`gpu`) | `uv run pytest -m gpu -k test_dice_amp_igual_a_fp32_para_lesao_minima` | ❌ W0 | ⬜ pending |
| Checkpoint carrega com `weights_only=True` | 03-02 | 2 | SEG-02 | D-41 | unit | `uv run pytest -k test_checkpoint_carrega_com_weights_only_true` | ❌ W0 | ⬜ pending |
| Modelo reconstruído só a partir do checkpoint | 03-02 | 2 | SEG-04 | D-41, D-44 | unit | `uv run pytest -k test_modelo_reconstruido_so_do_checkpoint` | ❌ W0 | ⬜ pending |
| Calibração do limiar varre só a validação | 03-03 | 3 | SEG-04 | D-43, D-44 | unit | `uv run pytest -k calibracao` | ❌ W0 | ⬜ pending |
| Inferência idêntica byte a byte (CPU) | 03-03 | 3 | SEG-04 | D-42 | determinismo | `uv run pytest -k test_inferencia_identica_byte_a_byte_cpu` | ❌ W0 | ⬜ pending |
| Inferência idêntica byte a byte (CUDA, via subprocess) | 03-03 | 3 | SEG-04 | D-42 | determinismo (`gpu`) | `uv run pytest -m gpu -k test_inferencia_identica_byte_a_byte_cuda` | ❌ W0 | ⬜ pending |
| Smoke CPU fim a fim: treino → checkpoint → inferência → máscara | 03-03 | 3 | SEG-01, SEG-02, SEG-04 | D-46 | smoke | `uv run pytest -m smoke` | ❌ W0 | ⬜ pending |
| Guarda do teste congelado (herdada) | — | — | PREP-06 | D-22 | unit | `uv run pytest -k "recusa_split_teste or importa_avaliacao"` | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Mapa dos critérios do ROADMAP

| # | Critério | Como é provado | Precisa GPU? | Precisa cache? |
|---|---|---|---|---|
| 1 | Treino roda fim a fim em GPU local consumindo só treino/validação | Execução manual (`--set treino.epocas=2`) **+** guardas automáticas `test_carregador_recusa_split_teste` e o teste AST | sim (só a execução manual) | sim (só a execução manual) |
| 1b | *Proxy automatizado do critério 1* | `uv run pytest -m smoke` — mesma U-Net de 5 níveis, 64×64, 8 imagens sintéticas, 2 épocas | **não** | **não** |
| 2 | Curvas registradas, checkpoints fora do sync, parada aplicada | 5 testes unitários (colunas de métricas, parada antecipada, `melhor`/`ultimo.pth`, raiz de saída) | **não** | **não** |
| 3 | Inferência reprodutível (mesma entrada → mesma saída) | Duas execuções do **script** por `subprocess` + `np.array_equal`, em CPU e em CUDA | parcial (a versão CUDA pula sem GPU) | **não** |
| 4 | Smoke test em CPU passa | `uv run pytest -m smoke` — é literalmente o critério | **não** | **não** |

**Por que 64×64 e não um brinquedo menor:** 64 é divisível por 2⁵, então o smoke test exercita
a **mesma** U-Net de 5 níveis da D-33, sem ramificação de código. Um tamanho não divisível
exigiria um caminho alternativo, e aí o teste deixaria de provar a arquitetura real.

**Por que o teste de determinismo chama um subprocesso:** `CUBLAS_WORKSPACE_CONFIG` precisa
estar no ambiente **antes** do `import torch`. Um teste in-process não consegue garantir isso —
e invocar o script é melhor de qualquer forma, porque prova o ponto de entrada que a Phase 5
vai usar, não uma função interna.

---

## Wave 0 Requirements

- [ ] Marcadores `smoke`, `gpu`, `cache` declarados em `pyproject.toml` (**primeiro de tudo** —
      `--strict-markers` derruba a coleta inteira se um marcador aparecer sem declaração)
- [ ] Fixture `cache_sintetico(tmp_path)` em `04-experimentos/testes/conftest.py` — 8 pares
      `hu/`+`mascara/` 64×64 (4 `Bleeding` com retângulo de ~200 HU, 4 `Normal`) e um
      `split_interno.csv` sintético com as colunas reais do 02-06
- [ ] `04-experimentos/testes/test_modelo.py`
- [ ] `04-experimentos/testes/test_conjunto_dados.py`
- [ ] `04-experimentos/testes/test_metricas.py`
- [ ] `04-experimentos/testes/test_inferencia.py`
- [ ] `04-experimentos/testes/test_smoke_cpu.py`

Nenhuma instalação de framework é necessária — pytest 9.2.0 já está no grupo `dev`.
`test_dados.py` e o teste AST **já existem** (02-06) e são herdados, não reescritos.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|---|---|---|---|
| Treino real fim a fim na RTX 2060 | SEG-01, SEG-02 | Exige GPU, o cache de 6.830 imagens e tempo de parede incompatível com uma suíte | `uv run python 04-experimentos/treinamento/execucao.py --config 04-experimentos/configuracoes/unet-base.yaml --set treino.epocas=2`; conferir que o diretório da execução contém os 4 artefatos da D-13, `metricas.csv` com as colunas novas, e `melhor.pth`/`ultimo.pth` |
| Pico de VRAM dentro dos 6 GB | SEG-01 | Medição de hardware | Durante o treino acima, `torch.cuda.max_memory_allocated()` ao fim da 1ª época; esperado ~1,92 GiB (medido na pesquisa) |

Todo o resto tem verificação automatizada.

---

## Validation Sign-Off

- [x] Todo entregável tem verificação automatizada ou dependência declarada de Wave 0
- [x] Continuidade de amostragem: não há 3 entregáveis consecutivos sem verificação automatizada
- [x] Wave 0 cobre todas as referências MISSING
- [x] Nenhuma flag de watch mode
- [x] Latência de feedback < 75 s
- [x] `nyquist_compliant: true` na frontmatter

**Approval:** pending
