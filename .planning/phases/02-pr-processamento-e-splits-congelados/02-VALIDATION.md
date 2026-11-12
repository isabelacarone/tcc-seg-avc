---
phase: 02
slug: pr-processamento-e-splits-congelados
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-11-11
---

# Phase 02 — Estratégia de Validação

> Contrato de validação da fase, para amostragem de feedback durante a execução.
> Derivado de `02-RESEARCH.md` §"Validation Architecture".

---

## Infraestrutura de Testes

| Propriedade | Valor |
|----------|-------|
| **Framework** | pytest 9.2.0 (já instalado e pinado na Phase 1) |
| **Arquivo de config** | `pyproject.toml` → `[tool.pytest.ini_options]` (`pythonpath=["04-experimentos"]`, `testpaths=["04-experimentos/testes"]`, `addopts="-q --strict-markers"`) |
| **Comando rápido** | `source 01-ambiente/guarda_ambiente.sh && uv run pytest -m "not base"` |
| **Suíte completa** | `source 01-ambiente/guarda_ambiente.sh && uv run pytest` |
| **Runtime estimado** | ~segundos (rápido) · ~2 min (completa, inclui `-m base`) |
| **Estado de partida** | 58 testes passando ao fim da Phase 1 |

**Restrição que quebra a suíte se ignorada:** `--strict-markers` está ligado. O marcador novo
`base` **precisa** ser declarado em `[tool.pytest.ini_options] markers`, senão **toda** a
coleta falha — não só os testes marcados.

---

## Taxa de Amostragem

- **Após cada commit de tarefa:** `uv run pytest -m "not base"`
- **Após cada wave:** `uv run pytest` (inclui os testes contra a base real)
- **Antes de `/gsd-verify-work`:** suíte completa verde **mais** relatório de aferição HU
  cobrindo 100% da base com zero imagens fora da tolerância
- **Latência máxima de feedback:** segundos no laço de tarefa, ~2 min no laço de wave

---

## Mapa Requisito → Verificação

| Req | Comportamento verificado | Tipo | Comando | Arquivo existe |
|---|---|---|---|---|
| PREP-01 | Decodificação de **todas** as sintaxes de transferência da base (pega o bloqueador D-29) | smoke | `uv run pytest -m base -k sintaxe` | ❌ Wave 0 |
| PREP-01 | HU correto nas 7 combinações reais de `(Intercept, BitsStored, PixelRepresentation)` | unit | `uv run pytest 04-experimentos/testes/test_imagem.py -x` | ❌ Wave 0 |
| PREP-01 | Clamp em [−1024, 3071] elimina as 3 sentinelas (−3024, −2048, −2000) | unit | idem | ❌ Wave 0 |
| PREP-01 | Âncoras na base real: ar em [−1050, −930]; moda do parênquima em [10, 70] | integração | `uv run pytest -m base -k ancoras` | ❌ Wave 0 |
| PREP-01 | Pillow e openjpeg produzem array idêntico (equivalência de decodificador) | integração | `uv run pytest -m base -k plugins` | ❌ Wave 0 |
| PREP-02 | Janelamento devolve [0,1] com os limites corretos das duas janelas | unit | `uv run pytest 04-experimentos/testes/test_imagem.py -k janela` | ❌ Wave 0 |
| PREP-02 | 2 canais empilhados; o preenchimento não vira tecido | unit | idem | ❌ Wave 0 |
| PREP-03 | 20 grupos / 40 imagens; sobrevive o menor ID; `exclusoes.csv` registra o motivo | unit | `uv run pytest 04-experimentos/testes/test_dedup.py` | ❌ Wave 0 |
| PREP-04 | Máscara idêntica para qualquer limiar em [1,63]; canal alfa descartado | unit | `uv run pytest 04-experimentos/testes/test_mascaras.py` | ❌ Wave 0 |
| PREP-04 | `order=0` na máscara produz só {0,1}; shape único entre imagem e máscara | unit | `uv run pytest 04-experimentos/testes/test_geometria.py` | ❌ Wave 0 |
| PREP-04 | Dice 1,0 contra as MASKS das 63 anotadas da External_Test | integração | `uv run pytest -m base -k dice_referencia` | ❌ Wave 0 |
| PREP-04 | `spacing_efetivo × 512 == spacing × max(lado)` — a identidade que mantém HD95/ASSD em mm | unit | `test_geometria.py` | ❌ Wave 0 |
| PREP-05 | Regeneração do split é **byte-idêntica** com semente 42 | unit | `uv run pytest 04-experimentos/testes/test_splits.py` | ❌ Wave 0 |
| PREP-05 | `teste ∩ (treino ∪ validação) = ∅` | unit | idem | ❌ Wave 0 |
| PREP-05 | 70/15/15 respeitado por estrato, com erro ≤ 1 imagem | unit | idem | ❌ Wave 0 |
| PREP-06 | `carregar_split("teste")` levanta `ValueError` | unit | `uv run pytest 04-experimentos/testes/test_dados.py` | ❌ Wave 0 |
| PREP-06 | `ConfiguracaoDados` não aceita `split_teste` | unit | `test_configuracao.py` (estender) | ⚠️ parcial |

---

## Requisitos de Wave 0

- [ ] Declarar o marcador `base` em `[tool.pytest.ini_options] markers` — **primeiro**, senão
      `--strict-markers` derruba a coleta inteira
- [ ] `conftest.py`: fixture `raiz_base` que faz `pytest.skip` se a base não estiver presente
      (a base é gitignored; a suíte precisa rodar sem ela)
- [ ] `conftest.py`: fixture `amostra_deterministica(n_por_grupo)` com `default_rng(42)`
- [ ] `conftest.py`: par OVERLAY/PNG sintético com retângulo de posição conhecida — permite
      testar máscara e geometria sem a base real
- [ ] `conftest.py`: índice sintético com estratos conhecidos — permite testar o split sem a base
- [ ] Novos: `test_imagem.py`, `test_geometria.py`, `test_mascaras.py`, `test_dedup.py`,
      `test_splits.py`, `test_dados.py`, `test_base_real.py`

---

## Verificações Manuais

| Comportamento | Requisito | Por que manual | Instruções |
|---|---|---|---|
| Confirmação de legitimidade dos 3 plugins de decodificação antes do `uv add` | PREP-01 (D-29) | Instalar dependência de terceiros muda o ambiente pinado que o artigo declara (CLAIM 2024, item 23). A auditoria por API do PyPI indicou pacotes da organização `pydicom`, mas a confirmação é da usuária | Checkpoint `human-verify` na primeira tarefa, mostrando nome, versão, origem e por que cada pacote é necessário |

Todo o resto tem verificação automatizada.

---

## Sign-Off da Validação

- [ ] Toda tarefa tem verificação `<automated>` ou dependência declarada de Wave 0
- [ ] Continuidade de amostragem: nunca 3 tarefas consecutivas sem verificação automatizada
- [ ] Wave 0 cobre todas as referências MISSING
- [ ] Nenhuma flag de watch-mode
- [ ] Latência de feedback < 120 s
- [ ] `nyquist_compliant: true` marcado no frontmatter

**Aprovação:** pendente
