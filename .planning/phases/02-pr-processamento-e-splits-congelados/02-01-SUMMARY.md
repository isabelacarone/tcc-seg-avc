---
phase: 02-pr-processamento-e-splits-congelados
plan: 01
subsystem: ambiente-e-testes
tags: [decodificacao-dicom, reprodutibilidade, pytest, licencas]
requires: []
provides:
  - "decodificação completa da base (as duas sintaxes de transferência)"
  - "marcador pytest `base` declarado sob --strict-markers"
  - "fixtures de Wave 0: raiz_base, amostra_deterministica, par_overlay_png_sintetico, indice_sintetico"
affects:
  - "todos os planos seguintes da Phase 2, que leem pixel data da base"
tech-stack:
  added:
    - "pylibjpeg==2.1.0"
    - "pylibjpeg-libjpeg==2.5.0"
    - "pylibjpeg-openjpeg==2.6.0"
  patterns:
    - "pin com == e reexportação do requirements.txt na mesma tarefa do uv add"
    - "teste que lê a base real pula (não falha) quando ela está ausente"
key-files:
  created:
    - "04-experimentos/testes/test_base_real.py"
    - "04-experimentos/testes/test_fixtures_wave0.py"
  modified:
    - "pyproject.toml"
    - "uv.lock"
    - "requirements.txt"
    - "01-ambiente/AMBIENTE.md"
    - "04-experimentos/testes/conftest.py"
decisions:
  - "D-29 executado: os 3 plugins instalados e pinados, com confirmação humana de legitimidade antes do install"
  - "Instalar apesar da GPL v3.0 do pylibjpeg-libjpeg — decisão da usuária, informada; a licença precisa ser resolvida antes do depósito público da Phase 5"
metrics:
  tasks: 3
  tests_before: 58
  tests_after: 62
  completed: 2026-11-12
---

# Phase 2 Plano 01: Decodificação DICOM e Wave 0 de Testes — Summary

Os 15 DICOMs em JPEG Lossless P14 SV1 passaram a decodificar com `pylibjpeg-libjpeg`, e a
suíte ganhou os dois testes de base que teriam pegado o bloqueador na Phase 1.

## O que foi feito

| # | Tarefa | Commit |
|---|--------|--------|
| 1 | Checkpoint de legitimidade dos 3 pacotes (aprovado pela usuária) | — |
| 2 | `uv add` dos 3 plugins, reexportação do `requirements.txt`, marcador `base` e licenças no AMBIENTE.md | `c34ccce` |
| 3 | Fixtures de Wave 0 e os testes que leem a base real | `288adb6` |

## O bloqueador está resolvido

Medido na base após o install (6.850 DICOMs):

| Sintaxe de transferência | Arquivos | Plugins disponíveis, na ordem em que o pydicom tenta |
|---|---|---|
| `1.2.840.10008.1.2.4.90` — JPEG 2000 Lossless | 6.835 | `('pillow', 'pylibjpeg')` |
| `1.2.840.10008.1.2.4.70` — JPEG Lossless P14 SV1 | 15 | `('pylibjpeg',)` |

Os 15 arquivos que levantavam `RuntimeError` em `ds.pixel_array` decodificam — o teste
`-k sintaxe` verifica **todos os 15**, não só um exemplar.

**Qual plugin o pydicom prefere para J2K:** `pillow` continua primeiro na ordem de tentativa
para `1.2.840.10008.1.2.4.90`; `pylibjpeg-openjpeg` entrou como segundo e, principalmente,
como decodificador **declarado** — antes disso o pipeline dependia, sem registrar em lugar
nenhum, de o Pillow estar servindo de decodificador J2K. Para P14 SV1 não há escolha:
`pylibjpeg` é o único. Os planos que materializarem cache devem registrar esta tabela na
proveniência da execução.

## A2 resolvido: os decodificadores são equivalentes

Sobre a amostra determinística de **100 imagens** (25 por grupo, `default_rng(42)` próprio):

- **100 de 100 comparados**, nenhum pulado — os 15 arquivos de P14 SV1 são raros demais para
  cair nesta amostra, então o caminho do `continue` existe mas não foi exercitado nesta base.
- **Nenhuma divergência** entre `decoding_plugin="pillow"` e `decoding_plugin="pylibjpeg"`
  (`np.array_equal` exato, bit a bit).
- **Nenhum `UserWarning`** do pydicom — o teste os transforma em falha via
  `warnings.simplefilter("error", UserWarning)`.

Consequência prática: o cache de pré-processamento dos planos seguintes **não** depende de
qual plugin estava instalado no dia. Era o risco A2 da pesquisa, e ele não se materializou.

## Licenças dos 3 pacotes — pendência real para a Phase 5

Lidas dos metadados dos pacotes instalados, não de memória:

| Pacote | Licença |
|---|---|
| `pylibjpeg==2.1.0` | campo `License` **vazio** no PyPI; classificador do pacote instalado diz MIT |
| `pylibjpeg-libjpeg==2.5.0` | **GPL v3.0** (classificadores: GPLv3 e *Other/Proprietary*) |
| `pylibjpeg-openjpeg==2.6.0` | MIT |

**A GPL v3.0 não cria obrigação enquanto o código não é distribuído.** O uso local, privado,
para produzir os números do artigo não é distribuição. **Mas o depósito público do código
(item 43 do CLAIM 2024, diferido para a Phase 5) exige decisão sobre isso antes de
acontecer** — adotar licença compatível, isolar/substituir a dependência GPL, ou declarar a
situação explicitamente no depósito.

**A decisão de instalar mesmo assim foi da usuária, informada da licença de cada um dos três
pacotes**, no checkpoint de legitimidade. A tabela acima e a ressalva estão registradas em
`01-ambiente/AMBIENTE.md` §"Decodificadores DICOM e suas licenças (D-29)", que é onde alguém
vai procurar, e não só neste SUMMARY.

## Checkpoint

**Task 1 (`human-verify`, `gate="blocking-human"`)** — apresentados nome, versão exata, origem
(`github.com/pydicom`, mesma organização do `pydicom==3.0.2` já pinado), idade e número de
releases dos três pacotes. A usuária aprovou. Nenhum `uv add` foi executado antes do aval, e a
lacuna `[ASSUMED]` da pesquisa (ausência de `slopcheck`) está fechada por conferência humana
no PyPI. O achado de licença surgiu nessa conferência e está registrado acima.

## Deviations from Plan

**1. [Rule 2 — funcionalidade crítica ausente] Testes de contrato das fixtures sintéticas**
- **Encontrado em:** Task 3
- **Problema:** o critério de sucesso 5 exige que as quatro fixtures sejam consumidas por pelo
  menos um teste, mas `par_overlay_png_sintetico` e `indice_sintetico` não eram consumidas por
  nenhum dos dois testes de base — ficariam como código morto não verificado até o plano que
  as usasse, e fixture com defeito faz vários testes passarem pelo motivo errado.
- **Correção:** `04-experimentos/testes/test_fixtures_wave0.py`, com dois testes verificando o
  contrato anunciado (a diferença OVERLAY−PNG é exatamente o retângulo; os estratos do índice
  têm resto não trivial por 70/15/15).
- **Commit:** `288adb6`

**2. [Rule 1 — bug] `get_decoder` não existe em `pydicom.pixels.decoders`**
- **Encontrado em:** Task 3
- **Problema:** o import escrito como `from pydicom.pixels.decoders import get_decoder`
  levantava `ImportError` e derrubava a coleta inteira. No pydicom 3.0.2 a função é exportada
  em `pydicom.pixels` (o submódulo `decoders` expõe só as classes `*Decoder`).
- **Correção:** `from pydicom.pixels import get_decoder, pixel_array`.
- **Commit:** `288adb6`

**3. [fora do plano, solicitado pelo orquestrador] Licenças no `01-ambiente/AMBIENTE.md`**
- Acrescentada a seção "Decodificadores DICOM e suas licenças (D-29)" e corrigida a contagem
  de pacotes resolvidos (107 → 110 no lock, 37 → 40 instalados), que o install tornou falsa.
- **Commit:** `c34ccce`

## Verificação

| Verificação | Resultado |
|---|---|
| `uv sync --frozen` com numpy 2.5.4 e torch cu130 | sem conflito (derruba A1 da pesquisa) |
| `JPEGLosslessSV1Decoder.available_plugins` contém `pylibjpeg` | sim |
| `diff requirements.txt` × reexportação do lock (`--no-header`) | sem diferença |
| `requirements.txt` contém as 3 linhas de `pylibjpeg` | sim (linhas 117, 119, 121) |
| `markers` com entrada `base` em `[tool.pytest.ini_options]` | sim |
| Suíte completa | **62 passaram** (58 da Phase 1 + 2 de base + 2 de fixtures), zero regressão |
| Suíte com `02-dados/dataset/` renomeado | 60 passaram, **2 `skipped`** (não `failed`); base restaurada |

## Known Stubs

Nenhum.

## Threat Flags

Nenhuma superfície nova além da já registrada no `<threat_model>` do plano. T-02-01 e T-02-SC
foram mitigados pelo checkpoint humano bloqueante; T-02-02 pelo `diff` contra a reexportação
do lock, que passou.

**Observação para a Phase 5 (não é flag desta fase):** a licença GPL v3.0 descrita acima é uma
obrigação legal condicionada à distribuição, e o depósito público planejado é exatamente o
gatilho dela.

## Self-Check: PASSED
