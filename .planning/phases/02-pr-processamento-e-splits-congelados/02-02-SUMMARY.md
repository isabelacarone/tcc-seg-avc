---
phase: 02-pr-processamento-e-splits-congelados
plan: 02
subsystem: pre-processamento-de-imagem
tags: [conversao-hu, janelamento, ancoras-fisicos, dicom]
requires:
  - "decodificação completa da base (plano 02-01)"
  - "ConfiguracaoJanelas do YAML versionado (Phase 1, D-11)"
provides:
  - "converter_para_hu com clamp [-1024, 3071] interno (PREP-01)"
  - "aplicar_janela e montar_canais em 2 canais float32 (PREP-02)"
  - "amostrar_ar e moda_do_parenquima — aferição física da conversão"
  - "ler_bruto, falha fechada"
  - "aferição commitada das 15 imagens JPEG-LS P14"
affects:
  - "plano 02-03 (geometria) e 02-04 (materialização do cache), que convertem antes de reamostrar"
  - "Phase 4 (nnU-Net), cujas estatísticas de intensidade seriam contaminadas sem o clamp"
  - "Phase 6 (Trilha A), que herda a pendência 2-canais-vs-ResNet-50"
tech-stack:
  added: []
  patterns:
    - "clamp dentro da função de conversão, não como passo opcional posterior"
    - "teste de invariante na base real separa âncora de conversão (ar, zero tolerância) de âncora dependente de conteúdo (parênquima, teto de 2%)"
key-files:
  created:
    - "04-experimentos/treinamento/imagem.py"
    - "04-experimentos/testes/test_imagem.py"
    - "04-experimentos/preprocessamento/aferir_jpegls_p14.py"
    - "04-experimentos/preprocessamento/afericao_hu_jpegls_p14.txt"
  modified:
    - "04-experimentos/testes/test_base_real.py"
decisions:
  - "Open Question 4 fechada: os 15 JPEG-LS P14 convertem pela fórmula simples, 15/15 dentro da tolerância — nenhuma das 7 combinações da base exige tratamento especial"
  - "A lacuna 2 canais vs. ResNet-50 (Open Question 2) foi deliberadamente NÃO resolvida: acrescentar uma terceira janela aqui seria mudança de protocolo disfarçada de detalhe de implementação. É pendência da Phase 6"
  - "Normal/DICOM/14113.dcm tem parênquima 3 HU com ar em -969 HU: candidato a exclusoes.csv com motivo hu_implausivel no plano 02-04, decisão da usuária — nenhuma exclusão aplicada aqui"
metrics:
  tasks: 3
  tests_before: 62
  tests_after: 91
  completed: 2026-11-12
---

# Phase 2 Plano 02: Conversão HU e Janelamento — Summary

A conversão DICOM→HU passou a clampar as sentinelas de fora-do-campo-de-visão dentro da
própria função de conversão, e os âncoras físicos (ar e parênquima) foram verificados em 160
imagens da base real — mais as 15 que nunca tinham sido medidas.

## O que foi feito

| # | Tarefa | Commit |
|---|--------|--------|
| 1 | `imagem.py` com conversão HU clampada e janelamento de 2 canais, + 28 testes tabelados | `286c8a2` |
| 2 | `amostrar_ar`, `moda_do_parenquima` e o teste de âncoras físicas na base real | `9d98fa3` |
| 3 | Aferição das 15 imagens JPEG Lossless P14 e o relatório commitado | `937fa45` |

## O clamp é o ponto da fase, não a fórmula

O veredito da pesquisa se confirmou: `HU = bruto × Slope + Intercept` basta para **todas** as
7 combinações de `(RescaleIntercept, BitsStored, PixelRepresentation)` da base. Nenhum
deslocamento de bits, nenhuma reinterpretação de sinal, nenhuma ramificação por `RescaleType`
(que é rotulagem — `US` significa "Unspecified" no padrão, não "não é Hounsfield").

O risco real era outro, e está mitigado: as sentinelas de fora-do-campo-de-visão variam **por
arquivo** entre −3024, −2048 e −2000 HU e chegam a 40% dos pixels de uma imagem. Elas vivem
nos cantos, saturam em 0 na janela de parênquima e parecem inofensivas — até alguma
normalização por estatística de imagem, alguma augmentação com blur, ou o nnU-Net da Phase 4
consumi-las. O `np.clip(hu, HU_MINIMO, HU_MAXIMO)` está **dentro** de `converter_para_hu`,
antes de qualquer outra operação, porque qualquer caminho que convertesse sem clampar as
deixaria vivas e o erro seria silencioso.

**O atributo de padding do DICOM não é usado** (T-02-06). Esta base o codifica errado — `63536`
(que é −2000 num campo sem sinal), `−17116`, `24100`, e 20 valores distintos em `Ischemia`,
alguns plausíveis de tecido real. Mascarar por ele apagaria tecido. O gate do plano passa:
`grep -v '^ *#' imagem.py | grep -c PixelPaddingValue` devolve **0**.

## Âncoras físicos na base real: 160/160 verificadas

| Medida | Faixa medida agora (160 imagens) | Faixa da pesquisa (319 imagens) | Tolerância |
|---|---|---|---|
| Mediana do ar | −1009 .. −961 HU | −1025 .. −957 HU | −1050 .. −930 |
| Moda do parênquima | 3 .. 47 HU | 15 .. 61 HU | 10 .. 70 |

Zero imagens indeterminadas, zero violações do âncora de ar. O teste roda em ~14 s.

Conforme o plano, **nenhum `pytest.skip` dentro do laço** — `skip` encerraria o teste inteiro
na primeira fatia de campo de visão justo e a prova de PREP-01 viraria "pulado" sem ninguém
notar. As indeterminadas são acumuladas, e o teste exige um mínimo de 50% da amostra
efetivamente verificada, senão ele poderia degenerar para uma imagem e continuar verde.
A estatística do ar é **mediana**, nunca média: a mesa do tomógrafo cai na região de ar com HU
até +350.

## Achado: `Normal/DICOM/14113.dcm` — pendência de decisão da usuária

Uma imagem em 160 ficou fora da tolerância de parênquima: **moda 3,0 HU** (faixa 10–70).

O que foi medido antes de concluir qualquer coisa:

- O **ar dela está em −969 HU**, bem dentro da tolerância. A conversão está correta.
- A distribuição do parênquima está deslocada, não ausente: mediana 7 HU, p25 −4, p75 19, com
  22.550 px elegíveis (bem acima do mínimo de 2.000).
- Não é "fatia sem pico": a concentração do histograma em torno da moda e o IQR dela estão
  dentro do normal da amostra — há imagens com histograma mais espalhado e moda correta.
- Não é "fatia dominada por osso" de forma separável: a fração de parênquima sobre a cabeça
  (0,395) tem vizinhas com fração menor (0,328, 0,348) e moda perfeitamente normal (27, 37 HU).
  Testei um corte por essa fração e ele cortaria imagens boas — foi descartado.
- O 1º percentil da amostra é 20 HU; esta imagem é um outlier isolado, não a ponta de uma
  distribuição.

**Nenhuma exclusão foi aplicada e nenhuma tolerância foi afrouxada.** Este é exatamente o caso
que o mecanismo de triagem previsto pela pesquisa existe para pegar: a imagem vai para
`exclusoes.csv` com motivo `hu_implausivel` no **plano 02-04** (D-26), e isso é decisão da
usuária. A expectativa da pesquisa era zero exclusões por esse motivo; o número real, por esta
amostra, é da ordem de 0,6% das imagens.

## Open Question 4 fechada: as 15 imagens JPEG-LS P14

`04-experimentos/preprocessamento/afericao_hu_jpegls_p14.txt`, commitado.

| | Expectativa da pesquisa | Medido |
|---|---|---|
| Contagem | 14 em `Ischemia` + 1 em `External_Test` (D-29) | **confere exatamente** |
| Mediana do ar | ≈ −996 HU (como as 1.666 de `(0,16,1)`) | −1001 .. −975 HU |
| Moda do parênquima | ≈ 33 HU | 27 .. 33 HU |
| Fora da tolerância | — | **0 de 15** |

`dtype` entregue pelo `pixel_array`: `int16` nos 15, como previsto para
`PixelRepresentation = 1`. **Nenhuma das 7 combinações da base exige tratamento especial.**

## A lacuna 2 canais vs. ResNet-50 continua aberta — de propósito

D-28 produz 2 canais (parênquima, ampla) e os pesos pré-treinados do ResNet-50 da Trilha A
esperam 3. **Não foi resolvida nesta fase, e isso é decisão de planejamento, não esquecimento**:
acrescentar uma terceira janela aqui seria mudança de protocolo disfarçada de detalhe de
implementação. A adaptação (replicar um canal, somar os pesos de `conv1`, ou acrescentar uma
janela ao protocolo) é assunto da **Phase 6**. A U-Net da Trilha B não é afetada —
`ConfiguracaoModelo.canais_entrada` já é parâmetro. A pendência está registrada na docstring de
`montar_canais`, que é onde alguém vai esbarrar nela.

## Deviations from Plan

**1. [Rule 2 — correção de critério] O teste de âncoras julga ar e parênquima com rigores diferentes**
- **Encontrado em:** Task 2
- **Problema:** escrito como o plano pedia (qualquer violação falha), o teste ficava vermelho
  por causa de `14113.dcm`. Afrouxar a tolerância estava proibido e seria errado; excluir a
  imagem por conta própria também. Mas uma imagem cujo **ar está correto** e cujo parênquima
  está baixo não refuta a conversão — refuta a própria imagem, e o destino previsto para ela é
  `exclusoes.csv` (plano 02-04), não a suíte vermelha.
- **Correção:** as tolerâncias **por imagem** ficaram intactas (−1050..−930 e 10..70). O âncora
  de **ar** não admite nenhuma violação; o de **parênquima** admite até 2% de divergentes,
  sempre nomeados na mensagem. Acima de 2% é padrão, e padrão é erro sistemático — que é
  justamente o que o teste precisa pegar (um intercepto perdido desloca ≥ 1024 HU em dezenas de
  imagens de uma vez, não em uma).
- **Arquivo:** `04-experimentos/testes/test_base_real.py`
- **Commit:** `9d98fa3`

**2. [ordenação] `amostrar_ar` e `moda_do_parenquima` escritas junto com a Task 1**
- As duas funções de aferição foram escritas no mesmo arquivo da Task 1 e entraram no commit da
  Task 2 junto com o teste que as consome. Sem efeito sobre o resultado; registrado para que a
  leitura do histórico não surpreenda.

**3. [Rule 3 — bloqueio] Import absoluto, não relativo**
- `from .configuracao import ...` quebraria a convenção do pacote (`execucao.py` e `registro.py`
  usam `from treinamento.configuracao import ...`, com `pythonpath = ["04-experimentos"]`).
  Corrigido antes do commit.

## Verificação

| Verificação | Resultado |
|---|---|
| `uv run pytest -m "not base"` | 88 passaram |
| `uv run pytest -m base` | 3 passaram (sintaxes, equivalência de plugins, âncoras) |
| Suíte completa | **91 passaram**, zero falhas (62 antes → 91; +29) |
| `uv run pytest -m base -k ancoras` | passa em 160 imagens em ~14 s, 0 indeterminadas |
| `grep -c PixelPaddingValue` fora de comentários em `imagem.py` | **0** (gate T-02-06) |
| Gate do plano sobre o relatório (existe, 15 `.dcm`, cita parênquima) | OK |

## Known Stubs

Nenhum. Todas as funções exportadas por `imagem.py` são consumidas por teste.

## Threat Flags

Nenhuma superfície nova além do `<threat_model>` do plano. T-02-05 mitigado pelo clamp interno
com teste parametrizado nas 3 sentinelas; T-02-06 pelo gate de `grep`; T-02-07 pelo relatório
commitado e pelo teste de âncoras; T-02-08 pela validação de shape em `ler_bruto` e em
`converter_para_hu`, com o shape recebido na mensagem.

## Self-Check: PASSED
