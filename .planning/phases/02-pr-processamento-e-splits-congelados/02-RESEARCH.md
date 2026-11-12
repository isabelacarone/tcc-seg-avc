# Phase 2: Pré-processamento e Splits Congelados - Research

**Researched:** 2026-11-11
**Domain:** Conversão DICOM→HU, geometria/janelamento de TC, derivação de máscara por diferença de imagem, partição estratificada reprodutível
**Confidence:** HIGH (quase tudo medido na própria base nesta sessão, não inferido)

## Summary

Três coisas mudam o planejamento desta fase, e todas foram **medidas na base** durante esta
pesquisa, não deduzidas de memória.

**Primeira: existe um bloqueador duro, não registrado em nenhum documento do projeto.** Os
6.850 DICOMs estão **todos comprimidos** — 6.835 em `JPEG 2000 Image Compression (Lossless
Only)` e **15 em `JPEG Lossless, Non-Hierarchical, First-Order Prediction (Process 14 SV1)`**.
O ambiente pinado na Phase 1 decodifica os primeiros apenas porque o Pillow serve de plugin
de JPEG 2000 para o pydicom; para os 15 restantes **o `pixel_array` levanta `RuntimeError`**.
Verificado executando no venv do projeto: 14 em `Ischemia`, 1 em `External_Test`. Sem uma
dependência nova e pinada, 15 imagens são ilegíveis e o pré-processamento falha no meio.

**Segunda: a fórmula simples de HU está correta para todos os grupos, inclusive o intercept
−8192.** A hipótese registrada nos Blockers (de que −8192 indicaria codificação diferente,
com deslocamento de bits) **é falsa**, e isso foi verificado empiricamente nas 7 combinações
`(RescaleIntercept, BitsStored, PixelRepresentation)` que existem na base. Os arquivos com
−8192 têm `PixelRepresentation=0` e valores brutos na faixa 7.151–10.542; `bruto × 1 + (−8192)`
devolve ar em −1001 HU e parênquima em 38 HU. Corretíssimo. O problema real é **outro e mais
sorrateiro**: os valores de fora do campo de visão (out-of-FOV) viram sentinelas que variam
por arquivo — **−3024, −2048 ou −2000 HU** — e chegam a **40% dos pixels** de uma imagem. É
isso que quebra qualquer validação de "ar nos cantos" e que, se não for cortado antes do
janelamento, contamina normalização e treino sem quebrar nada.

**Terceira: 5 dos 19 pares de duplicatas anotadas têm máscaras materialmente diferentes**
(Dice 0,84 / 0,87 / 0,88 / 0,91 / 0,97 entre as duas anotações da *mesma imagem*). O item
diferido do CONTEXT pedia essa verificação de passagem — ela deu resultado. Isso é
simultaneamente um alerta sobre D-24 e um achado citável: um **teto empírico de Dice** para
esta base, medido na própria base.

**Primary recommendation:** adicionar `pylibjpeg` + `pylibjpeg-openjpeg` + `pylibjpeg-libjpeg`
ao `pyproject.toml` antes de qualquer outra tarefa da fase; converter com a fórmula simples
seguida de **clamp em [−1024, 3071] HU**; materializar HU int16 512×512 em disco (decodificar
custa 27,5 ms/imagem contra 0,29 ms de `np.load` — 95× mais caro, pago a cada época); e validar
a conversão por **mediana do ar numa região extracraniana dentro do FOV**, nunca pelos cantos.

---

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

- **D-19:** **Teste duplo, com papéis distintos.** Os 15% do split interno são o **teste
  primário congelado** (~334 imagens com lesão, o que sustenta ICs por bootstrap). A pasta
  `External_Test` (200 imagens, com MASKS fornecidas pelos autores e `labels.csv`) é
  **validação externa independente**, reportada em tabela separada. Nenhuma das duas entra
  em treino ou em seleção de modelo.
- **D-20:** **Um único split estratificado, compartilhado pelas duas trilhas.** A Trilha B
  treina apenas nas imagens com lesão, mas avalia falsos positivos nas `Normal` do mesmo
  teste, como o protocolo exige.
- **D-21:** **Estratificação por classe + tercil de área da lesão.** As 3 classes
  (Normal/Ischemia/Bleeding) e, dentro das classes com lesão, o tercil de área.
- **D-22:** **O teste congelado é protegido pelo carregador de treino, por construção.** A
  função que monta dados de treino aceita apenas os rótulos `treino` e `validacao` e levanta
  erro ao receber `teste`; não existe parâmetro que permita o contrário. O teste só é legível
  pelo script de avaliação final, que é um ponto de entrada separado.
- **D-23:** **`Bleeding/12002.dcm` ≡ `External_Test/15325.dcm` — a cópia sai do pool de
  treino, não da External_Test.** A External_Test permanece com 200 imagens, 100% não vistas.
- **D-24:** **Nos 19 pares internos sobrevive a cópia de menor ID**, deterministicamente.
- **D-25:** **Máscara = qualquer pixel onde OVERLAY difere de PNG, sem casar cor.**
- **D-26:** **Rótulo positivo com máscara vazia: fora da Trilha B, dentro da Trilha A.** As
  exclusões vão para lista versionada **com o motivo**, e o número entra na declaração de
  limitações do artigo.
- **D-27:** **Não-512: escala isotrópica do maior lado para 512 + preenchimento com fundo.**
  A máscara passa pela mesma transformação com interpolação por **vizinho mais próximo**, para
  não inventar rótulo. O espaçamento permanece isotrópico e calculável (spacing × fator de
  escala), então **HD95 e ASSD em milímetros seguem exatos**.
- **D-28:** **As duas janelas do protocolo entram como canais do mesmo tensor** — parênquima
  (WL 40 / WW 80) e ampla (WL 80 / WW 200).

Da Phase 1, ainda vigentes e relevantes aqui: **D-15** (semente 42, fonte única em
`sementes.py`), **D-11** (YAML versionado por experimento), **D-16** (código novo como pacote
em `04-experimentos/treinamento/`), **D-17** (pytest onde erro silencioso corrompe resultado),
**D-18** (estilo de `perdas.py`: português, type hints, docstring citando o protocolo).

### Claude's Discretion

- **Conversão para Unidades Hounsfield (PREP-01) — decisão delegada à pesquisa técnica.** A
  pesquisa deve determinar o tratamento correto conforme o padrão DICOM e propor validação da
  conversão (ar ≈ −1000 HU, água ≈ 0 HU) como teste pytest.
- Formato e nome dos arquivos intermediários (se o pré-processamento é materializado em disco
  ou feito em tempo de carga) — não discutido, decisão de planejamento.
- Estrutura interna dos CSVs de split (colunas além de caminho/grupo/split) — decisão de
  planejamento, desde que atenda D-20, D-21 e D-22.

### Deferred Ideas (OUT OF SCOPE)

- **Hash dos CSVs de split verificado a cada execução** — recusado nesta fase, reconsiderar na
  Phase 5.
- **Um experimento por janela** (WL40/WW80 isolada contra WL80/WW200) — Phase 7, se houver tempo.
- **Critério de sobrevivência de duplicata por anotação mais completa** — recusado por
  complexidade; *"a pesquisa pode verificar de passagem se as máscaras das cópias duplicadas de
  fato diferem — se diferirem materialmente, vale revisitar D-24."* **Verificado nesta pesquisa:
  diferem em 5 dos 19 pares. Ver Open Question 1.**
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Descrição | Suporte da pesquisa |
|----|-----------|---------------------|
| PREP-01 | Lê DICOMs e converte para HU via RescaleSlope/Intercept | §Conversão HU resolvida empiricamente nas 7 combinações da base; fórmula simples + clamp [−1024, 3071]; bloqueador de decodificação identificado (15 arquivos JPEG Lossless P14); validação pytest especificada com tolerâncias medidas |
| PREP-02 | Aplica janelas WL40/WW80 e WL80/WW200 gerando entradas normalizadas | §Janelamento: fórmula, ordem de operações (clamp → geometria → janela), limites derivados ([0,80] e [−20,180] HU), armadilha do preenchimento com 0 HU; lacuna do 3º canal do ResNet-50 levantada (Open Question 2) |
| PREP-03 | Dedup por hash de PixelData com lista de exclusão versionada | 20 grupos / 40 imagens reconfirmados nesta sessão; schema de `exclusoes.csv` com motivo; achado novo de divergência de anotação em 5 pares |
| PREP-04 | Máscaras derivadas de OVERLAY−PNG, cores atípicas tratadas, resize consistente | §Derivação de máscara: medida uma lacuna limpa (magnitude mínima não-nula = 64; zero pixels abaixo de 32) que prova que `!=0` é seguro; alfa constante 255; geometria com `order=0` e cálculo único de shape |
| PREP-05 | Splits 70/15/15 (semente 42) em CSVs versionados, gerados uma vez | §Estratificação: algoritmo determinístico sem scikit-learn, maior-resto, 7 estratos todos grandes; 6 armadilhas de reprodutibilidade catalogadas; schema dos CSVs |
| PREP-06 | Treino só aceita treino/validação; teste só pelo avaliador final | §Guarda por construção: `ConfiguracaoDados` da Phase 1 já nasceu sem `split_teste`; especificação de `carregar_split` + teste `pytest.raises` |
</phase_requirements>

## Project Constraints (from CLAUDE.md)

Diretivas acionáveis que o plano precisa respeitar:

- **Idioma português em tudo** — código, nomes, comentários, docstrings, commits, docs.
- **snake_case em português** para módulos e funções (`converter_para_hu`, `derivar_mascara`),
  `UPPER_SNAKE_CASE` para constantes (`HU_MINIMO`, `JANELA_PARENQUIMA`).
- **Estilo de código de pipeline** (não o estilo compacto de `auditoria-base/`): `from
  __future__ import annotations`, type hints, docstrings citando a seção do protocolo,
  validação de pré-condição com `ValueError` que **cita o valor recebido**.
- **Comentários só para restrições que o código não mostra** (regras do protocolo, casos-limite).
- 4 espaços, aspas duplas. Sem formatter/linter configurado.
- **Conventional Commits em português com escopo**; mensagem diz o **porquê**; um commit por tarefa.
- **Semente 42**, teste congelado desde o split, métricas e janelas fixadas pelo protocolo —
  não são escolhas de implementação.
- **Dependências pinadas com `==`** (CLAIM 2024 item 23); saídas e checkpoints em `C:\tcc-runs`,
  fora de pasta sincronizada.
- **Fluxo GSD obrigatório** antes de Edit/Write.
- **Nenhum project skill** em `.claude/skills/`, `.agents/skills/` etc. — confirmado nesta sessão.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Decodificação do pixel data comprimido | Dependência externa (pydicom + plugin) | — | É codec; nunca implementar. Exige pacote pinado. |
| Conversão HU + clamp | Módulo puro (`imagem.py`) | — | Função determinística `ndarray → ndarray`; testável sem I/O e sem DICOM |
| Geometria (escala + pad) e rastreio de spacing | Módulo puro (`geometria.py`) | — | Função pura com contrato aritmético verificável |
| Janelamento (2 canais) | Módulo puro, **em tempo de carga** | Config YAML | Barato; deixa as janelas como parâmetro versionado sem re-materializar 3,3 GiB |
| Materialização do cache HU | Script de pré-processamento (executa uma vez) | Registro de proveniência da Phase 1 | Artefato de disco, não código de treino; precisa de `criar_execucao` |
| Hash/dedup/exclusões | Script de pré-processamento | — | Varredura determinística da base, uma vez |
| Geração dos splits | Script de ponto de não retorno | Registro de proveniência | Roda **uma única vez**; o artefato é o CSV commitado |
| Guarda do teste congelado | Carregador de dados (`dados.py`) | Schema de config | É invariante de API, não verificação em runtime |
| Leitura do teste | `avaliar_final.py` (Phase 5) | — | Ponto de entrada separado, por D-22 |

## Standard Stack

### Core — dependências NOVAS a pinar (bloqueador)

| Pacote | Versão | Propósito | Por que é o padrão |
|--------|--------|-----------|--------------------|
| `pylibjpeg` | `==2.1.0` | Framework de plugins de decodificação para pydicom | É o projeto oficial da **organização pydicom** no GitHub; a tabela de plugins do pydicom o lista como suporte para as duas sintaxes presentes na base [CITED: pydicom.github.io/pydicom/stable/guides/plugin_table.html] |
| `pylibjpeg-libjpeg` | `==2.5.0` | **Obrigatório**: decodifica `JPEG Lossless, Non-Hierarchical, First-Order Prediction (Process 14 SV1)` — as 15 imagens que hoje falham | Único plugin disponível para `1.2.840.10008.1.2.4.70` além do GDCM; o Pillow **não** suporta essa sintaxe [CITED: pydicom plugin_table] |
| `pylibjpeg-openjpeg` | `==2.6.0` | Decodifica JPEG 2000 Lossless com o codec de referência (openjpeg) | Substitui o Pillow como plugin de J2K, sem as restrições documentadas do Pillow; permite **validação cruzada** do pixel data (ver Pitfall 2) |

Wheels `cp312 / win_amd64` confirmados para as três [VERIFIED: PyPI JSON API, 2026-11-11].
`requires-python` de ambos os plugins é `>=3.10,<4.0` — compatível com o `==3.12.*` do projeto.

**Alternativa considerada e recusada:** `python-gdcm==3.2.6` cobre as duas sintaxes num único
pacote. Recusada porque é um binding de C++ muito maior, histórico de atrito de build em
Windows, e a família `pylibjpeg` é mantida pela mesma organização do pydicom — menor risco de
divergência de comportamento.

### Supporting — já pinadas, nada a instalar

| Pacote | Versão pinada | Uso nesta fase |
|--------|---------------|----------------|
| `pydicom` | `==3.0.2` | Leitura de DICOM e `pixel_array` |
| `numpy` | `==2.5.4` | Aritmética de HU, `default_rng(42)` para o split |
| `scikit-image` | `==0.26.0` | `transform.resize` para imagem (bilinear + anti-aliasing) e máscara (`order=0`) |
| `scipy` | `==1.18.1` | `ndimage.binary_fill_holes` / `label` / `binary_dilation` para amostrar ar na validação |
| `pillow` | `==13.0.0` | Leitura de PNG/OVERLAY/MASKS (RGBA) |
| `pandas` | `==3.1.1` | Montagem e escrita dos CSVs de split |
| `pytest` | `==9.2.0` | Testes de D-17 |
| `simpleitk` | `==2.5.7` | **Não usar nesta fase** — reservado para HD95/ASSD na Phase 5 |

### Alternatives Considered

| Em vez de | Poderia usar | Trade-off |
|-----------|--------------|-----------|
| `skimage.transform.resize` | `scipy.ndimage.zoom` | `zoom` calcula o shape de saída por arredondamento interno e **pode divergir em 1 px** entre imagem e máscara se chamado separadamente. `resize` recebe o shape alvo explícito — o mesmo para as duas. Preferir `resize`. |
| `skimage.transform.resize` | `SimpleITK.ResampleImageFilter` | SimpleITK é mais correto em espaçamento físico, mas para corte 2D isolado adiciona conversão ida-e-volta e um objeto com metadados a gerenciar. Rastrear o spacing num campo do CSV é mais simples e mais auditável. |
| Permutação manual por estrato | `sklearn.model_selection.StratifiedShuffleSplit` | **scikit-learn não está pinado no projeto** e adicioná-lo só para isso cria dependência cujo algoritmo interno pode mudar entre versões. Uma permutação por estrato com `default_rng(42)` é estável por versão, auditável em 15 linhas e dá controle exato do arredondamento. **Não adicionar scikit-learn.** |
| Cache em `.npy` por imagem | HDF5 / zarr / um `.npy` único memory-mapped | Um arquivo por imagem permite hash individual no manifesto, retomada parcial e diff mental trivial. `np.load` de 512×512 int16 custa 0,29 ms [VERIFIED: medido]. Não vale a complexidade de um formato de container. |

**Instalação:**

```bash
# D-01/D-18: todo comando uv roda na MESMA invocação de shell que a guarda
source 01-ambiente/guarda_ambiente.sh && uv add \
  "pylibjpeg==2.1.0" "pylibjpeg-openjpeg==2.6.0" "pylibjpeg-libjpeg==2.5.0"
```

## Package Legitimacy Audit

`slopcheck` **não pôde ser instalado nesta sessão** (ação bloqueada pelo classificador de
permissões do ambiente). Auditoria feita manualmente com a API JSON do PyPI
[VERIFIED: pypi.org/pypi/\<pkg\>/json, 2026-11-11].

| Pacote | Registro | Idade | Releases | Repositório | slopcheck | Disposição |
|--------|----------|-------|----------|-------------|-----------|------------|
| `pylibjpeg` | PyPI | 6,7 anos (1º em 2020-03-14) | 9 | `github.com/pydicom/pylibjpeg` | indisponível | Aprovado |
| `pylibjpeg-openjpeg` | PyPI | 6,4 anos (1º em 2020-06-12) | 19 | `github.com/pydicom/pylibjpeg-openjpeg` | indisponível | Aprovado |
| `pylibjpeg-libjpeg` | PyPI | 6,7 anos (1º em 2020-03-16) | 17 | `github.com/pydicom/pylibjpeg-libjpeg` | indisponível | Aprovado |

**Pacotes removidos por veredito [SLOP]:** nenhum.
**Pacotes marcados [SUS]:** nenhum.

**Por que estes podem ser tratados como `[VERIFIED]` apesar da ausência do slopcheck:** os três
foram **descobertos na tabela oficial de plugins do pydicom**, não por busca na web nem por
memória; os três pertencem à organização `pydicom` no GitHub, a mesma que publica o `pydicom`
já pinado no projeto; têm 6+ anos e histórico contínuo de releases. Ainda assim, por disciplina
de processo, **o plano deve inserir um `checkpoint:human-verify` antes do `uv add`** — a
usuária confirma visualmente os três nomes e a organização de origem antes do install. É o
custo de uma tela e fecha a única lacuna real.

## Architecture Patterns

### Fluxo de dados

```
   .dcm (J2K ou JPEG-LS P14)              OVERLAY/*.png + PNG/*.png
            │                                       │
            ▼                                       ▼
   pydicom.dcmread + pixel_array           |OVERLAY − PNG|.max(canal) > 0
   (EXIGE plugin pylibjpeg-*)                        │  (D-25)
            │                                       │
            ▼ bruto (int16/uint16)                  ▼ mascara bool nativa
   HU = bruto × Slope + Intercept                   │
            │                                       │
            ▼                                       │
   CLAMP [−1024, 3071]  ◄── mata sentinelas        │
            │              −3024/−2048/−2000        │
            └──────────────┬────────────────────────┘
                           ▼
          GEOMETRIA (shape alvo calculado UMA vez)
          imagem: resize order=1, anti_aliasing=True, pad = −1024 HU
          mascara: resize order=0, anti_aliasing=False, pad = 0
          registra spacing_efetivo = spacing × max(rows,cols)/512     (D-27)
                           │
                           ▼
            MATERIALIZA em C:\tcc-runs\preproc\
            hu/<grupo>/<id>.npy  (int16, 512×512)
            mascara/<grupo>/<id>.npy  (uint8, 512×512)
                           │
          ┌────────────────┴────────────────┐
          ▼                                 ▼
   hash PixelData → exclusoes.csv    índice de atributos
   (dedup PREP-03, D-23/D-24)        (grupo, area_mm2, spacing, ...)
          │                                 │
          └────────────────┬────────────────┘
                           ▼
          ESTRATIFICAÇÃO (classe × tercil de área, rng=default_rng(42))
          maior-resto → 70/15/15                               (D-21, D-15)
                           │
                           ▼
          splits/split_interno.csv  +  splits/external_test.csv
          (COMMITADOS — ponto de não retorno)                  (PREP-05)
                           │
          ┌────────────────┴────────────────┐
          ▼                                 ▼
   carregar_split("treino"|"validacao")   carregar_split_teste()
   janelamento 2 canais em tempo de carga  só em avaliar_final.py
   levanta ValueError em "teste"  (D-22)   (Phase 5)
```

### Recommended Project Structure

```
04-experimentos/
├── treinamento/
│   ├── imagem.py          # converter_para_hu, aplicar_janela, montar_canais
│   ├── geometria.py       # calcular_shape_alvo, redimensionar_para_512, spacing efetivo
│   ├── mascaras.py        # derivar_mascara (OVERLAY−PNG), area_mm2
│   ├── dados.py           # carregar_split (a guarda de D-22), Dataset do torch
│   └── configuracao.py    # ESTENDER: ConfiguracaoPreprocessamento
├── preprocessamento/
│   ├── materializar.py    # roda uma vez: decodifica, converte, geometria, grava cache
│   ├── deduplicar.py      # hash de PixelData → exclusoes.csv (PREP-03)
│   └── gerar_splits.py    # PONTO DE NÃO RETORNO (PREP-05)
├── configuracoes/
│   └── unet-base.yaml     # ESTENDER: bloco preprocessamento
└── testes/
    ├── test_imagem.py     # conversão HU tabelada + janelamento
    ├── test_geometria.py  # contrato aritmético do spacing
    ├── test_mascaras.py   # lacuna de magnitude, alfa, order=0
    ├── test_dados.py      # guarda de D-22
    └── test_base_real.py  # @pytest.mark.base: ar/parênquima na base real

02-dados/splits/           # COMMITADO
├── split_interno.csv
├── external_test.csv
├── exclusoes.csv
└── estratos.json          # fronteiras dos tercis + contagens por estrato
```

Os CSVs de split vão **no repositório** (`02-dados/splits/`, não gitignored), porque PREP-05
exige "materializados em CSVs versionados". O cache de 3,3 GiB vai para `C:\tcc-runs\preproc\`
pela raiz de saída já resolvida por `configuracao.resolver_raiz_saida` (D-12).

### Pattern 1: Conversão HU com clamp — a ordem importa

```python
HU_MINIMO: int = -1024   # ar seco a 1 atm; piso do intervalo CT de 12 bits
HU_MAXIMO: int = 3071    # teto do intervalo CT de 12 bits

def converter_para_hu(bruto: np.ndarray, inclinacao: float, intercepto: float) -> np.ndarray:
    """Converte valores armazenados em Unidades Hounsfield (Seção 2.3).

    A transformação é a LUT de modalidade linear do DICOM: `HU = bruto × Slope + Intercept`
    (PS3.3 C.11.1.1.2). Verificado nas 7 combinações de (Intercept, BitsStored,
    PixelRepresentation) presentes na base — inclusive Intercept = −8192 com
    PixelRepresentation = 0 —, todas com ar em ≈ −1000 HU após a fórmula simples.

    O clamp NÃO é cosmético: a base usa sentinelas de fora-do-campo-de-visão que variam por
    arquivo (−3024, −2048, −2000 HU, até 40% dos pixels de uma imagem). Sem o corte, essas
    sentinelas sobrevivem ao janelamento como fundo de magnitude arbitrária e desalinham a
    normalização entre imagens de scanners diferentes.
    """
    if bruto.ndim != 2:
        raise ValueError(f"esperado array 2D de um corte axial; recebido shape {bruto.shape}")
    hu = bruto.astype(np.float32) * np.float32(inclinacao) + np.float32(intercepto)
    return np.clip(hu, HU_MINIMO, HU_MAXIMO)
```

**Não** derivar nada de `RescaleType`, `BitsStored` nem `PixelRepresentation` — ver
§Conversão HU: o veredito.

### Pattern 2: Janelamento, derivando os limites do par WL/WW

```python
def aplicar_janela(hu: np.ndarray, centro: int, largura: int) -> np.ndarray:
    """Normaliza HU para [0, 1] na janela (centro, largura) — Seção 2.4, PREP-02.

    Parênquima (WL 40 / WW 80) → [0, 80] HU; ampla (WL 80 / WW 200) → [−20, 180] HU.
    """
    if largura <= 0:
        raise ValueError(f"largura de janela deve ser > 0; recebido {largura}")
    inferior = centro - largura / 2.0
    return np.clip((hu - inferior) / float(largura), 0.0, 1.0).astype(np.float32)
```

D-28 produz `canais = np.stack([parenquima, ampla])`, shape `(2, 512, 512)`.

### Pattern 3: Geometria com shape alvo calculado uma única vez

```python
LADO_ALVO: int = 512

def calcular_shape_alvo(linhas: int, colunas: int) -> tuple[tuple[int, int], float]:
    """Escala isotrópica do maior lado para 512 (D-27). Devolve (shape, fator)."""
    fator = LADO_ALVO / float(max(linhas, colunas))
    return (max(1, round(linhas * fator)), max(1, round(colunas * fator))), fator
```

O **mesmo** `shape` e o **mesmo** `fator` alimentam imagem e máscara. Calcular duas vezes é a
fonte número um de desalinhamento de 1 px entre imagem e alvo — erro que não quebra nada e
reduz o Dice de forma invisível.

- Imagem: `resize(hu, shape, order=1, anti_aliasing=True, preserve_range=True, mode="constant", cval=HU_MINIMO)`
- Máscara: `resize(mascara.astype(np.uint8), shape, order=0, anti_aliasing=False, preserve_range=True) > 0`
- Preenchimento até 512×512: **centralizado**, `np.pad` com `constant_values=HU_MINIMO` na
  imagem e `0` na máscara.
- `spacing_efetivo = spacing_original / fator` (e `fator ≤ 1` sempre nesta base, porque todas
  as imagens não-512 são **maiores** que 512 — verificado: `Rows` até 788, `Columns` até 565).

### Pattern 4: Derivação de máscara (D-25), com a lacuna medida

```python
LIMIAR_DIFERENCA: int = 32   # qualquer valor em [1, 63] dá a MESMA máscara

def derivar_mascara(overlay_rgba: np.ndarray, png_rgba: np.ndarray) -> np.ndarray:
    """Máscara = pixels onde o OVERLAY difere do PNG base, sem casar cor (D-25, PREP-04).

    Medido em 563 pares da base: a magnitude mínima não-nula da diferença é 64, e NENHUM pixel
    tem magnitude em [1, 31]. A anotação é opaca, sem anti-aliasing e sem ruído de compressão,
    então o limiar é folgado por construção — está aqui como guarda de regressão, não como
    ajuste. Este é o procedimento que deu Dice 1,0 contra as MASKS dos autores nas 63 imagens
    anotadas da External_Test.
    """
    if overlay_rgba.shape != png_rgba.shape:
        raise ValueError(
            f"OVERLAY e PNG devem ter o mesmo shape; recebidos "
            f"{overlay_rgba.shape} e {png_rgba.shape}"
        )
    a = overlay_rgba[..., :3].astype(np.int16)
    b = png_rgba[..., :3].astype(np.int16)
    return np.abs(a - b).max(axis=2) > LIMIAR_DIFERENCA
```

### Pattern 5: Estratificação determinística (D-21 + D-15)

```python
def particionar(estratos: dict[str, list[str]], semente: int = 42) -> dict[str, str]:
    """70/15/15 por estrato, com maior-resto (PREP-05).

    Gerador PRÓPRIO (`default_rng`), não o estado global de `fixar_sementes`: assim o split
    não muda se a ordem das chamadas em sementes.py mudar.
    """
    gerador = np.random.default_rng(semente)
    destino: dict[str, str] = {}
    for nome in sorted(estratos):                      # ordem das chaves é determinística
        ids = sorted(estratos[nome])                   # ordem dos itens também
        ordem = gerador.permutation(len(ids))
        n_treino, n_validacao, n_teste = repartir_maior_resto(len(ids), (0.70, 0.15, 0.15))
        for posicao, indice in enumerate(ordem):
            if posicao < n_treino:
                rotulo = "treino"
            elif posicao < n_treino + n_validacao:
                rotulo = "validacao"
            else:
                rotulo = "teste"
            destino[ids[indice]] = rotulo
    return destino
```

### Pattern 6: A guarda de D-22 por construção

A Phase 1 **já** preparou o terreno: `ConfiguracaoDados` tem só `split_treino` e
`split_validacao`, com o comentário `"Sem split_teste, por regra"`. Manter assim.

```python
SPLITS_DE_TREINO: frozenset[str] = frozenset({"treino", "validacao"})

def carregar_split(caminho: Path, split: str) -> pd.DataFrame:
    """Carrega um split para treino. O teste congelado é inacessível aqui (D-22, PREP-06).

    Não existe parâmetro, flag ou variável de ambiente que libere "teste": o teste é lido
    exclusivamente por `carregar_split_teste`, chamada só em `avaliar_final.py`.
    """
    if split not in SPLITS_DE_TREINO:
        raise ValueError(
            f"carregar_split aceita apenas {sorted(SPLITS_DE_TREINO)}; recebido {split!r}. "
            "O teste congelado só é legível por avaliar_final.carregar_split_teste (D-22)."
        )
    ...
```

### Anti-Patterns to Avoid

- **Amostrar ar nos cantos da imagem.** Medido: até 40% dos pixels são sentinela de
  out-of-FOV em −3024/−2048/−2000 HU, e são exatamente os cantos. Um teste "canto ≈ −1000"
  falharia em massa e, pior, um teste "canto < −900" passaria por motivo errado.
- **Preencher o pad com 0.** 0 HU é água/líquor. Na janela de parênquima ([0, 80] HU) o pad
  viraria uma borda cinza que o modelo aprende como tecido. Preencher com `HU_MINIMO`.
- **Janelar antes da geometria.** Interpolar em [0,1] pós-janela perde HU e torna o
  janelamento irreversível — e D-28 fica refém de re-materializar 3,3 GiB para mudar uma janela.
- **`anti_aliasing=True` na máscara.** Inventa rótulo fracionário na borda da lesão; contradiz
  D-27 explicitamente.
- **Chamar `resize`/`zoom` separado para imagem e máscara.** Shapes podem divergir em 1 px.
- **Usar `os.scandir`/`glob` sem `sorted()` para alimentar o split.** A ordem do sistema de
  arquivos não é garantida; muda entre máquinas e após defragmentação. `gerar_manifesto.py`
  já resolve isso — reusar o padrão.
- **Deduplicar depois do split.** PREP-03 diz "antes de qualquer split" por um motivo: uma
  duplicata atravessando treino/teste é vazamento.

## Don't Hand-Roll

| Problema | Não construir | Usar | Por quê |
|----------|---------------|------|---------|
| Decodificar JPEG 2000 / JPEG Lossless P14 | Decodificador próprio ou leitura manual de `PixelData` | `pylibjpeg-openjpeg`, `pylibjpeg-libjpeg` | São codecs. O `PixelData` de um DICOM comprimido é um fluxo encapsulado — ler bytes crus devolve lixo |
| Reamostragem 2D com anti-aliasing | Loop de interpolação bilinear | `skimage.transform.resize` | Anti-aliasing correto exige filtro gaussiano dependente do fator de escala |
| Componente conexa / preenchimento de buracos (máscara da cabeça na validação) | Flood fill próprio | `scipy.ndimage.label`, `binary_fill_holes`, `binary_dilation` | Rotulagem de componentes é clássica e tem casos-limite de conectividade |
| Sorteio reprodutível por estrato | `random.shuffle` com `random.seed` | `np.random.default_rng(42).permutation` | O `random` global é compartilhado e mutável por qualquer import; `default_rng` é um objeto isolado com garantia de estabilidade de fluxo entre versões do NumPy |
| Aplicar a LUT de modalidade | Interpretar `BitsStored`/`HighBit`/`PixelRepresentation` à mão | `ds.pixel_array` do pydicom + Slope/Intercept | O pydicom já aplica signedness, `BitsStored` e desempacotamento; refazer isso é o caminho mais curto para HU errado |

**Key insight:** o pydicom já entrega o `pixel_array` com o tipo e o sinal corretos — foi
verificado nesta sessão que `(−8192, BitsStored=16, PR=0)` chega como `uint16` e
`(0, BitsStored=13, PR=1)` como `int16`, ambos corretos. **Toda** a tentação de "tratar bits"
nesta fase é retrabalho de algo que a biblioteca já fez.

## Conversão HU: o veredito (PREP-01)

As quatro perguntas do CONTEXT, respondidas com medição na base.

### Distribuição real das combinações

Verificado nos 6.850 DICOMs [VERIFIED: pydicom no venv do projeto, 2026-11-11]:

| `(Intercept, BitsStored, PixelRepresentation)` | n | dtype entregue | HU após fórmula simples (mediana do ar / moda do parênquima) |
|---|---|---|---|
| `(−1024, 16, 1)` | 2.579 | `int16` | −993 / 31 |
| `(−1024, 12, 0)` | 1.963 | `uint16` | −998 / 36 |
| `(0, 16, 1)` | 1.666 | `int16` | −996 / 33 |
| **`(−8192, 16, 0)`** | **407** | `uint16` | **−1001 / 38** |
| `(0, 13, 1)` | 186 | `int16` | −998 / 39 |
| `(−1200, 12, 0)` | 34 | `uint16` | −1004 / 33 |
| `(0, 12, 1)` | 15 | `int16` | (os 15 arquivos JPEG-LS P14, hoje indecodificáveis) |

### 1. A fórmula simples basta?

**Sim. `HU = pixel × RescaleSlope + RescaleIntercept` é suficiente e correta para todos os
grupos, incluindo −8192.** Nenhum deslocamento de bits, nenhuma reinterpretação de sinal,
nenhum uso de `PixelPaddingValue` na conversão.

Justificativa normativa: o DICOM define a LUT de modalidade como `output = m × SV + b`, com
`m` = Rescale Slope e `b` = Rescale Intercept; ou existe uma `Modality LUT Sequence` **ou** o
par Slope/Intercept, nunca os dois [CITED: DICOM PS3.3 C.11.1 / C.11.1.1.2]. A base só tem o
par linear. `BitsStored` e `PixelRepresentation` descrevem o **empacotamento** dos valores
armazenados e são consumidos pelo decodificador, não pela LUT — e o `pixel_array` do pydicom
já os aplicou (prova: PR=1 devolve `int16` com mínimo negativo; PR=0 devolve `uint16`).

Justificativa empírica, que é a que vale aqui: nas 6 combinações decodificáveis, a mediana do
ar extracraniano ficou entre **−1025 e −957 HU** e a moda do parênquima entre **15 e 61 HU**
(319 imagens amostradas, 80 por grupo, semente 42). Um erro de interpretação de bits
produziria desvio de centenas ou milhares de HU, não de 40.

O caso −8192 é simplesmente um scanner que grava com **offset de 8192** em inteiro sem sinal:
valores brutos observados 7.151–10.542 → HU −1041..2350. Perfeitamente dentro da faixa física.
Não há nada de exótico.

### 2. O que significa `RescaleType = US`?

`US` é um **termo definido do DICOM que significa "Unspecified"** — unidades não especificadas;
`HU` significa Hounsfield Units; `H` não é termo definido pelo padrão, que permite
explicitamente valores fora da lista [CITED: DICOM PS3.3 C.11.1.1.2].

**`RescaleType` é rotulagem, não matemática.** Não participa da LUT de modalidade. **Não
ramificar o código por `RescaleType`.** Confirmado empiricamente: as imagens com `US` dão ar
em −996 HU e as com `HU` em −993 HU — estatisticamente indistinguíveis. Um scanner que grava
`US` com Slope/Intercept corretos é apenas um scanner desleixado no metadado descritivo.

O único uso legítimo é **documental**: registrar a distribuição de `RescaleType` no relatório
de pré-processamento, como evidência de heterogeneidade de origem da base para a seção de
limitações do artigo.

### 3. As imagens com intercept −8192 são tratáveis ou devem ser excluídas?

**Tratáveis. Não excluir nenhuma.** O que decide isso empiricamente — e o que foi feito:
converter com a fórmula simples e verificar que os âncoras físicos aparecem onde devem. Nas 10
amostras do grupo `(−8192, 16, 0)`: mediana do ar entre −1008 e −965 HU, p5 do ar entre −1060
e −1006, moda do parênquima entre 35 e 61 HU. **São os melhores números de todos os grupos**
(e, de passagem, os únicos com `frac_fora_fov = 0`, isto é, sem sentinela de out-of-FOV).

Esse mesmo critério deve ficar no código como **triagem automática e registrada**, não como
inspeção manual: `materializar.py` calcula ar e parênquima de cada imagem e grava num relatório
`preproc/aferição_hu.csv`; qualquer imagem fora da tolerância vai para `exclusoes.csv` com
motivo `hu_implausivel` e entra na contagem de limitações (coerente com D-26, que já estabelece
o padrão de excluir com motivo versionado). Pela medição atual, **a expectativa é zero
exclusões por esse motivo** — o mecanismo existe para pegar a imagem patológica que não foi
amostrada, não para resolver o −8192.

### 4. Validação como teste pytest

O alvo do CONTEXT é "ar ≈ −1000 HU e água ≈ 0 HU". **O ar é diretamente mensurável e robusto.
A água não existe numa TC de crânio** — não há phantom na imagem. Esta pesquisa testou o
substituto óbvio (líquor nos ventrículos, nominalmente 0–15 HU) e **descartou**: o percentil 2
do tecido intracraniano variou de −48 a +12 HU entre imagens (volume parcial com sulcos e
gordura orbitária), largura que torna qualquer tolerância ou inútil ou falsamente aprovadora.

O substituto defensável, medido e estável é a **moda do parênquima cerebral** (substância
branca/cinzenta, 20–45 HU nominal; medido 15–61 HU). Ela ancora a **escala** da conversão, que
é exatamente o que um erro de Slope/Intercept distorceria, e junto com o ar fixa os dois graus
de liberdade da transformação linear. Vale registrar essa substituição honestamente no artigo:
*"a calibração foi verificada por ar e por parênquima; não há referência de água na imagem."*

#### Teste A — unitário, sintético, determinístico (`test_imagem.py`, rápido)

É o teste que realmente pega erro de código. Tabelado sobre as 7 combinações reais da base,
sem tocar em disco:

```python
@pytest.mark.parametrize(
    ("bruto", "inclinacao", "intercepto", "esperado"),
    [
        # (Intercept, BitsStored, PixelRepresentation) presentes na base
        (np.int16(24), 1.0, -1024.0, -1000.0),      # (−1024, 16, 1): ar
        (np.uint16(26), 1.0, -1024.0, -998.0),      # (−1024, 12, 0): ar
        (np.int16(-1000), 1.0, 0.0, -1000.0),       # (0, 16, 1): já em HU
        (np.uint16(7192), 1.0, -8192.0, -1000.0),   # (−8192, 16, 0): ar — o caso suspeito
        (np.uint16(8192), 1.0, -8192.0, 0.0),       # (−8192, 16, 0): água
        (np.uint16(196), 1.0, -1200.0, -1004.0),    # (−1200, 12, 0): ar
        (np.int16(40), 1.0, 0.0, 40.0),             # (0, 13, 1): parênquima
    ],
)
def test_conversao_hu_cobre_as_combinacoes_da_base(bruto, inclinacao, intercepto, esperado):
    entrada = np.full((4, 4), bruto, dtype=bruto.dtype)
    assert converter_para_hu(entrada, inclinacao, intercepto)[0, 0] == pytest.approx(esperado)


@pytest.mark.parametrize("sentinela", [-3024.0, -2048.0, -2000.0])
def test_clamp_elimina_sentinelas_de_fora_do_fov(sentinela):
    """As três sentinelas observadas na base precisam cair em HU_MINIMO."""
    bruto = np.full((4, 4), sentinela, dtype=np.float32)
    assert (converter_para_hu(bruto, 1.0, 0.0) == HU_MINIMO).all()
```

#### Teste B — invariante sobre a base real (`test_base_real.py`, marcado `base`)

Amostra determinística (`default_rng(42)`, 40 imagens por grupo) para rodar em ~1 min; o
`materializar.py` roda a mesma aferição em 100% da base e grava o CSV.

**Como amostrar o ar de forma robusta** — a parte que importa, porque a abordagem ingênua
(cantos) está errada:

1. `valido = hu > HU_MINIMO` — descarta tudo que o clamp colapsou, isto é, as sentinelas de
   out-of-FOV. (Sem clamp: `hu >= -1500`.)
2. `cabeca = binary_fill_holes(hu > -300)`; manter a **maior componente conexa**; preencher
   buracos de novo. O limiar −300 HU separa cabeça de ar com folga enorme (gordura ≈ −100).
3. `ar = valido & ~binary_dilation(cabeca, iterations=8)` — a dilatação de 8 px (≈ 3,5 mm no
   spacing mediano de 0,488 mm) é a margem contra volume parcial na pele.
4. Exigir `ar.sum() >= 500` px; abaixo disso, `pytest.skip` com o id (FOV muito justo).
5. Estatística: **mediana**, nunca média. A mesa e o suporte de cabeça caem dentro da região
   de ar e aparecem com HU até +350 — medido: o p95 do ar chega a +349 em alguns arquivos,
   enquanto a mediana nunca passa de −957.
6. **Tolerância: `-1050 <= mediana(ar) <= -930`.** Medido em 319 imagens de todos os grupos:
   mínimo **−1025**, máximo **−957**. A faixa dá ~25 HU de margem em cada ponta — frouxa o
   bastante para não dar falso alarme, apertada o bastante para pegar qualquer erro real (um
   intercept perdido desloca ≥ 1024 HU; um Slope ignorado, centenas).

**Parênquima (o substituto da água):**

1. `intracraniano = cabeca & ~binary_dilation(hu > 400, iterations=3)` — remove crânio e a
   zona de volume parcial do osso.
2. `par = hu[intracraniano & (hu > -50) & (hu < 100)]`; exigir ≥ 2.000 px.
3. Moda num histograma de passo 2 HU em [−50, 100].
4. **Tolerância: `10 <= moda(parênquima) <= 70`.** Medido: mínimo **15**, máximo **61**.

```python
@pytest.mark.base
@pytest.mark.parametrize("caminho", amostra_deterministica(n_por_grupo=40))
def test_ancoras_fisicas_da_conversao_hu(caminho):
    """Ar ≈ −1000 HU e parênquima ≈ 20–45 HU (PREP-01, D-17).

    Tolerâncias derivadas de medição em 319 imagens da base (ar: −1025..−957;
    parênquima: 15..61), não de literatura. Usa MEDIANA do ar porque a mesa do
    tomógrafo cai na região extracraniana com HU até +350.
    """
    hu = converter_para_hu(*ler_bruto(caminho))
    ar = amostrar_ar(hu)
    if ar.size < 500:
        pytest.skip(f"campo de visão justo em {caminho}: só {ar.size} px de ar")
    assert -1050.0 <= float(np.median(ar)) <= -930.0
    assert 10.0 <= moda_do_parenquima(hu) <= 70.0
```

#### Teste C — disponibilidade de decodificador (o teste que teria pego o bloqueador)

```python
@pytest.mark.base
def test_toda_sintaxe_de_transferencia_da_base_e_decodificavel():
    """A base é 100% comprimida: 6.835 em JPEG 2000 Lossless e 15 em JPEG Lossless P14 SV1.
    Sem pylibjpeg-libjpeg instalado, os 15 levantam RuntimeError no pixel_array."""
    for sintaxe, exemplo in UM_EXEMPLO_POR_SINTAXE.items():
        pydicom.dcmread(exemplo).pixel_array   # não deve levantar
```

## Materializar em disco ou converter em tempo de carga?

**Decisão: materializar HU int16 512×512 em disco; janelar em tempo de carga.** Os três
critérios, com números medidos:

| Critério | Medição | Veredito |
|---|---|---|
| Custo de decodificação | **27,5 ms/imagem** (dcmread + pixel_array J2K). Base inteira: **3,1 min por época** só de decodificação; subconjunto com lesão da Trilha B: ~1 min/época | Materializar. Com 100+ épocas na RTX 2060 isso é mais de uma hora de CPU jogada fora, e em Windows os workers do DataLoader são processos novos com overhead de spawn |
| Custo de leitura do cache | `np.load` de int16 512×512: **0,29 ms** — **95× mais rápido** | Materializar |
| Custo de disco | HU int16 512×512 × 6.850 = **3,34 GiB** em `C:\tcc-runs\preproc\` (fora do sync, D-12). Se fosse float32 de 2 canais: 13,4 GiB | Aceitável |
| Rastreabilidade | O cache é um artefato hasheável, cobrível por manifesto, gerado por uma execução registrada por `criar_execucao` (D-13). "Qual pixel exato entrou no modelo" passa a ser uma pergunta respondível | Materializar |
| VRAM de 6 GB | Irrelevante para essa escolha: o cache mora em disco, não na GPU. O que a RTX 2060 exige é `batch_size` pequeno + AMP, já previsto no YAML da Phase 1 | Neutro |

**Por que materializar HU e não os canais já janelados:** janelar é um `clip` + divisão — custo
desprezível em tempo de carga. Materializar pós-janela congelaria D-28 no disco: trocar uma
janela, ou reabrir o item diferido "um experimento por janela" na Phase 7, exigiria
re-materializar 3,3 GiB. Mantendo HU no cache, as janelas seguem sendo **parâmetro do YAML
versionado** (`ConfiguracaoJanelas` já existe em `configuracao.py`) — que é exatamente o que
D-11 pede do artefato citável.

Materializar a **máscara** junto, como `uint8` 512×512 (3,34 GiB → na prática muito menos se
gravada com `np.savez_compressed`; mas manter `.npy` simples e hasheável individualmente).

Formato recomendado: `C:\tcc-runs\preproc\<versao>\hu\<grupo>\<id>.npy` e
`.../mascara/<grupo>/<id>.npy`, mais `.../indice.csv` com um registro por imagem, e
`.../MANIFESTO.csv` (mesmo schema de `02-dados/manifesto_integridade.csv`, reusando
`gerar_manifesto.py`). O `<versao>` no caminho evita que um bug corrigido sobrescreva
silenciosamente um cache que já produziu número.

## Geometria, spacing e as métricas em milímetros

Medido nos 6.850 DICOMs [VERIFIED: nesta sessão]:

- **256 imagens com `Rows != Columns`** (3,7%). Todas são **maiores** que 512 no maior lado
  (`Rows` até 788, `Columns` até 565), logo o fator de escala de D-27 é **sempre ≤ 1** — é
  sempre *downscale*, o que torna `anti_aliasing=True` na imagem obrigatório (sem ele,
  aliasing de subamostragem) e inofensivo na máscara (onde é proibido por D-27).
- **242 imagens com `PixelSpacing` linha ≠ coluna** — e **todas as 242 são exatamente as
  não-quadradas**. Mas a anisotropia é **numericamente irrelevante**: as razões
  `spacing_linha/spacing_coluna` são 1,000 (206 casos), 1,001 (24) e 0,999 (12). É
  arredondamento de string DICOM (ex.: `0.3984 × 0.3982`), não anisotropia física. **D-27 se
  sustenta**: o espaçamento é isotrópico para qualquer efeito prático, com erro máximo de 0,1%
  — três ordens de grandeza abaixo da resolução de HD95/ASSD.
- Spacing mediano 0,488 mm; 114 valores distintos.

**Contabilidade do spacing que torna HD95/ASSD exatos (D-27):**

```
fator = 512 / max(linhas, colunas)
spacing_efetivo_linha  = spacing_linha  / fator
spacing_efetivo_coluna = spacing_coluna / fator
```

Gravar **as duas** colunas no CSV de split, não um escalar. Custa duas colunas e (a) preserva o
0,1% de anisotropia caso a Phase 5 queira ser rigorosa, (b) deixa a invariante testável:

```python
def test_spacing_efetivo_preserva_a_extensao_fisica():
    """O campo de visão em mm não muda com a reamostragem (D-27) — é isso que mantém
    HD95 e ASSD em milímetros corretos apesar dos 114 espaçamentos da base."""
    shape, fator = calcular_shape_alvo(574, 512)
    assert 512 * (0.4734 / fator) == pytest.approx(574 * 0.4734, rel=1e-6)
```

**Armadilha do padding nas métricas:** a extensão física de 512 px passa a incluir a faixa de
preenchimento, que não existia na imagem original. Para Dice isso é inofensivo (pad é fundo em
imagem e máscara). Para HD95/ASSD também, **desde que** nenhuma predição caia no pad — o que o
módulo de avaliação da Phase 5 deve garantir mascarando pela região válida. Portanto: **gravar
também `linhas_validas` e `colunas_validas`** (o shape pós-escala, pré-pad) no CSV de split.
Sem esse par de colunas, a Phase 5 não tem como reconstruir a região válida, e isso é
exatamente o tipo de informação que não dá para recuperar depois de o split estar congelado.

## Estratificação reprodutível (PREP-05, D-21)

### Estratos

7 estratos: `Normal` (1) + `Ischemia` × tercil (3) + `Bleeding` × tercil (3). `External_Test`
**não entra no split** (D-19) — vai para `external_test.csv` com `split = "externo"`.

Tamanhos esperados após exclusões: Normal ≈ 4.426, Ischemia 1.130 (≈ 377/tercil), Bleeding
≈ 1.087 (≈ 362/tercil). **Nenhum estrato é pequeno** — o menor dá ~54 imagens no fatia de 15%,
então não há o problema clássico de estrato que não divide. O teste primário interno fica com
~334 imagens com lesão, confirmando o dimensionamento de D-19.

### Definição da área para o tercil

Recomendação: **área em mm²** = `n_px_mascara × spacing_linha × spacing_coluna`, calculada na
**máscara nativa, antes da reamostragem**. Razões: (a) é a grandeza fisicamente comparável
entre imagens, e a base tem 114 spacings — tercil em fração-de-imagem mistura lesão pequena
com scanner de FOV largo; (b) é a mesma unidade de HD95/ASSD, coerente com o artigo; (c) antes
da reamostragem não há perda por interpolação. Gravar **as três** colunas (`area_px`,
`area_mm2`, `area_fracao`) e as fronteiras dos tercis em `estratos.json`, para que um revisor
possa recalcular.

### Armadilhas de reprodutibilidade em estratificação multi-chave

1. **Ordem do sistema de arquivos.** `os.scandir`/`glob` não garantem ordem; ela muda entre
   máquinas. Toda lista que alimenta o sorteio passa por `sorted()` explícito — chaves dos
   estratos e itens dentro de cada estrato. Reusar o padrão de travessia determinística de
   `gerar_manifesto.py`.
2. **Gerador global compartilhado.** Usar `np.random.default_rng(42)` **próprio da função de
   split**, não o estado global de `fixar_sementes(42)`. Se qualquer coisa for inserida antes na
   ordem de consumo do RNG global, o split muda — e o split é irreversível. Isto é uma exceção
   deliberada e documentada a D-15: a semente é a mesma 42 de `SEMENTE_PROTOCOLO`, o gerador é
   isolado.
3. **Arredondamento inconsistente.** `int(0.70 * n)` em cada estrato faz os totais não fecharem
   em 100%. Usar **maior-resto**: calcular as três quotas exatas, truncar, distribuir os
   resíduos por ordem decrescente de parte fracionária com desempate determinístico (treino →
   validação → teste). Gravar os totais em `estratos.json`.
4. **`groupby` com ordem de categoria instável.** Em pandas, `groupby(..., sort=True)` e,
   se usar `Categorical`, fixar `categories` explicitamente. Nunca iterar `dict` de estratos
   sem `sorted()`.
5. **Fronteiras de tercil dependentes do conjunto.** Os tercis são calculados **após** as
   exclusões de PREP-03 e D-26. Se uma exclusão for adicionada depois, as fronteiras se movem
   e o split muda. Por isso: **exclusões primeiro, tercis depois, split por último, numa única
   execução de `gerar_splits.py`** — e as fronteiras gravadas em `estratos.json` como parte do
   artefato congelado.
6. **Float como chave.** Nunca usar `area_mm2` como chave de ordenação sem desempate: dois
   valores iguais podem trocar de posição. Ordenar por `(tercil, id)` com `id` inteiro.

### Teste de determinismo

```python
def test_split_e_reprodutivel_byte_a_byte(tmp_path):
    """PREP-05 exige geração única; se a regeneração divergir, o congelamento é fictício."""
    a = gerar_splits(indice_fixture, destino=tmp_path / "a", semente=42)
    b = gerar_splits(indice_fixture, destino=tmp_path / "b", semente=42)
    assert (tmp_path / "a" / "split_interno.csv").read_bytes() == \
           (tmp_path / "b" / "split_interno.csv").read_bytes()

def test_teste_nao_intersecta_treino_nem_validacao(split):
    """Vazamento é o defeito que o artigo inteiro não sobrevive (D-20)."""
    treino_val = set(split.query("split in ['treino','validacao']").id)
    assert not (treino_val & set(split.query("split == 'teste'").id))

def test_proporcoes_por_estrato(split):
    for _, g in split.groupby("estrato", sort=True):
        assert abs((g.split == "teste").sum() - 0.15 * len(g)) <= 1
```

## Formato dos CSVs (PREP-03 / PREP-05 / PREP-06)

Todos em `02-dados/splits/`, **commitados**, UTF-8, `\n`, cabeçalho em português, `id` como
inteiro, ordenados por `(grupo, id)` para que o diff do git seja legível.

### `split_interno.csv`

| Coluna | Tipo | Por que existe |
|---|---|---|
| `id` | int | Chave (o número do arquivo) |
| `grupo` | str | `Normal` / `Ischemia` / `Bleeding` |
| `caminho_dicom`, `caminho_png`, `caminho_overlay` | str | Relativos à raiz da base; `caminho_overlay` vazio em `Normal` (que não tem pasta OVERLAY) |
| `rotulo_ternario` | int | 0/1/2 — Trilha A (CLS-02/03) |
| `rotulo_binario` | int | 0/1 — Trilha A (CLS-01) |
| `split` | str | `treino` / `validacao` / `teste` — **a coluna que D-22 protege** |
| `estrato` | str | Ex.: `Bleeding_t2`; torna D-21 auditável sem recalcular |
| `tercil_area` | int\|vazio | 1/2/3; vazio em `Normal` |
| `area_px`, `area_mm2`, `area_fracao` | int/float | Base dos tercis e insumo de AVAL-02 (erro de área) |
| `linhas`, `colunas` | int | Shape nativo |
| `spacing_linha`, `spacing_coluna` | float | Nativos |
| `spacing_efetivo_linha`, `spacing_efetivo_coluna` | float | **Pós-D-27 — o que HD95/ASSD consomem** |
| `linhas_validas`, `colunas_validas` | int | Região não-preenchida; sem isso a Phase 5 não reconstrói a máscara de validade |
| `rescale_intercept`, `rescale_type`, `bits_stored`, `pixel_representation` | int/str | Evidência de heterogeneidade para a seção de limitações; permite auditar PREP-01 sem reler 6.850 DICOMs |
| `elegivel_trilha_a` | bool | Sempre `True` para quem está no CSV |
| `elegivel_trilha_b` | bool | `False` nas 5 de máscara vazia (D-26) e em `Normal` como alvo de treino de segmentação (mas `True` como negativa de avaliação — documentar a semântica escolhida na docstring) |

### `exclusoes.csv` — o artefato que PREP-03 e D-26 exigem

| Coluna | Conteúdo |
|---|---|
| `id`, `grupo`, `caminho` | Identificação |
| `motivo` | `duplicata_exata` \| `mascara_vazia` \| `hu_implausivel` |
| `escopo` | `total` (sai da base) \| `trilha_b` (sai só da segmentação — o caso de D-26) |
| `chave` | SHA-256 do `PixelData` nas duplicatas; vazio nos demais |
| `sobrevivente` | ID da cópia mantida (D-24); vazio nos demais |
| `dice_entre_anotacoes` | **novo**: Dice entre as máscaras das duas cópias — ver Open Question 1 |
| `detalhe` | Texto livre; ex.: `"contaminacao External_Test: a copia de Bleeding sai, a externa fica (D-23)"` |

### `estratos.json`

Fronteiras dos tercis em mm² por grupo, contagem por estrato e por split, semente, totais, e o
SHA-256 de `split_interno.csv`. É o que permite a um revisor refazer a conta sem rodar o código.

## Derivação das máscaras: as armadilhas verificadas (D-25, PREP-04)

As três preocupações levantadas no briefing foram **medidas**, e todas as três se resolvem
favoravelmente:

1. **Anti-aliasing nas bordas da anotação: não existe.** Em 563 pares OVERLAY/PNG (250 de
   Ischemia, 250 de Bleeding, 63 de External_Test), a **magnitude mínima não-nula** da
   diferença por canal é **64**, e **zero** pixels têm magnitude em [1, 31]. A anotação é opaca
   e com salto limpo. Qualquer limiar em [1, 63] dá a máscara idêntica. D-25 (`!= 0`) está
   correto; recomendo codificar o limiar `32` explícito como **guarda de regressão** — se uma
   versão futura da base trouxer overlay com transparência, o limiar e o teste associado
   quebram em vez de degradar em silêncio.
2. **Compressão do PNG: irrelevante.** São PNGs (sem perda) e a lacuna de 64 níveis acima prova
   que não há ruído de compressão. Confirmado também pelo Dice 1,0 contra as MASKS dos autores.
3. **Canal alfa do RGBA: constante 255.** Verificado em 12 arquivos de todos os grupos: o único
   valor de alfa presente é 255, tanto no OVERLAY quanto no PNG base. Portanto: **descartar o
   alfa** (`[..., :3]`), nunca incluí-lo na diferença. Incluir o alfa seria inofensivo hoje e
   uma bomba silenciosa se a base mudar.
4. **Detalhe adicional:** o PNG base é **RGBA mas cinza** (R=G=B verificado) — usá-lo como
   imagem de treino seria errado de qualquer forma; a imagem vem do DICOM, o PNG serve só como
   referência para a diferença. `Normal` não tem pasta `OVERLAY`: a máscara é toda zero por
   construção, e o código deve afirmar isso explicitamente em vez de tentar abrir arquivo
   inexistente.
5. **Shapes divergentes OVERLAY vs PNG:** a auditoria mostra pares onde o OVERLAY é
   `(512, 552)` e o PNG `(552, 512)` — ordem de eixos reportada diferente pelo PIL (`size` vs
   `shape`). O código deve comparar `np.array(...).shape` dos dois, não `Image.size`, e
   levantar `ValueError` se divergirem de fato.

## Common Pitfalls

### Pitfall 1: Os 15 arquivos JPEG Lossless P14 param o pipeline no meio

**O que dá errado:** `ds.pixel_array` levanta
`RuntimeError: Unable to decompress 'JPEG Lossless, Non-Hierarchical, First-Order Prediction
(Process 14 [Selection Value 1])' pixel data because all plugins are missing dependencies`.
**Por que acontece:** a base é 100% comprimida; o Pillow cobre JPEG 2000 mas não essa sintaxe,
e nem `pylibjpeg` nem `gdcm` estão no `pyproject.toml` (confirmado nesta sessão: só `PIL`
disponível; `JPEG2000LosslessDecoder.available_plugins == ('pillow',)`).
**Como evitar:** pinar `pylibjpeg-libjpeg==2.5.0` + `pylibjpeg==2.1.0` **na primeira tarefa da
fase**. Teste C acima.
**Sinais de alerta:** `materializar.py` processa 6.835 imagens e falha; ou pior, um
`try/except` largo (o estilo de `auditoria-base/`) engole os 15 e o pipeline segue com 6.835
imagens sem ninguém notar. **O script de materialização deve falhar fechado**, nunca
contabilizar silenciosamente.

### Pitfall 2: Trocar de plugin de decodificação muda o pixel data?

**O que dá errado:** o cache materializado hoje (decodificado pelo Pillow) pode não ser
byte-idêntico ao de amanhã (decodificado pelo openjpeg), e todo número do artigo nasce do cache.
**Por que acontece:** com `pylibjpeg-openjpeg` instalado, o pydicom muda a ordem de preferência
de plugins para J2K. A documentação do pydicom registra limitações do plugin Pillow —
JPEG 2000 com ≤ 8 bits exige 3 amostras por pixel, e o máximo suportado de `BitsStored` é 16
[CITED: pydicom.github.io/pydicom/stable/guides/plugin_table.html]. A base tem 1 amostra por
pixel e `BitsStored` 12/13/16, portanto **está dentro do suportado**, e nenhum aviso foi emitido
nas amostras testadas. Mas J2K lossless é determinístico: dois decodificadores corretos devem
devolver o mesmo array.
**Como evitar:** tarefa explícita de **validação cruzada única** — decodificar uma amostra
determinística (≥ 100 imagens cobrindo as 7 combinações) com `decoding_plugin="pillow"` e com
`decoding_plugin="pylibjpeg"`, e exigir `np.array_equal`. Se forem iguais (expectativa), fixar
`pylibjpeg` como plugin preferido, registrar o resultado no relatório de pré-processamento e
seguir. Se divergirem, é achado grave e para a fase.
**Sinais de alerta:** qualquer `UserWarning` do pydicom durante decodificação.

### Pitfall 3: Sentinelas de fora-do-FOV sobrevivendo ao janelamento

**O que dá errado:** até **40% dos pixels** de uma imagem valem −3024 HU (ou −2048, ou −2000,
conforme o scanner). Sem clamp, na janela de parênquima todos saturam em 0 — parece inofensivo.
Mas qualquer normalização por estatística de imagem (z-score, min-max, percentis), qualquer
augmentação que faça blur ou rotação, e o nnU-Net da Phase 4 (que calcula estatísticas de
intensidade da base para configurar a normalização) são contaminados por valores não-físicos
que variam por scanner.
**Como evitar:** clamp `[-1024, 3071]` **imediatamente** após a fórmula, antes de qualquer
outra operação, dentro de `converter_para_hu`. Nunca como passo opcional posterior.
**Sinais de alerta:** histograma de HU com pico abaixo de −1500; `hu.min() < -1024`.

### Pitfall 4: Validar a conversão pelos cantos da imagem

**O que dá errado:** o teste "cantos ≈ −1000 HU" reprova em massa (cantos valem −3024/−2048),
e o teste relaxado "cantos < −900" **passa por motivo errado** — aprovaria até uma conversão
com intercept duplicado.
**Como evitar:** a amostragem de 6 passos descrita em §Conversão HU item 4. Região
extracraniana **dentro** do FOV válido, **mediana**.
**Sinais de alerta:** um teste de HU que passa sem nunca ter sido visto falhar. Escrever o
teste e **confirmá-lo falhando** com um intercept propositalmente errado antes de considerá-lo
pronto.

### Pitfall 5: Preencher o pad com 0 HU

**O que dá errado:** 0 HU é água/líquor. Na janela de parênquima ([0, 80] HU) o pad fica no
limiar inferior visível e o modelo aprende a borda como tecido; na janela ampla ([−20, 180])
vira cinza claro. Em 256 imagens (3,7%) isso cria uma faixa artificial correlacionada com
"imagem de scanner com FOV diferente".
**Como evitar:** `np.pad(..., constant_values=HU_MINIMO)` na imagem, `0` na máscara. Preencher
em espaço HU, **antes** do janelamento.
**Sinais de alerta:** inspeção visual de um lote mostrando moldura retangular.

### Pitfall 6: Shape de imagem e de máscara calculado duas vezes

**O que dá errado:** arredondamento diverge em 1 px e a máscara fica deslocada em relação à
imagem. Não quebra nada; derruba o Dice alguns pontos de forma permanente e inexplicável.
**Como evitar:** `calcular_shape_alvo` chamada **uma vez**, resultado passado às duas
reamostragens e às duas chamadas de `np.pad`. Preferir `skimage.transform.resize` (recebe o
shape alvo) a `scipy.ndimage.zoom` (calcula o shape internamente).
**Sinais de alerta:** Dice de sanidade da máscara reamostrada contra ela mesma < 0,97; teste
de ida-e-volta em máscara sintética com retângulo de posição conhecida.

### Pitfall 7: Deduplicar após calcular os tercis

**O que dá errado:** as fronteiras dos tercis se movem quando as exclusões mudam, e o split
inteiro muda com elas. Como o split é irreversível por D-19, isso significa descongelar o que
não pode ser descongelado.
**Como evitar:** `gerar_splits.py` executa, numa única passada e nesta ordem: ler índice →
aplicar `exclusoes.csv` → calcular tercis → sortear → gravar. Nenhuma etapa intermediária
commitada separadamente.

### Pitfall 8: `PixelPaddingValue` mal codificado na base

**O que dá errado:** quem tentar usar `PixelPaddingValue` para mascarar o fora-do-FOV encontra
valores absurdos. A auditoria mostra `63536` (que é `65536 − 2000`, isto é, `−2000` gravado num
campo sem sinal), `−17116`, `24100`, `−8668`, e valores plausíveis de tecido como `36`, `−69`,
`−58`. Em `Ischemia` há **20 valores distintos**. Mascarar por `PixelPaddingValue` apagaria
tecido real em algumas imagens.
**Como evitar:** **não usar `PixelPaddingValue`.** O clamp em `[-1024, 3071]` resolve o
fora-do-FOV sem depender de um metadado que esta base codifica errado. Registrar a observação
no relatório de pré-processamento — é mais uma evidência de heterogeneidade para o artigo.

## Runtime State Inventory

Fase não é rename/refactor, mas **materializa estado fora do git**, o que exige o mesmo rigor:

| Categoria | Itens | Ação |
|---|---|---|
| Dados armazenados | Cache de pré-processamento em `C:\tcc-runs\preproc\<versao>\` (≈ 3,3 GiB de HU + máscaras) | Gerado por `materializar.py`; coberto por manifesto próprio; **versionar o diretório por `<versao>`** para que um bug corrigido não sobrescreva cache que já gerou número |
| Config de serviço vivo | Nenhuma — projeto é offline por decisão (D-14). Verificado: nenhum serviço externo no escopo | Nenhuma |
| Estado registrado no SO | Nenhum — scripts rodam manualmente, sem Task Scheduler. Verificado na Phase 1 (`AMBIENTE.md`) | Nenhuma |
| Segredos / variáveis de ambiente | `TCC_RAIZ_SAIDA` e `UV_PROJECT_ENVIRONMENT`, já estabelecidos na Phase 1; esta fase **não** introduz novos | Nenhuma |
| Artefatos de build / pacotes | `uv.lock` muda ao adicionar os 3 plugins; `requirements.txt` (exportação do lock, REPRO-01) precisa ser **reexportado** | Reexportar `requirements.txt` na mesma tarefa do `uv add`, senão REPRO-01 passa a mentir |

## Environment Availability

| Dependência | Requerida por | Disponível | Versão | Fallback |
|---|---|---|---|---|
| Python 3.12 + venv uv | tudo | ✓ | 3.12 em `C:\tcc-venv\venv-tcc` | — |
| `pydicom` | PREP-01 | ✓ | 3.0.2 | — |
| Plugin JPEG 2000 | PREP-01 (6.835 arquivos) | ✓ (via Pillow) | PIL 13.0.0 | Funciona, mas validar contra openjpeg (Pitfall 2) |
| **Plugin JPEG Lossless P14 SV1** | **PREP-01 (15 arquivos)** | **✗** | — | **Nenhum. Bloqueador: `pylibjpeg-libjpeg` é obrigatório** |
| `scipy`, `scikit-image`, `pandas`, `numpy`, `pillow` | PREP-02/04/05 | ✓ | pinados | — |
| `pytest` | D-17 | ✓ | 9.2.0, `testpaths=04-experimentos/testes` | — |
| Base completa | tudo | ✓ | 16.324 arquivos, manifesto sem divergências | — |
| Disco em `C:\tcc-runs` | cache de 3,3 GiB | a confirmar | — | Materializar só o subconjunto com lesão (≈ 1,1 GiB) |
| GPU RTX 2060 6 GB | — | ✓ | — | Não usada nesta fase |

**Faltantes sem fallback:** plugin de JPEG Lossless P14 SV1. **A primeira tarefa da fase.**
**Faltantes com fallback:** espaço em `C:\tcc-runs` — adicionar verificação de espaço livre em
`materializar.py` (`shutil.disk_usage`) que falhe antes de começar, não no meio.

## Validation Architecture

### Test Framework

| Propriedade | Valor |
|---|---|
| Framework | pytest 9.2.0 |
| Config | `pyproject.toml` → `[tool.pytest.ini_options]`: `pythonpath=["04-experimentos"]`, `testpaths=["04-experimentos/testes"]`, `addopts="-q --strict-markers"` |
| Fixtures existentes | `conftest.py`: `base_minima(tmp_path)`, `repositorio_git(tmp_path_factory)` |
| Estado atual | 58 testes passando ao fim da Phase 1 |
| Comando rápido | `source 01-ambiente/guarda_ambiente.sh && uv run pytest -m "not base"` |
| Suíte completa | `source 01-ambiente/guarda_ambiente.sh && uv run pytest` |

**Atenção:** `--strict-markers` está ligado, então o marcador novo `base` **precisa** ser
declarado em `[tool.pytest.ini_options] markers` ou toda a suíte falha na coleta.

### Mapa Requisito → Teste

| Req | Comportamento | Tipo | Comando | Existe? |
|---|---|---|---|---|
| PREP-01 | HU correto nas 7 combinações da base | unit | `uv run pytest 04-experimentos/testes/test_imagem.py -x` | ❌ Wave 0 |
| PREP-01 | Clamp mata as 3 sentinelas | unit | idem | ❌ Wave 0 |
| PREP-01 | Ar ≈ −1000 / parênquima 20–45 na base real | integração | `uv run pytest -m base -k ancoras` | ❌ Wave 0 |
| PREP-01 | Todas as sintaxes de transferência decodificam | smoke | `uv run pytest -m base -k sintaxe` | ❌ Wave 0 |
| PREP-01 | Pillow e openjpeg dão o mesmo array | integração | `uv run pytest -m base -k plugins` | ❌ Wave 0 |
| PREP-02 | Janela devolve [0,1] e os limites corretos | unit | `uv run pytest 04-experimentos/testes/test_imagem.py -k janela` | ❌ Wave 0 |
| PREP-02 | 2 canais empilhados, pad não vira tecido | unit | idem | ❌ Wave 0 |
| PREP-03 | 20 grupos / 40 imagens; sobrevive o menor ID; `exclusoes.csv` com motivo | unit (fixture sintética) | `uv run pytest 04-experimentos/testes/test_dedup.py` | ❌ Wave 0 |
| PREP-04 | Máscara idêntica para limiar em [1,63]; alfa descartado | unit | `uv run pytest 04-experimentos/testes/test_mascaras.py` | ❌ Wave 0 |
| PREP-04 | `order=0` só produz {0,1}; shape único imagem/máscara | unit | `uv run pytest 04-experimentos/testes/test_geometria.py` | ❌ Wave 0 |
| PREP-04 | Dice 1,0 contra as MASKS das 63 anotadas da External_Test | integração | `uv run pytest -m base -k dice_referencia` | ❌ Wave 0 |
| PREP-04 | `spacing_efetivo × 512 == spacing × max(lado)` | unit | `test_geometria.py` | ❌ Wave 0 |
| PREP-05 | Regeneração byte-idêntica | unit | `uv run pytest 04-experimentos/testes/test_splits.py` | ❌ Wave 0 |
| PREP-05 | Teste ∩ (treino ∪ validação) = ∅ | unit | idem | ❌ Wave 0 |
| PREP-05 | 70/15/15 por estrato com erro ≤ 1 imagem | unit | idem | ❌ Wave 0 |
| PREP-06 | `carregar_split("teste")` levanta `ValueError` | unit | `uv run pytest 04-experimentos/testes/test_dados.py` | ❌ Wave 0 |
| PREP-06 | `ConfiguracaoDados` não aceita `split_teste` | unit | `test_configuracao.py` (estender) | ⚠️ parcial |

### Taxa de amostragem

- **Por commit de tarefa:** `uv run pytest -m "not base"` (segundos)
- **Por merge de wave:** `uv run pytest` (inclui `-m base`, ~2 min)
- **Portão da fase:** suíte completa verde + relatório de aferição HU de 100% da base com zero
  imagens fora da tolerância, antes de `/gsd-verify-work`

### Lacunas (Wave 0)

- [ ] Declarar o marcador `base` em `[tool.pytest.ini_options] markers` (`--strict-markers`!)
- [ ] `conftest.py`: fixture `raiz_base` que faz `pytest.skip` se a base não estiver presente,
      e `amostra_deterministica(n_por_grupo)` com `default_rng(42)`
- [ ] `conftest.py`: fixture de par OVERLAY/PNG sintético com retângulo de posição conhecida
      (testa máscara e geometria sem base real)
- [ ] `conftest.py`: fixture de índice sintético com estratos conhecidos (testa split sem base)
- [ ] `test_imagem.py`, `test_geometria.py`, `test_mascaras.py`, `test_dedup.py`,
      `test_splits.py`, `test_dados.py`, `test_base_real.py` — todos novos

## Security Domain

Fase sem superfície de rede, autenticação, sessão ou criptografia: scripts locais sobre dados
já em disco. ASVS V2/V3/V4/V6 **não se aplicam**. Aplicáveis:

| Categoria | Aplica | Controle |
|---|---|---|
| V5 Validação de entrada | sim | Validação de pré-condições com `ValueError` que cita o valor recebido (D-18); `ds.pixel_array` nunca é assumido 2D/não-vazio sem checagem |
| V12 Manipulação de arquivos | sim | Reusar a travessia de `gerar_manifesto.py`, que já recusa symlink/junction e pula lixo de sistema. Caminhos dos CSVs validados contra traversal ao serem resolvidos |

| Padrão | STRIDE | Mitigação |
|---|---|---|
| DICOM malformado em parser de codec nativo (openjpeg/libjpeg são C) | Tampering / DoS | A base é verificada por manifesto SHA-256 contra a v3 do Kaggle (REPRO-02); não há ingestão de arquivo de terceiro no fluxo |
| Confusão de pacote no `uv add` dos 3 plugins novos | Spoofing | `checkpoint:human-verify` antes do install; hashes no `uv.lock`; auditoria de proveniência acima |
| Corrupção silenciosa do cache materializado | Tampering | Manifesto SHA-256 do cache; `<versao>` no caminho; proveniência por `criar_execucao` (D-13) |

## Assumptions Log

| # | Alegação | Seção | Risco se errada |
|---|---|---|---|
| A1 | `pylibjpeg-openjpeg` e `pylibjpeg-libjpeg` resolvem no `uv sync` sem conflito com numpy 2.5.4 / torch cu130 | Standard Stack | Baixo-médio. Wheels cp312/win confirmados e nenhum dos dois declara dependência de numpy pesada, mas só o `uv lock` prova. Primeira tarefa da fase |
| A2 | O array decodificado pelo Pillow é idêntico ao do openjpeg para esta base | Pitfall 2 | Alto se errada — o cache mudaria ao trocar de plugin. Por isso há tarefa de validação cruzada explícita, não confiança |
| A3 | `Normal` não tem pasta `OVERLAY`, logo máscara toda zero | Derivação de máscaras | Baixo. Confirmado por `ls` nesta sessão |
| A4 | Área em mm² é melhor base de tercil que fração de imagem | Estratificação | Médio. É julgamento, não medição. Área está na discrição do planejamento (D-21 fixa "tercil de área", não a unidade). Gravar as três colunas torna a escolha auditável e reversível **antes** do congelamento |
| A5 | Dilatação de 8 px é margem suficiente contra volume parcial na pele | Validação HU | Baixo. As tolerâncias foram medidas **com** esse valor; mudá-lo exige remedir |
| A6 | O clamp inferior correto é −1024 (e não −1000) | Pattern 1 | Baixo. −1024 é o piso do intervalo CT de 12 bits e o valor convencional de ar; medido, o p5 do ar chega a −1096 em alguns arquivos, que o clamp traz para −1024 — efeito desejado |
| A7 | 3,3 GiB livres em `C:\tcc-runs` | Materializar | Baixo e verificável. `materializar.py` checa antes de começar |

## Open Questions

### 1. Cinco pares de duplicatas têm máscaras MATERIALMENTE diferentes — e isso é um achado, não um detalhe

O item diferido do CONTEXT pediu para verificar "de passagem" se as máscaras das cópias
duplicadas diferem. **Diferem.** Dice entre as duas anotações da *mesma imagem*, medido nos 19
pares com OVERLAY:

| Par | Áreas (px) | Dice entre anotações |
|---|---|---|
| `Bleeding/10039` ↔ `Bleeding/11123` | 1.099 / 1.213 | **0,8365** |
| `Bleeding/12002` ↔ `External_Test/15325` | 843 / 648 | **0,8692** |
| `Bleeding/14098` ↔ `Bleeding/15506` | 315 / 246 | **0,8770** |
| `Bleeding/11716` ↔ `Bleeding/12033` | 1.184 / 1.312 | **0,9127** |
| `Bleeding/13385` ↔ `Bleeding/14040` | 332 / 345 | **0,9749** |
| outros 14 pares | idênticas | 1,0000 |

**Duas consequências, de pesos muito diferentes.**

*(a) Para o artigo — esta é a consequência valiosa.* São 5 casos em que a mesma imagem foi
anotada duas vezes de forma independente pelos autores da base, e a concordância entre as
anotações é **0,84–0,97 de Dice (mediana 0,88)**. Isso é uma estimativa empírica de
variabilidade de anotação **medida na própria base**, e funciona como **teto aproximado do Dice
alcançável** por qualquer modelo aqui: um modelo que marcasse 0,90 estaria dentro do ruído da
verdade de referência. Numa dissertação, poder escrever "o Dice de X do nosso modelo deve ser
lido contra uma concordância intra-base de 0,88 medida em 5 pares duplicados" é uma frase que
vale muito mais que o número isolado. **Recomendação forte:** gravar `dice_entre_anotacoes` em
`exclusoes.csv` e levar o número para a seção de limitações/discussão, junto da contaminação de
D-23. Custo: uma coluna.

*(b) Para D-24.* Manter o menor ID segue **reprodutível** e defensável. Mas em 5 pares a escolha
não é neutra: descarta uma anotação diferente, não uma cópia. Nenhuma das duas é "melhor" —
não há árbitro. O risco de reabrir a decisão (critério de "anotação mais completa") é inventar
um critério arbitrário com cara de objetivo, e o ganho é ~5 imagens entre ~2.220.
**Minha recomendação: manter D-24 como está**, e registrar o fato. A decisão é da usuária; o
dado que faltava para decidir agora existe.

### 2. D-28 produz 2 canais, mas o ResNet-50 espera 3

D-28 justifica as duas janelas como canais dizendo que "encaixa no ResNet-50 da Trilha A, que
espera 3 canais". Duas janelas dão **2** canais. A U-Net aceita qualquer `canais_entrada`
(`ConfiguracaoModelo` já tem o campo), mas pesos pré-treinados do ResNet-50 esperam 3.

- O que sabemos: a lacuna é real e afeta CLS-01/02/03 na Phase 6, não a Trilha B.
- O que não está claro: se o protocolo do artigo admite uma terceira janela ou se o número de
  janelas é fixado em duas.
- **Recomendação:** **não** adicionar uma terceira janela nesta fase — seria mudança de
  protocolo disfarçada de detalhe de implementação, e o item diferido "um experimento por
  janela" mostra que a usuária trata janelas como decisão científica. Em vez disso: materializar
  HU (que não compromete nada), deixar `montar_canais` devolver 2 canais, e **registrar a
  pergunta para a Phase 6**, onde a adaptação do ResNet-50 é o assunto. As três saídas lá serão:
  replicar um canal, somar os pesos de `conv1` nos 3 canais de entrada para 2, ou acrescentar uma
  terceira janela. Decisão com dono e lugar.

### 3. `elegivel_trilha_b` nas imagens `Normal`

D-20 diz que a Trilha B treina só nas imagens com lesão mas **avalia falsos positivos nas
`Normal` do mesmo teste**. Logo "elegível para a Trilha B" tem dois sentidos (alvo de treino vs.
negativa de avaliação) e uma coluna booleana única mente num deles.

- **Recomendação:** duas colunas, `treino_trilha_b` e `avaliacao_trilha_b`, com a semântica na
  docstring. Está dentro da discrição de planejamento ("estrutura interna dos CSVs"), mas é o
  tipo de ambiguidade que, depois do congelamento, vira uma reinterpretação silenciosa do
  protocolo na Phase 5.

### 4. As 15 imagens de `(0, 12, 1)` não puderam ser aferidas

São exatamente os 15 arquivos JPEG Lossless P14 indecodificáveis hoje, e por isso a única das
7 combinações sem medição de ar/parênquima nesta pesquisa. A expectativa é que `intercept = 0`
com `PixelRepresentation = 1` se comporte como as outras 1.666 imagens dessa família (ar −996,
parênquima 33). **Recomendação:** a primeira tarefa da fase, depois do `uv add`, é rodar a
aferição HU nesses 15 arquivos e registrar o resultado. Se divergirem, é a hora de descobrir.

## State of the Art

| Abordagem antiga | Abordagem atual | Impacto |
|---|---|---|
| `pydicom` com `gdcm` para tudo | Família `pylibjpeg` (`pylibjpeg-openjpeg` / `-libjpeg`), mantida pela própria organização pydicom | Wheels nativos, sem toolchain C++; é o que a tabela de plugins do pydicom recomenda hoje [CITED: pydicom plugin_table] |
| `ds.pixel_array` monolítico | pydicom 3.x com `pydicom.pixels` e `decoding_plugin` explícito por chamada | Permite a validação cruzada da Pitfall 2 — escolher o decodificador por chamada é recurso do pydicom 3 |
| `np.random.seed` global | `np.random.default_rng(semente)` | Gerador isolado, com garantia de estabilidade de fluxo entre versões do NumPy; é o que torna o split de PREP-05 defensável |

**Depreciado / a evitar:**
- Pillow como plugin de J2K para dados médicos — funciona nesta base (dentro das limitações
  documentadas), mas não é o caminho recomendado; usar como segunda opinião, não como primário.
- `scipy.ndimage.zoom` para par imagem/máscara — ver Pattern 3.

## Sources

### Primary (HIGH confidence)

- **Medição direta na base do projeto** (`C:\tcc\02-dados\dataset\Brain_Stroke_CT_Dataset`,
  venv `C:\tcc-venv\venv-tcc`, 2026-11-11) — sintaxes de transferência dos 6.850 DICOMs;
  7 combinações `(Intercept, BitsStored, PixelRepresentation)`; estatísticas de ar e parênquima
  em 319 imagens; anisotropia e não-quadratura em 6.850; magnitude da diferença OVERLAY−PNG em
  563 pares; canal alfa em 12 arquivos; Dice entre máscaras nos 20 grupos de duplicatas;
  throughput de decodificação e de `np.load`. **É a fonte mais forte deste documento.**
- [DICOM PS3.3 C.11 — Look Up Tables and Presentation States](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.html)
  — LUT de modalidade `output = m × SV + b`; `US` = Unspecified como termo definido; "either a
  Modality LUT Sequence ... or Rescale Slope and Intercept ... but not both".
- [pydicom — Pixel Data decoder plugin table](https://pydicom.github.io/pydicom/stable/guides/plugin_table.html)
  — quais plugins cobrem `1.2.840.10008.1.2.4.90` e `.70`; limitações documentadas do plugin
  Pillow.
- PyPI JSON API para `pylibjpeg`, `pylibjpeg-openjpeg`, `pylibjpeg-libjpeg`, `python-gdcm`,
  `scikit-learn` — versões, datas, `requires_python`, wheels cp312/win_amd64, repositórios.
- Artefatos do próprio projeto: `04-experimentos/auditoria-base/resultado_auditoria.txt`,
  `04-experimentos/treinamento/configuracao.py` (`ConfiguracaoDados` sem `split_teste`,
  `ConfiguracaoJanelas`), `pyproject.toml`, `conftest.py`.

### Secondary (MEDIUM confidence)

- [DICOM PS3.3 C.11 edição 2013](https://dicom.nema.org/dicom/2013/output/chtml/part03/sect_C.11.html)
  e [FHIR Imaging IG — dicom-modality-lut-and-rescale-types](https://build.fhir.org/ig/HL7/imaging-service-request-ig/CodeSystem-dicom-modality-lut-and-rescale-types.json.html)
  — confirmação cruzada de que `US` = Unspecified é estável entre edições do padrão.
- [pylibjpeg no PyPI](https://pypi.org/project/pylibjpeg/) e
  [pylibjpeg-openjpeg no PyPI](https://pypi.org/project/pylibjpeg-openjpeg/) — mapeamento de
  sintaxe de transferência para plugin, licenças.

### Tertiary (LOW confidence)

- Faixas nominais de HU por tecido (ar −1000, água 0, substância branca/cinzenta 20–45, osso
  > 700). [ASSUMED] quanto à origem, mas **todas as tolerâncias usadas nos testes foram
  derivadas de medição nesta base**, não dos valores nominais — os nominais só orientaram onde
  olhar.

## Metadata

**Confidence breakdown:**

| Área | Nível | Razão |
|---|---|---|
| Conversão HU e tratamento do −8192 | **HIGH** | Medido nas 6 combinações decodificáveis em 319 imagens, com respaldo normativo do PS3.3. A 7ª combinação (15 arquivos) é a Open Question 4 |
| Bloqueador de decodificação | **HIGH** | `RuntimeError` reproduzido; 6.850 sintaxes de transferência inventariadas; plugins confirmados em docs oficiais e no PyPI |
| Tolerâncias dos testes de ar/parênquima | **HIGH** | Derivadas de 319 imagens de todos os grupos, com margem explícita; a abordagem errada (cantos) foi testada e descartada com dado |
| Derivação de máscara (D-25) | **HIGH** | Lacuna de magnitude medida em 563 pares; alfa verificado; Dice 1,0 preexistente contra referência independente |
| Geometria e spacing | **HIGH** | 6.850 imagens inspecionadas; anisotropia quantificada como ≤ 0,1% (arredondamento, não física) |
| Materializar vs. tempo de carga | **HIGH** | Decisão baseada em 27,5 ms vs 0,29 ms e 3,34 GiB, todos medidos |
| Estratificação determinística | **MEDIUM-HIGH** | O algoritmo e as armadilhas são sólidos; a escolha de mm² como base do tercil é julgamento (A4), mitigado por gravar as três colunas de área |
| Resolução de dependências no `uv lock` | **MEDIUM** | Wheels e `requires-python` confirmados; só o `uv lock` prova (A1) |
| Equivalência Pillow ↔ openjpeg | **MEDIUM** | Esperada por J2K ser lossless e determinístico; não verificada — tarefa explícita no plano (A2) |

**Research date:** 2026-11-11
**Valid until:** 2026-12-11 (30 dias). O que pode mudar: versões dos 3 plugins novos. O que não
muda: tudo que foi medido na base, que é fixa e verificada por manifesto. Se a fase for
executada depois de ~2 semanas, revalidar as versões dos plugins junto da revalidação do par
torch/torchvision que a Phase 1 já exige.
