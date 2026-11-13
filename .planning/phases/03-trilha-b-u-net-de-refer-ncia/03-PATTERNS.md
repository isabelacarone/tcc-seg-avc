# Phase 3: Trilha B — U-Net de Referência · Mapa de Padrões

**Mapeado:** 2026-11-13
**Arquivos novos/modificados analisados:** 12
**Análogos encontrados:** 12 / 12 (nenhum arquivo fica sem análogo)

> Este documento responde a uma única pergunta: **de qual arquivo existente cada arquivo novo
> deve copiar o padrão?** Todos os trechos abaixo foram lidos do código real desta branch
> (`feature/fase-03-trilha-b-u-net-de-referencia`, já rebaseada sobre a `master` com o PR #2),
> não da especificação dos planos.

---

## 0. Os dois estilos do repositório — e qual vale aqui

O CLAUDE.md e o `.planning/codebase/CONVENTIONS.md` declaram **dois estilos coexistentes**:

| Estilo | Onde vive | Características | Vale na Phase 3? |
|---|---|---|---|
| **Script de auditoria descartável** | `04-experimentos/auditoria-base/*.py` | imports condensados (`import os,hashlib,json`), múltiplos statements por linha, `print` de `Counter` cru, `try/except` largo acumulando erros | **NÃO. Proibido imitar.** |
| **Código de pipeline** | `04-experimentos/treinamento/*.py`, `04-experimentos/preprocessamento/materializar.py` | docstring de módulo citando a seção do protocolo e as decisões D-NN, `from __future__ import annotations`, type hints, `ValueError`/`RuntimeError` citando o **valor recebido**, constantes de módulo em UPPER_SNAKE com comentário explicando por que o valor é aquele | **SIM — todos os arquivos desta fase.** |

Caso de fronteira: `preprocessamento/materializar.py` é um **script com CLI** e mesmo assim
segue o estilo de pipeline integralmente (docstring longa, `argparse`, falha fechada). É o
análogo certo para `inferencia.py`, que também é script com CLI. Nenhum arquivo desta fase
segue o estilo de auditoria.

---

## 1. Classificação dos Arquivos

| Arquivo novo/modificado | Papel | Fluxo de dados | Análogo mais próximo | Qualidade |
|---|---|---|---|---|
| `04-experimentos/treinamento/modelo.py` | model (nn.Module) | transform (tensor→tensor) | `04-experimentos/treinamento/perdas.py` | exata (mesmo pacote, mesma base `nn.Module`) |
| `04-experimentos/treinamento/conjunto_dados.py` | dataset/sampler/augment | file-I/O + batch | `04-experimentos/treinamento/geometria.py` (par imagem+máscara) + `04-experimentos/treinamento/dados.py` (leitura do split) | papel composto, dois análogos |
| `04-experimentos/treinamento/metricas.py` | utility pura | transform | `04-experimentos/treinamento/geometria.py` (módulo puro, sem I/O) | exata |
| `04-experimentos/treinamento/laco.py` | service (orquestração) | event-driven (por época) | `04-experimentos/preprocessamento/materializar.py` (laço sobre itens + registro ao final) + `04-experimentos/treinamento/registro.py` (ordem de pré-condições) | papel próximo |
| `04-experimentos/treinamento/inferencia.py` | entry point (CLI) | batch / file-I/O | `04-experimentos/treinamento/execucao.py` (CLI + `sys.path` + `principal`) e `preprocessamento/materializar.py` (CLI que escreve arrays) | exata |
| `04-experimentos/treinamento/calibracao.py` (ou dentro de `laco.py`) | utility | transform + JSON I/O | `04-experimentos/treinamento/registro.py` (gravação de artefato na pasta da execução) | papel-match |
| `04-experimentos/configuracoes/unet-base.yaml` (**modificado**: D-32, D-47, D-36, D-39) | config | — | o próprio arquivo + `ConfiguracaoPreprocessamento` em `configuracao.py` (padrão de bloco novo) | exata |
| `04-experimentos/treinamento/configuracao.py` (**modificado**) | config schema | — | `ConfiguracaoPreprocessamento` (bloco mais recente, já com os dois sabores de chave) | exata |
| `04-experimentos/treinamento/registro.py` (**talvez não modificado** — ver §5.2) | — | — | ele mesmo | — |
| `04-experimentos/testes/conftest.py` (**modificado**: fixture `cache_sintetico`) | test fixture | — | fixtures `par_overlay_png_sintetico` e `indice_sintetico` do próprio `conftest.py` | exata |
| `04-experimentos/testes/test_modelo.py`, `test_conjunto_dados.py`, `test_metricas.py` | test | — | `04-experimentos/testes/test_perdas.py` | exata |
| `04-experimentos/testes/test_inferencia.py`, `test_smoke_cpu.py` | test de integração | — | `04-experimentos/testes/test_registro.py` (exercita CLI + `tmp_path` + fixture autouse de sementes) | exata |

---

## 2. Idiomas a reusar **literalmente**

Estes cinco idiomas não são preferência de estilo: cada um existe porque um modo de falha
concreto foi encontrado no projeto. Copiar a forma, não só a ideia.

### 2.1 Argumento obrigatório por palavra-chave para tornar um default perigoso impossível
**Fonte:** `04-experimentos/treinamento/geometria.py`

```python
def redimensionar_par(
    hu: np.ndarray,
    mascara: np.ndarray,
    linhas: int,
    colunas: int,
    *,
    spacing_linha: float,
    spacing_coluna: float,
) -> ResultadoGeometria:
```

E a regra que a docstring declara e o módulo cumpre:

> "Por isso **não existe** neste módulo uma função pública que redimensione a máscara
> isoladamente, e não se deve criar uma."

**Aplicar a:** `conjunto_dados.aumentar_par(hu, mascara, *, gerador, p_flip, graus_max,
escala_max)` — a assinatura conjunta é o que impede duas interpolações com matrizes
diferentes (D-39/D-27). **Não** criar `aumentar_imagem` e `aumentar_mascara` separadas.

### 2.2 Pré-condição de ordem que levanta `RuntimeError` citando os dois valores
**Fonte:** `04-experimentos/treinamento/registro.py` (dentro de `criar_execucao`)

```python
semente_efetiva = int(torch.initial_seed())
if semente_efetiva != config.semente:
    raise RuntimeError(
        "as sementes não foram fixadas antes de criar a execução; "
        f"config.semente={config.semente}, "
        f"torch.initial_seed()={semente_efetiva}. "
        "Chame fixar_sementes(config.semente) antes de criar_execucao (D-15)."
    )
```

Três partes, sempre: (1) o que está errado, (2) **os valores recebidos**, (3) a ação corretiva
com a decisão citada. **Aplicar a:** o `laco.py` (ordem `fixar_sementes` → `criar_execucao` →
época 1); a `fixar_determinismo()` de `inferencia.py` (checar
`os.environ["CUBLAS_WORKSPACE_CONFIG"]` já definido com outro valor); o `AmostradorBalanceado`
(negativas insuficientes para a proporção).

### 2.3 Chave de YAML declarativa espelhada por constante de módulo + teste de igualdade
**Fonte:** `ConfiguracaoPreprocessamento` em `configuracao.py` + `unet-base.yaml` +
`testes/test_configuracao.py::test_config_espelha_as_constantes_do_modulo`

Docstring da dataclass (o texto que define a regra):

```
- **Ajustáveis**: `versao_cache`, `lado_alvo`, ... São lidos daqui pelo código que os consome.
- **Declarativas (espelho validado)**: `limiar_diferenca`, `hu_minimo` e `hu_maximo`. A fonte
  de verdade operacional continua sendo a constante de módulo ..., porque são invariantes do
  protocolo, não ajustes ... e `test_config_espelha_as_constantes_do_modulo` exige igualdade
  entre os dois lados.
```

Teste:

```python
def test_config_espelha_as_constantes_do_modulo():
    prep = carregar_configuracao(YAML_REFERENCIA).preprocessamento
    assert prep.limiar_diferenca == LIMIAR_DIFERENCA
    assert prep.hu_minimo == HU_MINIMO
    assert prep.hu_maximo == HU_MAXIMO
    assert prep.lado_alvo == LADO_ALVO
```

**Aplicar a:** os hiperparâmetros da D-36/D-39 (`proporcao_negativas`, bloco `augmentacao`,
agendador) são **ajustáveis** → só YAML, lidos da config. Já a grade de limiares da D-44 e o
teto de canais/níveis da U-Net são **invariantes de protocolo** → constante de módulo
(`GRADE_LIMIARES_PADRAO`, `CANAIS_POR_NIVEL`) espelhada declarativamente no YAML, com teste de
igualdade no mesmo molde.

### 2.4 Validação de forma de tensor/array com o shape recebido na mensagem
**Fonte:** `perdas.py::PerdaCombinada.forward`

```python
if logits.ndim != 4 or logits.shape[1] != 2:
    raise ValueError(
        f"logits deve ter forma (N, 2, H, W); recebido {tuple(logits.shape)}"
    )
```

E o teste que **obriga** a mensagem a citar o valor (`test_perdas.py`):

```python
with pytest.raises(ValueError, match=r"recebido \(1, 3, 4, 4\)"):
    criterio(logits_sem_canal_de_classe, alvo)
```

**Aplicar a:** o `__getitem__` do `Dataset` validando o shape do `.npy` carregado (pesquisa §8:
um `.npy` de outra versão de cache entraria em silêncio) e o `forward` de `modelo.py`.

### 2.5 RNG local em vez de estado global, para reprodutibilidade independente de ordem
**Fonte:** `testes/conftest.py::amostra_deterministica`

```python
gerador = np.random.default_rng(SEMENTE_AMOSTRA)
```
com a justificativa escrita: *"e não com o estado global fixado por `fixar_sementes`: a amostra
precisa ser a mesma independente de quanto do RNG global já foi consumido"*.

**Aplicar a:** o `AmostradorBalanceado` — `np.random.default_rng(semente_base + epoca)`, nunca
`np.random.choice` global. É exatamente o mesmo argumento, e já está escrito no repositório.

---

## 3. Atribuições por arquivo

### 3.1 `treinamento/modelo.py` (model, transform)

**Análogo:** `04-experimentos/treinamento/perdas.py`

**Forma da docstring de módulo** (perdas.py, linhas 1-22): título com a seção do protocolo →
parágrafo do papel → bloco `Convenções de tensores` com `----` → bloco `Regras do protocolo
refletidas aqui`. Copiar a estrutura inteira; `modelo.py` precisa de um bloco de convenções
declarando entrada `(N, 2, 512, 512) float32` e saída `(N, 2, H, W)` **logits crus, sem
ativação** — o contrato que `PerdaCombinada` já exige.

**Imports** (perdas.py):
```python
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
```
Agrupamento stdlib → terceiros → locais com linha em branco; módulos que precisam de config
importam `from treinamento.configuracao import ConfiguracaoJanelas` no terceiro grupo (ver
`imagem.py`).

**Constantes de módulo com o porquê** (perdas.py, linhas 32-38):
```python
# Limites do peso da classe hemorragia definidos no protocolo.
PESO_HEMORRAGIA_MIN = 1.0
PESO_HEMORRAGIA_MAX = 20.0

# Epsilon de suavização do Dice definido no protocolo.
EPSILON_DICE = 1e-6
```
→ `CANAIS_POR_NIVEL = (32, 64, 128, 256, 512)`, `N_NIVEIS = 5`, com comentário citando D-34 e
a medição de VRAM da pesquisa.

**Hierarquia de classes:** `perdas.py` usa blocos pequenos (`DiceLossSuave`,
`EntropiaCruzadaPonderada`) compostos por um agregador (`PerdaCombinada`). Mesmo desenho para a
U-Net: `BlocoDuploConv` → `Descida`/`Subida` → `UNet`. Classe em PascalCase português.

**Docstring de classe com exemplo de uso** (perdas.py, `PerdaCombinada`): o repositório coloca
o exemplo de uso dentro da docstring da classe/módulo, não em README. Repetir.

---

### 3.2 `treinamento/conjunto_dados.py` (dataset + sampler + augmentação)

**Análogos:** `geometria.py` (par imagem+máscara, pad, interpolação por ordem) e `dados.py`
(leitura do split, dataclass por linha, guarda).

**O que o Dataset lê — layout real do cache** (de `preprocessamento/materializar.py`):
```python
SUBPASTA_CACHE = "preproc"; SUBPASTA_HU = "hu"; SUBPASTA_MASCARA = "mascara"

def raiz_do_cache(raiz_saida: Path, versao: str) -> Path:
    """`<raiz_saida>/preproc/<versao>/`. Nunca relativo ao repositório (D-12)."""
    return raiz_saida / SUBPASTA_CACHE / versao

relativo_hu = f"{SUBPASTA_HU}/{grupo}/{id_imagem}.npy"       # int16, 512×512
relativo_mascara = f"{SUBPASTA_MASCARA}/{grupo}/{id_imagem}.npy"  # uint8 {0,1}
```
**Não** remontar esse caminho à mão: `RegistroSplit.caminho_hu` / `.caminho_mascara` já trazem
exatamente essas strings relativas (confirmado em `test_dados.py`, que as constrói como
`hu/Bleeding/1.npy`). O `Dataset` compõe `raiz_do_cache(...) / registro.caminho_hu` e importa
`raiz_do_cache` de `preprocessamento.materializar` ou reimplementa a composição — decisão do
planner, mas **uma só fonte**.

**Preenchimento e ordem de interpolação** — copiar de `geometria.redimensionar_par`:
```python
# Imagem: order=1, cval=HU_MINIMO (-1024, ar).
# Máscara: order=0, anti_aliasing=False, binarizando com `> 0`.
```
A docstring de `redimensionar_par` já contém o argumento físico pronto para ser citado na de
`aumentar_par`: *"Preencher a imagem com 0 HU seria errado: 0 HU é água/líquor e, na janela de
parênquima ([0, 80] HU), o pad viraria uma borda cinza que o modelo aprende como tecido."*

**Guarda de split** — nunca ler o CSV direto:
```python
from treinamento.dados import RegistroSplit, carregar_split
registros = carregar_split(caminho_csv, split)   # aceita só "treino"/"validacao" (D-22)
```
`test_dados.py::test_nao_existe_parametro_que_libere_o_teste` afirma que a assinatura é
exatamente `["caminho_csv", "split"]` sem defaults — qualquer wrapper novo que acrescente
parâmetro ao caminho de carga precisa preservar isso.

**Filtro da D-35** — `classe == "Bleeding"`, nunca `alvo_trilha_b` (campo existente em
`RegistroSplit` e que também é `true` para `Ischemia`).

---

### 3.3 `treinamento/metricas.py` (utility pura)

**Análogo de forma:** `geometria.py` — o único outro "módulo puro" declarado como tal:

> "Módulo puro: dada uma fatia em HU e sua máscara nativas, produz o par reamostrado ... e
> devolve o que a Phase 5 precisa"

`metricas.py` deve abrir com a mesma frase de contrato ("módulo puro: numpy/torch, sem I/O, sem
configuração") **e** declarar explicitamente que a Phase 5 importa daqui e que a direção
inversa é proibida pela D-22 — porque `test_dados.py::test_nenhum_modulo_de_treinamento_importa_avaliacao`
varre `treinamento/*.py` por AST e **vai incluir `metricas.py` automaticamente** assim que o
arquivo existir. Nenhum import de `avaliacao` pode aparecer nele.

**Idioma de "dois caminhos, uma conta só"** — `geometria.spacing_efetivo`:
> "É a **mesma** implementação usada para preencher os campos de `ResultadoGeometria` — há duas
> formas de obter o valor, nunca duas contas."

É literalmente a regra inegociável da pesquisa §7 (métrica de parada == métrica reportada).
Copiar a frase de justificativa para a docstring.

**Nada de `EPSILON_DICE` aqui** — ele é constante de `perdas.py` (perda diferenciável). A
métrica de avaliação não o usa; a docstring deve dizer por quê.

**Dataclass de resultado agregado**, se houver mais de um número por chamada: seguir
`ResultadoGeometria` (`@dataclass(frozen=True)` com docstring explicando por que cada campo
existe e o que se perde sem ele).

---

### 3.4 `treinamento/laco.py` (training loop)

**Análogos:** `registro.py` (ordem de pré-condições, gravação de artefatos) e
`materializar.py` (laço longo com falha fechada e escrita só ao final).

**Ordem obrigatória, já documentada em `execucao.py::principal`:**
```python
config = carregar_configuracao(opcoes.config, opcoes.overrides)
fixar_sementes(config.semente)
execucao = criar_execucao(config, exigir_arvore_limpa=..., repositorio=RAIZ_REPOSITORIO)
```
O laço se encaixa **depois** dessa sequência, dentro de `execucao.py` (que hoje termina com
`print("execucao: laço de treino não implementado nesta fase (Phase 3).")` — essa linha é o
ponto de inserção literal).

**Registro por época:**
```python
registrar_metricas_da_epoca(execucao, {"epoca": epoca, "dice_val": 0.78})
```
Comportamento real a explorar: o CSV grava só as colunas do cabeçalho e **o JSONL grava tudo**,
com aviso no console para as chaves fora do cabeçalho. Métricas diagnósticas (passos pulados
pelo `GradScaler`, pico de VRAM, tempo por época) podem ir **só no JSONL**, sem renegociar o
cabeçalho — é a intenção declarada na docstring de `registrar_metricas_da_epoca`.

**Escrita de artefato de texto** (idioma Windows-safe, `registro._gravar_texto`):
```python
with destino.open("w", encoding="utf-8", newline="\n") as fh:
```
Usar isso para o `calibracao_limiar.json` da D-44 — `json.dumps` + `newline="\n"`, não
`json.dump` em modo padrão, senão o Windows grava `\r\n` e o artefato fica sujo para diff.

**Falha fechada no laço:** `materializar.py` declara *"Nenhum `try/except` largo. ... **param o
script**, com o caminho na mensagem"*. Vale igual para o laço: nada de capturar `OutOfMemory`
ou `nan` e seguir.

---

### 3.5 `treinamento/inferencia.py` (entry point determinístico)

**Análogo principal:** `treinamento/execucao.py`.

Copiar na ordem: docstring com bloco `Uso\n---` e o comando `uv run python ...` completo; o
hack de `sys.path` com a justificativa já escrita (`04-experimentos` começa com dígito e nunca
pode ser pacote) e os `# noqa: E402` nos imports que vêm depois:

```python
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from treinamento.configuracao import carregar_configuracao  # noqa: E402
...
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso."""
...
def principal(argumentos: list[str] | None = None) -> int:
    ...
    return 0

if __name__ == "__main__":
    raise SystemExit(principal())
```

Duas consequências para a D-42:
1. `construir_parser()` exposto é o que permite o teste in-process **e** o teste por
   `subprocess` (`test_registro.py` usa as duas formas: importa `principal` e também roda
   `sys.executable`). O teste de determinismo precisa do subprocesso por causa de
   `CUBLAS_WORKSPACE_CONFIG`, mas a CLI segue sendo testável sem ele.
2. `RAIZ_REPOSITORIO` derivado de `__file__`, nunca do `cwd` — a justificativa está escrita em
   `execucao.py` e vale igual aqui.

**Escrita dos `.npy` de predição:** copiar de `materializar.materializar_imagem`:
```python
arquivo = destino / relativo
arquivo.parent.mkdir(parents=True, exist_ok=True)
np.save(arquivo, vetor)
```
e o índice CSV via o helper `escrever_csv(destino, COLUNAS, linhas)` com
`lineterminator="\n"` (padrão de `materializar.py` e `registro._inicializar_metricas`).

**Idempotência:** `materializar.exigir_cache_ausente(destino_indice, forcar)` é o molde exato
para "não sobrescrever predições de uma execução anterior sem `--forcar`", com a mesma
justificativa (um resultado que vem de metade de uma versão e metade de outra).

---

### 3.6 YAML e schema (D-32, D-47, D-36, D-39)

**Estado real do YAML, verificado:**
```yaml
dados:
  raiz_dataset: 02-dados/dataset
  split_treino: 02-dados/splits/treino.csv        # arquivo inexistente (D-47)
  split_validacao: 02-dados/splits/validacao.csv  # arquivo inexistente (D-47)
modelo:
  arquitetura: unet
  canais_entrada: 1     # D-32 corrige para 2
```

**Restrição estrutural a preservar ao mexer em `ConfiguracaoDados`:** a docstring de
`configuracao.py` justifica a ausência de `split_teste` assim — *"a ausência da chave é a
garantia estrutural de que nenhum laço de treino consegue, por configuração, enxergar o
teste"*. Ao fundir `split_treino`/`split_validacao` numa chave única apontando para
`split_interno.csv`, essa garantia **muda de lugar**: passa a depender só de
`carregar_split(caminho, split)` recusar `"teste"`. O planner deve registrar isso
explicitamente no plano e no comentário do YAML, senão um argumento de proteção se perde na
edição. Note que `ConfiguracaoPreprocessamento.caminho_split_interno` **já existe** e aponta
para `02-dados/splits/split_interno.csv` — a chave correta pode já ter dono, e duplicá-la em
`dados:` criaria duas fontes de verdade (exatamente o que a §2.3 proíbe).

**`__post_init__` como validador** — todo bloco novo copia este formato:
```python
def __post_init__(self) -> None:
    if self.epocas <= 0:
        raise ValueError(f"treino.epocas deve ser > 0; recebido {self.epocas}")
```
Prefixo = caminho pontuado da chave no YAML (`treino.epocas`), não o nome do atributo isolado.

**Default presente de propósito** — `ConfiguracaoExperimento.preprocessamento` tem default com
o comentário *"as configurações montadas por dicionário nos testes ... não precisam declarar o
bloco novo para continuarem válidas"*. Fazer o mesmo com o bloco `augmentacao` da D-39.

**Comentário de YAML no tom do arquivo:** os comentários de `unet-base.yaml` explicam o
**porquê** e citam a decisão (ver o bloco `ATENÇÃO — as TRÊS chaves abaixo são DECLARATIVAS`).
As chaves novas da D-36/D-39 precisam do mesmo tratamento: é artefato citável do artigo.

---

## 4. Convenções de teste (fonte: `testes/` real)

| Aspecto | Padrão observado | Exemplo |
|---|---|---|
| **Nome de arquivo** | `test_<modulo>.py`, espelhando o módulo testado | `test_perdas.py` ↔ `perdas.py` |
| **Nome de teste** | `test_` + frase em **português**, afirmando o comportamento, não o método | `test_forma_invalida_cita_valor`, `test_nao_existe_parametro_que_libere_o_teste`, `test_config_espelha_as_constantes_do_modulo` |
| **Docstring do módulo de teste** | diz **por que o teste existe** e cita a decisão (D-17 e a decisão coberta) | `test_dados.py`: *"um `ValueError` pode ser removido num refactor sem que nada mais quebre, e o vazamento resultante só apareceria no número final do artigo — tarde demais (D-17)"* |
| **Docstring de teste individual** | só quando o teste é um contrato de uma decisão | `test_nenhum_modulo_de_treinamento_importa_avaliacao`: *"A guarda que não depende de ninguém ler a docstring (D-22)"* |
| **Comentário inline** | explica a escolha do dado, não o código | `test_dados.py`: *"Tipos convertidos, não strings cruas: um `rotulo` em texto seria verdadeiro em qualquer teste booleano, inclusive para '0'"* |
| **Fixtures compartilhadas** | `testes/conftest.py`, cada uma com docstring justificando a construção do dado | `par_overlay_png_sintetico`, `indice_sintetico`, `repositorio_git`, `raiz_base` |
| **Fixture `autouse` para pré-condição** | `test_registro.py` usa uma para a ordem de sementes | `@pytest.fixture(autouse=True) def sementes_fixadas(): fixar_sementes(SEMENTE_PROTOCOLO)` |
| **Marcadores** | declarados em `pyproject.toml → [tool.pytest.ini_options] markers`, usados como `@pytest.mark.base`; `--strict-markers` está ligado | o comentário no `pyproject.toml` já avisa que um marcador não declarado derruba a coleta inteira |
| **Dado ausente: `skip` ou sintético?** | `raiz_base` faz `pytest.skip` (base gitignored); as fixtures sintéticas **nunca** pulam | a D-46 pede o segundo modo: o smoke test não pode pular |
| **Asserção de mensagem de erro** | `pytest.raises(..., match=r"recebido ...")` — obriga o código a citar o valor | `test_perdas.py` |
| **Números "feios" de propósito nas fixtures** | `indice_sintetico` usa (17, 23, 11, 29, 40) *"para que 70/15/15 caia em fração não trivial"* | a `cache_sintetico` deve escolher 4+4 imagens e um retângulo de área conhecida com a mesma intenção: a resposta certa é conhecida por construção |

**Como um teste expressa "isto é contrato da decisão D-NN":** a decisão aparece **na docstring
do módulo ou do teste**, entre parênteses no fim da frase (`(D-22)`, `(D-15)`, `(CLAIM 2024)`),
e a mensagem de erro do código de produção repete a mesma citação. Os dois lados citam a mesma
decisão — é assim que `registro.py` e `test_registro.py` se amarram.

**Fixture `cache_sintetico` — molde a seguir:** `par_overlay_png_sintetico` constrói o array
com `np.full`, grava em `tmp_path` e **devolve também o dicionário com a resposta certa**
(`retangulo` com `pixels` calculado, não escrito à mão). A `cache_sintetico` deve devolver
`(raiz_cache, caminho_csv_split, esperado)` no mesmo espírito — e, como `base_minima`, calcular
o esperado em vez de literalizá-lo, *"para que a fixture não possa discordar de si mesma"*.

---

## 5. Verificação dos helpers que a pesquisa citou

### 5.1 Confirmados, com assinatura real

| Helper | Assinatura verificada | Observação |
|---|---|---|
| `treinamento.sementes.semear_worker` | `semear_worker(id_worker: int) -> None` | usar como `worker_init_fn`; **só funciona em par com `generator=`**, conforme a docstring |
| `treinamento.sementes.fixar_sementes` | `fixar_sementes(semente: int = SEMENTE_PROTOCOLO) -> torch.Generator` | devolve o `Generator` do DataLoader; **define `cudnn.benchmark=True` e `cudnn.deterministic=False`** (D-15) — a inferência precisa sobrescrever depois, com comentário citando D-42 vs. D-15 |
| `treinamento.registro.criar_execucao` | `criar_execucao(config, exigir_arvore_limpa=False, repositorio=None, colunas_metricas=COLUNAS_METRICAS)` | ver §5.2 |
| `treinamento.registro.registrar_metricas_da_epoca` | `(execucao, metricas: Mapping[str, Any]) -> None` | chave fora do cabeçalho vai só para o JSONL, com aviso |
| `treinamento.registro.ler_metricas` | `(execucao) -> list[dict[str, str]]` | útil nos testes de parada antecipada |
| `treinamento.dados.carregar_split` | `carregar_split(caminho_csv: Path, split: str) -> list[RegistroSplit]` | aceita só `treino`/`validacao` |
| `treinamento.dados.ler_registros` | `ler_registros(caminho_csv, split)` | **existe e a pesquisa não mencionou**: é a função sem a guarda, compartilhada com `avaliacao`. O código de treino deve usar `carregar_split`, nunca `ler_registros` |
| `treinamento.imagem.montar_canais` | `montar_canais(hu: np.ndarray, janelas: ConfiguracaoJanelas) -> np.ndarray` | devolve `(2, H, W) float32`; canal 0 = parênquima, canal 1 = ampla — **ordem é contrato** |
| `treinamento.imagem.HU_MINIMO / HU_MAXIMO` | `-1024 / 3071` (`int`) | `HU_MINIMO` é o `cval` da augmentação |
| `treinamento.geometria.redimensionar_par` | `(hu, mascara, linhas, colunas, *, spacing_linha, spacing_coluna) -> ResultadoGeometria` | o cache já está em 512×512; a Phase 3 **não** chama esta função, só copia o idioma |
| `treinamento.geometria.LADO_ALVO` | `512` | |
| `treinamento.mascaras.medir_area` | existe (`mascaras.py:97`) | útil para a área predita em mm² da §7 da pesquisa |
| `preprocessamento.materializar.raiz_do_cache` | `(raiz_saida: Path, versao: str) -> Path` | `<raiz_saida>/preproc/<versao>/` |
| `scipy` | `scipy==1.18.1` em `pyproject.toml`; `scipy.ndimage.{binary_dilation, binary_fill_holes, label}` já importados em `imagem.py` | `affine_transform` e `label` disponíveis sem dependência nova |

### 5.2 Correções ao que a pesquisa e o CONTEXT afirmaram

1. **`COLUNAS_METRICAS` pode NÃO precisar crescer.** O 03-CONTEXT.md diz que ela *"precisa
   crescer"* e chama isso de "a única alteração prevista em código já entregue". Mas
   `criar_execucao` já aceita `colunas_metricas: tuple[str, ...] = COLUNAS_METRICAS` como
   parâmetro — a Phase 3 pode passar a tupla estendida no ponto de chamada sem tocar em
   `registro.py`. O comentário no módulo é explícito: *"Colunas mínimas do CSV de métricas; a
   Phase 3 acrescenta as suas."* O planner deve escolher conscientemente entre (a) estender a
   constante (fica citável e testável por `test_colunas_metricas_cobrem_fp_e_termos_separados`,
   como o 03-VALIDATION.md prevê) e (b) passar no call site. A validação já pede um teste sobre
   `COLUNAS_METRICAS`, o que favorece (a) — mas é decisão, não necessidade técnica.

2. **`geometria.py` usa `skimage.transform.resize`, não `scipy.ndimage`.** A pesquisa (§5) diz
   que *"`geometria.py` já faz reamostragem no mesmo espírito"* com scipy — o espírito é o
   mesmo (`order=1` imagem / `order=0` máscara, `cval` explícito), mas a biblioteca é outra, e
   a docstring de `geometria.py` explica por que **rejeitou** `scipy.ndimage.zoom` (*"calcula o
   shape de saída por arredondamento interno e pode divergir em 1 px"*). Isso **não** contraindica
   `scipy.ndimage.affine_transform` para a augmentação (lá o shape de saída é o mesmo da entrada,
   então o defeito do `zoom` não se aplica), mas a justificativa na docstring de `aumentar_par`
   precisa dizer isso, senão parece contradizer o módulo vizinho. `scikit-image==0.26.0` também
   está pinado, caso o planner prefira manter uma biblioteca só.

3. **Nenhum helper citado pela pesquisa está ausente.** Todos os seis nomeados
   (`sementes.semear_worker`, `registro.criar_execucao`, `dados.carregar_split`,
   `imagem.montar_canais`, `geometria.redimensionar_par`, `scipy.ndimage`) existem com as
   assinaturas acima. A afirmação do §"Disponibilidade do Ambiente" da pesquisa de que
   `dados.py` e os splits estariam faltando está **desatualizada** e já corrigida pela seção
   "Correção do orquestrador" — `04-experimentos/treinamento/dados.py` existe e foi lido para
   este documento.

4. **`AmostradorBalanceado` e `aumentar_par` não têm análogo direto no repositório** — são as
   duas únicas peças genuinamente novas. O esboço da pesquisa (§4 e §5) é o ponto de partida; o
   que este documento adiciona é a exigência de que ambos sigam os idiomas §2.1 (argumento
   keyword-only), §2.2 (pré-condição com valor recebido) e §2.5 (RNG local).

---

## 6. Padrões compartilhados (aplicam-se a todos os arquivos novos)

### 6.1 Cabeçalho de módulo
**Fonte:** `perdas.py`, `dados.py`, `geometria.py`, `sementes.py` — todos iguais.
```
"""<uma linha: o que o módulo faz> (Seção N.N; D-NN, REQ-NN).

<parágrafo: o papel do módulo no pipeline>

<Bloco com título e sublinhado ---- para cada restrição não-óbvia>
"""

from __future__ import annotations
```
Blocos recorrentes com nome próprio e que valem reusar: `Convenções de tensores/arrays`,
`Regras do protocolo refletidas aqui`, `Falha fechada (D-18)`, `Exemplo de uso`,
`RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA:` (usado inline, em caixa alta, quando a regra é externa ao
código — ver `sementes.semear_worker` e `dados.py`).

### 6.2 Falha fechada (D-18)
Aplicar a: `modelo.py`, `conjunto_dados.py`, `metricas.py`, `laco.py`, `inferencia.py`.
Nenhum `try/except` largo. Os dois únicos `try/except` do código de pipeline são estreitos e
reempacotam com `from erro` (`registro.py` no `mkdir`, `configuracao.py` na sonda de escrita) —
esse é o único uso aceito.

### 6.3 Idioma e nomenclatura
Português em tudo: módulos e funções `snake_case` (`aumentar_par`, `calibrar_limiar`,
`dice_por_imagem`, `taxa_falso_positivo`), classes PascalCase (`UNet`, `ConjuntoBleeding`,
`AmostradorBalanceado`), constantes `UPPER_SNAKE` (`GRADE_LIMIARES_PADRAO`, `CANAIS_POR_NIVEL`).
Variáveis descritivas em código de pipeline (`prob_hemorragia`, `soma_volumes`) — nunca as
abreviações dos scripts de auditoria. Aspas duplas, 4 espaços, sem formatter.

### 6.4 Portabilidade Windows na escrita de arquivos
Toda escrita de texto do repositório passa por `newline="\n"` explícito, com o motivo escrito:
```python
def _gravar_texto(destino: Path, conteudo: str) -> None:
    """Escrita UTF-8 com `\\n` explícito: no Windows o padrão gravaria `\\r\\n`."""
    with destino.open("w", encoding="utf-8", newline="\n") as fh:
```
e todo CSV usa `open(..., newline="")` + `csv.DictWriter(..., lineterminator="\n")`. O índice
de predições e o `calibracao_limiar.json` precisam disso.

### 6.5 Caminho derivado de `__file__`, nunca do `cwd`
`execucao.py`, `conftest.py` e `test_dados.py` todos fazem
`Path(__file__).resolve().parents[N]`, com a justificativa escrita em `execucao.py`. Vale para
`inferencia.py` e para qualquer teste novo.

---

## 7. Sem análogo

| Arquivo/peça | Papel | Por que não há análogo | O que usar no lugar |
|---|---|---|---|
| `AmostradorBalanceado` (em `conjunto_dados.py`) | sampler | nenhum `torch.utils.data.Sampler` existe no repositório | esboço da 03-RESEARCH.md §4 + idiomas §2.1/§2.2/§2.5 deste documento |
| `aumentar_par` (em `conjunto_dados.py`) | augmentação | nenhuma augmentação existe ainda | `geometria.redimensionar_par` para a forma (par, `order`, `cval`) + 03-RESEARCH.md §5 |
| laço de AMP (`GradScaler`/`autocast`) | treino | nenhum treino existe no repositório | receita medida em 03-RESEARCH.md §2 (API `torch.amp.*`) |
| `fixar_determinismo()` | inferência | `sementes.py` faz o oposto por decisão (D-15) | 03-RESEARCH.md §3; a função deve documentar explicitamente que complementa `fixar_sementes` **só na inferência** |

---

## Metadados

**Escopo da busca:** `04-experimentos/treinamento/`, `04-experimentos/preprocessamento/`,
`04-experimentos/avaliacao/`, `04-experimentos/testes/`, `04-experimentos/configuracoes/`,
`pyproject.toml`.
**Arquivos lidos integralmente:** `perdas.py`, `dados.py`, `sementes.py`, `geometria.py`,
`registro.py`, `configuracao.py`, `execucao.py`, `testes/conftest.py`, `testes/test_perdas.py`,
`testes/test_dados.py`, `unet-base.yaml`.
**Arquivos lidos em trechos:** `imagem.py` (constantes + `montar_canais`),
`preprocessamento/materializar.py` (docstring + layout do cache + CLI), `testes/test_registro.py`
(cabeçalho e fixtures), `testes/test_configuracao.py` (teste de espelho), `pyproject.toml`
(dependências e marcadores).
**Data da extração:** 2026-11-13
