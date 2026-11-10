# Phase 1: Fundação e Reprodutibilidade - Pattern Map

**Mapped:** 2026-11-10
**Files analyzed:** 17 novos/modificados
**Analogs found:** 8 / 17 (1 exato, 7 parciais, 9 sem analog)

> **Regra de ouro desta fase:** existem dois estilos no repositório e só um vale como
> modelo. Todo código novo segue `04-experimentos/treinamento/perdas.py`.
> `04-experimentos/auditoria-base/*.py` é estilo **descartável** (múltiplos statements
> por linha, `import os,hashlib,json`, variáveis de 1 letra, `print` cru) e **não deve
> ser imitado** — dele se aproveita apenas a *ideia* de varredura da base, nunca a forma.

---

## File Classification

| Novo/Modificado | Role | Data Flow | Analog mais próximo | Match |
|---|---|---|---|---|
| `pyproject.toml` | config | — | — | **nenhum** (repo não tem config de build/deps) |
| `.python-version` | config | — | — | **nenhum** |
| `uv.lock` | config (gerado) | — | — | **nenhum** (gerado por `uv lock`, nunca editado à mão) |
| `requirements.txt` | config (gerado) | — | — | **nenhum** (gerado por `uv export`) |
| `.gitignore` (modificar) | config | — | `.gitignore` atual | **exato** (próprio arquivo) |
| `04-experimentos/treinamento/__init__.py` | package marker | — | — | **nenhum** (não existe `__init__.py` no repo) |
| `04-experimentos/treinamento/configuracao.py` | config loader / model | transform (YAML→dataclass) | `perdas.py` | role-parcial (estilo + validação) |
| `04-experimentos/treinamento/sementes.py` | utility | transform (estado global) | `perdas.py` | role-parcial (estilo + constante + validação) |
| `04-experimentos/treinamento/proveniencia.py` | service | batch / coleta | `perdas.py` (estilo) + `auditar_base.py` (coleta) | parcial |
| `04-experimentos/treinamento/registro.py` | service | file-I/O (append CSV/JSONL) | `perdas.py` (estilo) + `auditar_base.py` (`csv.DictReader`) | parcial |
| `04-experimentos/integridade/gerar_manifesto.py` | script/CLI | file-I/O (walk + hash + CSV) | `auditar_base.py` | **parcial — só a ideia, não o estilo** |
| `04-experimentos/integridade/verificar_integridade.py` | script/CLI | file-I/O (compara disco × CSV) | `validar_mascaras.py` (acumular divergências) | parcial — idem |
| `04-experimentos/configuracoes/unet-base.yaml` | config de dados | — | — | **nenhum** (não há YAML no repo) |
| `04-experimentos/testes/conftest.py` | test fixture | — | — | **nenhum** (sem pytest hoje) |
| `04-experimentos/testes/test_perdas.py` | test | — | — | **nenhum** |
| `04-experimentos/testes/test_integridade.py` | test | — | — | **nenhum** |
| `04-experimentos/testes/test_configuracao.py` | test | — | — | **nenhum** |

**Restrição estrutural a respeitar em qualquer plano:** `04-experimentos` começa com
dígito e contém hífen, logo **nunca** pode ser um pacote Python nem aparecer num
`import`. O pacote de nível superior é `treinamento`, alcançado por
`[tool.pytest.ini_options] pythonpath = ["04-experimentos"]`. **Não** propor layout
`src/` nem projeto instalável (`[tool.uv] package = false`).

---

## Pattern Assignments

### `04-experimentos/treinamento/configuracao.py` (config loader, transform)

**Analog:** `04-experimentos/treinamento/perdas.py` — único analog de estilo. O conteúdo
funcional (YAML, dataclass, overrides) não tem analog no repo; usar o esqueleto de
RESEARCH.md §Pattern 2 (linhas 505-598) com a forma de `perdas.py`.

**Docstring de módulo citando o protocolo** (`perdas.py` 1-23) — replicar esta forma:
cabeçalho de uma linha + seção do protocolo entre parênteses, parágrafo explicando o
papel, e seções com sublinhado `---` para convenções e regras do protocolo:

```python
"""Função de perda combinada para segmentação de hemorragia intracraniana (Seção 2.7).

Perda total = 0,5 * Entropia Cruzada Ponderada + 0,5 * Dice Loss suavizado,
para segmentação binária (fundo vs. hemorragia) na Trilha B do protocolo
(U-Net de referência, Brain Stroke CT Dataset v3).

Convenções de tensores
----------------------
- `logits`: saída crua da rede, forma (N, 2, H, W) — canal 0 = fundo,
  canal 1 = hemorragia. Nenhuma ativação deve ser aplicada antes.

Regras do protocolo refletidas aqui
-----------------------------------
- Pesos iguais (50/50) entre os dois termos da perda.
"""
```

Para `configuracao.py` a seção equivalente deve citar **Seção 2.6** e registrar
explicitamente a regra que `perdas.py` já documenta: *o conjunto de teste jamais
participa do cálculo de pesos (teste congelado)* — por isso o YAML de referência traz
`split_treino`/`split_validacao` e **não** `split_teste` (RESEARCH.md linha 466).

**Imports** (`perdas.py` 25-29): `from __future__ import annotations`, linha em branco,
depois os grupos stdlib → terceiros → locais, aspas duplas, 4 espaços:

```python
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
```

**Constantes de módulo em UPPER_SNAKE_CASE com comentário de proveniência**
(`perdas.py` 31-36) — o comentário existe porque o valor vem do protocolo, não do código:

```python
# Limites do peso da classe hemorragia definidos no protocolo.
PESO_HEMORRAGIA_MIN = 1.0
PESO_HEMORRAGIA_MAX = 20.0

# Epsilon de suavização do Dice definido no protocolo.
EPSILON_DICE = 1e-6
```

→ Em `configuracao.py`: `SEMENTE_PROTOCOLO = 42`, `VAR_AMBIENTE_RAIZ_SAIDA = "TCC_RAIZ_SAIDA"`.

**Validação de pré-condição — o padrão mais importante a copiar** (`perdas.py` 151-159).
Toda mensagem de erro **inclui o valor recebido**; há um teste da fase que verifica
literalmente isso (`test_batch_size_invalido_cita_valor`, `match=r"recebido -1"`):

```python
if logits.ndim != 4 or logits.shape[1] != 2:
    raise ValueError(
        f"logits deve ter forma (N, 2, H, W); recebido {tuple(logits.shape)}"
    )
if alvo.shape != (logits.shape[0], *logits.shape[2:]):
    raise ValueError(
        f"alvo deve ter forma (N, H, W) compatível com logits; "
        f"recebido {tuple(alvo.shape)}"
    )
```

Forma canônica: `f"<chave> deve <condição>; recebido {valor}"`. Em dataclasses,
o lugar é `__post_init__` (RESEARCH.md 537-548).

**Saneamento por clamp em vez de erro, quando o protocolo define limites**
(`perdas.py` 92-98) — útil para parâmetros com faixa declarada:

```python
def __init__(self, peso_hemorragia: float | None = None) -> None:
    super().__init__()
    if peso_hemorragia is not None:
        peso_hemorragia = float(
            min(max(peso_hemorragia, PESO_HEMORRAGIA_MIN), PESO_HEMORRAGIA_MAX)
        )
```

**Comentários reservados a restrições que o código não mostra** (`perdas.py` 76-77,
104-106) — nunca narrar o óbvio:

```python
# Epsilon no numerador e no denominador: com imagem negativa
# perfeita (predição ~0 e alvo 0), o Dice tende a 1 e a perda a 0.
```

**Docstring de função: motivo + caso-limite, não assinatura** (`perdas.py` 42-48):

```python
def calcular_peso_hemorragia(
    n_pixels_fundo: float, n_pixels_hemorragia: float
) -> float:
    """Razão fundo/hemorragia limitada a [1, 20].

    Usar com contagens agregadas do conjunto de TREINO quando se optar
    pelo peso fixo (parametrizado). Com zero pixels de hemorragia a razão
    satura no limite superior; nesse caso o peso é irrelevante para a CE
    (não há pixels da classe 1 a ponderar), mas mantemos um valor finito.
    """
```

**Exemplo de uso dentro da docstring de classe** (`perdas.py` 125-132) — o repo já usa
este recurso; vale repetir em `ConfiguracaoExperimento` e em `fixar_sementes`:

```python
"""...
Exemplo de uso no laço de treinamento:
    criterio = PerdaCombinada()                      # peso dinâmico por lote
    criterio = PerdaCombinada(peso_hemorragia=14.3)  # peso fixo do treino

    perda = criterio(logits, mascara)   # escalares prontos para .backward()
"""
```

---

### `04-experimentos/treinamento/sementes.py` (utility, transform)

**Analog:** `perdas.py` (estilo integral; ver excertos acima).

Reaproveitar exatamente: docstring de módulo citando a decisão (D-15) **com um aviso em
caixa alta sobre a consequência** (`cudnn.benchmark = True` ⇒ runs não são bit a bit
idênticos), `SEMENTE_PROTOCOLO = 42` como constante de módulo, e validação
`if semente < 0: raise ValueError(f"semente deve ser >= 0; recebido {semente}")` — que é
a forma de `perdas.py` 151-159 aplicada a escalar. Esqueleto pronto em RESEARCH.md
linhas 838-899.

Observação de coerência: `SEMENTE_PROTOCOLO` aparece tanto no Pattern 2 quanto no
Pattern 5 do RESEARCH.md. **Definir em um único módulo** (`sementes.py`) e importar no
outro — `perdas.py` estabelece o hábito de constante única por conceito.

---

### `04-experimentos/treinamento/proveniencia.py` (service, batch)

**Analogs:** `perdas.py` (estilo) + `auditar_base.py` (ideia de coleta agregada em dict).

**O que aproveitar de `auditar_base.py`:** apenas a *ideia* de montar um dicionário de
relatório e serializá-lo em JSON (linhas 26-29):

```python
out={t:dict(c[t].most_common(6)) for t in tags}
rep[g]={'n':len(fs),'erros':err[:5],'nerros':len(err),'presenca':dict(p),'tags':out}
print(json.dumps(rep,ensure_ascii=False,indent=0))
```

**O que NÃO aproveitar:** nomes de 1-3 letras (`out`, `rep`, `c`, `p`), `print` como
saída, aspas simples, statements concatenados com `;`. Em `proveniencia.py`: nomes
descritivos em português (`versoes`, `pendencias`, `propriedades`), retorno de `dict` em
vez de `print`, e `json.dumps(..., ensure_ascii=False, indent=2)` gravado em arquivo.
`ensure_ascii=False` é a única escolha de `auditar_base.py` que vale manter — texto em
português não deve virar escape `\uXXXX`.

**Erro com contexto em subprocesso** — aplicar a regra de `perdas.py` (mensagem inclui o
que foi recebido) a `subprocess`; RESEARCH.md 747-751:

```python
if resultado.returncode != 0:
    raise RuntimeError(
        f"git {' '.join(argumentos)} falhou (código {resultado.returncode}): "
        f"{resultado.stderr.strip()}"
    )
```

**Import local deliberado, com comentário justificando** (RESEARCH.md 791) — segue a
regra de comentar só o não-óbvio:

```python
def ambiente_execucao() -> dict[str, Any]:
    import torch  # import local: proveniência de integridade não precisa de torch
```

---

### `04-experimentos/treinamento/registro.py` (service, file-I/O)

**Analogs:** `perdas.py` (estilo); `auditar_base.py` linha 38 (`csv.DictReader`) é o
único uso de `csv` no repo — confirma a família de API, nada mais.

Padrões obrigatórios do RESEARCH.md §Pattern 3 que se aplicam também aqui, porque o
destino é commitado/diffado: `open(..., encoding="utf-8", newline="")` e
`csv.writer(fh, lineterminator="\n")`. Sem isso o Windows grava `\r\r\n` e o diff do git
fica sujo.

---

### `04-experimentos/integridade/gerar_manifesto.py` (script/CLI, file-I/O)

**Analog:** `04-experimentos/auditoria-base/auditar_base.py` — **PARCIAL em dois sentidos,
e ambos precisam estar explícitos no plano:**

1. **Semântica diferente.** `auditar_base.py` hasheia **`ds.PixelData`** com **MD5**
   (linha 24); este módulo hasheia o **arquivo completo** com **SHA-256** (D-06), para
   pegar também alteração de metadados DICOM e cobrir PNG/OVERLAY/MASKS. Não é extensão
   do script antigo — é outra garantia.
2. **Estilo vetado.** `auditar_base.py` é script descartável. Copiar a *ideia* de
   varredura; escrever no estilo `perdas.py`.

**Ideia a aproveitar — travessia e agrupamento por hash** (`auditar_base.py` 9-11, 24, 36-37):

```python
for g in G:
    d=os.path.join(R,g,'DICOM');c=C.defaultdict(C.Counter)
    fs=sorted(os.listdir(d));ids[g]=set(os.path.splitext(f)[0] for f in fs)
    ...
            hash_all[hashlib.md5(ds.PixelData).hexdigest()].append(g+'/'+f)
dup=[v for v in hash_all.values() if len(v)>1]
```

Note que ele já ordena (`sorted`) e já agrupa por hash — a dedup por hash de PixelData,
porém, foi **diferida para a Phase 2** (PREP-03); não trazer para cá.

**Também vetado:** a estrutura de grupos fixos `G=['Normal','Ischemia','Bleeding','External_Test']`
(linha 5) e o `DICOM` hard-coded. O manifesto varre a base inteira com
`raiz.rglob("*")`, sem conhecer a taxonomia de pastas.

**Forma a escrever** — RESEARCH.md linhas 616-673 (docstring citando REPRO-02,
`COLUNAS_MANIFESTO` como constante UPPER_SNAKE, `sha256_do_arquivo` com docstring
explicando *por que* `hashlib.file_digest`, validação
`if not raiz.is_dir(): raise ValueError(f"raiz da base não é um diretório: {raiz}")`
na forma de `perdas.py`, ordenação por `.relative_to(raiz).as_posix()`).

**Entrada por `sys.argv` é tradição do repo** (`auditar_base.py` 4: `R=sys.argv[1]`;
`validar_mascaras.py` 4: idem) — manter a ideia de receber caminhos por argumento, mas
com `argparse` e nomes legíveis, não `R`.

**Ajuste de `sys.path` obrigatório se este script importar `treinamento`**
(RESEARCH.md 971-980) — consequência direta da D-16; o comentário faz parte do padrão:

```python
import sys
from pathlib import Path

# `04-experimentos` não é um nome de pacote Python válido (começa com
# dígito), então o diretório entra no sys.path para que `treinamento`
# seja importável. O pytest faz o equivalente via
# [tool.pytest.ini_options] pythonpath.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
```

---

### `04-experimentos/integridade/verificar_integridade.py` (script/CLI, file-I/O)

**Analog:** `04-experimentos/auditoria-base/validar_mascaras.py` — parcial: aporta o
*formato de relatório* de um verificador (acumular categorias de divergência e reportar
contagens no fim), não o estilo.

**Ideia a aproveitar — acumular categorias separadas e listar suspeitos** (`validar_mascaras.py` 10-17, 20-30):

```python
ds=[];emp=C.Counter();g='External_Test'
for f in sorted(os.listdir(os.path.join(R,g,'MASKS'))):
    ...
    if m.sum()==0 and d.sum()==0: emp['ambas vazias']+=1;continue
    if m.sum()==0 or d.sum()==0: emp['so uma vazia']+=1;ds.append(0.0);continue
...
        if a>0.25 or hue=='outro': bad.append((f,round(float(a),3),hue))
    print(g,len(fs),dict(st),...,'suspeitos',len(bad),bad[:8])
```

Isso mapeia direto nas **três categorias exigidas** (RESEARCH.md 675-681): `faltando`,
`sobrando`, `divergente` — reportadas separadamente, com saída ≠ 0 se qualquer uma for
não-vazia. Diferença de estilo obrigatória: três listas nomeadas em português em vez de
`emp`/`st`/`bad`, e `sys.exit(1)` em vez de só imprimir.

**Otimização obrigatória:** comparar `st_size` **antes** de hashear (RESEARCH.md 681).

**Nota (D-09):** `comparar_kaggle.py` fica **intocado**. Não estendê-lo com hashes; ele é
registro histórico da paridade por tamanho com a v3 do Kaggle (2026-11-06). O manifesto
local complementa, não substitui.

---

### `04-experimentos/treinamento/__init__.py` (package marker)

Nenhum analog: **não existe um único `__init__.py` no repositório hoje**. É o arquivo
sem o qual nada do Pattern 6 funciona. Conteúdo mínimo recomendado: uma docstring de
uma linha em português identificando o pacote, no estilo das docstrings de `perdas.py`.

Dois detalhes do RESEARCH.md (960-961) que o plano deve respeitar:
- `04-experimentos/testes/` **não** leva `__init__.py`.
- Remover o `04-experimentos/treinamento/__pycache__/perdas.cpython-314.pyc` legado do
  Python 3.14 global na tarefa de setup (já gitignored, mas confunde).

---

### `.gitignore` (modificar)

**Analog:** o próprio arquivo — seguir seus cabeçalhos de seção em português, em
comentário, **sem acentos** (o arquivo atual escreve "Saidas", "temporarios",
"Credenciais"); manter essa grafia por consistência local:

```
# Dados brutos e derivados - nunca versionar
02-dados/dataset/

# Modelos e checkpoints
*.pth
04-experimentos/**/checkpoints/

# Python
__pycache__/
.venv/
```

Entradas novas a acrescentar (RESEARCH.md 1093-1112): seção `# uv` (venv fora do
projeto), seção de saídas de experimento caso alguém aponte a raiz para dentro do repo, e
uma negação `!` garantindo que o manifesto de integridade **nunca** seja ignorado
(REPRO-02). Verificação: `git check-ignore -v 02-dados/manifesto_integridade.csv` deve
sair 1.

---

### `04-experimentos/testes/*.py` e `conftest.py` (test)

**Nenhum analog — não há framework de teste no repositório** (`STACK.md`: "Nenhum
framework"). O planner usa o layout de RESEARCH.md §Pattern 6 (verificado por execução
real) e o mapa Requisito→Teste (RESEARCH.md 1273-1304), que já nomeia cada teste.

Convenções a aplicar na ausência de analog, derivadas de CONVENTIONS.md:
- Nomes de teste em **português**, descrevendo o comportamento:
  `test_manifesto_usa_separador_posix`, `test_override_preserva_tipo`,
  `test_raiz_saida_dentro_do_onedrive_falha`.
- Asserção de erro verificando que a mensagem cita o valor:
  `pytest.raises(ValueError, match=r"recebido -1")` — é o contrato de `perdas.py` 151-159
  transformado em teste.
- `conftest.py`: mini-base em `tmp_path` com 3 arquivos de bytes conhecidos + repositório
  git temporário (`git init`) para os testes de proveniência.
- Separar **testes unitários** (pytest, sem GPU, sem base) de **verificações de ambiente**
  (comandos de shell em tarefas de verificação). Um teste que falha por falta de GPU não
  deve existir (RESEARCH.md 1268-1271).
- Escopo honesto: HU e janelamento **não existem ainda** (Phase 2); esta fase testa
  `perdas.py` + os módulos que ela cria (RESEARCH.md 1306).

---

## Shared Patterns

### Estilo de pipeline (aplicar a TODOS os `.py` novos)
**Fonte:** `04-experimentos/treinamento/perdas.py`
**Aplicar a:** `configuracao.py`, `sementes.py`, `proveniencia.py`, `registro.py`,
`gerar_manifesto.py`, `verificar_integridade.py`, `__init__.py`, testes.

Checklist derivado de CONVENTIONS.md 27-31 e verificado no arquivo:
1. `from __future__ import annotations` na primeira linha de código.
2. Docstring de módulo em português citando a seção do protocolo e/ou a decisão (D-xx) /
   requisito (REPRO-xx) implementada.
3. Type hints em toda assinatura pública; `X | None` moderno.
4. Constantes de módulo em UPPER_SNAKE_CASE, com comentário de proveniência quando o
   valor vem do protocolo.
5. Nomes de função/variável em português descritivo (`calcular_peso_hemorragia`,
   `prob_hemorragia`, `soma_volumes`) — nunca abreviações de 1-3 letras.
6. Validação de pré-condição no topo, `raise ValueError`/`RuntimeError` com mensagem que
   **inclui o valor recebido**.
7. Comentários só para restrições que o código não expressa.
8. 4 espaços, **aspas duplas**.

### Estilo de auditoria — NÃO IMITAR
**Fonte:** `04-experimentos/auditoria-base/auditar_base.py` linhas 1-8, `validar_mascaras.py` 1-4
**Vale como alerta para:** todo arquivo novo.

```python
import os,hashlib,json,collections as C,csv,sys
import numpy as np, pydicom
from PIL import Image
R=sys.argv[1]
G=['Normal','Ischemia','Bleeding','External_Test']
rep={};hash_all=C.defaultdict(list);ids={};uids=C.defaultdict(lambda:C.defaultdict(set))
```

Marcadores do anti-padrão: imports agrupados por vírgula, `;` encadeando statements,
nomes de uma letra, aspas simples, zero docstring, zero type hint, `print` como
interface. Ferramenta descartável — preservada por valor histórico (D-09), nunca
estendida nem copiada.

### Escrita de CSV portável e diffável
**Fonte:** RESEARCH.md §Pattern 3, linhas 606-672 (sem analog no repo)
**Aplicar a:** `gerar_manifesto.py`, `registro.py`

`open(..., encoding="utf-8", newline="")` + `csv.writer(fh, lineterminator="\n")`;
caminhos sempre `.as_posix()`; ordenar a lista final de caminhos POSIX (nunca confiar na
ordem de `os.walk`/`rglob`); `hashlib.file_digest(fh, "sha256")`; **sem paralelismo**
(ordem não-determinística por ~40 s de ganho não compensa).

### Falha explícita em vez de default silencioso
**Fonte:** RESEARCH.md 492-501 e 579-597; espírito de `perdas.py` 151-159
**Aplicar a:** `configuracao.py` (raiz de saída), `verificar_integridade.py` (código de saída)

Precedência da raiz de saída: `--set` > YAML > env var `TCC_RAIZ_SAIDA` > **erro
explicativo**. Nunca `./saidas` como default — recriaria exatamente o problema que a
D-12 existe para evitar.

### Git e commits
**Fonte:** CONVENTIONS.md 51-55
Conventional Commits em português com escopo, dizendo o **porquê**; um commit por tarefa.

---

## No Analog Found

Arquivos sem nenhum equivalente no repositório — o planner deve usar os padrões
verificados do RESEARCH.md, não inventar analogia:

| Arquivo | Role | Fonte do padrão |
|---|---|---|
| `pyproject.toml` | config | RESEARCH.md §Pattern 1 (377-434) — `uv lock` real nesta máquina, 108 pacotes |
| `.python-version` | config | RESEARCH.md 247-250 — `"3.12"`, commitado |
| `uv.lock` | config gerado | gerado por `uv lock`; nunca editado à mão |
| `requirements.txt` | config gerado | `uv export` (Pitfall 7, linha 1074) — REPRO-01 exige literalmente o arquivo |
| `04-experimentos/configuracoes/unet-base.yaml` | config de dados | RESEARCH.md §Pattern 2 (456-490) |
| `04-experimentos/treinamento/__init__.py` | package marker | não existe `__init__.py` no repo |
| `04-experimentos/testes/conftest.py` | test fixture | RESEARCH.md 1321 |
| `04-experimentos/testes/test_*.py` | test | RESEARCH.md 1273-1304 (mapa Req→Teste) |
| `02-dados/manifesto_integridade.csv` | dado gerado commitado | RESEARCH.md §Pattern 3; ~16 325 linhas, ~1,4 MB |

Razão comum: o repositório **nunca teve** gerenciamento de dependências, testes, YAML de
configuração nem pacote Python real. Esta fase introduz as quatro coisas.

---

## Metadata

**Analog search scope:** `04-experimentos/` (todo), raiz do repositório (`.gitignore`,
ausência de `pyproject.toml`/`requirements.txt`/`*.yaml`/`conftest.py`)
**Files scanned:** 4 fontes Python (`perdas.py`, `auditar_base.py`, `validar_mascaras.py`,
`comparar_kaggle.py` — este último inspecionado por decisão D-09, preservado intocado),
`.gitignore`, CONVENTIONS.md, CONTEXT.md, RESEARCH.md (§Recommended Structure, Patterns 1-6,
Anti-Patterns, Validation Architecture)
**Pattern extraction date:** 2026-11-10
