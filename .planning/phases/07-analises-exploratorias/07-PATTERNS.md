# Fase 7: Análises Exploratórias - Mapa de Padrões

**Mapeado em:** 2026-12-07
**Arquivos analisados:** 13 (novos; nenhum existente é modificado)
**Análogos encontrados:** 11 / 13 (os 2 sem análogo são a figura com matplotlib e a pré-registro versionado)

Restrição respeitada: só código foi lido, mais cabeçalhos de CSV e uma linha de `split_interno.csv` com `split=treino`. Nenhuma linha de teste v2, nenhuma predição e nenhuma saída de teste foi aberta.

## Verificação pedida: matplotlib no lock

`matplotlib==3.11.2` está **pinado em `pyproject.toml` (linha 32)** e presente em `uv.lock` (`name = "matplotlib"`, `version = "3.11.2"`, linha 672; listado também nas dependências do projeto na linha 795). Logo as figuras estão liberadas (CONTEXT, Claude's Discretion). Nenhum código atual do repositório importa matplotlib (só aparece como nome em `treinamento/proveniencia.py:59` e num comentário em `treinamento/registro.py:29`), então **não há análogo de figura**: usar `matplotlib.use("Agg")` antes do `pyplot` (CPU, sem janela) e `numpy==2.5.4`, `scipy==1.18.1`, `pandas==3.1.1` já pinados.

## Classificação dos arquivos

Estrutura proposta (RESEARCH, "Padrões e estrutura sugerida"), com `analises/` como pacote irmão de `avaliacao/` e `treinamento/` (o `pythonpath = ["04-experimentos"]` do pytest já resolve `import analises...`).

| Arquivo novo | Papel | Fluxo de dados | Análogo mais próximo | Qualidade |
|---|---|---|---|---|
| `04-experimentos/analises/__init__.py` | config | n/a | `04-experimentos/avaliacao/__init__.py` | exata |
| `04-experimentos/analises/posicao_lesao.py` | utilitário (funções puras) | transformação (máscara -> categoria/centroide/mapa) | `avaliacao/bootstrap.py` (módulo puro, numpy, sem I/O) + `treinamento/mascaras.py` | papel igual |
| `04-experimentos/analises/leitura_treino_validacao.py` (ou dentro de `perfil_isquemia.py`) | utilitário (leitura com guarda) | file-I/O | `treinamento/dados.py` (`carregar_split`) + `avaliacao/mapa_pseudo_pacientes.py` | exata |
| `04-experimentos/analises/perfil_isquemia.py` | serviço | batch / transformação | `avaliacao/avaliar_classificacao.py` (`calcular_resultados`, `linhas_csv`, `tabela_markdown`) | papel igual |
| `04-experimentos/analises/desempenho_por_estrato.py` (onda 2, bloqueada pelo 06.1-16) | serviço | batch + bootstrap | `avaliacao/avaliar_classificacao.py::_ic/calcular_resultados` e `avaliacao/avaliar.py::_ic_medio/_unidades_por_populacao` | exata |
| `04-experimentos/analises/mapas_frequencia.py` (figuras) | utilitário | transformação -> PNG | sem análogo | nenhuma |
| `04-experimentos/analises/executar_analises.py` | CLI | requisição-resposta (argparse -> arquivos) | `avaliacao/avaliar_classificacao.py` (`construir_parser`, `principal`, `_gravar_*`) | exata |
| `04-experimentos/analises/DEFINICAO-POSICAO.md` (pré-registro) | documento de protocolo | n/a | nenhum arquivo versionado equivalente; usar o estilo de `06.1-CONTEXT.md` | nenhuma |
| `04-experimentos/analises/resultados/{posicao,isquemia}/resultados.json|csv + TABELA.md` | saída versionada | file-I/O | `avaliacao/resultados/classificacao/ternaria-teste/{resultados.json,resultados.csv,TABELA.md}` (só estrutura e cabeçalho) | exata |
| `04-experimentos/testes/test_analises_posicao.py` | teste (smoke) | n/a | `testes/test_mapa_pseudo_pacientes.py` | exata |
| `04-experimentos/testes/test_analises_isquemia.py` | teste (smoke) | n/a | `testes/test_dados.py` + `conftest.py::cache_sintetico` | papel igual |
| `04-experimentos/testes/test_analises_ic.py` | teste (smoke) | n/a | `testes/test_bootstrap.py` | exata |
| `04-experimentos/testes/test_analises_guarda_teste.py` (ou dentro do de posição) | teste (guarda AST) | n/a | `test_dados.py::test_nenhum_modulo_de_treinamento_importa_avaliacao` e `test_mapa_pseudo_pacientes.py::test_modulo_so_importa_a_stdlib` | exata |

## Atribuições de padrão

### `analises/leitura_treino_validacao.py` (D-97): leitura com guarda contra o teste

**Análogo:** `04-experimentos/treinamento/dados.py` (linhas 20-112). `carregar_split` já aceita só `treino` e `validacao` **por construção**, sem parâmetro que libere `teste`. É exatamente a guarda que D-97 pede: reusar, não reimplementar o filtro.

**Imports e constante** (dados.py 20-33):
```python
from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from pathlib import Path

SPLITS_DE_TREINO: frozenset[str] = frozenset({"treino", "validacao"})
```

**Núcleo a copiar** (dados.py 104-112):
```python
def carregar_split(caminho_csv: Path, split: str) -> list[RegistroSplit]:
    """Carrega um split de treino. O teste congelado é inacessível aqui (D-22, PREP-06)."""
    if split not in SPLITS_DE_TREINO:
        raise ValueError(
            f"carregar_split aceita apenas {sorted(SPLITS_DE_TREINO)}; recebido {split!r}. "
            ...
        )
    return ler_registros(caminho_csv, split)
```

**Como a Fase 7 usa:** `from treinamento.dados import RegistroSplit, carregar_split`; o módulo de análise chama `carregar_split(caminho_split_interno_v2, "treino")` e `"validacao"` e concatena. `RegistroSplit` já traz `id, grupo, classe, caminho_mascara, split, tercil, estrato, area_px, area_mm2, fracao_area, linhas_validas, colunas_validas, spacing_efetivo_*`. **Atenção:** o CSV v2 tem uma 20a coluna `pseudo_paciente` que `RegistroSplit` não declara (a conversão ignora colunas extras, `_converter` lê só os campos do dataclass); o pseudo-paciente deve vir de `ler_pseudo_pacientes` (abaixo), não do split.

**NÃO importar** `avaliacao.dados_avaliacao` nem `treinamento.dados.ler_registros` com `"teste"` no módulo de análise da parte descritiva. O teste AST (abaixo) proíbe.

**Mapa imagem -> pseudo-paciente** (`avaliacao/mapa_pseudo_pacientes.py` 45-117, 120-125). Módulo só-stdlib, fail-closed:
```python
CAMINHO_PADRAO_V2: str = "02-dados/splits/v2/pseudo_pacientes.csv"
MapaDePseudoPacientes = dict[tuple[str, str], tuple[str, str]]   # (grupo,id) -> (pseudo_paciente, classe_do_grupo)

def ler_pseudo_pacientes(caminho: Path, split: str) -> MapaDePseudoPacientes: ...   # filtra por split; recusa linha ausente, vazio, duplicada
def unidades_das_imagens(chaves, mapa) -> tuple[list[str], list[str]]: ...        # (pseudo_paciente, classe_do_grupo) na ordem das chaves
```
Chamar `ler_pseudo_pacientes(caminho, "treino")` e `("validacao")` separadamente (o CSV cobre os 4 splits; a função só devolve o split pedido). Nunca chamar com `"teste"` na onda 1.

---

### `analises/posicao_lesao.py` (D-95, D-96): funções puras de posição

**Análogos:** `avaliacao/bootstrap.py` (docstring de módulo puro, 1-44, e constantes 55-76) para o **estilo**; `treinamento/geometria.py` para a **geometria do padding**; `treinamento/mascaras.py::medir_area` (97-121) para a validação de máscara 2D.

**Docstring de módulo e cabeçalho** (copiar o molde de `bootstrap.py` 1-6, 46-53):
```python
"""Posição da lesão na matriz da imagem (EXP-02; protocolo seções 1, 9.3 e 10; D-95, D-96).

Módulo **puro**: numpy/scipy, sem I/O, sem leitura de teste. ...
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
```
Constantes em `UPPER_SNAKE_CASE` com comentário do protocolo, como `N_REAMOSTRAGENS` (bootstrap.py 55-65). Candidatas: `FRACAO_FAIXA_CENTRAL: float = 0.20` (D-96), `CATEGORIAS_POSICAO = ("esquerda", "direita", "bilateral", "central")`.

**Armadilha obrigatória: centro da área válida, não da matriz 512.** `geometria.py` 113-133 (`_pad_centralizado`) mostra que o pad é simétrico, com o menor lado do **começo** recebendo `falta // 2`:
```python
falta_linhas = LADO_ALVO - linhas
falta_colunas = LADO_ALVO - colunas
antes_linhas = falta_linhas // 2
antes_colunas = falta_colunas // 2
return np.pad(vetor, ((antes_linhas, falta_linhas - antes_linhas),
                      (antes_colunas, falta_colunas - antes_colunas)), mode="constant", constant_values=valor)
```
Logo a região válida de uma imagem de `colunas_validas` colunas ocupa `[antes_colunas, antes_colunas + colunas_validas)` com `antes_colunas = (512 - colunas_validas) // 2`, e o centro válido é `antes_colunas + colunas_validas / 2`. Importar `LADO_ALVO` de `treinamento.geometria` (`LADO_ALVO: int = 512`, linha 41) em vez de escrever 512 literal. `linhas_validas` e `colunas_validas` já estão em `RegistroSplit` e em `split_interno.csv`, então a função recebe esses dois inteiros como argumentos (sem reler DICOM).

**Validação de entrada** (copiar o estilo de `mascaras.py` 111-117 e `bootstrap.py::_vetor` 112-123):
```python
if mascara.ndim != 2:
    raise ValueError(f"esperada máscara 2D; recebido shape {mascara.shape}")
```
Mensagens de erro com o valor recebido, em português.

**Centroide/componentes:** `scipy.ndimage.center_of_mass`, `scipy.ndimage.label` (RESEARCH "Não reinventar"; scipy 1.18.1 pinado). Máscara é `uint8` 512x512 em `.npy` (conftest.py 317-323, `np.save(destino, mascara)`).

**Carga de máscara do cache** (copiar `avaliar.py` 345-351):
```python
def _carregar_mascara(caminho: Path) -> np.ndarray:
    if not caminho.is_file():
        raise FileNotFoundError(f"máscara ausente: {caminho}")
    mascara = np.load(caminho)
    if mascara.ndim != 2:
        raise ValueError(f"{caminho}: máscara deve ser 2D; recebido shape {mascara.shape}")
    return mascara
```
O caminho absoluto é `raiz_do_cache(raiz_saida, versao) / registro.caminho_mascara`. Exemplo real de linha de treino v2: `caminho_mascara = mascara/Bleeding/10002.npy` (relativo ao cache).

**Raiz do cache** (`preprocessamento/materializar.py` 421-423):
```python
def raiz_do_cache(raiz_saida: Path, versao: str) -> Path:
    """`<raiz_saida>/preproc/<versao>/`. Nunca relativo ao repositório (D-12)."""
    return raiz_saida / SUBPASTA_CACHE / versao
```
Uso nas CLIs (`avaliar.py` 1243-1245):
```python
config = carregar_configuracao(str(_resolver_caminho(opcoes.config)), opcoes.overrides)
raiz_saida = resolver_raiz_saida(config.saida.raiz)
raiz_cache = raiz_do_cache(raiz_saida, config.preprocessamento.versao_cache)
```
Importar `materializar` arrasta `pydicom`; ele já é dependência. Se quiser evitar o import (e o `sys.path.insert` dele), a função são 1 linha: preferir importar `raiz_do_cache` para não divergir do layout (regra da `conftest.py` 276-278: "nunca escrito a mão").

**Pré-registro (D-96):** o arquivo de definição operacional precisa ser **commitado antes de qualquer resultado**. Sem análogo; deve fixar (a) centro da área válida, (b) regra de bilateral, (c) lesão que cruza a faixa central. Os números/limiares ficam como constantes no módulo, citando o arquivo.

---

### `analises/perfil_isquemia.py` e `analises/desempenho_por_estrato.py`: tabelas e IC

**Análogo principal:** `avaliacao/avaliar_classificacao.py`, estruturas `calcular_resultados` (483-593), `_celula` (465-475), `_fmt` (601-605), `tabela_markdown` (608-671), `linhas_csv` (708-739), `_gravar_texto`/`_gravar_csv` (747-767).

**IC por pseudo-paciente (D-100): padrão exato** (`avaliar_classificacao.py` 434-462):
```python
def _ic(metrica, rotulos, *, semente, n_reamostragens, unidades=None) -> ResultadoIC:
    if unidades is None:
        return ic_de_metrica(
            np.arange(len(rotulos)), metrica, semente=semente,
            n_reamostragens=n_reamostragens, estratificar_por=rotulos,
        )
    return ic_de_metrica(
        np.arange(len(rotulos)), metrica, semente=semente,
        n_reamostragens=n_reamostragens, grupos=list(unidades[0]),
        estratificar_por=list(unidades[1]),
    )
```
A **unidade opaca é o índice** (`np.arange(n)`) e a métrica fecha sobre vetores já calculados e recebe os índices reamostrados (tamanho variável com `grupos`).

**Armadilha de D-100 (estrato por imagem não serve):** `bootstrap.py::_estrato_por_grupo` (170-198) **levanta `ValueError`** se `estratificar_por` varia dentro do grupo:
```python
"com grupos, o estrato é a classe do grupo e tem de ser constante dentro "
f"dele; o grupo {rotulos_dos_grupos[codigo].item()!r} tem os rótulos {achados}"
```
Posição por imagem e tercil por imagem **não podem** ir em `estratificar_por`. Opções válidas, a cobrir em `test_analises_ic.py`:
1. `ic_de_metrica(unidades, metrica, grupos=pp)` **sem** `estratificar_por` (caminho `_contagens_de_grupos(..., estratos_dos_grupos=None)`, bootstrap.py 209-230), ou
2. `grupos=pp, estratificar_por=classe_do_grupo` (o `classe` que vem de `unidades_das_imagens`), e **filtrar a subpopulação (célula posição x classe) na própria `metrica`** (selecionar índices do estrato dentro do subconjunto recebido).
Métrica indefinida numa réplica (célula sem a classe, AUC sem uma classe) é descartada e contada em `n_descartes` (bootstrap.py 453-458, `_FALHAS_DE_METRICA`), e o resultado carrega `n_grupos`. Reportar `n` (imagens) e `n_grupos` por célula.

**IC por imagem como sensibilidade** (D-100, igual às tabelas v2): chamar `ic_de_metrica(unidades, metrica)` sem `grupos`. Sem `grupos`, `ic_de_metrica` aceita `estratificar_por` por imagem (ramo manual, bootstrap.py 517-527), mas `ic_percentil`, `ic_percentil_pareado` e `ic_de_razao` o recusam via `_recusar_estratificacao_sem_grupos` (146-153). Cobrir os dois ramos em teste.

**Bloco de sensibilidade e CSV** (padrão a copiar, `avaliar_classificacao.py` 581-592, 701-705):
```python
resultado[CHAVE_SENSIBILIDADE] = {
    "unidade_de_reamostragem": UNIDADE_DE_REAMOSTRAGEM_GRUPO,
    "estratificado_por": ESTRATO_DA_SENSIBILIDADE,
    "nota": NOTA_SENSIBILIDADE,
    "n_grupos": len(set(unidades[0])),
    "linhas": linhas_g,
    "acuracia": acuracia_g,
}
COLUNAS_RESULTADOS_CSV: tuple[str, ...] = (
    "tarefa", "split", "linha", "metrica", "valor", "inferior", "superior", "n_descartes",
)
COLUNAS_RESULTADOS_CSV_COM_GRUPOS = (*COLUNAS_RESULTADOS_CSV, "unidade", "n_grupos")
```
Para a Fase 7 estender com `estrato`, `n` e `n_grupos` por célula (D-100, "Reportar o N de cada célula"). Constantes importáveis de `avaliacao.bootstrap`: `N_REAMOSTRAGENS=2000`, `SEMENTE_PADRAO=42`, `UNIDADE_DE_REAMOSTRAGEM_GRUPO="pseudo_paciente"`, `ResultadoIC.como_dicionario()`.

**Formatação de célula** (`_fmt`, 601-605): vírgula decimal e `valor [inf; sup]`:
```python
def _fmt(celula):
    def numero(valor): return f"{valor:.4f}".replace(".", ",")
    return f"{numero(celula['valor'])} [{numero(celula['inferior'])}; {numero(celula['superior'])}]"
```

**Para o perfil descritivo da isquemia (onda 1, sem modelo, sem IC de desempenho):** contagens, área (`area_px`, `area_mm2`, `fracao_area`), `tercil` e `estrato` direto do `RegistroSplit`, posição de `posicao_lesao.py`. IC só se reportar proporção; se reportar, mesmo padrão de grupos.

**Onda 2 (bloqueada pelo 06.1-16): como ler predições sem tocar o teste por conta própria.** `avaliar_classificacao.py` 811-826 mostra o formato das predições da Trilha A que o 06.1-16 vai gravar em `tcc-runs/.../predicoes/teste/` (colunas `id, grupo, classe, rotulo, logit_0..logit_{k-1}`; `predicoes.json` com `n_classes`, `limiar`, `split`, `nomes_classes`, `semente`):
```python
def ler_predicoes(raiz_split: Path) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, dict[str, Any]]:
    metadados = json.loads((raiz_split / ARQUIVO_METADADOS).read_text(encoding="utf-8"))
    with (raiz_split / ARQUIVO_PREDICOES).open(encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    ...
```
Reusar `ler_predicoes`, `calcular_resultados`, `_softmax` e as métricas de `treinamento/metricas_classificacao.py` (`matriz_de_confusao`, `sensibilidade`, `especificidade`, `auc_binaria`, `auc_ovr_por_classe`, `predizer_classes`) importando de `avaliacao.avaliar_classificacao`. **Cuidado:** esse módulo importa `torch` no topo (linhas 119-122). Para manter a fase CPU-only e sem inicializar CUDA, importar só funções puras ou aceitar o import de torch (importar torch não inicializa a CUDA; o que a inicializa é `.cuda()`/`torch.cuda.*`); registrar essa escolha no plano. Alternativa segura: copiar a lógica pura de `calcular_resultados` para dentro de `desempenho_por_estrato.py`, ou extrair as funções puras para `treinamento/metricas_classificacao.py`.

**Atribuir estrato (posição/tercil) às predições:** juntar por chave `(grupo, id)` com o split v2 (metadados já em `split_interno.csv`: `tercil`, `area_px`) e com a posição calculada das máscaras de referência do teste. **Ler máscara de referência de teste é "leitura do teste"** (RESEARCH A1): só depois do 06.1-16, e preferencialmente pela mesma via de avaliação. Para a Trilha B, `avaliar.py::parear_por_grupo_id` (248-286) é o análogo do join por `(grupo, id)`.

---

### `analises/executar_analises.py`: CLI

**Análogo:** `avaliacao/avaliar_classificacao.py` 1054-1122 (e `avaliar.py` 1235-1268). Copiar: `construir_parser()` exposto para teste sem subprocesso, `principal(argumentos: list[str] | None = None) -> int`, `if __name__ == "__main__": raise SystemExit(principal())`, `_resolver_caminho` relativo ao repositório.

**Bootstrap de `sys.path`** (avaliar_classificacao.py 125-126; vale também para `materializar.py` 72), necessário porque a CLI roda como script:
```python
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avaliacao.bootstrap import (  # noqa: E402
    ...
)
```
**Raiz do repositório e caminho** (avaliar.py 144 e 1235-1238):
```python
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

def _resolver_caminho(valor: str) -> Path:
    """Relativo resolvido contra o REPOSITÓRIO, nunca contra o cwd."""
    caminho = Path(valor)
    return caminho if caminho.is_absolute() else RAIZ_REPOSITORIO / caminho
```
(`parents[2]` porque `analises/` fica no mesmo nível que `avaliacao/`: `04-experimentos/analises/x.py` -> `parents[2]` = raiz do repositório.)

**Parser** (molde, 1059-1090): `argparse.ArgumentParser(description=...)`, opções em português com `help`. Sugestão: `--splits` com `choices=("treino","validacao")` e **sem** `teste`, `--config` (para `saida.raiz` e `versao_cache`), `--pseudo-pacientes`, `--destino`. A recusa do teste na CLI da onda 1 deve ser pelo `choices`, não por convenção. Para a onda 2, a CLI é outra (`--predicoes`, depende do 06.1-16 e do registro).

**Gravação atômica de artefatos** (`avaliar_classificacao.py` 747-767, copiar literalmente `_gravar_texto` e `_gravar_csv`):
```python
def _gravar_texto(destino: Path, conteudo: str) -> None:
    """UTF-8, `\\n` explícito, atômica (temporário + `replace`)."""
    temporario = destino.with_name(destino.name + ".tmp")
    try:
        with temporario.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(conteudo)
        temporario.replace(destino)
    finally:
        temporario.unlink(missing_ok=True)

def _gravar_csv(destino, colunas, linhas):
    ...
            escritor = csv.DictWriter(fh, fieldnames=list(colunas), lineterminator="\n")
```
Ao imitar o layout de resultados: `resultados.json` com `json.dumps(resultado, ensure_ascii=False, indent=2) + "\n"` (linha 898), `resultados.csv`, `TABELA.md`. **Recusar sobrescrever** resultados já existentes (`gravar_resultados` 848-852: "já existem resultados em ...; esta CLI não sobrescreve"). Para análises descritivas reexecutáveis, decidir se aplica (a Fase 7 onda 1 é determinística e pode regerar; se mantiver a recusa, documentar o `--forcar`; a materialização usa `exigir_cache_ausente` + `--forcar`, `materializar.py` 426-438, como alternativa).

**Proveniência nas tabelas** (`gravar_resultados` 882-894): gravar `sha256` do `split_interno.csv` e do `pseudo_pacientes.csv` (use `avaliacao.mapa_pseudo_pacientes.sha256_do_csv`), `commit_git` e `arvore_suja` (`treinamento.proveniencia.commit_git`, `estado_da_arvore`), e `gerado_em`. Isso é o que torna a leitura rastreável no relatório 06.1-17.

**Rótulo "EXPLORATÓRIO"** em todo `TABELA.md`/documento (CONTEXT, Specific Ideas): primeira linha do cabeçalho, como `tabela_markdown` faz com o título (`# Trilha A, tarefa ...`).

---

### `analises/mapas_frequencia.py` (D-96, opções A e D; figura): sem análogo

Nenhum código do repositório gera figura (`registro.py:29` diz só que "as figuras do artigo são geradas depois, com matplotlib, a partir destes arquivos"). Padrão a seguir, por RESEARCH "Armadilhas": mapa de frequência = soma de máscaras por classe (6.313 x 512x512 `uint8` cabem em memória por classe), e **normalizar pelo centro da área válida** antes de somar (centralizar cada máscara pela região válida, não pelo 512 com padding). Declarar na legenda "metade esquerda/direita da imagem" e jamais "hemisfério". Forçar backend `Agg`, `savefig` com `dpi` fixo, e gravar o PNG em `analises/resultados/`. Os dados numéricos do mapa (contagem por pixel) não são commitados (volumoso); gravar só o PNG e a tabela de contagens por categoria.

---

### `testes/test_analises_*.py`: estrutura e marcadores

**Marcadores** (`pyproject.toml` 68-79, `--strict-markers`): só existem `base`, `smoke`, `gpu`. Os testes da Fase 7 são puros (CPU, sintéticos): usar `pytestmark = pytest.mark.smoke` no módulo (como `test_smoke_cpu.py:69`) **ou** sem marcador, que é o caso de `test_mapa_pseudo_pacientes.py` e `test_bootstrap.py` (sem marcador, rodam sempre). Os testes que dependem da base real (`02-dados/splits/v2/` e cache) levam `@pytest.mark.base` e a fixture que pula (`conftest.py::raiz_base`, 89-101). Nenhum marcador novo.

**Cabeçalho de teste** (molde `test_mapa_pseudo_pacientes.py` 1-18):
```python
"""Testes do ... (`avaliacao.mapa_pseudo_pacientes`).

<por que cada recusa existe>. Fixtures sintéticas em `tmp_path`: nunca o split v2 real.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path

import pytest

from avaliacao import mapa_pseudo_pacientes as modulo
```
Funções `test_<comportamento_em_português>`, `pytest.raises(ValueError, match=...)`, `parametrize` para variações.

**Teste unitário que falha se o módulo de análise lê linhas `teste` (D-97): dois ramos a copiar.**

1) Guarda AST de imports, molde de `test_dados.py` 107-124:
```python
def test_nenhum_modulo_de_treinamento_importa_avaliacao():
    modulos = sorted(PASTA_TREINAMENTO.glob("*.py"))
    assert modulos, f"nenhum modulo em {PASTA_TREINAMENTO}"
    for modulo in modulos:
        arvore = ast.parse(modulo.read_text(encoding="utf-8"), filename=str(modulo))
        for no in ast.walk(arvore):
            if isinstance(no, ast.Import):
                nomes = [alias.name for alias in no.names]
            elif isinstance(no, ast.ImportFrom):
                nomes = [no.module or ""]
            else:
                continue
            for nome in nomes:
                assert not nome.split(".")[0] == "avaliacao", ...
```
Adaptar: percorrer `analises/*.py` da **onda 1** e afirmar que nenhum importa `avaliacao.dados_avaliacao` nem usa o literal `"teste"` como argumento de `ler_registros`/`ler_pseudo_pacientes` (varrer `ast.Constant` com valor `"teste"`/`"externo"` fora de listas de recusa). Como a onda 2 vai ler o teste, separar os módulos: o guarda cobre só os da onda 1 (ex.: `posicao_lesao.py`, `perfil_isquemia.py`, `leitura_treino_validacao.py`, `executar_analises.py`), e `desempenho_por_estrato.py` fica fora dele, em pacote/arquivo separado e nomeado, como `avaliacao/` está separada de `treinamento/`.

2) Comportamental com CSV sintético contendo uma linha `teste`, molde `test_mapa_pseudo_pacientes.py::BASE` (42-48) e `test_dados.py` 60-62:
```python
def test_carregar_split_recusa_teste(tmp_path):
    caminho = _csv_de_split(tmp_path)
    with pytest.raises(ValueError, match="'teste'"):
        carregar_split(caminho, "teste")
```
Escrever um split sintético com linhas `treino`, `validacao` **e `teste`** (e uma `externo`), rodar a análise, e afirmar que nenhum `id` da linha `teste` aparece na saída (contagem exata por classe).

**Fixture de máscaras e cache:** reusar `conftest.py::cache_sintetico` (249-295; 64x64, retângulos "feios" conhecidos, split_interno sintético) e `cache_sintetico_classificacao` (398-421; 2 de cada classe por split). Posição esperada por construção: os retângulos de `especificacao` (ex.: `(13, 30, 21, 44)` = linhas 13-30, colunas 21-44) dão a resposta certa conhecida; o `esperado` é calculado, nunca literal. Para o caso de padding (centro da área válida) construir máscara 512x512 com `linhas_validas/colunas_validas < 512` (molde `cache_sintetico_com_gemeos`, 500-700, que grava 512x512). Cobrir: máscara na metade esquerda, direita, cruzando a linha média (bilateral), contida na faixa de 20% (central), caso limite exato na borda da faixa, imagem não quadrada com pad assimétrico (`falta` ímpar).

**Teste do IC (`test_analises_ic.py`), molde de `test_bootstrap.py`:** casos analíticos conferidos por fora com o mesmo gerador (`np.random.default_rng(semente)`), `test_ic_de_metrica_coincide_com_ic_percentil` (190), `test_unidade_de_reamostragem_do_grupo_e_o_ic_principal_nao_mudou` (429). Cobrir D-100: (a) `estratificar_por` constante por grupo funciona; (b) `estratificar_por` variando dentro do grupo (posição por imagem) levanta `ValueError` com `"constante dentro"`; (c) a forma escolhida sem estratificação por estrato reproduz o número esperado e é determinística pela semente 42; (d) `n` e `n_grupos` aparecem na célula.

**Reprodutibilidade:** semente 42 via `SEMENTE_PADRAO` de `avaliacao.bootstrap`; gerador próprio por chamada (docstring de bootstrap 41-44), nunca o estado global.

---

## Padrões compartilhados

### Leitura segura do split (todas as análises da onda 1)
**Fonte:** `treinamento/dados.py` 104-112 (`carregar_split`, só `treino`/`validacao`) + `avaliacao/mapa_pseudo_pacientes.py` 45-117 (`ler_pseudo_pacientes`, fail-closed).
**Aplicar a:** `posicao_lesao` (via orquestrador), `perfil_isquemia`, `executar_analises`, mapas.

### IC por pseudo-paciente, IC por imagem como sensibilidade
**Fonte:** `avaliacao/avaliar_classificacao.py` 434-462 (`_ic`) e 465-475 (`_celula`, com `n_grupos` só no IC por grupo); `avaliacao/bootstrap.py` 461-539 (`ic_de_metrica`), 146-153 e 170-198 (recusas).
**Aplicar a:** `desempenho_por_estrato`, e a qualquer proporção/média com IC no perfil.

### Tabela `resultados.json` + `resultados.csv` + `TABELA.md`
**Fonte:** `avaliacao/avaliar_classificacao.py` 198-200 (nomes), 701-739 (`linhas_csv`), 747-767 (`_gravar_*` atômicos), 829-903 (`gravar_resultados`). Os `resultados.csv` v1 têm cabeçalho `modelo,tipo,metrica,populacao,estimativa,ic_inferior,ic_superior,n,n_avaliado,n_excluido,n_reamostragens,n_descartes,semente` (Trilha B, `avaliacao/resultados/resultados.csv`) e `tarefa,split,linha,metrica,valor,inferior,superior,n_descartes[,unidade,n_grupos]` (Trilha A). Reusar o da Trilha A, que já traz `unidade`/`n_grupos`, acrescentando `estrato` e `n`.
**Aplicar a:** saídas versionadas de posição e isquemia.

### Raiz de saída e cache
**Fonte:** `treinamento/configuracao.py::resolver_raiz_saida` (796-818, sem default, recusa pasta sincronizada), `preprocessamento/materializar.py::raiz_do_cache` (421-423). Config: `04-experimentos/configuracoes/unet-base-v2.yaml` fornece `saida.raiz` e `preprocessamento.versao_cache`/`caminho_split_interno` do v2.
**Aplicar a:** CLI da onda 1 (para achar `mascara/<grupo>/<id>.npy`).

### Estilo de código e idioma
**Fonte:** CLAUDE.md do projeto e `avaliacao/bootstrap.py`: português; `from __future__ import annotations`; type hints; docstrings que citam seção do protocolo e decisão D-xx; aspas duplas; 4 espaços; stdlib -> terceiros -> locais com linha em branco; erros `ValueError` com o valor recebido; comentários só para restrições que o código não mostra. Nomes: `snake_case` em português, constantes `UPPER_SNAKE_CASE`.

### Fase só CPU
**Fonte:** CONTEXT Specific Ideas. Nada de `.cuda()`/`torch.cuda.*`; se carregar checkpoint, `map_location="cpu"` e `torch.set_grad_enabled(False)`. A onda 1 não precisa de torch; preferir não importá-lo (o módulo `mapa_pseudo_pacientes` é só-stdlib de propósito, ver sua docstring, por causa de `CUBLAS_WORKSPACE_CONFIG`; **não** importar `avaliacao.avaliar` do módulo da Fase 7, pois ele importa `treinamento.inferencia`, que fixa `CUBLAS_WORKSPACE_CONFIG` ao ser importada).

## Sem análogo

| Arquivo | Papel | Fluxo | Motivo |
|---|---|---|---|
| `analises/mapas_frequencia.py` (figura) | utilitário | transformação -> PNG | Nenhum código do repositório importa matplotlib (está pinado em `uv.lock`/`pyproject.toml`, v3.11.2); usar o RESEARCH e `Agg` |
| `analises/DEFINICAO-POSICAO.md` | documento de pré-registro | n/a | Não há documento análogo de pré-registro de análise; a ordem de commits (definição antes dos resultados) é o requisito, não o formato |

## Metadados

**Escopo de busca de análogos:** `04-experimentos/{avaliacao,treinamento,preprocessamento,testes,configuracoes}`, `pyproject.toml`, `uv.lock`, `02-dados/splits/v2/` (só cabeçalho e uma linha `treino`).
**Arquivos lidos integralmente ou por trecho:** `bootstrap.py`, `mapa_pseudo_pacientes.py`, `dados.py`, `dados_avaliacao.py`, `geometria.py` (trecho), `materializar.py` (trechos), `avaliar_classificacao.py` (trechos 434-903, 1054-1122), `avaliar.py` (trechos), `conftest.py`, `test_mapa_pseudo_pacientes.py`, `test_dados.py` (trecho), `test_bootstrap.py` (cabeçalho e índice de testes), `registro_leituras.py` e `mascaras.py` (índices/trechos).
**Não lido por restrição:** teste v2, predições, saídas de `tcc-runs` de teste, conteúdo de `resultados*.csv/json` de teste (só cabeçalhos).
**Data de extração:** 2026-12-07
