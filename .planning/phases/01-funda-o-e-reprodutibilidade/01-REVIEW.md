---
phase: 01-funda-o-e-reprodutibilidade
reviewed: 2026-11-11T00:00:00Z
depth: standard
files_reviewed: 19
files_reviewed_list:
  - 04-experimentos/treinamento/sementes.py
  - 04-experimentos/treinamento/configuracao.py
  - 04-experimentos/treinamento/proveniencia.py
  - 04-experimentos/treinamento/registro.py
  - 04-experimentos/treinamento/execucao.py
  - 04-experimentos/treinamento/__init__.py
  - 04-experimentos/configuracoes/unet-base.yaml
  - 04-experimentos/integridade/gerar_manifesto.py
  - 04-experimentos/integridade/verificar_integridade.py
  - 01-ambiente/verificar_indice_lock.py
  - 04-experimentos/testes/conftest.py
  - 04-experimentos/testes/test_sementes.py
  - 04-experimentos/testes/test_configuracao.py
  - 04-experimentos/testes/test_proveniencia.py
  - 04-experimentos/testes/test_registro.py
  - 04-experimentos/testes/test_integridade.py
  - 04-experimentos/testes/test_perdas.py
  - pyproject.toml
  - .gitignore
findings:
  critical: 4
  warning: 11
  info: 6
  total: 21
status: issues_found
---

# Phase 1: Relatório de Revisão de Código

**Revisado:** 2026-11-11
**Profundidade:** standard
**Arquivos revisados:** 19
**Status:** issues_found

## Summary

A fundação de reprodutibilidade é sólida em desenho: semente com fonte única, ausência estrutural de `split_teste`, `safe_load`, recusa de raiz de saída sem default, detecção de árvore suja por `--porcelain` (e não `--dirty`), e testes que são provas de comportamento em vez de grep de texto. O vazamento do conjunto de teste foi procurado ativamente e **não foi encontrado**: não há caminho de código que leia o split de teste, e `aplicar_overrides` prova que a chave não pode nascer por `--set`.

Os defeitos concentram-se exatamente onde o contexto diz que mais dói: **a proveniência gravada pode ser falsa ou irreprodutível sem que nada quebre**. Quatro achados são críticos: (1) o ponto de entrada da CLI não informa o repositório e lê o git do diretório corrente, podendo registrar o commit de outro repositório — ou falhar — sem relação com o código executado; (2) o artefato "citável" `configuracao_efetiva.yaml` **não é recarregável** pelo próprio loader, então o YAML que o artigo cita não pode re-executar o experimento; (3) duas execuções no mesmo segundo compartilham o diretório e truncam silenciosamente o CSV de métricas e a proveniência da primeira; (4) `criar_execucao` grava `semente_aplicada` sem que nada garanta que a semente foi aplicada, o que torna um campo de proveniência uma afirmação não verificada.

## Narrative Findings (AI reviewer)

## Critical Issues

### CR-01: A CLI coleta proveniência git do diretório corrente, não do repositório do projeto

**File:** `04-experimentos/treinamento/execucao.py:85-87` (com `04-experimentos/treinamento/registro.py:128-142`)
**Issue:** `principal()` chama `criar_execucao(config, exigir_arvore_limpa=...)` sem passar `repositorio`. O parâmetro cai em `None`, e `_git` roda com `cwd=None`, isto é, **no diretório corrente do processo**. O script é executável por caminho absoluto (`uv run python 04-experimentos/treinamento/execucao.py`), então quem o invocar de fora de `c:\tcc` registra:
- o commit e o estado de árvore de **outro** repositório git, se o cwd estiver em um (ex.: outro projeto, ou `C:\tcc` com submódulo/worktree distinto), ou
- um `RuntimeError` de `rev-parse` fora de repositório, abortando a execução.

O primeiro caso é o grave: `proveniencia_git.json` fica com um commit plausível e **errado**, e `--exigir-arvore-limpa` passa a validar a limpeza da árvore errada — a garantia da Phase 5 de que "nenhum número do artigo vem de código não commitado" deixa de valer, silenciosamente. Toda a docstring de `proveniencia.py` justifica o parâmetro `repositorio` para os testes, mas o único consumidor de produção é o que não o usa.
**Fix:** derivar o repositório da localização do próprio módulo, que é invariante ao cwd:
```python
# execucao.py
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
...
execucao = criar_execucao(
    config,
    exigir_arvore_limpa=opcoes.exigir_arvore_limpa,
    repositorio=RAIZ_REPOSITORIO,
)
```
Complementarmente, em `proveniencia.commit_git`, registrar também `_git("rev-parse", "--show-toplevel")` no dicionário, para que o artefato prove **de qual árvore** o commit veio.

### CR-02: `configuracao_efetiva.yaml` não é recarregável pelo próprio loader

**File:** `04-experimentos/treinamento/registro.py:158-165`
**Issue:** `criar_execucao` acrescenta `semente_aplicada` e `semente_padrao_do_protocolo` ao dicionário antes de gravar. `_construir` (configuracao.py:294-299) rejeita chaves desconhecidas, então o artefato gravado falha ao ser lido de volta. Verificado empiricamente:
```
ROUNDTRIP FALHA: configuração tem chaves desconhecidas
['semente_aplicada', 'semente_padrao_do_protocolo']
```
A docstring do módulo e o YAML de referência afirmam que esta cópia é "a resposta literal ao item 25 do CLAIM 2024" e o elo de rastreabilidade do número até a configuração que o produziu. Como está, reproduzir uma execução a partir do artefato exige editar o arquivo à mão — exatamente a etapa manual silenciosa que a D-13 existe para eliminar, e que ninguém vai lembrar em 2027/1.
**Fix:** manter o artefato (a) como configuração **pura e recarregável** e mover os metadados para fora do schema, em bloco separado ou em arquivo irmão:
```python
efetiva = configuracao_como_dicionario(config)   # nada é acrescentado aqui
_gravar_texto(
    diretorio / ARQUIVO_CONFIGURACAO_EFETIVA,
    yaml.safe_dump(efetiva, allow_unicode=True, sort_keys=False),
)
# metadados de semente vão para a proveniência, não para o schema citável
git["semente_aplicada"] = config.semente
git["semente_padrao_do_protocolo"] = SEMENTE_PROTOCOLO
```
E acrescentar um teste que feche o ciclo, que é o que faltou:
```python
def test_configuracao_efetiva_e_recarregavel(config_em, repositorio_git):
    execucao = criar_execucao(config_em(), repositorio=repositorio_git)
    recarregada = carregar_configuracao(execucao.diretorio / "configuracao_efetiva.yaml")
    assert recarregada == config_em()
```

### CR-03: Colisão de carimbo de tempo sobrescreve artefatos e trunca o CSV de métricas

**File:** `04-experimentos/treinamento/registro.py:84, 136-140, 183`
**Issue:** `FORMATO_CARIMBO = "%Y%m%d-%H%M%S"` tem resolução de **um segundo** e `diretorio.mkdir(parents=True, exist_ok=True)` aceita um diretório preexistente sem reclamar. Duas execuções do mesmo `nome_experimento` iniciadas no mesmo segundo (trivial em smoke tests, scripts de varredura e, em geral, em qualquer laço que dispare execuções) compartilham o diretório. A segunda:
- sobrescreve `configuracao_efetiva.yaml`, `proveniencia_git.json` e `ambiente.json` (`_gravar_texto` abre em `"w"`), e
- **trunca `metricas.csv`** (`_inicializar_metricas` abre em `"w"`), apagando as métricas por época já gravadas pela primeira, enquanto `metricas.jsonl` é mantido em modo append e passa a conter as duas execuções misturadas sem distinção.

O resultado é perda silenciosa de dados de resultado e um par CSV/JSONL mutuamente inconsistente — e nada no código avisa. Nenhum teste cobre a reentrância do diretório.
**Fix:** tornar a criação do diretório exclusiva, de modo que a colisão seja erro ou sufixo novo, nunca sobrescrita:
```python
diretorio = resolver_diretorio_execucao(raiz, f"{config.nome_experimento}-{carimbo}")
try:
    diretorio.mkdir(parents=True, exist_ok=False)
except FileExistsError as erro:
    raise RuntimeError(
        f"diretório de execução já existe; recebido {diretorio}. "
        "Duas execuções no mesmo segundo sobrescreveriam os artefatos da D-13."
    ) from erro
```
(Alternativa aceitável: acrescentar ao carimbo um sufixo de desambiguação — `%f` ou contador — mas a falha explícita é mais fiel ao estilo "erro em vez de default silencioso" adotado no resto do módulo.)

### CR-04: `semente_aplicada` é gravada sem que nada garanta que a semente foi aplicada

**File:** `04-experimentos/treinamento/registro.py:159-161` (e `04-experimentos/treinamento/proveniencia.py:166-169`)
**Issue:** `criar_execucao` grava `semente_aplicada: 42` lendo apenas `config.semente`. A aplicação de fato acontece em outro lugar (`execucao.py:84`, `fixar_sementes`), e `criar_execucao` não verifica nada. Qualquer chamador que use `criar_execucao` sem chamar `fixar_sementes` — a Phase 3, um notebook, um script de avaliação — produz um artefato de proveniência que **afirma** uma semente que nunca foi aplicada a nenhum gerador. Sendo o campo de proveniência que o artigo cita, é uma afirmação falsa gravada por construção.

O mesmo defeito atinge `ambiente_execucao`, que registra `cudnn_benchmark` e `determinismo_estrito` lendo os flags no instante da coleta: chamada antes de `fixar_sementes`, grava os defaults do PyTorch em vez do estado real do treino — e de novo, plausível e errado.
**Fix:** ler o estado efetivo dos RNGs em vez de confiar na configuração, e tornar a ordem obrigatória:
```python
import random
import torch

estado_rng = {
    "semente_declarada": config.semente,
    "semente_padrao_do_protocolo": SEMENTE_PROTOCOLO,
    # Prova de que a semente foi aplicada: torch.initial_seed() reflete o
    # último manual_seed, não o que a configuração diz.
    "torch_initial_seed": torch.initial_seed(),
}
if torch.initial_seed() != config.semente:
    raise RuntimeError(
        "sementes não foram fixadas antes de criar a execução; "
        f"config.semente={config.semente}, torch.initial_seed()={torch.initial_seed()}. "
        "Chame fixar_sementes(config.semente) antes de criar_execucao (D-15)."
    )
```

## Warnings

### WR-01: `resolver_raiz_saida` aplica a heurística do OneDrive ao caminho não resolvido

**File:** `04-experimentos/treinamento/configuracao.py:348-356`
**Issue:** `Path(bruto).expanduser()` não é `.resolve()`. Um caminho **relativo** (`--set saida.raiz=runs`, ou `TCC_RAIZ_SAIDA=.\saidas`) nunca contém a string `onedrive` e passa pela heurística mesmo quando o cwd está dentro da pasta sincronizada — que é o cenário padrão desta máquina. O mesmo vale para junction/symlink do Windows e para caminho curto 8.3 (`C:\Users\ISABEL~1\OneDrive\...`). A docstring assume que o valor "resolvido" é inspecionado; o código inspeciona o valor cru.
**Fix:** resolver antes de testar (e manter o teste antes do `mkdir`):
```python
raiz = Path(bruto).expanduser().resolve()
if MARCADOR_PASTA_SINCRONIZADA in raiz.as_posix().lower():
    raise ValueError(...)
```
`resolve()` em caminho inexistente é válido no Python 3.6+ (`strict=False` é o default), e já normaliza relativo contra o cwd.

### WR-02: `fixar_sementes` aceita semente que `numpy` rejeita

**File:** `04-experimentos/treinamento/sementes.py:68-72`
**Issue:** a validação é só `semente < 0`. `torch.manual_seed` aceita até 2**64-1, mas `np.random.seed` exige `0 <= semente < 2**32`. Verificado: `np.random.seed(2**32+1)` levanta `ValueError: Seed must be between 0 and 2**32 - 1`. Um estudo de sensibilidade com `--set semente=4294967296` falha com erro de biblioteca em vez da mensagem citando o valor que o resto do módulo pratica — e falha **depois** de `random.seed` já ter sido chamado, deixando o processo com RNGs parcialmente semeados.
**Fix:**
```python
LIMITE_SEMENTE = 2**32
if not 0 <= semente < LIMITE_SEMENTE:
    raise ValueError(
        f"semente deve estar em [0, {LIMITE_SEMENTE}); recebido {semente}"
    )
```
A mesma faixa deve ser validada em `ConfiguracaoExperimento.__post_init__` (configuracao.py:173), que hoje também só checa `< 0`.

### WR-03: Cópia profunda por round-trip de YAML pode alterar valores

**File:** `04-experimentos/treinamento/configuracao.py:260`
**Issue:** `efetivo = yaml.safe_load(yaml.safe_dump(dados))` é usado como cópia profunda. O round-trip não é neutro: `safe_dump` falha com qualquer objeto não representável, e tipos como `datetime`, `date` e strings ambíguas (`"on"`, `"1.0e-4"`, `"null"`) podem voltar com tipo diferente do que entrou. Num módulo cuja razão de existir é "a configuração gravada é idêntica à usada", introduzir uma transformação silenciosa de valores é o risco errado a correr por uma cópia.
**Fix:**
```python
import copy
efetivo = copy.deepcopy(dados) if dados else {}
```

### WR-04: `os.access(raiz, os.W_OK)` não detecta diretório não gravável no Windows

**File:** `04-experimentos/treinamento/configuracao.py:359-360`
**Issue:** no Windows, `os.access` com `W_OK` para diretórios retorna `True` praticamente sempre (ignora ACLs), conforme documentado pelo CPython. Como este é o único ambiente de execução declarado, a verificação é efetivamente morta: dá falsa confiança e a falha real aparecerá horas depois, na primeira gravação de checkpoint.
**Fix:** verificar por tentativa de escrita, que é o único teste confiável nesta plataforma:
```python
sonda = raiz / ".tcc-escrita-ok"
try:
    sonda.write_bytes(b"")
    sonda.unlink()
except OSError as erro:
    raise ValueError(f"raiz de saída não é gravável; recebido {raiz}: {erro}") from erro
```

### WR-05: `registrar_metricas_da_epoca` quebra com `StopIteration` se o CSV estiver vazio

**File:** `04-experimentos/treinamento/registro.py:207-208`
**Issue:** `colunas = next(csv.reader(fh))` sem default. Se `metricas.csv` existir com 0 bytes — execução interrompida entre o `mkdir` e `_inicializar_metricas`, ou o diretório reaproveitado de CR-03 — a função levanta `StopIteration` nua. Dentro de um gerador ou de código assíncrono, `StopIteration` tem semântica especial e pode ser engolida, abortando o laço de treino sem mensagem. Não há teste para CSV vazio.
**Fix:**
```python
colunas = next(csv.reader(fh), None)
if not colunas:
    raise RuntimeError(
        f"CSV de métricas está sem cabeçalho; recebido {destino_csv}. "
        "Chame criar_execucao antes de registrar métricas."
    )
```

### WR-06: O aviso de árvore suja vai para stdout e se perde

**File:** `04-experimentos/treinamento/registro.py:156, 185`
**Issue:** `print(aviso)` escreve em stdout, misturado com o log normal da execução. Num treino de 100 épocas com stdout redirecionado para arquivo ou tubulado, o aviso de que **o resultado não é rastreável até um commit** fica soterrado entre milhares de linhas de progresso. O artefato (b) guarda o aviso, mas o operador só descobre depois.
**Fix:** mandar avisos de proveniência para stderr:
```python
print(aviso, file=sys.stderr)
```

### WR-07: Nenhum artefato registra a data/hora da execução

**File:** `04-experimentos/treinamento/registro.py:136, 158-180`
**Issue:** o instante da execução vive apenas no **nome do diretório**, derivado de `datetime.now()` (sem fuso). Renomear a pasta, ou copiá-la sem preservar o nome, apaga a informação; e nenhum dos três JSON/YAML gravados contém um campo de tempo. Para o item 42 do CLAIM, "quando" é tão rastreável quanto "qual commit".
**Fix:** gravar o carimbo em formato ISO com fuso dentro do artefato (b):
```python
from datetime import datetime, timezone
inicio = datetime.now(timezone.utc).astimezone()
git["inicio_execucao"] = inicio.isoformat()
```

### WR-08: `_git` não trata `git` ausente nem timeout com mensagem útil

**File:** `04-experimentos/treinamento/proveniencia.py:71-83`
**Issue:** o módulo trata cuidadosamente `returncode != 0`, mas deixa escapar nus `FileNotFoundError` (git fora do PATH — comum ao rodar sob um launcher que não herda o ambiente do shell) e `subprocess.TimeoutExpired` (os 20 s de `TIMEOUT_GIT_SEGUNDOS`, atingíveis em repositório grande sincronizado pelo OneDrive). Em ambos os casos o treino aborta com um traceback que não diz que o problema é a coleta de proveniência.
**Fix:** envolver a chamada e reerguer com contexto:
```python
try:
    resultado = subprocess.run(...)
except FileNotFoundError as erro:
    raise RuntimeError(
        "git não encontrado no PATH; a proveniência da D-13 não pode ser coletada"
    ) from erro
except subprocess.TimeoutExpired as erro:
    raise RuntimeError(
        f"git {' '.join(argumentos)} excedeu {TIMEOUT_GIT_SEGUNDOS}s"
    ) from erro
```

### WR-09: `distribuicoes_instaladas` quebra ou perde dados com metadados defeituosos

**File:** `04-experimentos/treinamento/proveniencia.py:142-146`
**Issue:** duas falhas. (a) `distribuicao.metadata["Name"]` levanta se `distribuicao.metadata` for `None`, o que acontece com diretórios `.dist-info` truncados — e uma venv de 5 GB reconstruída por `uv` numa máquina Windows com OneDrive é exatamente onde isso aparece; a coleta de proveniência inteira aborta por causa de um pacote irrelevante. (b) nomes duplicados (o mesmo pacote visível em dois caminhos do `sys.path`) são sobrescritos silenciosamente, de modo que o dump "completo" esconde o conflito que mais interessaria registrar.
**Fix:**
```python
for distribuicao in metadata.distributions():
    try:
        nome = (distribuicao.metadata or {}).get("Name")
    except Exception:
        continue
    if not nome:
        continue
    anterior = completo.get(nome)
    if anterior is not None and anterior != distribuicao.version:
        completo[nome] = f"{anterior} / {distribuicao.version} (DUPLICADO)"
    else:
        completo[nome] = distribuicao.version
```

### WR-10: O manifesto de integridade inclui lixo do OneDrive e segue junctions

**File:** `04-experimentos/integridade/gerar_manifesto.py:48`
**Issue:** `raiz.rglob("*")` é deliberadamente cego à taxonomia, mas também é cego ao ambiente: num diretório sincronizado pelo OneDrive no Windows ele captura `desktop.ini` e `Thumbs.db` (que o próprio `.gitignore` do projeto reconhece como lixo de sistema, linhas 48-49). Esses arquivos mudam por conta do sistema, não da base, e passam a produzir divergências `sobrando`/`divergente` espúrias em `verificar_integridade` — ruído que, depois da terceira vez, treina o operador a ignorar o verificador antes de uma rodada de resultados. Além disso, `rglob` segue junctions/symlinks de diretório no Windows, o que pode duplicar arquivos no manifesto ou recursar indefinidamente.
**Fix:** excluir o lixo de sistema explicitamente e documentar a exclusão, mantendo o determinismo:
```python
ARQUIVOS_DE_SISTEMA = frozenset({"desktop.ini", "thumbs.db", ".ds_store"})

arquivos = [
    caminho
    for caminho in raiz.rglob("*")
    if caminho.is_file() and caminho.name.lower() not in ARQUIVOS_DE_SISTEMA
]
```

### WR-11: `pyproject.toml` e `CLAUDE.md` discordam da versão do Python, e um teste fixa a versão

**File:** `pyproject.toml:5` e `04-experimentos/testes/test_proveniencia.py:65`
**Issue:** `requires-python = "==3.12.*"` contradiz o `CLAUDE.md` do projeto, que declara "Python 3.14 — todos os scripts". Para um projeto cuja entrega é um ambiente declarado (CLAIM 2024, item 23), a documentação do stack apontar uma versão major diferente do pin executável é precisamente o tipo de divergência que invalida a seção de reprodutibilidade do artigo. Agravante: `test_ambiente_execucao_funciona_sem_gpu` asserta `ambiente["python"].startswith("3.12")`, acoplando a suíte à versão e transformando qualquer atualização futura em falha de teste que não indica defeito.
**Fix:** corrigir a seção "Languages/Runtime" do `CLAUDE.md` para 3.12 (o pin é a fonte de verdade) e afrouxar a asserção para o que o teste realmente quer provar — que a coleta funciona e reporta algo plausível:
```python
assert re.fullmatch(r"3\.\d+\.\d+", ambiente["python"]), ambiente["python"]
```

## Info

### IN-01: `extrasaction="ignore"` é inoperante

**File:** `04-experimentos/treinamento/registro.py:212-215`
**Issue:** o `DictWriter` recebe `extrasaction="ignore"`, mas a linha escrita é reconstruída com `{chave: metricas.get(chave) for chave in colunas}` — nunca há chave extra para ignorar. O parâmetro sugere ao leitor uma proteção que não está em uso.
**Fix:** remover `extrasaction="ignore"`; a filtragem explícita já documenta a intenção.

### IN-02: `ler_metricas` não valida a existência do CSV

**File:** `04-experimentos/treinamento/registro.py:229-232`
**Issue:** diferente de `registrar_metricas_da_epoca`, que checa `is_file()` e levanta mensagem explicativa, a leitura deixa escapar `FileNotFoundError` nu — inconsistente com o padrão de erro do módulo.
**Fix:** reaproveitar a mesma guarda de `is_file()` com `RuntimeError` citando o caminho.

### IN-03: `gerar_manifesto` não cria o diretório do destino

**File:** `04-experimentos/integridade/gerar_manifesto.py:58`
**Issue:** `destino.open("w")` com um pai inexistente resulta em `FileNotFoundError` apontando para o CSV, não para a pasta que falta — enquanto `listar_arquivos` valida a raiz com mensagem clara duas linhas antes.
**Fix:** `destino.parent.mkdir(parents=True, exist_ok=True)` antes de abrir.

### IN-04: Caminho duplicado no manifesto é absorvido em silêncio

**File:** `04-experimentos/integridade/verificar_integridade.py:59`
**Issue:** `registros[caminho] = (...)` sobrescreve sem avisar. Um manifesto com a mesma linha duas vezes (merge mal resolvido, concatenação manual) é lido como válido, e a verificação compara contra a última ocorrência.
**Fix:** `if caminho in registros: raise ValueError(f"caminho duplicado no manifesto; recebido {caminho}")`.

### IN-05: `int(tamanho)` sem conversão de erro na leitura do manifesto

**File:** `04-experimentos/integridade/verificar_integridade.py:59`
**Issue:** uma coluna `bytes` corrompida produz `ValueError: invalid literal for int()`, sem citar o arquivo nem a linha — contraste com as duas validações explicativas imediatamente acima.
**Fix:** envolver em `try/except ValueError` e reerguer citando `caminho` e o valor recebido.

### IN-06: `verificar_indice_lock.py` resolve `uv.lock` contra o diretório corrente

**File:** `01-ambiente/verificar_indice_lock.py:86-91`
**Issue:** o default `"uv.lock"` é relativo ao cwd. Rodado de outro diretório, o script falha com "lock não é um arquivo" ou — pior — inspeciona o lock de outro projeto e reporta `OK`. O mesmo padrão de robustez pedido em CR-01 se aplica aqui.
**Fix:** `default=Path(__file__).resolve().parents[1] / "uv.lock"`.

---

_Reviewed: 2026-11-11_
_Reviewer: Claude (gsd-code-reviewer)_
_Depth: standard_
