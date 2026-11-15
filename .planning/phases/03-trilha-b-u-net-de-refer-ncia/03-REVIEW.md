---
phase: 03-trilha-b-u-net-de-refer-ncia
reviewed: 2026-11-13T00:00:00Z
depth: standard
files_reviewed: 20
files_reviewed_list:
  - 04-experimentos/configuracoes/unet-base.yaml
  - 04-experimentos/testes/conftest.py
  - 04-experimentos/testes/test_configuracao.py
  - 04-experimentos/testes/test_conjunto_dados.py
  - 04-experimentos/testes/test_fixtures_wave0.py
  - 04-experimentos/testes/test_inferencia.py
  - 04-experimentos/testes/test_laco.py
  - 04-experimentos/testes/test_metricas.py
  - 04-experimentos/testes/test_modelo.py
  - 04-experimentos/testes/test_registro.py
  - 04-experimentos/testes/test_smoke_cpu.py
  - 04-experimentos/treinamento/configuracao.py
  - 04-experimentos/treinamento/conjunto_dados.py
  - 04-experimentos/treinamento/execucao.py
  - 04-experimentos/treinamento/inferencia.py
  - 04-experimentos/treinamento/laco.py
  - 04-experimentos/treinamento/metricas.py
  - 04-experimentos/treinamento/modelo.py
  - 04-experimentos/treinamento/registro.py
  - pyproject.toml
findings:
  critical: 2
  warning: 9
  info: 4
  total: 15
status: issues_found
---

# Phase 3: Code Review Report

**Reviewed:** 2026-11-13
**Depth:** standard
**Files Reviewed:** 20
**Status:** issues_found

## Summary

O eixo que mais importava nesta revisão — **vazamento do teste congelado** — está
limpo. Nenhum módulo de `treinamento/` alcança o rótulo `teste`: a única porta é
`dados.carregar_split`, que recusa por lista branca, e `inferencia.py` passa por
ela (`inferencia.py:489`). A assimetria da probabilidade (float32 só na
validação) está concentrada em `deve_gravar_probabilidade`, sem caminho
alternativo. O filtro da Trilha B é `classe == "Bleeding"` via constante nomeada
(`conjunto_dados.py:66,200`), com fixture que planta uma `Ischemia` com
`alvo_trilha_b=true` para provar a armadilha. A arquitetura da U-Net fecha
(5 pools, `divisor_do_lado=32`, concatenações alinhadas). Dice sem epsilon, com
`vazio_vazio` declarado, Dice médio por imagem separado do agregado,
desempate por valor e não por posição: a camada de métricas é sólida. Não há
acumulação de tensor em GPU entre épocas nem vazamento óbvio de VRAM.

O que **não** está sólido é o comportamento do laço quando o treino dá errado.
A docstring de `laco.py` promete falha fechada ("um `nan` capturado e seguido em
frente produziria número de artigo vindo de um treino que não aconteceu"), mas
não há nenhuma verificação de finitude: um treino que diverge atravessa as 100
épocas, grava `melhor.pth`, calibra um limiar e produz um pacote de inferência
indistinguível de um treino bem-sucedido. Somado à parada antecipada que **nunca
dispara** sobre um histórico exatamente constante (WR-01), o cenário "Dice 0,0
em toda época, 100 épocas gastas, artefatos completos, nenhum erro" é alcançável
hoje. E o único artefato da fase — `melhor.pth` — é reescrito in-place a cada
época sem escrita atômica.

## Critical Issues

### CR-01: Treino divergente (NaN/inf) completa e produz artefatos publicáveis

**File:** `04-experimentos/treinamento/laco.py:411-437`, `455-456`, `499-512`
**Issue:** Nenhum ponto do laço verifica a finitude da perda ou do Dice. Com AMP,
o `GradScaler` pula passos com inf/nan e a contagem vai para o JSONL
(`passos_pulados`), mas nada age sobre ela; sem AMP (`usar_amp=false`, o caminho
do smoke e de qualquer rodada em CPU) nem essa contagem existe — o `nan` entra
nos pesos e fica.

Falha concreta, passo a passo: a taxa de aprendizado é elevada por `--set` ou a
perda explode numa época qualquer → os pesos viram `nan` → `softmax(nan)` é
`nan` → `prob >= limiar` é `False` em todo pixel → `dice_medio_por_imagem`
devolve **0.0**, não `nan`, porque as preditas ficam vazias e as referências
não. O histórico vira `[0.0, 0.0, ...]`, a parada antecipada não dispara
(ver WR-01), `melhor.pth` foi gravado na época 1 (`0.0 > -inf`), a calibração
acha a curva toda em zero e devolve o limiar 0,95 (desempate), a inferência
aceita esse checkpoint e grava máscaras vazias `uint8` perfeitamente válidas. A
`perda_treino` no CSV é `nan`, mas é a única pista, e nenhum código a lê.
**Fix:**
```python
# dentro do laço de lotes, logo após o backward:
if not torch.isfinite(perda):
    raise RuntimeError(
        f"perda não-finita na época {epoca}, lote {n_lotes + 1}: {float(perda)}. "
        "Falha fechada (D-18): seguir em frente produziria número de artigo "
        "vindo de um treino que não aconteceu."
    )
# e após a validação:
if not np.isfinite(linha["perda_treino"]) or not np.isfinite(dice):
    raise RuntimeError(f"métricas não-finitas na época {epoca}: {linha}")
```

### CR-02: `melhor.pth` reescrito in-place a cada época, sem escrita atômica

**File:** `04-experimentos/treinamento/laco.py:176` (`torch.save(conteudo, destino)`), chamado em `502-512`, `515-532`, `647-657`
**Issue:** `torch.save` escreve direto sobre o caminho final. `melhor.pth` (~80 MB)
e `ultimo.pth` (~240 MB, com estado do Adam) são regravados em **toda** época de
uma rodada de 100 épocas numa máquina de mesa. Qualquer interrupção durante a
escrita — Ctrl-C, queda de energia, disco cheio, antivírus do Windows segurando
o handle — deixa o arquivo truncado, e não há cópia anterior: o melhor
checkpoint da rodada inteira, que é o artefato central da fase e a entrada da
Phase 5, é perdido. O mesmo vale para a regravação final em `calibrar_e_gravar`
(`laco.py:647`): se ela falhar no meio, destrói o `melhor.pth` válido que já
existia, e a mensagem resultante na Phase 5 será sobre um `.pth` corrompido, não
sobre a causa.
**Fix:**
```python
def salvar_checkpoint(destino: Path, ...) -> None:
    ...
    temporario = destino.with_suffix(destino.suffix + ".tmp")
    torch.save(conteudo, temporario)
    temporario.replace(destino)  # os.replace é atômico no mesmo volume, inclusive no Windows
```

## Warnings

### WR-01: `deve_parar` nunca dispara sobre um histórico exatamente constante

**File:** `04-experimentos/treinamento/laco.py:119-135`
**Issue:** A docstring afirma "O empate conta como 'sem ganho'", mas a
implementação usa a **última** posição do máximo (`max(indice for ...)`), o que
faz todo empate **reiniciar** a contagem — o oposto do que está escrito e do que
a D-40 descreve no artigo ("15 épocas sem ganho de Dice"). Verificado:
`historico = [0.0] * 50` com `paciencia=15` devolve `False`; idem para um platô
de valores idênticos de qualquer tamanho. Isso também diverge da seleção de
checkpoint, que usa `dice > melhor_dice` (estrito) e portanto fixa a **primeira**
ocorrência do máximo: `melhor_epoca` reportado e a época de referência da parada
são posições diferentes do mesmo histórico.

Falha concreta: um modelo que prediz vazio nas primeiras épocas (Dice 0,0
repetido) ou que estabiliza num platô numericamente idêntico roda as 100 épocas
inteiras, e o artigo descreve um critério de parada que o código não
implementa. Nenhum teste cobre o caso: `test_parada_antecipada_dispara_apos_paciencia`
só usa histórico estritamente decrescente após o pico.
**Fix:** usar a primeira ocorrência do máximo, alinhando com `dice > melhor_dice`:
```python
ultima_melhora = historico_dice.index(melhor)   # primeira ocorrência = empate não é progresso
```
E acrescentar um teste `deve_parar([0.0] * (paciencia + 1), paciencia) is True`.

### WR-02: positivas/negativas da validação separadas por `alvo.any()`, não pela classe

**File:** `04-experimentos/treinamento/laco.py:218-222` e `589-593`
**Issue:** `_conjuntos` monta o subconjunto de validação por classe
(`indices_por_classe`, D-35), mas `avaliar` e `_probabilidades` reclassificam
cada imagem pela máscara: `if alvo.any()`. Uma imagem `Bleeding` cuja máscara em
cache esteja vazia — anotação perdida, lesão eliminada pelo recorte/resize, bug
de uma versão futura do pré-processamento — migra em silêncio para o balde das
negativas. O efeito é **inflar** o Dice (sai do denominador exatamente a imagem
em que o modelo não acharia nada) e poluir a taxa de FP. Nada erra, nada muda de
shape; o sintoma é um número melhor do que o verdadeiro.
**Fix:** receber os rótulos de classe junto dos lotes (ou passar a lista de
índices positivos já conhecida) e **falhar fechado** quando os dois critérios
discordarem:
```python
n_por_classe = len(positivas_val)
if len(preditas_positivas) != n_por_classe:
    raise ValueError(
        f"{n_por_classe} imagens Bleeding na validação, mas "
        f"{len(preditas_positivas)} têm máscara não-vazia; uma positiva com "
        "referência vazia sairia do Dice e inflaria a métrica (D-35/D-38)"
    )
```

### WR-03: calibração aceita curva degenerada sem nenhum aviso

**File:** `04-experimentos/treinamento/metricas.py:261-270`; chamada em `laco.py:636-638`
**Issue:** Quando todos os 91 pontos da curva têm o mesmo Dice — tipicamente
`0.0`, o caso de um modelo que não prediz nada (ver CR-01) — `max` + desempate
pelo maior limiar devolve `0.95` e o `ResultadoCalibracao` fica
indistinguível de uma calibração legítima. Esse limiar é gravado dentro de
`melhor.pth`, aceito pela inferência e levado à Phase 5. O artigo citaria um
"limiar calibrado de 0,95" que na verdade é o artefato do desempate sobre uma
curva plana.
**Fix:** em `calibrar_e_gravar` (ou no fim de `calibrar_limiar`), recusar o
caso degenerado:
```python
if melhor <= 0.0 or len(set(dice_medio)) == 1:
    raise RuntimeError(
        "curva de calibração degenerada: Dice "
        f"{melhor} constante nos {len(grade_ordenada)} limiares. O limiar "
        "escolhido seria apenas a regra de desempate, não uma calibração."
    )
```

### WR-04: `modelo.arquitetura` é declarado no YAML, gravado na proveniência e nunca verificado

**File:** `04-experimentos/treinamento/configuracao.py:148`; `laco.py:334-339`
**Issue:** `treinar` instancia `UNet` incondicionalmente. `--set modelo.arquitetura=vnet`
passa a validação, é gravado em `configuracao_efetiva.yaml` e dentro do bloco
`configuracao` do checkpoint, e uma U-Net treina do mesmo jeito — proveniência
falsa a custo zero. O módulo já tem o idioma certo para isso em
`OTIMIZADOR_IMPLEMENTADO` / `AGENDADOR_IMPLEMENTADO` (`laco.py:103-104,310-319`);
a arquitetura ficou de fora.
**Fix:**
```python
ARQUITETURA_IMPLEMENTADA = "unet"
...
if config.modelo.arquitetura != ARQUITETURA_IMPLEMENTADA:
    raise ValueError(
        f"arquitetura {config.modelo.arquitetura!r} não implementada; este "
        f"módulo só implementa {ARQUITETURA_IMPLEMENTADA!r}"
    )
```

### WR-05: override em chave "declarativa" é registrado como se tivesse efeito

**File:** `04-experimentos/treinamento/laco.py:636-638`; `testes/test_configuracao.py:203-217`
**Issue:** `calibrar_limiar` é chamada sem `grade=`, logo usa sempre
`GRADE_LIMIARES_PADRAO`. O teste de espelho protege apenas o **YAML de
referência** (`carregar_configuracao(YAML_REFERENCIA)`), não a configuração
efetiva da execução. Resultado: `--set treino.grade_limiares.passo=0.05` é
aceito, gravado em `configuracao_efetiva.yaml` e no checkpoint, e a calibração
varre outra grade — exatamente o descasamento "o artigo cita uma grade e a
calibração varre outra" que o teste dizia impedir. O mesmo padrão vale para
`preprocessamento.limiar_diferenca` / `hu_minimo` / `hu_maximo`.
**Fix:** validar o espelho sobre a configuração **efetiva**, no início de
`treinar`, em vez de (apenas) sobre o arquivo de referência no teste:
```python
grade = config.treino.grade_limiares
if (grade.inicio, grade.fim, grade.passo) != (
    GRADE_LIMIARES_PADRAO[0],
    GRADE_LIMIARES_PADRAO[-1],
    round(GRADE_LIMIARES_PADRAO[1] - GRADE_LIMIARES_PADRAO[0], 2),
):
    raise ValueError("treino.grade_limiares é declarativa; override não tem efeito")
```

### WR-06: caminhos de leitura e de escrita montados com campos do CSV, sem contenção

**File:** `04-experimentos/treinamento/inferencia.py:366-380`; `conjunto_dados.py:277-278`
**Issue:** `destino / f"predicoes/{split}/mascara/{registro.grupo}/{registro.id}.npy"`
e `raiz_cache / registro.caminho_hu` confiam integralmente no conteúdo do CSV.
Um `id` como `../../melhor` ou um `caminho_hu` absoluto escreve/lê fora da raiz
pretendida, e `_gravar_npy` cria os diretórios no caminho. O CSV real é
versionado, mas o caminho dele é parâmetro de linha de comando
(`--set preprocessamento.caminho_split_interno=...`) e o smoke test já o usa
assim. O repositório aplica a guarda certa em dois outros pontos
(`versao_cache`, `configuracao.py:377`; `resolver_diretorio_execucao`,
`configuracao.py:662`) — aqui ela ficou faltando.
**Fix:** resolver e exigir contenção antes de gravar/ler:
```python
alvo = (destino / relativo_mascara).resolve()
if destino.resolve() not in alvo.parents:
    raise ValueError(f"predição escaparia do destino: id={registro.id!r} -> {alvo}")
```

### WR-07: `--forcar` regrava o índice mas não remove as predições antigas

**File:** `04-experimentos/treinamento/inferencia.py:282-293`, `496-521`
**Issue:** `exigir_predicoes_ausentes` olha só para `predicoes.csv`. Com
`--forcar`, os `.npy` da execução anterior que não forem reescritos continuam no
disco. Cenário: inferir `validacao` com um split de 200 imagens, depois apontar
`caminho_split_interno` para um split menor (ou um checkpoint diferente) e
reinferir com `--forcar` — o diretório fica com máscaras de duas rodadas
misturadas, e só o CSV sabe quais são da atual. Qualquer consumidor da Phase 5
que varra o diretório (como o próprio `_exigir_identicos` do teste faz, com
`rglob("*.npy")`) lê a mistura. É o defeito que a docstring de
`exigir_predicoes_ausentes` diz estar evitando.
**Fix:** com `--forcar`, apagar `raiz_split` inteira antes de gravar
(`shutil.rmtree(raiz_split, ignore_errors=True)`), ou gravar sempre num
diretório novo e recusar reescrita.

### WR-08: `predicoes.json` afirma `"determinismo": true` como constante

**File:** `04-experimentos/treinamento/inferencia.py:532`
**Issue:** O valor é literal, não medido. Quando `principal` é chamado
**in-process** (o smoke test faz exatamente isso, `test_smoke_cpu.py:185`), o
`os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ...)` do topo do módulo já roda
depois de o torch ter sido importado por outro módulo de teste, e a variável não
tem efeito sobre o cuBLAS — mas o artefato de proveniência continua afirmando
determinismo. O risco é atenuado (o torch costuma levantar erro no operador
não-determinístico), não eliminado.
**Fix:** registrar o estado observado, não a intenção:
```python
"determinismo": bool(torch.are_deterministic_algorithms_enabled()),
"cublas_workspace_config": os.environ.get(VAR_CUBLAS),
"cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
```

### WR-09: `dice_agregado` fixa 1.0 no caso vazio/vazio enquanto `dice_binario` o declara

**File:** `04-experimentos/treinamento/metricas.py:137-138`
**Issue:** `dice_binario` trata o 0/0 com o parâmetro declarado `vazio_vazio`,
precisamente para que a Phase 5 possa pedir outro valor; `dice_agregado`
embute `1.0`. Se a Phase 5 reportar a métrica por imagem com `vazio_vazio=0.0`
(escolha legítima e defensável), as duas métricas publicadas lado a lado
passarão a usar convenções opostas para o mesmo caso degenerado, sem nada no
artefato denunciando.
**Fix:** `def dice_agregado(preditas, referencias, *, vazio_vazio: float = 1.0)` e
`return float(vazio_vazio)` quando `soma == 0`.

### WR-10: `_bloco_comparavel` quebra com `KeyError` nu em checkpoint sem o bloco

**File:** `04-experimentos/treinamento/inferencia.py:240`
**Issue:** `configuracao[bloco]` em um checkpoint gravado antes de o bloco
`preprocessamento` existir (ou por uma versão futura que o renomeie) levanta
`KeyError: 'preprocessamento'` — justamente a mensagem sobre shapes/chaves que
`carregar_checkpoint` foi escrita para evitar, em um módulo cujo contrato é
"erro ruidoso ensina".
**Fix:**
```python
if bloco not in configuracao:
    raise ValueError(
        f"o checkpoint não grava o bloco {bloco!r}; foi produzido por uma versão "
        "anterior do laço e não pode ser comparado — reinfira a partir de um "
        "checkpoint desta versão."
    )
```

## Info

### IN-01: aviso de colunas fora do cabeçalho impresso em toda época

**File:** `04-experimentos/treinamento/registro.py:303-309`
**Issue:** `laco` sempre envia as diagnósticas (`passos_pulados`, picos de VRAM,
`segundos`, ...) e elas sempre estão fora de `COLUNAS_METRICAS`, então a
mensagem sai 100 vezes por rodada, idêntica. Um aviso que aparece sempre deixa
de ser aviso e afoga as linhas de progresso.
**Fix:** emitir só na primeira época (ou quando o conjunto de desconhecidas
mudar em relação à chamada anterior).

### IN-02: marcador `cache` declarado e nunca usado

**File:** `pyproject.toml` (bloco `markers`)
**Issue:** `cache` foi acrescentado junto de `smoke` e `gpu`, mas nenhum teste o
aplica (`smoke` e `gpu` são usados). Com `--strict-markers` o custo é zero, mas é
configuração morta que sugere uma suíte que não existe.
**Fix:** remover, ou aplicar nos testes que de fato exigem o cache real.

### IN-03: `gpu` depende de `skip` manual dentro de cada teste

**File:** `04-experimentos/testes/test_inferencia.py:543-545`; `test_metricas.py:245`
**Issue:** A descrição do marcador no `pyproject.toml` diz "pulados quando
`torch.cuda.is_available()` é falso", mas não há hook
`pytest_collection_modifyitems` — o pulo é escrito à mão em cada teste. O
próximo teste marcado `gpu` que esquecer as duas linhas falhará numa máquina sem
CUDA, por um motivo que o marcador prometia cobrir.
**Fix:** hook em `conftest.py` que aplica `pytest.mark.skip` a todo item com o
marcador `gpu` quando CUDA está ausente.

### IN-04: `_exigir_identicos` compara valores, não bytes

**File:** `04-experimentos/testes/test_inferencia.py:521-529`
**Issue:** O nome do teste e a docstring do módulo prometem identidade "byte a
byte"; `np.array_equal` compara valores e ignora diferenças de dtype/ordem de
memória no cabeçalho do `.npy`. Para `uint8` e `float32` o resultado é
equivalente na prática, mas a asserção é mais fraca do que a alegação do
critério 3 do ROADMAP.
**Fix:** comparar `Path.read_bytes()` dos dois arquivos, e manter a comparação
numérica apenas como mensagem de diagnóstico quando falhar.

---

_Reviewed: 2026-11-13_
_Reviewer: Claude (gsd-code-reviewer)_
_Depth: standard_
