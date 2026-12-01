---
phase: 05-avalia-o-de-segmenta-o
reviewed: 2026-12-01T00:00:00Z
depth: standard
files_reviewed: 16
files_reviewed_list:
  - 04-experimentos/avaliacao/avaliar.py
  - 04-experimentos/avaliacao/bootstrap.py
  - 04-experimentos/avaliacao/converter_teste_nnunet.py
  - 04-experimentos/avaliacao/distancias.py
  - 04-experimentos/avaliacao/inferir_teste.py
  - 04-experimentos/nnunet_trilha_b/exportar_predicoes.py
  - 04-experimentos/treinamento/dados.py
  - 04-experimentos/treinamento/metricas.py
  - 04-experimentos/testes/conftest.py
  - 04-experimentos/testes/test_avaliar.py
  - 04-experimentos/testes/test_bootstrap.py
  - 04-experimentos/testes/test_converter_teste_nnunet.py
  - 04-experimentos/testes/test_distancias.py
  - 04-experimentos/testes/test_exportar_predicoes_nnunet.py
  - 04-experimentos/testes/test_inferir_teste.py
  - 04-experimentos/testes/test_metricas.py
findings:
  critical: 0
  warning: 8
  info: 4
  total: 12
status: issues_found
---

# Phase 5: Relatório de revisão de código

**Revisado:** 2026-12-01
**Profundidade:** standard (revisão estática; nada que leia o split de teste ou `tcc-runs` foi executado)
**Arquivos revisados:** 16
**Status:** issues_found

## Resumo

Revisão estática do pipeline de avaliação da Trilha B. Foram trabalhados com atenção o pareamento por `(grupo, id)`, as populações, os denominadores, a convenção de HD95/ASSD, a semente e o pareamento do bootstrap, a agregação do Dice e as guardas que falham aberto.

**Nenhum achado muda um número já publicado em `04-experimentos/avaliacao/resultados/resultados.json`.** Os pontos conferidos e considerados corretos:

- Pareamento: o conjunto de chaves `(grupo, id)` é exigido igual nos três lados (a, b e split), com checagem de `classe`. Os índices das populações e dos espaçamentos são todos derivados da mesma lista `registros`, sem desalinhamento.
- Populações: `classe == "Bleeding"`, nunca `alvo_trilha_b`. 162 + 664 + 168 = 994, igual ao `n_imagens` do JSON.
- Dice: o refactor de `metricas.py` para `componentes_do_dice` é numericamente idêntico ao anterior. `2.0*int/soma` virou `(2*int)/soma`, igual em float64. Os testes de "uma conta só" cobrem o par numerador/denominador.
- HD95/ASSD: `distance_transform_edt(~borda)` com `sampling` na ordem (linha, coluna) está correto. Concatenado com percentil 95 linear e média das médias é a convenção do medpy. A borda interna de conectividade 1 com `border_value=0` está correta.
- Bootstrap: um `default_rng(semente)` por chamada e um único sorteio `(B, n)` por réplica. O vetor de índices é compartilhado entre a, b e as razões, tanto no pareado de médias quanto em `_ic_diferenca_de_razoes`. O alinhamento das distâncias pela interseção está correto (JSON: `n_pareado` 158, com 159 e 158 individuais).
- Os 130 testes dos arquivos em escopo passam.

Os achados abaixo são guardas que falham aberto, proveniência afirmada e não observada, e lacunas de teste. O mais relevante é WR-01, a trava de leitura única do teste, mais fraca do que o documentado.

## Warnings

### WR-01: A trava de "leitura única do teste" só olha o índice, que é escrito por último

**Arquivos:** `04-experimentos/avaliacao/inferir_teste.py:179,211-212`, `04-experimentos/avaliacao/converter_teste_nnunet.py:139,182`, `04-experimentos/treinamento/inferencia.py:344-349`

**Problema:** `exigir_predicoes_ausentes` (em `inferir_teste`) e `_exigir_conversao_ausente` (no conversor) testam apenas se `predicoes.csv` / `conversao_teste.csv` existe. Em ambos os caminhos o índice é escrito depois de todo o trabalho. Em `inferir_teste`, `inferir()` grava os `.npy` e só depois vem `escrever_csv` na linha 212. No conversor, as imagens `.nii.gz` são gravadas antes do índice.

Qualquer interrupção (OOM de CUDA, Ctrl-C, energia) no meio da leitura deixa o teste parcialmente lido, sem índice. A reexecução passa pela trava sem aviso e lê o teste de novo. A docstring do módulo promete o contrário: "A segunda execução no mesmo destino é barrada" e "o teste é lido uma vez por modelo". Em `inferir_teste` há ainda um segundo buraco, entre o CSV (linha 212) e o `predicoes.json` (linha 242): uma falha ali deixa o índice sem os metadados.

Isso não altera os números atuais, porque as duas leituras já ocorreram uma vez cada. Mas enfraquece o argumento de congelamento que o artigo vai fazer.

**Correção:** gravar uma sentinela antes de qualquer registro do teste ser lido, e barrar por qualquer conteúdo no diretório, não só pelo índice.
```python
# em inferir_teste, antes de carregar_split_de_avaliacao:
raiz_split.mkdir(parents=True, exist_ok=False)          # falha se o diretório já existe
(raiz_split / "LEITURA_INICIADA").write_text(commit_inferencia, encoding="utf-8")
```
E trocar a checagem por `if raiz_split.exists() and any(raiz_split.iterdir()): raise ...`. Fazer o análogo em `converter_teste` (sentinela criada antes do primeiro `np.load` do teste). Ter de limpar a mão após uma falha é exatamente o ato deliberado que o desenho quer.

### WR-02: A referência carregada do cache nunca é conferida contra `area_px` do split

**Arquivo:** `04-experimentos/avaliacao/avaliar.py:311-320,690-695`

**Problema:** `_exigir_populacoes` garante que as positivas não têm referência vazia e que as negativas não têm lesão usando `registros[i].area_px`, que é metadado do CSV. A máscara de referência é carregada em seguida, nas linhas 690-693, e nunca é comparada com esse valor. Se o cache e o CSV divergirem (cache regenerado, versão errada, máscara de outra imagem), a guarda passa. Para uma positiva com máscara vazia no cache, o HD95 a exclui sem avisar e o Dice sai 0. Para uma negativa com lesão no cache, o "falso positivo" passa a incluir lesão real. A própria predição, ao contrário, é conferida contra o índice (linhas 484-488), então a assimetria é gratuita.

Também não há checagem de que a referência é binária. `_carregar_mascara` aceita qualquer dtype e `_binaria` faz `astype(bool)`. Um cache com 255, ou com rótulo 2, entraria sem aviso.

Não foi possível confirmar sem ler as máscaras do teste (proibido nesta revisão), então não se sabe se algum número publicado é afetado. A conferência é barata e deve ser feita antes de o artigo citar os números.

**Correção:** dentro do laço das referências (linha 691), logo após `_carregar_mascara`:
```python
if not np.isin(referencia, (0, 1)).all():
    raise ValueError(f"{registro.caminho_mascara}: referência não binária")
if int(referencia.sum()) != registro.area_px:
    raise ValueError(
        f"{registro.caminho_mascara}: área da máscara {int(referencia.sum())} "
        f"difere de area_px do split ({registro.area_px})"
    )
```
Aplicar o mesmo em `_carregar_mascara` para as predições (valores em {0,1}).

### WR-03: Classe desconhecida some silenciosamente das três populações

**Arquivo:** `04-experimentos/avaliacao/avaliar.py:300-320,722`

**Problema:** `separar_populacoes` filtra por igualdade de string com `Bleeding`/`Normal`/`Ischemia`. Qualquer outra classe (grafia diferente, `External_Test`, espaço sobrando) não cai em nenhuma população e é descartada em silêncio. `_exigir_populacoes` só confere que cada população não é vazia e não verifica cobertura. No JSON atual a soma bate (994), mas a guarda não impede que deixe de bater. `n_imagens` e `composicao` seriam publicados lado a lado sem uma asserção entre eles.

**Correção:** em `_exigir_populacoes`:
```python
cobertas = sum(len(v) for v in populacoes.values())
if cobertas != len(registros):
    raise ValueError(f"{len(registros) - cobertas} registros fora de qualquer população do protocolo")
```

### WR-04: Caminhos vindos de CSV entram sem contenção, ao contrário do resto do pipeline

**Arquivo:** `04-experimentos/avaliacao/avaliar.py:482,691`

**Problema:** `raiz_execucao / linha["caminho_predicao"]` e `raiz_cache / registro.caminho_mascara` concatenam um valor de CSV. Um valor absoluto ou com `..` escapa da raiz (em `pathlib`, `Path("a") / "/x"` vira `/x`). O conversor (`converter_teste_nnunet.py:152,157`) e o exportador (`exportar_predicoes.py:589,611`) usam `resolver_contido` justamente por T-04-01. A superfície aqui é pequena (artefatos locais da própria pesquisadora), mas o padrão do projeto não foi seguido e a lógica de leitura é a que mais confia em CSV.

**Correção:** usar `resolver_contido(raiz_execucao, linha["caminho_predicao"], descricao=...)` e `resolver_contido(raiz_cache, registro.caminho_mascara, descricao=...)`.

### WR-05: As guardas de esquema e de decisão aceitam combinações inconsistentes

**Arquivo:** `04-experimentos/avaliacao/avaliar.py:258-279,391-406`

**Problema:**
- `validar_esquema` aceita `bool` como `n_avaliado`, porque `isinstance(True, int)` é verdadeiro. A `_entrada_distancia` já exclui bool, mas o validador, que é a rede de segurança, não.
- O validador identifica distâncias pelo prefixo da chave (`hd95`/`assd`). Uma métrica de distância com outro nome (por exemplo `hausdorff_mm`) escaparia da regra D-65.
- Nada confere `n_avaliado + n_excluido == n_populacao`. O teste só verifica isso sobre o resultado, e não na guarda.
- `descrever_decisao` aceita qualquer `metodo_de_decisao`: `"argmax"` com `limiar` não nulo, `"limiar"` com `limiar_calibrado=False`, ou um método desconhecido. Só o par `limiar` + nulo é recusado. A U-Net legada cai no default por ausência de chave e passa sem nenhuma conferência positiva.

**Correção:** no validador, usar `type(valor.get(campo)) is int` e conferir a soma quando `n_populacao` existir. Em `descrever_decisao`, exigir `metodo in {"limiar", "argmax"}` e que `argmax` implique `limiar is None` e `limiar_calibrado is False`.

### WR-06: Proveniência do nnU-Net afirmada por constante, não observada

**Arquivo:** `04-experimentos/nnunet_trilha_b/exportar_predicoes.py:439,466-475,524`

**Problema:**
- `tta_espelhamento: True` e `pos_processamento: False` são literais. O `nnUNetv2_predict` aceita `--disable_tta`, e o exportador não tem como saber como ele foi invocado. O checkpoint também é assumido como `checkpoint_final.pth` (D-56), sem checagem de que a predição veio dele (`-chk`). O artefato, e o artigo que o cita, ficariam com proveniência falsa se o comando divergisse. O JSON atual afirma `tta_espelhamento: true` para o nnU-Net.
- `commit_git` do nnU-Net é o `HEAD` da exportação (`commit_git(RAIZ_REPOSITORIO)`). O comentário em `inferir_teste.py:218-220` diz que, para a U-Net, a chave é o commit do **treino**. O mesmo nome de chave tem dois sentidos. No JSON, o `commit_git` do nnU-Net (`c42f48d`) coincide com o `commit_git_inferencia` da U-Net, e não com o commit de treino. O nnU-Net também não grava `commit_git_inferencia`/`arvore_suja_inferencia`, que a U-Net grava no teste.

**Correção:** registrar a linha de comando do `nnUNetv2_predict` em `debug.json`/arquivo irmão e lê-la, ou receber `--tta/--sem-tta` explícito e gravá-lo com o valor recebido. Gravar no nnU-Net `commit_git` do treino, lido do `debug.json` ou do log da rodada, e `commit_git_inferencia` com o do exportador, para igualar o esquema da U-Net.

### WR-07: `--forcar` apaga as predições antes de validar a entrada; duplicatas no índice sobrescrevem em silêncio

**Arquivo:** `04-experimentos/nnunet_trilha_b/exportar_predicoes.py:168-169,522-526`

**Problema:**
- Na validação, `exigir_predicoes_ausentes(raiz_split, forcar)` (linha 522) faz `shutil.rmtree` do destino antes de `_exigir_checkpoint`, da lista de NIfTI e da checagem de conjunto completo. Se alguma dessas falhar, as predições boas anteriores já foram apagadas e nada novo foi gravado. O comentário da linha 523 ("falhar cedo, sem nenhum `.npy` gravado") descreve só metade do efeito.
- `_ler_indice_conversao` faz `indice[linha["case_id"]] = linha` sem checar repetição. Um `case_id` duplicado com `split` diferente deixa o último valer, e as guardas de WR-04 (split do caso, conjunto esperado) passam a olhar a linha errada. Em `avaliar.py` a mesma classe de erro foi tratada (`_indexar`).

**Correção:** mover a chamada com `forcar` para depois de todas as validações, imediatamente antes da primeira escrita. Em `_ler_indice_conversao`, levantar `ValueError` quando o `case_id` já estiver em `indice`.

### WR-08: Semântica de `n_excluido` muda na comparação pareada, e o CSV perde os N que a explicam

**Arquivos:** `04-experimentos/avaliacao/avaliar.py:556-562,587-603`

**Problema:** na entrada pareada de distância, `n_excluido = n_pos - len(comuns)` (4 no JSON atual), enquanto nas linhas individuais `n_excluido` é o excluído **daquele modelo** (3 e 4). A mesma chave tem outro significado na comparação. Os campos `n_pareado`, `n_avaliado_a` e `n_avaliado_b` existem no JSON mas não vão para `resultados.csv`, que só carrega `n_avaliado`/`n_excluido`. Quem lê só o CSV vê a linha pareada com N=158/4 sem saber que a interseção foi 158 de 159 e 158. Isso fere a própria intenção da D-65 (o N viaja com a métrica), no formato que provavelmente será usado para a tabela do artigo.

**Correção:** acrescentar ao CSV as colunas `n_pareado`, `n_avaliado_a` e `n_avaliado_b` (vazias fora da comparação), ou renomear na comparação para `n_excluido_na_interseção`.

## Info

### IN-01: A convenção de HD95 é atribuída ao "nnU-Net" sem apoio

**Arquivo:** `04-experimentos/avaliacao/distancias.py:18-19,61-65`

**Problema:** a docstring e `CONVENCAO_HD95` dizem "convenção medpy/nnU-Net". O nnU-Net v2 reporta Dice, IoU, TP/FP/FN/TN no `evaluate_predictions` e, até onde pude verificar na leitura, não calcula HD95. Como `CONVENCAO_HD95` é gravada no `resultados.json` e citada pelo relatório, a atribuição pode ir parar no artigo.

**Correção:** manter só "convenção do medpy (`medpy.metric.binary.hd95`)", ou verificar a afirmação no código do nnU-Net antes de manter.

### IN-02: Checagem de destino recusado diferencia maiúsculas no Windows

**Arquivo:** `04-experimentos/avaliacao/converter_teste_nnunet.py:100,106`

**Problema:** `destino.name == "imagesTs"` e `NOME_DATASET in destino.parts` comparam strings exatas, mas o sistema de arquivos do Windows ignora caixa. `imagestS` ou `dataset501_avctc2d` passam pela recusa e levam ao mesmo diretório. O destino também não é resolvido (`..`, symlink) antes da checagem.

**Correção:** comparar `.casefold()` e `Path(destino).resolve().parts`.

### IN-03: O literal `"teste"` continua replicado em vários módulos

**Arquivos:** `04-experimentos/treinamento/dados.py:34`, `04-experimentos/avaliacao/avaliar.py:97`, `04-experimentos/avaliacao/inferir_teste.py:112`, `04-experimentos/avaliacao/converter_teste_nnunet.py:81`, `04-experimentos/avaliacao/dados_avaliacao.py:21`

**Problema:** `SPLIT_TESTE` foi criado em `dados.py` justamente para não redigitar o literal, mas `avaliar`, `inferir_teste`, `converter_teste_nnunet` e `dados_avaliacao` mantêm o seu próprio `"teste"`. Um teste (`test_split_vem_de_dados_avaliacao`) guarda parte disso, o que torna a duplicação intencional, mas o motivo de criar a constante se perde.

**Correção:** importar `SPLIT_TESTE` nos módulos de `avaliacao/`, que já importam `treinamento.dados`.

### IN-04: Faltam testes para as guardas de população e de classe

**Arquivo:** `04-experimentos/testes/test_avaliar.py`

**Problema:** não há teste para nenhum dos ramos de `_exigir_populacoes` (população vazia, positiva com `area_px == 0`, negativa com `area_px != 0`) nem para a recusa de `classe divergente` em `parear_por_grupo_id` (`avaliar.py:219-224`). São justamente as guardas que protegem os denominadores da AVAL-01/02, e uma regressão que as relaxasse passaria a suíte inteira. Também não há teste do ramo `argmax` com `limiar` não nulo (ver WR-05) nem do caso de referência não binária (WR-02).

**Correção:** acrescentar um teste por ramo, em cima do `_cenario` existente, adulterando uma linha do CSV de split ou do índice e esperando `ValueError` com `match` na mensagem.

---

_Revisado: 2026-12-01_
_Revisor: Claude (gsd-code-reviewer)_
_Profundidade: standard_
