---
phase: 04-trilha-b-nnu-net-2d
reviewed: 2026-11-17T12:02:42Z
depth: standard
files_reviewed: 15
files_reviewed_list:
  - 01-ambiente/guarda_nnunet.sh
  - 04-experimentos/nnunet_trilha_b/__init__.py
  - 04-experimentos/nnunet_trilha_b/caminhos.py
  - 04-experimentos/nnunet_trilha_b/conversao.py
  - 04-experimentos/nnunet_trilha_b/exportar_predicoes.py
  - 04-experimentos/nnunet_trilha_b/splits.py
  - 04-experimentos/testes/conftest.py
  - 04-experimentos/testes/test_artefatos_treino_nnunet.py
  - 04-experimentos/testes/test_conversao_nnunet.py
  - 04-experimentos/testes/test_exportar_predicoes_nnunet.py
  - 04-experimentos/testes/test_splits_nnunet.py
  - 04-experimentos/treinamento/inferencia.py
  - pyproject.toml
  - 01-ambiente/AMBIENTE.md
  - 04-experimentos/configuracoes/nnunet/PROVENIENCIA.md
findings:
  critical: 1
  warning: 6
  info: 6
  total: 13
status: issues_found
---

# Phase 4: Relatório de Revisão de Código

**Revisado:** 2026-11-17T12:02:42Z
**Profundidade:** standard
**Arquivos revisados:** 15
**Status:** issues_found

## Narrative Findings (AI reviewer)

## Resumo

Revisados a conversão para o formato nnU-Net, a geração do `splits_final.json`, o exportador
de predições, a guarda de ambiente, os testes da fase e os dois documentos de proveniência.
A guarda D-22 contra o teste congelado se sustenta: `carregar_split` é a única porta de
leitura, `imagesTs` nunca é criado e nenhum `case_id` de teste aparece nos artefatos. Também
verifiquei empiricamente sobre a execução real que as máscaras exportadas estão alinhadas com
as máscaras do cache (Dice médio 0,847 nas 162 `Bleeding` da validação; 0,104 com a máscara
transposta) e que `probabilidade > 0,5` reproduz a máscara em 997/997 casos.

O problema central (CR-01) é de **rótulo**, não de código de leitura. A validação entra
"inteira" em `imagesTr/labelsTr`, e por isso as 171 imagens `Ischemia` da validação foram
gravadas com a lesão isquêmica marcada como `1 = "hemorragia"`. Isso contamina o fingerprint
de intensidade que define a normalização do modelo treinado. A janela D-58 ([9, 88] HU), que
vai para o artigo, é justificada em `PROVENIENCIA.md` por uma afirmação que os dados
desmentem. As demais observações são de robustez: a época do checkpoint é lida com uma
ordenação frágil, o exportador não confere o split nem a completude, e um teste não distingue
os dois caminhos de leitura que diz verificar.

## Critical Issues

### CR-01: A lesão isquêmica da validação é gravada como "hemorragia" em `labelsTr` e contamina a normalização do modelo (D-35/D-58)

**Arquivos:** `04-experimentos/nnunet_trilha_b/conversao.py:172-177, 288-308`; `04-experimentos/configuracoes/nnunet/PROVENIENCIA.md:71-75`

**Problema:** `selecionar_casos` aplica o filtro por `classe` (D-35) **só ao treino**. A
validação é devolvida inteira (`de_validacao = sorted(registros_validacao, ...)`), e
`converter` grava a `mascara` do cache como label de toda imagem. No split congelado, a
validação tem 162 `Bleeding`, **171 `Ischemia` com `area_px > 0`** e 664 `Normal`. Conferi o
dataset real em `tcc-runs/nnunet/raw/Dataset501_AVCTC2D`: os 171 `labelsTr` isquêmicos têm
937.290 pixels com rótulo 1, com mediana de 25 HU (as hemorragias ficam em torno de 54 HU).

Consequências:

1. **A normalização do modelo treinado foi afetada.** O `DatasetFingerprintExtractor` amostra
   a intensidade do foreground (`segmentation > 0`) de **todos** os casos de `imagesTr`,
   validação incluída. Medido sobre o dataset convertido:
   - só `Bleeding`: p0,5 = 17 HU, p99,5 = 88 HU, média ≈ 54 HU, desvio ≈ 18;
   - com os isquêmicos: p0,5 ≈ 7 HU, média ≈ 46 HU.

   O fingerprint versionado traz p0,5 = 9, média 47,5 e desvio 20,06, o que é coerente com a
   contaminação. O `CTNormalization` que o modelo usa (clipe [9, 88] e z-score com 47,5/20,06)
   foi portanto calculado em parte sobre lesão isquêmica rotulada como hemorragia.
2. **A proveniência versionada afirma o contrário.** `PROVENIENCIA.md:72-74` diz que "as
   estatísticas vêm **só de pixels de hemorragia**", e o `04-02-SUMMARY` repete isso. É esse
   texto que justifica a janela [9, 88] HU que vai para o artigo (D-58). A "limitação
   declarada" de vazamento da validação no 04-03-SUMMARY não cobre o fato de o vazamento ter
   **rótulo errado**.
3. **O `summary.json` (Dice 0,3925) mede outra tarefa.** Nas 171 isquêmicas o ground truth tem
   "hemorragia" e o modelo, corretamente, prevê vazio em 154 delas. O SUMMARY atribui a
   distância para 0,8487 a "convenções diferentes", mas boa parte dela vem do rótulo, e o
   número de sanidade não serve como sanidade.
4. **Assimetria não declarada com a U-Net.** A U-Net restringe a validação a Bleeding + Normal
   (`treinamento/laco.py:408-423`) justamente para não "medir Dice sobre uma isquemia". O
   nnU-Net valida e tira estatísticas sobre elas.

A exportação (997 casos, pareada com a U-Net) não é afetada: a Phase 5 lê as máscaras do
cache pelo `(grupo, id)`. O que fica comprometido é o modelo, por causa da normalização, e o
texto da D-58.

**Correção:** a decisão é de protocolo e cabe à pesquisadora. Opções:
```python
# (a) Em conversao.converter: o label da Trilha B é a máscara de HEMORRAGIA, e numa
#     imagem cuja classe não é a positiva ela é vazia por definição (D-35).
if registro.classe != CLASSE_POSITIVA:
    mascara = np.zeros_like(mascara)
# Exige reconverter, replanejar (o fingerprint muda) e retreinar.
```
- (b) Restringir a validação de `imagesTr`/`splits_final.json` a Bleeding + Normal, como a
  U-Net faz (826 casos), e inferir as 171 isquêmicas com `nnUNetv2_predict` para manter o
  pareamento de 997. Também exige retreino.
- (c) Manter a rodada e corrigir `PROVENIENCIA.md` e a D-58, declarando no artigo que a
  janela foi estimada com lesão isquêmica rotulada como foreground. É a opção mínima, mas o
  texto atual precisa ser corrigido em qualquer cenário.

Acrescente também um teste: nenhum `labelsTr` de caso com `classe != "Bleeding"` pode ter
pixel 1.

## Warnings

### WR-01: `conversao.py` e `splits.py` podem selecionar casos diferentes (semente e CSV vêm de fontes distintas)

**Arquivos:** `04-experimentos/nnunet_trilha_b/conversao.py:386-404`; `04-experimentos/nnunet_trilha_b/splits.py:539-543, 577-580`

**Problema:** a conversão sorteia as negativas com `semente=config.semente` (YAML + `--set`) e
lê o CSV de `config.preprocessamento.caminho_split_interno`. O `splits.py` chama
`selecionar_casos` sem semente, ou seja com o padrão `SEMENTE_PROTOCOLO`, e usa um CSV
padrão fixo no código. A docstring de `splits.py` diz que "a seleção é a MESMA função da
conversão", mas a função é a mesma e os parâmetros não são. Um `--set semente=7` ou um YAML
com outro `caminho_split_interno` produz `imagesTr` e `splits_final.json` divergentes. Casos
a mais em `imagesTr` não quebram o treino: entram no fingerprint em silêncio.

**Correção:** derivar o `splits_final.json` do `conversao.csv` já gravado (colunas
`case_id`/`split`), que é a fonte auditável, em vez de refazer o sorteio. Outra saída é fazer
`splits.py` aceitar `--config`/`--set` e passar `semente=config.semente`.

### WR-02: `--forcar` na conversão não apaga `imagesTr`/`labelsTr` antigos

**Arquivo:** `04-experimentos/nnunet_trilha_b/conversao.py:197-207, 270-273`

**Problema:** `_exigir_dataset_ausente` só olha o `conversao.csv`. Com `--forcar`, os arquivos
de uma conversão anterior que não forem reescritos (outro CSV, outra semente) continuam em
`imagesTr`. O `dataset.json` não tem a chave `dataset`, então o nnU-Net enumera o diretório:
os casos órfãos entram no fingerprint e no pré-processamento, e `numTraining` passa a
divergir do disco. É exatamente o defeito que o WR-07 da Phase 3 corrigiu em
`inferencia.exigir_predicoes_ausentes` com `shutil.rmtree`.

**Correção:**
```python
if forcar:
    for sub in (caminhos.pasta_imagens_tr(pasta_dataset), caminhos.pasta_labels_tr(pasta_dataset)):
        if sub.is_dir():
            shutil.rmtree(sub)
```

### WR-03: A leitura da época do checkpoint depende de ordenação lexicográfica e só olha o último log

**Arquivo:** `04-experimentos/nnunet_trilha_b/exportar_predicoes.py:201-225`

**Problema:** o nnU-Net 2.8.1 nomeia o log como `training_log_%d_%d_%d_%02.0d...`
(`nnUNetTrainer.py:179`), com **mês e dia sem zero à esquerda**. `sorted(fold.glob(...))[-1]`
põe `training_log_2026_11_9_...` depois de `training_log_2026_11_16_...`. Numa rodada que
atravesse esse tipo de virada, o exportador lê a época de um log antigo. A rodada real passou
porque os quatro logs começam em 16/11. Há um segundo caso: uma reexecução com `--val --npz`
(o remédio natural quando o `--npz` foi esquecido) cria um log novo sem linhas `Epoch`. Nesse
caso a função cai em silêncio no `debug.json`, que guarda o número **pedido**, e a docstring
diz que esse é o valor que ela evita.

**Correção:** extrair `Epoch N` de **todos** os logs e usar `max(...) + 1`. Isso dispensa a
ordenação e cobre a retomada com `--c`:
```python
numeros = [int(n) for log in fold.glob(PADRAO_LOG_TREINO)
           for n in re.findall(r"Epoch (\d+)\s*$", log.read_text(encoding="utf-8", errors="replace"), flags=re.MULTILINE)]
```

### WR-04: O exportador rotula como `validacao` qualquer caso que encontre e não confere a completude

**Arquivo:** `04-experimentos/nnunet_trilha_b/exportar_predicoes.py:386-451`

**Problema:** o exportador grava `split = "validacao"` para todo `.nii.gz` cujo `case_id`
esteja no `conversao.csv`, inclusive os de treino (`registro["split"] == "treino"`). Se
`--raiz-validacao` apontar para uma saída de `nnUNetv2_predict` sobre `imagesTr`, ou para um
`fold_all` (F3, em que `val_keys = tr_keys`), casos de treino viram "validação" no artefato
da Phase 5. Uma validação interrompida (as quedas descritas no SUMMARY) exporta menos de
997 casos sem erro. As duas garantias existem só em `test_artefatos_treino_nnunet.py`, que
pula por padrão; a falha fechada (D-18) que a docstring promete não está no código.

**Correção:** dentro de `exportar`, exigir `registro["split"] == split` e, ao final, que o
conjunto exportado seja igual ao dos `case_id` com `split == "validacao"` no `conversao.csv`.

### WR-05: `checkpoint` é declarado sem verificar que existe, e com semântica diferente da U-Net

**Arquivos:** `04-experimentos/nnunet_trilha_b/exportar_predicoes.py:103, 319`; `04-experimentos/treinamento/inferencia.py:599`

**Problema:** o exportador grava `"checkpoint": "checkpoint_final.pth"` como constante, sem
checar `fold / NOME_CHECKPOINT`. Isso contraria o próprio princípio do módulo ("lidos dos
artefatos, nunca digitados"). Uma validação gerada a partir de `checkpoint_best.pth`
(`--val_best`) ou de `checkpoint_latest` sairia declarando `final`. Além disso, a U-Net grava
o **caminho completo** nessa mesma chave e o nnU-Net grava só o nome do arquivo. A Phase 5,
que "não sabe de qual arquitetura veio", recebe duas semânticas sob a mesma chave.

**Correção:** exigir `(fold / NOME_CHECKPOINT).is_file()` e gravar o caminho completo,
`str(fold / NOME_CHECKPOINT)`, simétrico ao da U-Net.

### WR-06: O teste da época não distingue o caminho do log do fallback do `debug.json`

**Arquivo:** `04-experimentos/testes/test_exportar_predicoes_nnunet.py:111-131, 313`

**Problema:** a fixture grava `debug.json` com `num_epochs = 250` **e** um log com
`Epoch 0..249`. Os dois caminhos devolvem 250, então
`assert metadados["epoca_do_checkpoint"] == EPOCAS` passa mesmo que a regex do log quebre.
O comentário do próprio teste existe para evitar exatamente isso ("Uma âncora `^Epoch` nunca
casaria, e o módulo cairia sempre no `debug.json`"). A regressão que ele documenta não seria
detectada.

**Correção:** gravar `num_epochs` diferente do log no `debug.json` da fixture (por exemplo
1000, o padrão do trainer) e acrescentar um caso só com `debug.json` e outro com dois logs
de retomada (`Epoch 0..184` e `Epoch 150..249`).

## Info

### IN-01: `versao_torch` descreve o exportador, não a rodada

**Arquivo:** `04-experimentos/nnunet_trilha_b/exportar_predicoes.py:322`
**Problema:** o módulo justifica longamente que os flags de determinismo "descrevem o treino,
não este processo", mas grava `torch.__version__` do processo de exportação. O `debug.json`
do treino tem `torch_version` (e também `cudnn_version` e `gpu_name`).
**Correção:** ler `debug["torch_version"]`, com o mesmo tratamento de ausência que `device`.

### IN-02: Falta o sanity check entre máscara e probabilidade

**Arquivo:** `04-experimentos/nnunet_trilha_b/exportar_predicoes.py:294-300`
**Problema:** a única verificação é de forma. Em imagens 512×512, uma probabilidade
transposta passa por ela. Conferi a rodada real e ela está consistente (0/997 divergências),
mas a guarda não está no código.
**Correção:** com duas classes, exigir `np.array_equal(probabilidade > 0.5, mascara.astype(bool))`,
ou tolerar só empates exatos.

### IN-03: Variável de ambiente morta e subprocesso sem timeout no controle negativo

**Arquivo:** `04-experimentos/testes/test_artefatos_treino_nnunet.py:252-268`
**Problema:** `TCC_PYTEST_FILHO` é definida e nenhum código a lê. O `subprocess.run` não tem
`timeout`, então uma coleta travada pendura a suíte.
**Correção:** remover a variável ou usá-la de fato; passar `timeout=300`.

### IN-04: A guarda de AST da D-22 não barra `ler_registros`

**Arquivo:** `04-experimentos/testes/test_splits_nnunet.py:115-164`
**Problema:** a docstring de `conversao.py` diz que `ler_registros` contornaria a guarda, mas
o teste só barra o pacote `avaliacao` e imports dinâmicos. Um `ler_registros(csv, "teste")`
num módulo da fase passa.
**Correção:** barrar imports e chamadas de `ler_registros` em `nnunet_trilha_b/*.py`.

### IN-05: A guarda não limpa exportações anteriores quando falha

**Arquivo:** `01-ambiente/guarda_nnunet.sh:44-49`
**Problema:** "na dúvida, nada é exportado" vale para a invocação atual. Num shell em que a
guarda já rodou, uma segunda falha deixa os `nnUNet_*` antigos exportados, e o comando
encadeado por `&&` não roda, mas um comando posterior roda.
**Correção:** `unset nnUNet_raw nnUNet_preprocessed nnUNet_results TCC_EXECUCAO_NNUNET` no
início de `_guarda_nnunet`.

### IN-06: `selecionar_casos` reinicia o RNG global do processo

**Arquivo:** `04-experimentos/nnunet_trilha_b/conversao.py:165-166`
**Problema:** `fixar_sementes` reseta as sementes globais (numpy/torch/random) como efeito
colateral de uma função de seleção, e a fixture de teste a chama duas vezes.
**Correção:** `np.random.default_rng(semente).choice(...)` local. Isso muda a amostra sorteada,
então só faz sentido se houver reconversão (por exemplo, por causa do CR-01).

---

_Revisado: 2026-11-17T12:02:42Z_
_Revisor: Claude (gsd-code-reviewer)_
_Profundidade: standard_
