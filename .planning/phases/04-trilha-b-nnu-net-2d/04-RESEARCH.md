# Phase 4: Trilha B — nnU-Net 2D - Research

**Pesquisado:** 2026-11-15
**Domínio:** nnU-Net v2 (`nnunetv2` 2.8.1) para segmentação 2D de hemorragia em TC, sob Windows 11 + RTX 2060 (6 GiB)
**Confiança geral:** ALTA — quase toda afirmação técnica abaixo foi lida no **código-fonte da 2.8.1**, baixado do PyPI e extraído em diretório temporário isolado (sdist `nnunetv2-2.8.1.tar.gz`, sha do arquivo oficial do PyPI). Nada foi instalado, nada no repositório foi tocado.

> **Nota de método.** O pacote ainda **não está instalado** na venv (`uv sync --group nnunet` não foi rodado). Por isso nada aqui foi executado; tudo foi **lido no fonte**. Onde a resposta depende de executar (patch/batch size que o planejador vai escolher, tempo por época, pico real de VRAM), isto está dito explicitamente e virou tarefa de medição no plano, não estimativa no papel.

---

<user_constraints>
## User Constraints (de 04-CONTEXT.md)

### Decisões travadas (não reabrir — pesquisar COMO implementar)

- **D-49:** O nnU-Net recebe os HU do cache da Phase 2 como **1 canal** e planeja a normalização de intensidade sozinho. Geometria compartilhada com a U-Net (`.npy` já reamostrados por D-27); intensidade entregue ao método (z-score global sobre foreground com clipe nos percentis 0,5/99,5, padrão CT do nnU-Net). Assimetria declarada no artigo: a U-Net vê 2 janelas, o nnU-Net vê 1 canal normalizado por ele.
- **D-50:** `nnUNetv2_plan_and_preprocess` roda e seu resultado é **versionado no repositório** como artefato citável: `plans.json` e `dataset_fingerprint.json` entram no git (CLAIM 25). Os dados pré-processados (vários GB) **não**.
- **D-51:** Mesmas 750 `Bleeding` do treino + subconjunto **FIXO** de 750 `Normal`, sorteado com semente 42. Oversampling nativo do nnU-Net (33% dos patches centrados em foreground) **permanece ligado**. Divergência declarada em relação à D-37 (a U-Net resorteia as negativas por época; o nnU-Net não sabe fazer isso).
- **D-52:** `splits_final.json` escrito à mão com **UMA ÚNICA entrada**, cujo `train`/`val` são exatamente os IDs de treino e validação de `02-dados/splits/split_interno.csv`. Sem CV de 5 folds, sem ensemble. A verificar **por teste**, não por inspeção.
- **D-53:** `nnUNetTrainer_250epochs`, variante oficial. Argumento do artigo: 250 × 250 = **62.500 atualizações** contra ~24.000 da U-Net (2,6×).

### Claude's Discretion

- **Pós-processamento: DESLIGADO** (D-45 valendo para a fase inteira), explicitamente.
- Layout de diretórios `nnUNet_raw` / `nnUNet_preprocessed` / `nnUNet_results`, sob `TCC_RAIZ_SAIDA` em `tcc-runs/`, fora do git (D-12).
- Formato intermediário da conversão; mapeamento reversível e auditável ID do CSV ↔ arquivo.
- Nome e número do Dataset nnU-Net (`DatasetXXX_...`).

### Deferred (FORA DE ESCOPO)

- Ensemble de 5 folds do nnU-Net.
- Pós-processamento por componente conectado.
- Guarda declarativa do pré-processamento (`grade-declarativa-preprocessamento.md`) — código da Phase 2, não dobrar aqui.
- Predições do **teste congelado** (Phase 5, D-22) e todas as métricas AVAL-*.
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Descrição | Apoio desta pesquisa |
|----|-----------|----------------------|
| SEG-03 | nnU-Net 2D treina via framework oficial (nnunetv2) com a base convertida para o formato nnU-Net, respeitando exatamente os mesmos splits versionados | §1 (formato do dataset e `dataset.json`), §2 (`splits_final.json` e como o nnU-Net o consome — e quando ele o ignora), §3 (normalização CT e reamostragem), §4 (`-tr nnUNetTrainer_250epochs`), §6 (restrição de VRAM via `-gpu_memory_target`), §7 (predições de validação prontas sem comando extra), §8 (Windows) |
</phase_requirements>

---

## Summary

A boa notícia é grande: **as cinco decisões travadas (D-49 a D-53) são todas implementáveis na 2.8.1, por caminhos oficialmente suportados**, e três delas são mais baratas do que o contexto supunha. O `splits_final.json` pode ser **versionado no git dentro de `nnUNet_raw/DatasetXXX_.../`** e o próprio planejador o copia para `nnUNet_preprocessed/`, verificando com `assert` que não diverge de uma cópia já existente (`default_experiment_planner.py:85-87, 574-589`) — a D-52 ganha, de graça, exatamente a guarda que o contexto pediu que fosse provada por teste. O `nnUNetTrainer_250epochs` existe literalmente, com `num_epochs = 250`, e `num_iterations_per_epoch` é de fato **250**: o número 62.500 da D-53 está **correto** e, como se verá em §4, é até conservador. E o `nnUNetv2_train` já roda a predição do conjunto de validação ao final do treino, gravando-a em `<pasta_do_fold>/validation/` — a Phase 4 não precisa de um comando de inferência separado, só de um conversor para o formato da Phase 5.

As duas más notícias são precisas e precisam entrar no plano agora. **Primeira: o nnU-Net 2.8.1 não fixa semente nenhuma no treino.** Não há `torch.manual_seed`, `np.random.seed` nem `random.seed` em nenhum lugar do caminho de treino (verificado por grep em todo o pacote: as duas únicas ocorrências estão em scripts de conversão de datasets de terceiros), e `run_training.py:195-197` **liga explicitamente** `cudnn.benchmark = True` e `cudnn.deterministic = False`. O treino do nnU-Net não é reproduzível bit a bit, e nenhum ajuste nosso muda isso sem deixar de usar o framework oficial — que é o que a SEG-03 pede. A D-42 (determinismo byte a byte na inferência), que a Phase 3 provou para a U-Net, **não tem equivalente possível** aqui. A proveniência desta fase tem de ser documental (`plans.json`, `dataset_fingerprint.json`, log de treino, checkpoint), não reprodutiva.

**Segunda: a normalização CT do nnU-Net calcula suas estatísticas apenas sobre voxels de *foreground*, isto é, apenas sobre pixels de hemorragia** (`fingerprint_extractor.py:60` — `foreground_mask = segmentation[0] > 0`). As 750 `Normal` da D-51, de máscara vazia, contribuem com **zero** pixels para a estatística. O resultado é que o clipe em [p0,5, p99,5] será um intervalo HU estreito, da ordem da própria faixa de densidade da hemorragia — na prática, uma janela **mais estreita que a janela de parênquima do protocolo**, com osso e ar saturados. Isso é o nnU-Net fazendo o que o nnU-Net faz (é assim que ele trata segmentação de órgãos em TC) e portanto é compatível com a D-49, mas é um número que o artigo tem de citar explicitamente, lido do `dataset_fingerprint.json`, porque é a resposta à pergunta "qual foi o janelamento do nnU-Net?".

**Recomendação primária:** converter cada fatia do cache da Phase 2 para um **NIfTI 2D de verdade** (`.nii.gz` bidimensional, lido nativamente pelo `SimpleITKIO`), com **spacing escrito como (1,0; 1,0)** para que o nnU-Net não reamostre nada; declarar `channel_names: {"0": "CT"}`; versionar `splits_final.json` em `nnUNet_raw`; planejar com `-gpu_memory_target 5.5 -overwrite_plans_name nnUNetPlans_6GB -c 2d`; treinar com `nnUNetv2_train <id> 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB`; e **nunca rodar `nnUNetv2_find_best_configuration` nem `nnUNetv2_apply_postprocessing`** — é só isso que "desligar pós-processamento" significa na 2.8.1.

---

## Architectural Responsibility Map

| Capacidade | Dono primário | Dono secundário | Racional |
|------------|---------------|-----------------|----------|
| Seleção dos IDs (750 Bleeding + 750 Normal, D-51) | Código nosso (`treinamento/dados.py` + `sementes.py`) | — | `carregar_split` já carrega a guarda da D-22; o sorteio tem de ser reproduzível pela semente 42 |
| Materialização NIfTI de `imagesTr`/`labelsTr` | Código nosso (script de conversão idempotente) | SimpleITK | Idempotência byte a byte é padrão estabelecido da Phase 2 |
| `dataset.json` + `splits_final.json` | Código nosso, **artefatos versionados no git** | — | D-50/D-52 pedem citabilidade e correspondência 1:1 provada por teste |
| Normalização de intensidade | **nnU-Net** (`CTNormalization`) | — | D-49: a intensidade é entregue ao método |
| Escolha de patch/batch/profundidade | **nnU-Net** (`ExperimentPlanner`), sob teto de VRAM imposto por nós | — | É o que faz dele nnU-Net; o teto de 6 GiB é restrição física, não de protocolo |
| Reamostragem geométrica | **Phase 2** (D-27, já feita) | nnU-Net (no-op, se o spacing for forçado a 1,0) | D-49: geometria compartilhada com a U-Net |
| Laço de treino, aumentação, perda, oversampling | **nnU-Net** | — | SEG-03 exige o framework oficial |
| Predição da validação | **nnU-Net** (`perform_actual_validation`, automático) | — | Sai de graça ao fim de `nnUNetv2_train` |
| Conversão `.nii.gz` → `predicoes/<split>/mascara/<grupo>/<id>.npy` + `predicoes.csv`/`.json` | Código nosso | `treinamento/registro.py` (escrita atômica), `preprocessamento/materializar.escrever_csv` | Contrato da Phase 5 (§7) |
| Pós-processamento | **Ninguém** — desligado por omissão (D-45) | — | Não é default de inferência; só existe se um comando separado for rodado |

---

## 1. Formato do dataset: schema, layout e o mapeamento reversível

### 1.1 `dataset.json` — schema exato da v2

`generate_dataset_json` (`nnunetv2/dataset_conversion/generate_dataset_json.py`) grava exatamente este conjunto de chaves `[VERIFIED: fonte 2.8.1]`:

```json
{
  "channel_names": {"0": "CT"},
  "labels": {"background": 0, "hemorragia": 1},
  "numTraining": 2497,
  "file_ending": ".nii.gz",
  "licence": "...",
  "converted_by": "...",
  "name": "AVC_TC_Bleeding_2D",
  "description": "...",
  "overwrite_image_reader_writer": "SimpleITKIO"
}
```

Regras lidas no fonte:

- **`channel_names` precisa de chaves `str`** — a função converte `int → str` automaticamente, mas quem escreve o JSON à mão tem de usar `"0"`.
- **`labels` precisa de valores `int`, consecutivos, com 0 = background.** Com 2 classes, `len(dataset_json['labels'])` é o número de canais de saída da rede (`default_experiment_planner.py:306`).
- **`numTraining` é conferido** contra o número de casos encontrados — tem de bater com `len(imagesTr)` (ou com o tamanho do dicionário `dataset`, abaixo).
- **`file_ending`** determina o leitor: `.nii.gz` → `SimpleITKIO` (`reader_writer_registry.py:LIST_OF_IO_CLASSES`, ordem `NaturalImage2DIO, SimpleITKIO, Tiff3DIO, NibabelIO, NibabelIOWithReorient`). `overwrite_image_reader_writer: "SimpleITKIO"` torna a escolha explícita e imune à ordem da lista.
- `regions_class_order` só é exigido se algum valor de `labels` for tupla (treino baseado em regiões) — **não é o nosso caso**.

### 1.2 Qual formato em disco para fatias 2D de HU `int16`

**Resposta: NIfTI 2D genuíno (`.nii.gz` com 2 dimensões), lido pelo `SimpleITKIO`.** `[VERIFIED: simpleitk_reader_writer.py:44-48]`

O `SimpleITKIO` trata explicitamente o caso `npy_image.ndim == 2`:

```python
if npy_image.ndim == 2:
    npy_image = npy_image[None, None]
    max_spacing = max(spacings[-1])
    spacings_for_nnunet.append((max_spacing * 999, *list(spacings[-1])[::-1]))
```

Ou seja: **não é preciso inventar uma terceira dimensão dummy**. Grava-se um `sitk.Image` 2D (tamanho `(512, 512)`) e o nnU-Net insere sozinho o eixo de fatia com spacing artificialmente enorme (`max*999`), que é o sinal pelo qual o planejador decide que o dataset é 2D. E o `write_seg` do mesmo leitor usa `len(properties['sitk_stuff']['spacing'])` para devolver a predição com a **mesma dimensionalidade da entrada** — predições saem como NIfTI 2D 512×512.

Com `new_median_shape_transposed[0] == 1`, o planejador **pula inteiramente** os blocos `3d_fullres` e `3d_lowres` e produz **apenas a configuração `2d`** (`default_experiment_planner.py:435, 481-484`) `[VERIFIED]`. Não é necessário nem possível treinar 3D aqui.

**Caminhos recusados, com motivo:**

| Alternativa | Por que não |
|---|---|
| PNG/BMP via `NaturalImage2DIO` | Não guarda `int16` com sinal. HU vai de −1024 a 3071; PNG de 16 bits é **unsigned**, exigiria um offset arbitrário que contamina a estatística do fingerprint. Além disso `NaturalImage2DIO` força `spacing = (999, 1, 1)` fixo, sem controle. |
| `.npz`/blosc2 diretamente | O blosc2 (`nnUNetDatasetBlosc2`, `nnunet_dataset.py:307`) é o formato **de saída do pré-processamento** do nnU-Net, em `nnUNet_preprocessed`, não um formato de entrada. Não há leitor de entrada para ele. Escrever lá à mão seria pular o `plan_and_preprocess` que a D-50 manda rodar. |
| TIFF 3D via `Tiff3DIO` | Exige 3D e um `.json` de spacing por caso. Mais partes móveis que o NIfTI 2D, sem ganho. |

### 1.3 Convenção de nomes e o mapeamento reversível para o `id` do CSV

Layout padrão `[VERIFIED: utilities/utils.py:68-71]`:

```
$nnUNet_raw/Dataset501_AVCTCBleeding2D/
├── dataset.json
├── splits_final.json          ← ver §2.2 (opcional aqui, e é a melhor opção)
├── imagesTr/
│   ├── <CASE_ID>_0000.nii.gz  ← sufixo _0000 = canal 0; obrigatório
│   └── ...
└── labelsTr/
    ├── <CASE_ID>.nii.gz       ← SEM sufixo de canal
    └── ...
```

- O sufixo de canal tem **4 dígitos** e é obrigatório nas imagens; com 1 canal, é sempre `_0000`.
- O `CASE_ID` é o identificador que aparece como chave em `splits_final.json`, como nome do arquivo de predição em `validation/`, e como chave no dataset pré-processado. É a **costura crítica** que o contexto apontou.
- **`imagesTs/` não deve existir** — a guarda da D-22. Nenhum comando desta fase precisa dele, e o `nnUNetv2_predict` aponta para uma pasta arbitrária via `-i`, então a ausência de `imagesTs` não limita nada.

**Mapeamento reversível — duas opções, ambas suportadas:**

**(a) `CASE_ID` derivado determinística e reversivelmente do CSV.** O `id` do `split_interno.csv` combinado com o `grupo` (ex.: `Bleeding_12817`, `Normal_14113`). Reversível por `split("_", 1)` desde que nem `grupo` nem `id` contenham `_`. **O plano precisa verificar isso por teste contra o CSV real** — hoje os grupos são `Bleeding`/`Normal`/`Ischemia` e os `id` são numéricos, mas isso é afirmação sobre dados, não sobre código.

**(b) Chave `dataset` explícita no `dataset.json`.** `[VERIFIED: utilities/utils.py:61-66]` — se `dataset.json` contiver a chave `dataset`, o nnU-Net **não varre `imagesTr`** e usa o mapeamento literal:

```json
"dataset": {
  "Bleeding_12817": {"images": ["./imagesTr/Bleeding_12817_0000.nii.gz"],
                     "label": "./labelsTr/Bleeding_12817.nii.gz"}
}
```

Isso dá um índice explícito e auditável dentro do próprio artefato versionado. Vale notar que a chave `dataset` é expandida com `os.path.expandvars` e `abspath` contra a pasta raw.

**Recomendação:** usar **(a)** para o nome e, adicionalmente, gravar um **índice de conversão próprio** (`conversao.csv` com `id, grupo, classe, split, case_id, caminho_imagem, caminho_label`) ao lado do dataset — artefato nosso, versionado, no idioma de `materializar.escrever_csv`. Ele é o que torna o critério 1 do ROADMAP ("script versionado e auditável") verificável, e é o que a Phase 5 lê se algum dia precisar fechar o ciclo sem reparsear nomes de arquivo. A opção (b) é redundante com ele e acrescenta uma segunda fonte de verdade — o anti-padrão que a D-47 já recusou neste projeto.

### 1.4 Quantos casos vão para `imagesTr`

**Atenção, porque é contraintuitivo:** no nnU-Net, treino **e** validação vivem os dois em `imagesTr`; a separação é feita só pelo `splits_final.json`. Logo:

- 750 `Bleeding` (treino) + 750 `Normal` fixas (treino, D-51) = **1.500 casos de treino**
- **997 casos de validação** (todo o split `validacao` do CSV, que é o que a Phase 3 inferiu em SEG-04a)
- **`numTraining` = 2.497**

**Consequência a declarar:** o `dataset_fingerprint.json` — e portanto a média/desvio/percentis da `CTNormalization` — é calculado sobre **todos os 2.497 casos, incluindo os 997 de validação**. É um vazamento de estatística de intensidade da validação para a normalização. É o comportamento padrão e inevitável do nnU-Net (no uso normal dele, o fold de validação faz parte do pool de treino por construção), não é defeito de implementação nossa, e é pequeno — mas é o tipo de detalhe que um revisor de método encontra. Entra como uma linha nas limitações.

---

## 2. Impor o nosso split (D-52)

### 2.1 Schema e localização

`[VERIFIED: nnUNetTrainer.py:596-654 + documentation/manual_data_splits.md]`

Arquivo: `$nnUNet_preprocessed/Dataset501_AVCTCBleeding2D/splits_final.json`
Conteúdo: **lista** de dicionários, cada um com as chaves `train` e `val`, valores = listas de `CASE_ID`.

Para a D-52, lista de **um** elemento:

```json
[
  {
    "train": ["Bleeding_10001", "...", "Normal_14113"],
    "val":   ["Bleeding_12002", "...", "Normal_13000"]
  }
]
```

### 2.2 O nnU-Net regenera o arquivo se ele já existe?

**Não.** `[VERIFIED: nnUNetTrainer.py:619-630]`

```python
if not isfile(splits_file):
    self.print_to_log_file("Creating new 5-fold cross-validation split...")
    splits = generate_crossval_split(all_keys_sorted, seed=12345, n_splits=5)
    save_json(splits, splits_file)
else:
    self.print_to_log_file("Using splits from existing split file:", splits_file)
    splits = load_json(splits_file)
```

A geração só acontece quando o arquivo **não existe**. Mas o `splits_final.json` é lido no momento do **treino**, não do `plan_and_preprocess` — ou seja, há uma janela em que o arquivo precisa já estar lá.

**E há um caminho melhor, que o contexto não previa:** o `ExperimentPlanner.__init__` procura um `splits_final.json` **dentro de `nnUNet_raw/DatasetXXX_.../`** e o copia para `nnUNet_preprocessed/` `[VERIFIED: default_experiment_planner.py:85-87]`. E a função de cópia **não sobrescreve** — se o destino já existe, ela **compara e dispara `assert`** se os conjuntos divergirem `[VERIFIED: default_experiment_planner.py:574-589]`:

```python
def _maybe_copy_splits_file(splits_file, target_fname):
    if not isfile(target_fname):
        shutil.copy(splits_file, target_fname)
    else:
        splits_source = load_json(splits_file); splits_target = load_json(target_fname)
        for i in range(len(splits_source)):
            assert set(splits_target[i]['train']) == set(splits_source[i]['train'])
            assert set(splits_source[i]['val'])   == set(splits_target[i]['val'])
```

**Isto resolve a D-52 de forma elegante e é a recomendação:** gerar o `splits_final.json` a partir do CSV, gravá-lo em `nnUNet_raw/Dataset501_.../splits_final.json` (dentro de `tcc-runs`, fora do git) **e** versionar uma cópia no repositório (é texto, e é o artefato que prova o critério 2). O planejador o propaga, e qualquer re-execução com um split divergente **quebra com `AssertionError`** em vez de treinar em silêncio sobre a partição errada.

### 2.3 O que passar ao `nnUNetv2_train`

```
nnUNetv2_train <DATASET_ID> 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB
                              ^-- fold, posicional, obrigatório
```

`fold` é **argumento posicional**, `str` convertido para `int` (ou a string literal `"all"`) `[VERIFIED: run_training.py:209-215, 245-247]`. Com uma única entrada no arquivo, **`0` é o único valor correto**.

### 2.4 Modos de falha em que o nnU-Net silenciosamente ignora o nosso split

Três, todos lidos no fonte, e **todos silenciosos no console** (vão só para o log do treino):

| # | Gatilho | O que acontece | Evidência |
|---|---|---|---|
| F1 | `splits_final.json` **ausente** em `nnUNet_preprocessed` no momento do treino | Gera 5 folds próprios com `seed=12345` e treina no fold 0 **do split dele**. A partição congelada é ignorada e a validação da U-Net vai parar no treino do nnU-Net. | `nnUNetTrainer.py:619-623` |
| F2 | `fold >= len(splits)` — ex.: passar `1` com uma única entrada | **Não é erro.** Imprime `"INFO: You requested fold %d ... I am now creating a random (but seeded) 80:20 split!"` e treina num 80:20 aleatório. | `nnUNetTrainer.py:640-651` |
| F3 | `fold == "all"` | Usa **todos** os casos para treino **e** para validação (`val_keys = tr_keys`). Contamina tudo. | `nnUNetTrainer.py:609-612` |

Há ainda uma guarda fraca, só informativa: se houver interseção treino∩validação, o trainer imprime `'WARNING: Some validation cases are also in the training set'` e **continua** (`nnUNetTrainer.py:652-654`).

**Consequência para o plano:** o critério 2 do ROADMAP **não pode ser verificado só olhando o `splits_final.json`**. Os três modos acima produzem um `splits_final.json` perfeito no disco e um treino em outra partição (F2, F3) ou um arquivo gerado pelo próprio nnU-Net (F1). A verificação tem de ser em **três camadas**:

1. **Teste (antes do treino):** o `splits_final.json` gerado tem `len == 1`; `set(train)` e `set(val)` são exatamente os IDs de `treino` e `validacao` do `split_interno.csv` lidos por `carregar_split`; interseção vazia; nenhum ID do split `teste` presente em lugar nenhum (D-22).
2. **Guarda nativa:** o `assert` de `_maybe_copy_splits_file` (§2.2), que pega divergência numa re-execução.
3. **Teste pós-treino (prova, não declaração):** fazer `grep` no `training_log_*.txt` por `"Using splits from existing split file"` e pelo número de casos — o trainer loga `"This split has %d training and %d validation cases."`, que tem de dizer **1500 e 997**. A ausência dessa linha, ou a presença de `"Creating new 5-fold"` ou `"I am now creating a random"`, é falha do critério 2. Além disso, `len(os.listdir(validation/))` tem de ser 997.

---

## 3. Normalização (D-49) e a questão da reamostragem

### 3.1 Qual `channel_names` dispara a normalização CT

`[VERIFIED: preprocessing/normalization/map_channel_name_to_normalization.py]`

```python
channel_name_to_normalization_mapping = {
    'ct': CTNormalization, 'nonorm': NoNormalization, 'zscore': ZScoreNormalization,
    'rescale_to_0_1': RescaleTo01Normalization, 'rgb_to_0_1': RGBTo01Normalization
}
# lookup por .casefold(); qualquer outro nome cai em ZScoreNormalization
```

**`"CT"` (ou `"ct"`, indiferente ao caixa) é o valor que a D-49 exige.** Um erro de digitação — `"CT scan"`, `"HU"` — **não é erro**: cai silenciosamente em `ZScoreNormalization` por imagem, que é um método diferente. Isto deve ser travado por teste de espelho sobre o `dataset.json` versionado, no padrão já estabelecido no projeto.

### 3.2 O que a `CTNormalization` faz e de onde vêm os números

`[VERIFIED: default_normalization_schemes.py:58-72]`

```python
class CTNormalization(ImageNormalization):
    def run(self, image, seg=None):
        assert self.intensityproperties is not None, "CTNormalization requires intensity properties"
        lower_bound = self.intensityproperties['percentile_00_5']
        upper_bound = self.intensityproperties['percentile_99_5']
        np.clip(image, lower_bound, upper_bound, out=image)
        image -= self.intensityproperties['mean']
        image /= max(self.intensityproperties['std'], eps)
```

É **global ao dataset** (um único quádruplo mean/std/p0,5/p99,5 por canal, vindo do `dataset_fingerprint.json`), não por imagem. E **sim, exige o passo de fingerprint** — o `assert` acima falha sem ele, e o `ExperimentPlanner.__init__` já levanta `RuntimeError('Fingerprint missing for this dataset...')` antes. `nnUNetv2_plan_and_preprocess` roda fingerprint → planejamento → pré-processamento nessa ordem, então não há o que fazer além de usá-lo (que é o que a D-50 manda).

Também verificado: `CTNormalization.leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False`, logo `use_mask_for_norm` sai `False` no `plans.json` (`default_experiment_planner.py:206`). Não há máscara de não-zero envolvida.

### 3.3 ⚠️ O achado que precisa estar no artigo: o foreground são os pixels de hemorragia

`[VERIFIED: experiment_planning/dataset_fingerprint/fingerprint_extractor.py:42-88]`

```python
foreground_mask = segmentation[0] > 0
for i in range(len(images)):
    foreground_pixels = images[i][foreground_mask]
    intensities_per_channel.append(rs.choice(foreground_pixels, num_samples, replace=True) if num_fg > 0 else [])
```

`segmentation > 0` é a **máscara de hemorragia**. Casos sem lesão (`num_fg == 0`) contribuem com lista vazia. Portanto:

- O `mean`, `std`, `percentile_00_5` e `percentile_99_5` usados pela `CTNormalization` descrevem a distribuição de HU **dentro das hemorragias**, não do crânio.
- O clipe resultante é uma janela estreita centrada na densidade da hemorragia. Osso, ar e grande parte do parênquima normal ficam **saturados** no valor de borda.
- Isto é exatamente como o nnU-Net trata TC em geral, e é o que a D-49 contratou ("a normalização de intensidade **é** o nnU-Net"). Não há nada a corrigir.
- **Mas é a resposta à pergunta "qual janela o nnU-Net usou?", e ela tem de aparecer no artigo em HU.** O plano deve, logo após o `plan_and_preprocess`, ler `dataset_fingerprint.json` e registrar os quatro números no resumo e no artefato de proveniência.

Nota secundária: a amostragem do fingerprint usa `np.random.RandomState(seed=1234)` com `num_samples = 10e7 // numTraining` por caso (≈ 40.048 amostras/caso com 2.497 casos), com reposição. É determinística — este passo **é** reproduzível, ao contrário do treino.

### 3.4 O nnU-Net vai reamostrar os dados já reamostrados pela Phase 2?

**Depende inteiramente do spacing que escrevermos no NIfTI — e aqui há um risco real.**

O cache da Phase 2 é 512×512 para todas as imagens, mas com **spacing efetivo diferente por imagem**: `geometria.spacing_efetivo(spacing_original, fator) = spacing_original / fator`, e o CSV de split grava `spacing_efetivo_linha` e `spacing_efetivo_coluna` por imagem `[VERIFIED: 04-experimentos/treinamento/geometria.py:63-84; preprocessamento/materializar.py:111-112]`. A D-27 escalou o maior lado para 512 **preservando a extensão física**, então o tamanho do pixel em mm varia de imagem para imagem.

Se escrevermos esses spacings reais no cabeçalho NIfTI:

- `determine_fullres_target_spacing` toma a **mediana** dos spacings do dataset;
- `compute_new_shape` reamostra cada imagem para essa mediana comum → **shapes diferentes de 512×512, variáveis por imagem**;
- o nnU-Net treina numa grade que **não é a da U-Net** — exatamente o que a D-49 quis evitar.

As predições finais voltam para 512×512 (o `export_prediction_from_logits` reamostra de volta para `shape_after_cropping_and_before_resampling` e desfaz o crop e a transposição, `export_prediction.py:24-56`), então a comparação na Phase 5 **não** quebraria. Mas o espírito da D-49 — "a geometria é compartilhada" — quebraria, e haveria uma interpolação a mais no caminho de cada predição.

**Recomendação (e é decisão de implementação, dentro da discrição do planejador, mas de consequência protocolar — vale checkpoint humano):** escrever **spacing (1,0; 1,0) uniforme** em todos os NIfTI. Então a mediana é 1,0, `compute_new_shape` devolve 512×512 e a reamostragem do nnU-Net é **no-op**. Justificativa: a D-49 trava a geometria como compartilhada, e as métricas em mm da Phase 5 são calculadas a partir das colunas `spacing_efetivo_*` do CSV congelado, **não** do cabeçalho NIfTI — o cabeçalho não carrega informação de que ninguém dependa. Custo declarado: desliga a normalização de resolução do nnU-Net (um dos componentes do método). Entra como terceira linha de assimetria declarada no artigo, ao lado das de D-49, D-51 e D-53.

### 3.5 Crop para a região não-zero

`crop_to_nonzero` roda sempre, tanto no fingerprint quanto no pré-processamento `[VERIFIED: fingerprint_extractor.py:98]`. Com HU em `int16` e ar em ≈ −1000 (não 0), a máscara de não-zero cobre praticamente toda a imagem, e o crop deve ser no-op ou quase. **Mas o padding da D-27 preenche com `HU_MINIMO = -1024`**, que também é não-zero — então o crop não remove nem o pad. O que o plano deve verificar, depois do fingerprint, é que `relative_size_after_cropping ≈ 1,0` e que `original_median_shape_after_transp` no `plans.json` é `[1, 512, 512]`. Se não for, a premissa da D-49 caiu e é parada obrigatória.

### 3.6 Como inspecionar e limitar

O `plans.json` é **editável à mão** e `save_plans` preserva configurações customizadas já existentes (`default_experiment_planner.py:548-556`). Mas editar o `plans.json` a mão é precisamente deixar de usar o nnU-Net: a D-50 manda **versionar** o que ele decidiu, não corrigir. A única intervenção recomendada é a de VRAM (§6), que o próprio framework expõe como argumento de linha de comando.

---

## 4. `nnUNetTrainer_250epochs` e a aritmética da D-53

### 4.1 A variante existe

`[VERIFIED: training/nnUNetTrainer/variants/training_length/nnUNetTrainer_Xepochs.py:51-56]`

```python
class nnUNetTrainer_250epochs(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
```

Variantes disponíveis na 2.8.1: 1, 5, 10, 20, 50, 100, **250**, 500, 750, 2000, 4000, 8000. Argumento: `-tr nnUNetTrainer_250epochs` (o `-tr` é resolvido por `recursive_find_trainer_class_by_name`, busca recursiva por nome de classe — o nome tem de ser exato).

### 4.2 As iterações por época

`[VERIFIED: nnUNetTrainer.py:157-159]`

```python
self.num_iterations_per_epoch = 250
self.num_val_iterations_per_epoch = 50
self.num_epochs = 1000      # sobrescrito para 250 pela variante
```

e o laço confirma (`nnUNetTrainer.py:1425`): `for batch_id in range(self.num_iterations_per_epoch)`.

### 4.3 Veredito sobre o número que vai para o artigo

**A afirmação da D-53 está CORRETA, e é conservadora.** 250 × 250 = **62.500 passos de otimizador**, exato `[VERIFIED]`.

Do outro lado: a U-Net (`unet-base.yaml`, `batch_size: 4`; D-36 com `proporcao_negativas: 1.0` → 750 positivas + 750 negativas = 1.500 imagens/época → 375 lotes/época) rodou **65 épocas** na execução de referência → **24.375 atualizações**. O "~24.000" do contexto bate.

Mas a comparação por **amostras vistas** é ainda mais favorável ao nnU-Net, e o artigo faria bem em usar as duas:

| | atualizações | batch size | amostras apresentadas |
|---|---|---|---|
| U-Net (Phase 3, referência) | 24.375 | 4 (fixo, YAML) | 97.500 |
| nnU-Net 250ep | 62.500 | **a planejar** (§6; ~8–12 esperado) | ~500.000–750.000 |

**Três ressalvas honestas que devem acompanhar o número no artigo, porque um revisor as levanta:**

1. **"Época" no nnU-Net não é uma passada pelo dataset.** São 250 lotes **amostrados aleatoriamente**, independentemente do tamanho do dataset. Com 1.500 casos e batch ~10, uma época nnU-Net ≈ 1,67 passadas. As duas curvas de "época" dos dois modelos **não são comparáveis no eixo x**; qualquer figura que as sobreponha tem de usar atualizações ou amostras, não épocas.
2. **A unidade de treino do nnU-Net é o *patch*, não a imagem.** Se o planejador escolher patch 512×512 (o esperado, §6), patch = imagem inteira e a comparação é direta. Se ele reduzir o patch por causa dos 6 GiB, cada atualização vê um recorte, e isso precisa aparecer na tabela do artigo (vem do `plans.json`, que a D-50 já manda versionar).
3. **Os otimizadores são diferentes e isso é parte do método:** nnU-Net usa SGD com momentum, `initial_lr = 1e-2` e `PolyLRScheduler` sobre `num_epochs` (`nnUNetTrainer.py:153, 553-555`); a U-Net usa Adam 1e-4 com `ReduceLROnPlateau`. Importa porque o `PolyLRScheduler` é parametrizado por `num_epochs = 250`: a taxa chega a zero no fim das 250 épocas. **Encurtar o treino não é "parar antes", é mudar o agendador inteiro** — o que, aliás, é o argumento certo para usar a variante oficial em vez de interromper um treino de 1000 épocas no meio. Bom ponto para o artigo.

### 4.4 Qual checkpoint é usado — e por que a D-40 não tem equivalente aqui

`[VERIFIED: nnUNetTrainer.py:987, 1182-1188; run_training.py:198-203]`

O nnU-Net grava três: `checkpoint_latest.pth` (a cada N épocas), `checkpoint_best.pth` (quando a **EMA do pseudo-Dice de foreground** melhora) e `checkpoint_final.pth` (ao fim). A validação final usa o **`checkpoint_final`** por padrão; `--val_best` troca para o `best`.

O `checkpoint_best` do nnU-Net **não é o análogo do `melhor.pth` da D-40**: o pseudo-Dice vem de apenas **50 lotes aleatórios** por época (`num_val_iterations_per_epoch = 50`), calculado sobre patches com deep supervision ligada, e ainda passa por uma EMA. A U-Net selecionou seu checkpoint pelo Dice sobre o **conjunto de validação inteiro**, em imagem completa. São critérios diferentes, e nenhum ajuste nosso os iguala sem sair do framework.

**Recomendação:** usar o `checkpoint_final` (o default do nnU-Net, o que a literatura publica) e **declarar a diferença de critério de seleção** como mais uma assimetria. Trocar para `--val_best` seria pior: daria a impressão de equivalência com a D-40 sem a ter.

---

## 5. Desligar o pós-processamento

**É mais simples do que o contexto temia: o pós-processamento não é default de nada.** `[VERIFIED: grep por "postprocessing" em nnunetv2/inference/ e nnunetv2/training/ → nenhuma aplicação, só dois comentários]`

- `nnUNetv2_train` **não** aplica pós-processamento. A validação ao fim do treino escreve a segmentação crua do `argmax`.
- `nnUNetv2_predict` **não** aplica pós-processamento.
- O componente conectado só é **determinado** por `nnUNetv2_find_best_configuration` (que chama `determine_postprocessing`, `find_best_configuration.py:157`) e só é **aplicado** pelo comando separado `nnUNetv2_apply_postprocessing`.

**Portanto, "desligar o pós-processamento" = não rodar `nnUNetv2_find_best_configuration` nem `nnUNetv2_apply_postprocessing`.** Nenhuma flag, nenhum patch.

Como isto é uma garantia por **omissão** e não por construção — e o padrão deste projeto é "o que protege é o arquivo não existir, não a disciplina de quem o leria" — o plano deve travá-la por teste: **assertar que não existe nenhum `postprocessing.pkl`, `postprocessing.json` nem `inference_instructions.txt` sob `$nnUNet_results/Dataset501_.../`**, e que o `predicoes.json` desta fase grava `pos_processamento: false` explicitamente. Nota de bônus: `find_best_configuration` também não faz sentido aqui — ele compara configurações e exige resultados de 5 folds, que a D-52 não produz.

---

## 6. VRAM: 6 GiB contra um planejador que mira 8

### 6.1 O mecanismo

`[VERIFIED: default_experiment_planner.py:27, 54-69, 315-378; plan_and_preprocess_entrypoints.py]`

```python
def __init__(self, dataset_name_or_id, gpu_memory_target_in_gb: float = 8, ...)
...
self.UNet_reference_val_2d = 85000000        # proxy de "tamanho de feature map" para 8 GB
self.UNet_reference_val_corresp_GB = 8
self.UNet_reference_val_corresp_bs_2d = 12
self.UNet_min_batch_size = 2
self.max_dataset_covered = 0.05
...
reference = self.UNet_reference_val_2d * (self.UNet_vram_target_GB / 8)
while (estimate / ref_bs * 2) > reference:   # encolhe o patch
    ...
batch_size = round((reference / estimate) * ref_bs)
batch_size = max(min(batch_size, bs_corresponding_to_5_percent), self.UNet_min_batch_size)
```

**O default é 8 GB.** Numa RTX 2060 de 6 GiB isso é OOM provável. O mecanismo oficial de restrição é:

```bash
nnUNetv2_plan_and_preprocess -d 501 -c 2d \
  -gpu_memory_target 5.5 \
  -overwrite_plans_name nnUNetPlans_6GB \
  --verify_dataset_integrity -npfp 4 -np 4
```

O `-overwrite_plans_name` é **obrigatório na prática** (a própria ajuda do argumento diz "best practice"): sem ele o `nnUNetPlans.json` default é sobrescrito, e aí o `-p` de treino e predição deixa de ter significado estável. Com ele, **todos** os comandos seguintes precisam de `-p nnUNetPlans_6GB`. Esquecer o `-p` no `nnUNetv2_train` é um modo de falha caro: ele carrega o plano de 8 GB e estoura — mas só depois de inicializar.

`-pl` (classe de planejador) **não** é o caminho: é para trocar a classe inteira (ex.: planejadores ResEnc) e exigiria código nosso.

### 6.2 O que esperar para 512×512 em 6 GiB — e por que não acreditar nesta seção

`[INFERRED — a aritmética é do fonte, os números são previsão]`

O patch inicial 2D é escalado para área 2048², depois **cortado pela mediana do shape** (`default_experiment_planner.py:268`): com mediana 512×512, o patch inicial é **512×512** com 7 estágios (512/2⁶ = 8 ≥ 4). A trava dos 5% do dataset não morde (1.500 casos × 262.144 px × 0,05 / 262.144 ≈ 75 ≫ 12). Então o que decide é o laço de VRAM: com `reference` reduzida de 85e6 para 58,4e6 (5,5/8), ou o patch encolhe para 384×384 / 448×448, ou o patch fica em 512×512 e o batch cai de ~12 para ~8.

**Não planejar com base nestes números.** A lição da Phase 3 é literal e está no STATE.md: a estimativa de VRAM da U-Net errou por quase 2× (previu 1,92 GiB, mediu 3,76) porque não modelava as ativações guardadas para o backward — e o pico real veio da **validação**, não do treino. O `static_estimate_VRAM_usage` do nnU-Net é pior ainda como preditor: ele devolve `net.compute_conv_feature_map_size(patch_size)`, um **proxy adimensional** calibrado empiricamente contra o hardware do DKFZ, não bytes.

**O plano precisa de uma tarefa de medição dirigida, no molde do 03-07:** rodar `nnUNetv2_train <id> 2d 0 -tr nnUNetTrainer_1epoch -p nnUNetPlans_6GB`, medir `torch.cuda.max_memory_reserved()` (ou `nvidia-smi` em polling) **durante o treino e durante a validação final**, e só então lançar as 250 épocas. É também a medição que converte a estimativa de ~10h da D-53 em número (o contexto já observa que a estimativa da Phase 3 errou 30%, na direção otimista para o usuário — levou menos). Com `nnUNetTrainer_1epoch` o custo dessa medição é de minutos e ela já exercita o caminho inteiro, inclusive a `perform_actual_validation` sobre os 997 casos.

**Atenção à validação final:** `perform_actual_validation` instancia `nnUNetPredictor(..., perform_everything_on_device=True)` (`nnUNetTrainer.py:1340`) — tudo na GPU. Se o pico de VRAM estourar ali, **estoura depois das 250 épocas**, com o treino já gasto. Essa é a razão específica para medir a validação na rodada de 1 época. (O `nnUNetv2_predict` tem `--not_on_device` para esse caso; a validação embutida **não** expõe a flag.)

---

## 7. Saída de inferência e integração com a Phase 5

### 7.1 A boa notícia: não é preciso rodar `nnUNetv2_predict`

`[VERIFIED: run_training.py:198-203, nnUNetTrainer.py:1330-1405]`

`nnUNetv2_train` chama **sempre** `perform_actual_validation` ao final do treino (não é opcional, não há flag para pular). Ela:

- chama `self.do_split()` e prediz **exatamente os `val_keys`** — ou seja, exatamente os 997 da D-52;
- usa `nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True)` — **janela deslizante com janela gaussiana e TTA por espelhamento**;
- grava em `$nnUNet_results/Dataset501_.../nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/fold_0/validation/<CASE_ID>.nii.gz`, em `uint8`, **na geometria original** (reamostrado de volta, crop desfeito, transposição desfeita — `export_prediction.py:24-56`);
- com `--npz`, grava também `<CASE_ID>.npz` (chave `probabilities`, `float`, shape `(n_classes, 1, 512, 512)`) e `<CASE_ID>.pkl` com as propriedades;
- e calcula `validation/summary.json` com métricas próprias contra `nnUNet_preprocessed/.../gt_segmentations/`.

**Recomendação:** usar `--npz`. A U-Net gravou mapa de probabilidade `float32` só na validação (decisão de protocolo do 03-06), e a simetria importa: sem a probabilidade do nnU-Net, a Phase 5 não consegue fazer curva ROC/PR para as duas arquiteturas. E a guarda da D-22 continua intacta, porque o `--npz` só afeta o split de validação — o teste não é predito nesta fase de jeito nenhum.

Se por algum motivo for preciso reproduzir só a validação sem retreinar: `nnUNetv2_train <id> 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB --val --npz` (exige `checkpoint_final.pth` presente). `nnUNetv2_predict` é desnecessário e, para este caso, **pior**: exigiria apontar `-i` para uma pasta com os 997 NIfTI de validação, o que recria à mão a seleção que o `splits_final.json` já faz — e é mais uma chance de errar o conjunto.

Nota: `summary.json` do nnU-Net **não** é a avaliação da Phase 5. Ele usa métricas e convenções próprias (Dice global por caso, sem HD95/ASSD, sem bootstrap, sem as regras da AVAL-02). Serve como verificação de sanidade ("o número está na faixa do Dice 0,84 da U-Net?"), nunca como fonte de resultado do artigo. O plano deve dizer isso em voz alta, porque é um `summary.json` pronto e tentador.

### 7.2 O contrato exato que o conversor precisa cumprir

Lido em `04-experimentos/treinamento/inferencia.py` `[VERIFIED]`:

**Árvore de saída**, com raiz no diretório da execução:

```
<destino>/predicoes/<split>/mascara/<grupo>/<id>.npy          # uint8 em {0,1}, (512,512)
<destino>/predicoes/<split>/probabilidade/<grupo>/<id>.npy    # float32, SÓ split "validacao"
<destino>/predicoes/<split>/predicoes.csv
<destino>/predicoes/<split>/predicoes.json
```

**`predicoes.csv`** — `COLUNAS_PREDICOES`, nesta ordem exata, gravado por `materializar.escrever_csv` (`lineterminator="\n"`):

```
id, grupo, classe, split, caminho_predicao, caminho_probabilidade, area_predita_px
```

Os dois campos de caminho são **relativos ao `<destino>`**, com separador `/` literal (não `os.path.join`), no formato `predicoes/<split>/mascara/<grupo>/<id>.npy`. `caminho_probabilidade` **existe sempre** como coluna e fica **vazio** quando não há — "um CSV que mudasse de forma entre splits obrigaria a Phase 5 a sniffar o cabeçalho". `area_predita_px` é `str(int(mascara.sum()))`.

**`predicoes.json`** — chaves gravadas pela U-Net: `limiar`, `checkpoint`, `epoca_do_checkpoint`, `commit_git`, `versao_torch`, `split`, `n_imagens`, `device`, `determinismo`, `cudnn_deterministic`, `cudnn_benchmark`, `cublas_workspace_config`, `caminho_split_interno`, `probabilidade_gravada`. Gravado com `newline="\n"` explícito e `indent=2`.

**Divergências inevitáveis no `predicoes.json` do nnU-Net, e como tratá-las honestamente:**

| Chave | Valor para o nnU-Net | Por quê |
|---|---|---|
| `limiar` | **`null`**, e **nunca 0,5** | O nnU-Net decide por `argmax` sobre as classes; não há limiar calibrado, e a D-44 não se aplica. Gravar `0.5` afirmaria uma calibração que não houve. A Phase 5 precisa saber distinguir. |
| `epoca_do_checkpoint` | 250 (ou o que o `checkpoint_final.pth` disser) | — |
| `determinismo`, `cudnn_deterministic`, `cudnn_benchmark` | `false`, `false`, **`true`** | Estado **observado**, como já faz a U-Net. O nnU-Net liga `benchmark` de propósito (§9). |
| `arquitetura` / `plans` | acrescentar: `trainer`, `plans_identifier`, `configuration`, `fold`, `patch_size`, `batch_size`, `nnunetv2_versao` | É o equivalente do `unet-base.yaml` citável; a D-50 depende disso |
| `pos_processamento` | `false` | §5 — garantia por omissão precisa virar registro explícito |
| `tta_espelhamento` | `true` | §7.3 |

O `escrever_csv` de `preprocessamento.materializar` e o `registro.py` (escrita atômica `.tmp` + `replace`, proveniência git) devem ser **reusados**, não reimplementados — é o que o `<code_context>` do CONTEXT.md já determina.

### 7.3 ⚠️ Assimetria não prevista: TTA por espelhamento

A validação embutida usa `use_mirroring=True`. A inferência da U-Net (`inferencia.py`) faz **uma única passada**, sem TTA. O nnU-Net, portanto, prediz com augmentação em tempo de teste e a U-Net não.

Isso é parte legítima do método nnU-Net (é assim que ele é publicado), e por isso a recomendação é **mantê-lo e declará-lo** — é a quarta linha de assimetria, junto com canais de entrada (D-49), negativas fixas (D-51) e orçamento de iterações (D-53). Desligá-lo exigiria a variante `nnUNetTrainer_..._NoMirroring` (que existe, em `variants/training_length/nnUNetTrainer_Xepochs_NoMirroring.py`), mas isso mudaria também a **augmentação de treino**, não só a inferência — seria pagar caro pela simetria errada. Vale, porém, um **checkpoint humano**: é decisão de protocolo (afeta um número do artigo), não de implementação.

---

## 8. Windows: o que tem de estar explícito no plano

### 8.1 Variáveis de ambiente

`[VERIFIED: nnunetv2/paths.py]` — a 2.8.1 trocou as variáveis por uma classe `_EnvPath` com resolução **preguiçosa**: `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` (e `nnUNet_extTrainer`, para trainers externos) só são lidas quando usadas, e a ausência levanta `RuntimeError` explicativo em vez de falhar no import. Melhoria real em relação às versões antigas, mas **as três continuam obrigatórias**.

Todas devem apontar para dentro de `TCC_RAIZ_SAIDA` (`C:\dev\uvv\tcc-runs`), por D-12. E, pela regra permanente do projeto (estado de shell não persiste entre chamadas), **toda invocação é uma única chamada de shell**:

```bash
source 01-ambiente/guarda_ambiente.sh \
  && export nnUNet_raw="$TCC_RAIZ_SAIDA/nnunet/raw" \
  && export nnUNet_preprocessed="$TCC_RAIZ_SAIDA/nnunet/preprocessed" \
  && export nnUNet_results="$TCC_RAIZ_SAIDA/nnunet/results" \
  && uv run --group nnunet nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB --npz
```

**Recomendação forte:** criar um `01-ambiente/guarda_nnunet.sh` que faça `source guarda_ambiente.sh` e then exporte as três, falhando fechado no mesmo molde (incluindo a rejeição por substring `OneDrive`). Repetir três `export` em cada comando de um plano de duas dezenas de tarefas é como uma delas vai acabar apontando para o lugar errado. Observação: o grupo `nnunet` é isolado por D-05, então os comandos precisam de `uv run --group nnunet` (ou um `uv sync --group nnunet` prévio com o grupo ativo) — **confirmar o idioma exato do `uv` ao executar**, porque a semântica de `--group` em `uv run` mudou entre versões e isto é `[ASSUMED]`.

### 8.2 Multiprocessing e número de workers

`[VERIFIED: configuration.py, utilities/default_n_proc_DA.py, fingerprint_extractor.py:127, nnUNetTrainer.py:1352]`

- `default_num_processes = 8`, sobrescrito pela env `nnUNet_def_n_proc`.
- `get_allowed_n_proc_DA()` é uma **tabela de hostnames do DKFZ**; qualquer máquina desconhecida cai em `use_this = 12`, limitado por `min(..., os.cpu_count())`. Sobrescrito pela env `nnUNet_n_proc_DA`.
- Todos os pools usam `multiprocessing.get_context("spawn")` explicitamente — o modo do Windows, já correto.

**12 workers de augmentação em paralelo com o treino, numa máquina doméstica, é receita de travamento por RAM** (cada worker `spawn` recarrega torch e o dataset). O plano deve fixar explicitamente, e com valor medido:

```bash
export nnUNet_n_proc_DA=4      # workers de data augmentation no treino
export nnUNet_def_n_proc=4     # pools de pré-processamento e export de segmentação
```

e passar `-npfp 4 -np 4` ao `plan_and_preprocess` (a própria ajuda do `-np` avisa: *"MONITOR RAM USAGE AND DECREASE -np IF YOUR RAM FILLS UP TOO MUCH!"*). Ajustar para cima depois, se a medição de 1 época mostrar folga.

### 8.3 `torch.compile` — já resolvido pelo framework

`[VERIFIED: nnUNetTrainer.py:280-301]` — `_do_i_compile()` retorna `False` em `os.name == 'nt'`, com comentário explícito sobre a ausência de wheels de Triton para Windows. O default "compile ligado" da 2.8 **não** se aplica aqui, e não há nada a desligar. Um risco a menos.

### 8.4 Comprimento de caminho

Os caminhos ficam longos: `$nnUNet_results/Dataset501_AVCTCBleeding2D/nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/fold_0/validation/<CASE_ID>.nii.gz`. Com `C:\dev\uvv\tcc-runs` como raiz (já curta — o projeto saiu do OneDrive justamente por isso) e `CASE_ID` curto, fica bem abaixo dos 260 caracteres. **Mas o nome do dataset e o `-overwrite_plans_name` entram no caminho duas vezes**: manter ambos curtos é decisão de implementação com consequência operacional. `Dataset501_AVCTC2D` e `nnUNetPlans_6GB` são adequados; `Dataset501_BrainStrokeCTv3_Bleeding_Segmentation_2D_Isotropic` não é.

### 8.5 O que mais pode derrubar o processo depois de horas

- **Antivírus do Windows** segurando handle num `.b2nd` sendo escrito pelo pool de export de segmentação. Mitigação: excluir `C:\dev\uvv\tcc-runs` do Defender antes da rodada longa — e isto é ação da usuária, não do agente.
- **A máquina em uso durante o treino.** A margem de VRAM da Phase 3 foi de ~10%; aqui pode ser menor. A nota do 03-07-SUMMARY.md vale igual.
- **Falta de disco.** O `nnUNet_preprocessed` guarda 2.497 casos como `float32` 512×512 + segmentação: da ordem de **2,5–6 GiB** `[INFERRED]`, além do `nnUNet_raw` em NIfTI comprimido. Vale uma checagem de espaço livre antes de começar.

---

## 9. Determinismo e proveniência (D-50 e CLAIM 2024)

### 9.1 ⚠️ O nnU-Net não fixa semente alguma no treino

`[VERIFIED: grep recursivo por `manual_seed|np.random.seed|random.seed(` em todo o pacote 2.8.1 → 2 ocorrências, ambas em scripts de conversão de datasets de terceiros (`Dataset119_ToothFairy2`, `Dataset996_IntegrationTest`). Nenhuma no caminho de treino.]`

E, pior para a reprodutibilidade, `run_training.py:195-197` liga o oposto, deliberadamente:

```python
if torch.cuda.is_available():
    cudnn.deterministic = False
    cudnn.benchmark = True
```

**Consequências que o plano tem de assumir, em vez de tentar contornar:**

1. **O treino do nnU-Net não é reproduzível bit a bit.** Nem a inicialização dos pesos, nem a ordem de amostragem dos patches, nem a augmentação. Rodar duas vezes dá dois modelos.
2. **A D-42 não tem equivalente nesta fase.** O teste de identidade byte a byte que a Phase 3 provou para a U-Net **não pode** ser escrito aqui, e tentar escrevê-lo produziria um teste intermitente — pior que não tê-lo. O plano deve dizer isso explicitamente no lugar onde o teste "deveria" estar, para que a ausência seja uma decisão registrada e não um esquecimento.
3. **A semente 42 do protocolo (D-15) continua valendo onde é nossa:** no sorteio das 750 `Normal` fixas da D-51 (via `treinamento/sementes.fixar_sementes`) e em nada mais do lado do nnU-Net.
4. **O que É reproduzível, e deve ser verificado por teste:** a conversão NIfTI (idempotente byte a byte, no padrão da Phase 2), o `splits_final.json`, o `dataset.json`, e o `dataset_fingerprint.json` (amostragem com `RandomState(1234)` fixo). Também o `plans.json`, desde que o fingerprint e os argumentos sejam os mesmos — **com uma ressalva**: `static_estimate_VRAM_usage` instancia uma rede real em PyTorch; o valor devolvido é o tamanho do feature map, determinístico, então o `plans.json` deve ser estável. `[INFERRED, de confiança média — verificável rodando `nnUNetv2_plan_experiment` duas vezes e comparando hashes; barato, vale a tarefa.]`
5. **Uma rodada só.** Como não há reprodutibilidade, a variância entre sementes não é mensurável sem N rodadas de 10h. O artigo reporta um modelo treinado uma vez, como a U-Net, e declara a ausência de intervalo de confiança **sobre o treino** (os ICs da AVAL-04 são por bootstrap **sobre as imagens**, que continua possível e não é afetado).

### 9.2 Artefatos de proveniência que o nnU-Net produz

| Artefato | Onde | Para que serve | Versionar? |
|---|---|---|---|
| `dataset_fingerprint.json` | `$nnUNet_preprocessed/DatasetXXX/` | Spacings, shapes, e as **estatísticas de intensidade** (§3.3) que definem a normalização | **SIM** (D-50) |
| `nnUNetPlans_6GB.json` | `$nnUNet_preprocessed/DatasetXXX/` | `patch_size`, `batch_size`, `features_per_stage`, `strides`, `normalization_schemes`, `use_mask_for_norm`, `spacing`, `batch_dice`, nome da classe da arquitetura | **SIM** (D-50) — é o `unet-base.yaml` do nnU-Net |
| `dataset.json` | `$nnUNet_raw/` e copiado para `$nnUNet_preprocessed/` | Canais, rótulos, `file_ending` | **SIM** |
| `splits_final.json` | `$nnUNet_raw/` (nosso) e `$nnUNet_preprocessed/` | Critério 2 do ROADMAP | **SIM** |
| `training_log_<data>.txt` | `.../fold_0/` | Loss por época, pseudo-Dice, tempo/época, **e as linhas que provam qual split foi usado** (§2.4) | **SIM** — é texto e é a prova |
| `progress.png` | `.../fold_0/` | Curvas (`nnunet_logger.py:226`) | Figura do artigo; versionar ou copiar para `03-escrita/` |
| `validation/summary.json` | `.../fold_0/validation/` | Dice interno do nnU-Net, **sanidade apenas**, nunca resultado do artigo | Sim, pequeno |
| `checkpoint_final.pth` | `.../fold_0/` | O modelo | **NÃO** — `.gitignore` já exclui `*.pth` |
| `debug.json` | `.../fold_0/` | Hiperparâmetros efetivos do trainer | Sim, pequeno |

**Cuidado com o nome do arquivo de plano no git.** Como o `-overwrite_plans_name` muda o nome (`nnUNetPlans_6GB.json`, não `plans.json`), e a D-50 fala em "`plans.json`", o plano deve copiar para o repositório com nome estável e documentado — por exemplo `04-experimentos/configuracoes/nnunet/plans.json` + `dataset_fingerprint.json` + `dataset.json` + `splits_final.json` — e o SUMMARY deve registrar de qual arquivo original cada um veio. Caso contrário, meses depois, ninguém sabe se o `plans.json` versionado é o de 8 GB ou o de 6.

### 9.3 Resposta ao CLAIM 2024

| Item CLAIM | Como é atendido |
|---|---|
| 23 (versões declaradas) | `nnunetv2==2.8.1` já pinado em `pyproject.toml` com `uv.lock`; versão também gravada no `predicoes.json` |
| 25 (todo hiperparâmetro) | `nnUNetPlans_6GB.json` + `debug.json` + `-tr nnUNetTrainer_250epochs` (`num_epochs=250`, `num_iterations_per_epoch=250`, `initial_lr=1e-2`, SGD + PolyLR, `oversample_foreground_percent=0.33`, `batch_dice=True`) |
| Semente / reprodutibilidade | **Declarar a ausência**: semente 42 vale para a seleção das negativas; o treino do framework oficial não é semeado. Isto é um fato sobre a ferramenta, e um artigo que afirme reprodutibilidade bit a bit do nnU-Net estará errado. |

---

## Don't Hand-Roll

| Problema | Não construir | Usar | Por quê |
|---|---|---|---|
| Escolher patch/batch/profundidade para 6 GiB | Arquitetura e tamanhos à mão | `ExperimentPlanner` com `-gpu_memory_target` | É literalmente o que a SEG-03 pede que seja avaliado. Patch escolhido à mão = "U-Net com cara de nnU-Net" |
| Respeitar o split congelado | Filtrar o dataset, pastas separadas de treino/val, dataset só com 1.500 casos | `splits_final.json` com uma entrada, em `nnUNet_raw` | É o mecanismo oficial, e o `assert` de `_maybe_copy_splits_file` vem de brinde |
| Inferir a validação | Script de inferência próprio ou `nnUNetv2_predict` com `-i` montado à mão | A `perform_actual_validation` que o `nnUNetv2_train` já roda | Prediz exatamente os `val_keys` do split, com as convenções do método, sem risco de o conjunto divergir |
| Normalizar HU | Aplicar as janelas do protocolo e usar `noNorm` | `channel_names: {"0": "CT"}` | A D-49 recusou isso explicitamente |
| NIfTI 2D | Empilhar dimensão dummy, inventar leitor | `SimpleITKIO` + `sitk.Image` 2D | Trata `ndim == 2` nativamente (§1.2) |
| Escrita de CSV / proveniência git / escrita atômica | Reimplementar | `preprocessamento.materializar.escrever_csv`, `treinamento.registro`, `treinamento.proveniencia` | Padrão do projeto; `escrever_csv` já fixa `lineterminator="\n"`, que a Phase 5 espera |
| Leitura do split | `pandas.read_csv` direto | `treinamento.dados.carregar_split` | A guarda da D-22 mora nela; ler o CSV à mão é o caminho pelo qual o teste congelado vaza |

---

## Common Pitfalls

### P1: `fold` diferente de 0 — e não é erro
**O que dá errado:** `nnUNetv2_train ... 1` treina num 80:20 aleatório com `seed=12345+1`. A partição congelada da Phase 2 é ignorada.
**Por que acontece:** o nnU-Net foi feito para 5 folds; `-f 0 1 2 3 4` é o idioma normal da documentação, e o `fold` é posicional, fácil de errar num comando longo.
**Como evitar:** uma única entrada em `splits_final.json` e `0` literal. O teste pós-treino de §2.4 (grep no log por `"This split has 1500 training and 997 validation cases."`) pega.
**Sinal de alerta:** `"I am now creating a random (but seeded) 80:20 split!"` no log.

### P2: Esquecer `-p nnUNetPlans_6GB` no treino ou na predição
**O que dá errado:** carrega o plano de 8 GB (ou nenhum, se não existir) → OOM, ou treino com configuração diferente da versionada pela D-50.
**Como evitar:** não gerar o plano default — passar `-overwrite_plans_name` já no `plan_and_preprocess`, e verificar por teste que `nnUNetPlans.json` **não** existe em `$nnUNet_preprocessed/DatasetXXX/`. Se só existe um plano e ele é o nosso, esquecer o `-p` falha ruidosamente em vez de rodar o errado.
**Sinal de alerta:** o banner `"INFO: You are using the old nnU-Net default plans"` (`run_training.py:145`), que aparece **exatamente quando** `-p` é o default.

### P3: Escrever o spacing real no NIfTI e perder a grade comum
**O que dá errado:** spacings heterogêneos (que é o que a D-27 produz) → nnU-Net reamostra para a mediana → treina em grade diferente da U-Net, com uma interpolação extra na ida e outra na volta.
**Como evitar:** spacing uniforme (1,0; 1,0) — §3.4.
**Sinal de alerta:** `original_median_shape_after_transp` no `plans.json` diferente de `[1, 512, 512]`, ou `patch_size` que não é divisor natural de 512.

### P4: Confundir "época" do nnU-Net com passada pelo dataset
**O que dá errado:** figura comparativa com épocas no eixo x; afirmação de que "ambos treinaram N épocas"; conclusão errada sobre convergência.
**Como evitar:** sempre converter para atualizações ou amostras (§4.3). 1 época nnU-Net = 250 lotes aleatórios, independentemente do tamanho do dataset.

### P5: Publicar o `validation/summary.json` do nnU-Net como resultado
**O que dá errado:** números com definição de Dice, agregação e tratamento de caso vazio diferentes dos da Phase 5; a U-Net não tem equivalente; a tabela do artigo fica incomparável consigo mesma.
**Como evitar:** o `summary.json` é sanidade. Os números do artigo saem **todos** do módulo de avaliação da Phase 5, lendo `predicoes/<split>/mascara/...` das duas arquiteturas pelo mesmo caminho.

### P6: Materializar `imagesTs`
**O que dá errado:** fura a guarda da D-22 por construção — o artefato existe e convida ao `nnUNetv2_predict -i imagesTs` meses depois.
**Como evitar:** o script de conversão **nunca** chama `carregar_split(..., "teste")` (e não conseguiria: a guarda está em `carregar_split`), e um teste assevera que `$nnUNet_raw/DatasetXXX/imagesTs` não existe. Vale também o teste de AST contra o import de `avaliacao/dados_avaliacao.py`, no molde já existente.

### P7: Rodar `nnUNetv2_find_best_configuration` "só para ver"
**O que dá errado:** grava `postprocessing.pkl` e `inference_instructions.txt`. Nada é aplicado automaticamente, mas o artefato passa a existir — e a próxima pessoa segue as instruções.
**Como evitar:** não rodar, e assertar a não-existência (§5).

### P8: VRAM estourando na validação final, depois de 250 épocas
**O que dá errado:** 10h de GPU perdidas no último passo. `perform_actual_validation` roda com `perform_everything_on_device=True` e não expõe flag para mudar.
**Como evitar:** medir o pico da **validação** na rodada de `nnUNetTrainer_1epoch` (§6.2). Se faltar margem, reduzir `-gpu_memory_target` e replanejar **antes** da rodada longa.
**Mitigação se acontecer:** `nnUNetv2_train ... --val --npz` reaproveita o `checkpoint_final.pth`; e `nnUNetv2_predict --not_on_device` é a saída de emergência.

### P9: 12 workers de augmentação travando a máquina
**O que dá errado:** `get_allowed_n_proc_DA()` devolve 12 em hostname desconhecido; com `spawn`, 12 processos carregam torch. RAM acaba, ou o treino fica mais lento que com 4.
**Como evitar:** `nnUNet_n_proc_DA=4` e `nnUNet_def_n_proc=4` explícitos, medidos (§8.2).

---

## Risks to the LOCKED decisions

> Pedido explícito do orquestrador: dizer sem rodeios o que, nas decisões D-49..D-53, é tecnicamente impossível ou silenciosamente diferente do descrito. Nenhuma das cinco precisa ser **reaberta**; três precisam de **uma frase a mais** no artigo, e uma precisa de um checkpoint humano.

| Decisão | Veredito | O que precisa mudar |
|---|---|---|
| **D-49** | **Implementável.** `channel_names: {"0": "CT"}` dispara exatamente a `CTNormalization` descrita. | **Duas adições.** (a) As estatísticas vêm **só dos pixels de hemorragia** (§3.3) — a "janela" efetiva do nnU-Net é estreita e precisa ser citada em HU, lida do fingerprint. (b) "Geometria compartilhada" só é verdade se o spacing for forçado a uniforme (§3.4); com spacing real, o nnU-Net reamostra. **Isto é decisão de protocolo disfarçada de implementação e merece checkpoint humano.** |
| **D-50** | **Implementável e barata.** Todos os artefatos são JSON pequeno. | Nomear os arquivos no repositório de forma estável, já que o `-overwrite_plans_name` muda o nome de origem (§9.2). |
| **D-51** | **Implementável.** Dataset fixo em disco, oversampling de 33% é default do trainer (`oversample_foreground_percent = 0.33`, `nnUNetTrainer.py:155`) e não precisa de nada. | **Uma correção de contagem:** o dataset nnU-Net tem **2.497** casos (1.500 de treino **+ 997 de validação**), não 1.500 — validação vive em `imagesTr` (§1.4). E o fingerprint, logo a normalização, é calculado sobre os 2.497, incluindo a validação. Linha extra nas limitações. |
| **D-52** | **Implementável, e com uma guarda nativa melhor que a prevista** (o `assert` de `_maybe_copy_splits_file`, §2.2). | **A verificação não pode ser por inspeção do arquivo** — três caminhos silenciosos treinam noutra partição com o `splits_final.json` intacto no disco (§2.4). O critério 2 do ROADMAP exige a verificação em três camadas descrita lá, incluindo o grep no log pós-treino. |
| **D-53** | **Correta. O número 62.500 está certo** (`num_epochs=250` × `num_iterations_per_epoch=250`, ambos verificados no fonte) e é conservador: por amostras apresentadas a vantagem é de ~5–7×, não 2,6×. | Três ressalvas metodológicas em §4.3 (época ≠ passada; unidade é o patch; o `PolyLRScheduler` é parametrizado por `num_epochs`, o que é na verdade o **melhor** argumento a favor da variante oficial). A estimativa de ~10h continua sendo estimativa — medir com `nnUNetTrainer_1epoch`. |

**Riscos transversais, não cobertos por nenhuma decisão:**

- **R1 — Sem determinismo.** O treino do nnU-Net não é semeado e `cudnn.benchmark=True` (§9.1). A D-42 não tem análogo. Precisa estar no artigo e o plano **não deve** tentar escrever um teste de identidade byte a byte.
- **R2 — TTA por espelhamento na validação do nnU-Net, ausente na U-Net** (§7.3). Quarta assimetria. Checkpoint humano recomendado.
- **R3 — Critério de seleção de checkpoint diferente** da D-40 (§4.4). Usar `checkpoint_final` e declarar.
- **R4 — Não há limiar calibrado.** O nnU-Net decide por `argmax`; a D-44 não se aplica. `predicoes.json` grava `limiar: null`, e a Phase 5 precisa tratar esse caso. Vale notar a tensão: o limiar calibrado da U-Net (0,30 na execução de referência) é uma otimização que o nnU-Net **não** recebe — uma assimetria que desta vez favorece a U-Net.

### 2D nnU-Net em fatias axiais isoladas: modos de falha conhecidos

`[ASSUMED — conhecimento de treinamento, não verificado nesta sessão contra literatura]`

Duas coisas valem ser ditas, e nenhuma é bloqueante:

1. **Perder contexto 3D é a limitação conhecida** da configuração 2D em TC de crânio — hemorragia subaracnóidea fina e artefato de endurecimento de feixe junto ao osso são os casos em que a fatia isolada é ambígua e o volume não seria. **Mas isto não é escolha nossa:** a base é de cortes axiais isolados, sem `PatientID` nem `StudyInstanceUID` para reagrupar em volumes, e "Modelos 3D / volumes" já está em Out of Scope no REQUIREMENTS.md. A limitação é da base e já está declarada; a configuração 2D é consequência, não decisão.
2. **Oversampling de 33% num dataset 50/50 positivo/negativo.** O `oversample_foreground_percent=0.33` força que ~1/3 dos patches de cada lote sejam centrados em foreground. Com 50% dos casos sem lesão nenhuma, o amostrador tem de desenhar o terço de foreground dos 750 positivos. O efeito líquido é ver as hemorragias mais vezes que a U-Net — o que é a favor do nnU-Net, é parte do método, e a D-51 já decidiu manter. Sem ação; só não confundir com desequilíbrio de dataset no momento de interpretar a AVAL-02.

---

## Standard Stack

### Núcleo

| Biblioteca | Versão | Papel | Por que é a padrão |
|---|---|---|---|
| `nnunetv2` | **2.8.1** | O framework inteiro desta fase | Implementação oficial do método (Isensee et al., Nature Methods 2021); é literalmente o que a SEG-03 exige. 2.8.1 é a **última versão** publicada no PyPI `[VERIFIED: PyPI JSON API, 2026-11-15]` |
| `SimpleITK` | 2.5.7 (já instalado) | Escrita dos NIfTI 2D e leitura das predições | Já é dependência direta do projeto **e** do nnU-Net; é o leitor que trata `ndim==2` nativamente |
| `torch` | 2.14.1+cu130 (já instalado) | — | O nnU-Net 2.8.1 exige `torch>=2.1.2, !=2.9.*` `[VERIFIED: requires_dist no PyPI]` — 2.14.1 satisfaz |

### Trazidas pelo grupo `nnunet`

`[VERIFIED: requires_dist do nnunetv2 2.8.1 no PyPI]` — `acvl-utils>=0.2.6,<0.3`, `dynamic-network-architectures>=0.4.4,<0.5`, `batchgenerators>=0.25.1`, `batchgeneratorsv2>=0.3.2`, `blosc2>=3.3.2`, `nibabel`, `scikit-learn`, `seaborn`, `graphviz`, `tifffile`, `imagecodecs`, `yacs`, `einops`, `requests`.

Três notas operacionais:

- **`blosc2>=3.3.2`** é o formato novo dos dados pré-processados (`.b2nd`). Não afeta nada do que escrevemos, mas é a razão de o `nnUNet_preprocessed` não ser inspecionável com `np.load`.
- **`graphviz`** é usado para plotar a arquitetura da rede no início do treino; falha no Windows sem o binário do Graphviz no PATH, mas o trainer **captura a exceção e segue** (`nnUNetTrainer.py:585-593`: `except Exception as e: self.print_to_log_file("Unable to plot network architecture:")`). Não é bloqueante — só não esperar a figura.
- **O grupo é isolado por D-05.** A resolução conjunta já foi verificada quando o `pyproject.toml` foi escrito, mas `uv sync --group nnunet` ainda não rodou nesta máquina. **Primeira tarefa do plano**, e ela é um ponto de falha real (`seaborn`, `scikit-learn`, `nibabel` são pacotes novos no lock).

**Instalação:**
```bash
source 01-ambiente/guarda_ambiente.sh && uv sync --group nnunet
```

---

## Package Legitimacy Audit

| Pacote | Registro | Idade | Downloads | Repositório | slopcheck | Disposição |
|---|---|---|---|---|---|---|
| `nnunetv2` 2.8.1 | PyPI | Projeto público desde 2022 (12 releases 2.x listados, de 2.4 a 2.8.1) | n/d | github.com/MIC-DKFZ/nnUNet | não executado | **Aprovado** — já pinado em `pyproject.toml` por decisão anterior (D-05); existência e versão confirmadas pela API JSON do PyPI nesta sessão |

**Removidos por veredito `[SLOP]`:** nenhum.
**Sinalizados como suspeitos `[SUS]`:** nenhum.

**slopcheck não foi executado** nesta sessão (exigiria instalar um pacote na máquina da usuária, o que esta tarefa é de pesquisa e não autoriza). O único pacote em questão é o `nnunetv2`, que **não** foi descoberto por busca: ele já estava pinado no `pyproject.toml` por decisão registrada, é a implementação oficial citada na publicação da Nature Methods, e o `requires_dist` foi lido da API oficial do PyPI. As dependências transitivas são resolvidas pelo `uv` contra o `uv.lock` com hashes (REPRO-01). Não há pacote novo escolhido por esta pesquisa.

---

## Project Constraints (de CLAUDE.md)

| Diretriz | Consequência para o plano |
|---|---|
| Idioma **português** em código, comentários, docstrings, commits e docs | Módulos novos em snake_case português (`converter_nnunet.py`, `exportar_predicoes.py`); docstrings citando a seção do protocolo |
| Estilo do código de pipeline (não o dos scripts de auditoria): `from __future__ import annotations`, type hints, validação de pré-condições com exceção específica e valor recebido | Vale para todo módulo novo desta fase |
| `uv` em modo projeto; **toda** invocação é `source 01-ambiente/guarda_ambiente.sh && uv ...` numa única chamada de shell | §8.1 — e é por isso que o `guarda_nnunet.sh` é recomendado |
| Artefatos pesados em `TCC_RAIZ_SAIDA`, nunca no repositório (D-12) | `nnUNet_raw`/`preprocessed`/`results` todos sob `tcc-runs/` |
| `.gitignore` exclui `*.pth`, `*.pt`, `*.ckpt`, `*.onnx` | `checkpoint_*.pth` não entram no git por construção |
| Conventional Commits em português com escopo; **um commit, uma preocupação** | `feat(04):`, `test(04):`, `docs(04):` separados |
| Branch `feature/fase-04-trilha-b-nnu-net-2d`, já criada e ativa; `git fetch` + contagem antes de criar branch, commitar ou mergear | Já na branch certa |
| `uv run pytest` completo antes de mergear | Suíte em 308 testes na Phase 3; a desta fase soma a ela |
| Sem formatter/linter; 4 espaços, aspas duplas | — |
| Testes sem GPU e sem a base real (marcadores `smoke`/`gpu`/`cache` sob `--strict-markers`, fixture `cache_sintetico`) | Os testes desta fase devem rodar sobre o cache sintético; a conversão NIfTI e a geração do `splits_final.json` são perfeitamente testáveis assim |

---

## Validation Architecture

`workflow.nyquist_validation` não está desativado em `.planning/config.json` — seção incluída.

### Framework de teste

| Propriedade | Valor |
|---|---|
| Framework | pytest 9.2.0 (grupo `dev`) |
| Configuração | `[tool.pytest.ini_options]` em `pyproject.toml`; `pythonpath = ["04-experimentos"]`, `testpaths = ["04-experimentos/testes"]`, `addopts = "-q --strict-markers"` |
| Comando rápido | `source 01-ambiente/guarda_ambiente.sh && uv run pytest -q -k nnunet` |
| Suíte completa | `source 01-ambiente/guarda_ambiente.sh && uv run pytest` |

### Requisitos da fase → mapa de testes

| Req | Comportamento | Tipo | Comando | Existe? |
|---|---|---|---|---|
| SEG-03 / crit. 1 | Conversão para NIfTI é **idempotente byte a byte** | unit | `pytest 04-experimentos/testes/test_conversao_nnunet.py -x` | ❌ Wave 0 |
| SEG-03 / crit. 1 | `dataset.json` tem `channel_names == {"0": "CT"}` (espelho validado — um typo cairia em z-score, §3.1) | unit | mesmo arquivo | ❌ Wave 0 |
| SEG-03 / crit. 1 | Mapeamento `case_id` ↔ (`grupo`, `id`) é bijetivo e reversível sobre o CSV real | unit (`cache`) | mesmo arquivo | ❌ Wave 0 |
| SEG-03 / crit. 2 | `splits_final.json` tem `len == 1`; `train`/`val` == IDs do CSV; interseção vazia | unit | `pytest ... test_splits_nnunet.py -x` | ❌ Wave 0 |
| SEG-03 / crit. 2 | **Nenhum** ID do split `teste` aparece no dataset nem no `splits_final.json` (D-22) | unit | mesmo arquivo | ❌ Wave 0 |
| SEG-03 / crit. 2 | `imagesTs` não existe; nenhum módulo da fase importa `avaliacao.dados_avaliacao` (teste de AST, no molde da Phase 2) | unit | mesmo arquivo | ❌ Wave 0 |
| SEG-03 / crit. 2 | **Pós-treino:** log contém `"Using splits from existing split file"` e `"1500 training and 997 validation cases"`; `validation/` tem 997 arquivos | integração (artefato) | `pytest ... test_artefatos_treino.py -x` (pula se a execução não existir) | ❌ Wave 0 |
| SEG-03 / crit. 3 | `predicoes.csv` tem `COLUNAS_PREDICOES` na ordem exata; `.npy` são `uint8` em {0,1} e 512×512; `caminho_probabilidade` nunca ausente como coluna | unit | `pytest ... test_exportar_predicoes.py -x` | ❌ Wave 0 |
| SEG-03 / crit. 3 | `predicoes.json` grava `limiar: null`, `pos_processamento: false`, `tta_espelhamento: true`, versão do nnunetv2, `patch_size`/`batch_size` | unit | mesmo arquivo | ❌ Wave 0 |
| D-45 | Nenhum `postprocessing.pkl` / `inference_instructions.txt` sob `$nnUNet_results` | integração (artefato) | `test_artefatos_treino.py` | ❌ Wave 0 |
| D-51 | O sorteio das 750 `Normal` com semente 42 é reproduzível (duas chamadas, mesma lista) | unit | `test_conversao_nnunet.py` | ❌ Wave 0 |

**Deliberadamente ausente, e a ausência é a decisão:** não há teste de identidade byte a byte das predições do nnU-Net. §9.1 — o framework não é determinístico, e esse teste seria intermitente. O plano deve registrar isso onde o teste "deveria" estar.

### Taxa de amostragem

- **Por commit de tarefa:** `uv run pytest -q -k nnunet`
- **Por merge de onda:** `uv run pytest` (suíte completa, 308+ testes)
- **Portão da fase:** suíte verde antes de `/gsd-verify-work`

### Lacunas de Wave 0

- [ ] `04-experimentos/testes/test_conversao_nnunet.py`
- [ ] `04-experimentos/testes/test_splits_nnunet.py`
- [ ] `04-experimentos/testes/test_exportar_predicoes.py`
- [ ] `04-experimentos/testes/test_artefatos_treino.py` (pula quando a execução real não existe, no molde dos testes marcados `base`)
- [ ] Possível fixture nova em `conftest.py`: um mini-dataset nnU-Net sintético derivado do `cache_sintetico`

---

## Security Domain

Fase de pesquisa local, sem rede, sem autenticação, sem entrada de terceiros. Categorias ASVS de aplicação web (V2 autenticação, V3 sessão, V4 controle de acesso) **não se aplicam**. Duas que se aplicam, e já estão cobertas por decisões existentes do projeto:

| Preocupação | STRIDE | Mitigação |
|---|---|---|
| `id`/`grupo` vindos de CSV compondo caminho de escrita (`../..` escaparia do destino) | Tampering | `configuracao.resolver_contido`, já usado por `inferencia.py` para exatamente isso. O exportador desta fase deve usá-lo, não `os.path.join` nu |
| Desserialização de checkpoint | RCE | `torch.load(..., weights_only=True)` é o padrão travado do projeto (T-03-14). **Nota:** o `nnUNetv2_train` carrega os próprios checkpoints internamente e **não** usamos `torch.load` sobre eles; se algum código nosso vier a abrir um `checkpoint_final.pth`, `weights_only=True` vale igual |
| Validação de entrada (V5) | — | O `dataset.json`, `splits_final.json` e o índice de conversão são **gerados** por código nosso a partir de artefatos versionados, não editados à mão. O espelho validado por teste é a validação |
| Pacote de terceiros (supply chain) | Tampering | `uv.lock` com hashes; `nnunetv2` pinado em `==2.8.1` (REPRO-01) |

---

## Environment Availability

| Dependência | Exigida por | Disponível | Versão | Alternativa |
|---|---|---|---|---|
| `nnunetv2` | tudo | **✗ — não instalado** | — | nenhuma; `uv sync --group nnunet` é a primeira tarefa |
| Python 3.12 | tudo | ✓ | 3.12.15 (venv em `tcc-venv/venv-tcc`) | — |
| PyTorch CUDA | treino | ✓ | 2.14.1+cu130 | — |
| GPU NVIDIA | treino | ✓ | RTX 2060, **6144 MiB** | nenhuma; CPU seria inviável para 250 épocas |
| SimpleITK | conversão NIfTI | ✓ | 2.5.7 | — |
| Cache da Phase 2 | conversão | ✓ | `tcc-runs/preproc/v1`, 6.830 imagens, 5,01 GiB | — |
| `split_interno.csv` | splits | ✓ | congelado em `6c8aa4b` | — |
| Graphviz (binário) | figura da arquitetura | **✗ provável** | — | **Tem**: exceção capturada, treino segue (§Standard Stack) |
| Espaço em disco para `nnUNet_preprocessed` | pré-processamento | **não medido** | — | nenhuma; checar antes de começar |

**Faltando, bloqueante:** `nnunetv2` (resolvido pela primeira tarefa do plano — e ela **é** um ponto de falha: pacotes novos no lock).
**Faltando, com alternativa:** Graphviz (degrada em silêncio, por design do próprio nnU-Net).
**Não medido, a medir antes da rodada longa:** espaço em disco; pico de VRAM; tempo por época.

---

## Assumptions Log

| # | Afirmação | Seção | Risco se errada |
|---|---|---|---|
| A1 | `uv run --group nnunet <comando>` é o idioma correto para executar um console script do grupo isolado | §8.1 | Baixo — erro imediato e ruidoso na primeira tarefa; corrige-se na hora |
| A2 | Patch 512×512 com batch ~8–12 sob `-gpu_memory_target 5.5` | §6.2 | **Médio** — por isso a tarefa de medição com `nnUNetTrainer_1epoch`; nenhum número desta pesquisa deve entrar no plano como fato |
| A3 | `nnUNet_preprocessed` ocupa 2,5–6 GiB | §8.5 | Baixo — checar `df` antes |
| A4 | `grupo` e `id` do CSV não contêm `_`, tornando `Grupo_Id` reversível | §1.3 | **Médio** — quebraria o mapeamento ID↔arquivo em silêncio. **Tem de virar teste sobre o CSV real**, não suposição |
| A5 | O `plans.json` é byte a byte estável entre duas execuções do planejamento | §9.1 | Baixo — verificável em segundos comparando hashes; se falhar, a D-50 versiona o plano da execução que de fato treinou |
| A6 | A limitação conhecida da configuração 2D em TC de crânio é a perda de contexto entre fatias (hemorragia fina, artefato junto ao osso) | §Riscos | Baixo — é afirmação de discussão do artigo, não de implementação; **verificar na literatura antes de escrever a seção de limitações**, não aqui |
| A7 | Os 997 casos de validação do nnU-Net são os mesmos 997 que a Phase 3 inferiu (todo o split `validacao`, sem filtro de classe) | §1.4 | **Médio** — se a U-Net tiver filtrado, a comparação pareada da Phase 5 não fecha. **Verificar no `predicoes.csv` da execução `unet-base-20261114-193853`** antes de planejar |

---

## Open Questions

1. **Spacing uniforme (1,0) ou spacing real no NIfTI?** (§3.4) — **(RESOLVED)**
   - Fechada pela **D-54** (`04-CONTEXT.md`, adendo pós-pesquisa): spacing artificial (1,0; 1,0)
     uniforme, para que a reamostragem do nnU-Net seja no-op e a grade continue compartilhada com
     a U-Net. A ser declarado no artigo, porque um leitor que abra os NIfTI verá spacing fictício.
   - Implementada em `04-01-PLAN.md`, Tarefa 2 (`test_nifti_tem_spacing_uniforme`) e conferida
     sobre a base real em `04-02-PLAN.md`, Tarefa 1, Passo 3
     (`original_median_shape_after_transp == [1, 512, 512]`).
   - Sabe-se: com spacing real e heterogêneo, o nnU-Net reamostra para a mediana e treina noutra grade; as predições voltam a 512×512 de qualquer modo.
   - Não se sabe: se a usuária lê a D-49 ("a geometria é compartilhada") como obrigação sobre a grade de **treino** ou apenas sobre a grade das **predições**.
   - Recomendação: spacing uniforme, e **checkpoint humano** — afeta um parágrafo de métodos do artigo.

2. **Manter o TTA por espelhamento?** (§7.3) — **(RESOLVED)**
   - Fechada pela **D-55**: o TTA por espelhamento fica **ligado**, como quarta assimetria
     deliberada, pela mesma lógica da D-49 — desligá-lo seria avaliar um nnU-Net mutilado.
   - Implementada em `04-03-PLAN.md`, Tarefa 1 (`tta_espelhamento: true` no `predicoes.json`,
     travado por teste) e declarada na lista de assimetrias da Tarefa 3.
   - Sabe-se: `perform_actual_validation` o liga sem flag; desligá-lo exige a variante `_NoMirroring`, que também muda a augmentação de treino.
   - Recomendação: manter (é o método) e declarar como quarta assimetria. **Checkpoint humano.**

3. **Qual o conjunto exato de validação da Phase 3?** (A7) — **(RESOLVED — respondido empiricamente em 2026-11-15)**
   - Lido em `tcc-runs/unet-base-20261114-193853/predicoes/validacao/predicoes.csv`: a U-Net
     inferiu as **997** imagens do split `validacao`, **sem filtro de classe** — 664 `Normal`,
     171 `Ischemia` e 162 `Bleeding` —, batendo exatamente com o `split_interno.csv` congelado.
   - Consequência para o plano: o dataset nnU-Net leva os 997 inteiros para `imagesTr`
     (§1.4), e o pareamento das duas arquiteturas vira teste em `04-03-PLAN.md`, Tarefa 3
     (`test_pareamento_exato_com_as_predicoes_da_unet`), que compara o conjunto de `(grupo, id)`
     dos **dois** `predicoes.csv`. Comparar só contra o CSV congelado provaria menos: provaria
     que cada arquitetura é consistente consigo mesma, não que as duas listas são a mesma lista
     — e é a mesma lista que a avaliação pareada da Phase 5 exige.

4. **O que fazer se a rodada de 1 época mostrar que 250 épocas levam 20h, não 10?** — **(RESOLVED — encaminhada, não decidida pelo planejador)**
   - A recomendação foi adotada: `04-02-PLAN.md` termina num `checkpoint:decision` **bloqueante**,
     com o tempo por época medido e a extrapolação na mão, e três opções explícitas
     (`manter-250`, `reduzir`, `replanejar-vram`). A opção `reduzir` traz escrito o custo que a
     torna cara: 100 épocas dão 25.000 atualizações contra as 24.375 da U-Net, razão de 1,03× —
     o argumento "2,6×" da D-53 deixa de existir. A decisão é da usuária; o planejador só a
     coloca antes do fato irreversível.
   - Sabe-se: a D-53 recusou 500 épocas por custo; 250 era a escolha de ~10h.
   - Não se sabe: se 20h é aceitável, ou se a decisão volta a 100 épocas (variante que existe, 25.000 atualizações — ainda acima das 24.375 da U-Net, mas por uma margem que destrói o argumento "2,6×").
   - Recomendação: **checkpoint humano com o número medido na mão**, antes de lançar a rodada longa. É exatamente o padrão dos 3 checkpoints da Phase 2 e dos 2 da Phase 3: parar antes do fato irreversível.

---

## Sources

### Primárias (confiança ALTA) — fonte 2.8.1 lido diretamente

Sdist oficial `nnunetv2-2.8.1.tar.gz` do PyPI, extraído em diretório temporário isolado. Arquivos lidos:

- `nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py` — `do_split` (596-654), defaults (153-159), checkpointing (987, 1182-1188), `perform_actual_validation` (1330-1405), `_do_i_compile` (280-301), plot de arquitetura (585-593)
- `nnunetv2/run/run_training.py` — CLI completa, `cudnn` (195-197), ordem treino→validação (198-203)
- `nnunetv2/experiment_planning/experiment_planners/default_experiment_planner.py` — `__init__` (26-87), `get_plans_for_configuration` (228-400), `plan_experiment` (415-541), `_maybe_copy_splits_file` (574-589)
- `nnunetv2/experiment_planning/dataset_fingerprint/fingerprint_extractor.py` — `collect_foreground_intensities` (42-88), `analyze_case` (90-112)
- `nnunetv2/experiment_planning/plan_and_preprocess_entrypoints.py` — todos os argumentos de CLI
- `nnunetv2/preprocessing/normalization/{map_channel_name_to_normalization,default_normalization_schemes}.py`
- `nnunetv2/imageio/{reader_writer_registry,simpleitk_reader_writer,natural_image_reader_writer}.py`
- `nnunetv2/inference/export_prediction.py` (1-110), `nnunetv2/inference/predict_from_raw_data.py` (CLI, 812-940)
- `nnunetv2/training/nnUNetTrainer/variants/training_length/nnUNetTrainer_Xepochs.py`
- `nnunetv2/dataset_conversion/generate_dataset_json.py`, `nnunetv2/utilities/utils.py`, `nnunetv2/paths.py`, `nnunetv2/configuration.py`, `nnunetv2/utilities/default_n_proc_DA.py`
- `nnunetv2.egg-info/entry_points.txt` — os 21 comandos de console

### Primárias — API e documentação oficiais

- `https://pypi.org/pypi/nnunetv2/json` — 2.8.1 é a última versão; `requires_python >=3.10`; `requires_dist` completo (consultado 2026-11-15)
- `https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/manual_data_splits.md` (HTTP 200, conteúdo lido)
- `https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md` (HTTP 200)
- `https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/explanation_plans_files.md` (HTTP 200)
- `https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/setting_up_paths.md` (HTTP 200)
- `https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how_to_use_nnunet.md` (HTTP 200)

### Primárias — código do próprio projeto

`04-experimentos/treinamento/{inferencia,geometria}.py`, `04-experimentos/configuracoes/unet-base.yaml`, `04-experimentos/preprocessamento/materializar.py`, `pyproject.toml`, `01-ambiente/guarda_ambiente.sh`, `.planning/{STATE.md,REQUIREMENTS.md}`, `.planning/phases/04-trilha-b-nnu-net-2d/04-CONTEXT.md`

### Terciárias (confiança BAIXA, sinalizadas)

- Modos de falha da configuração 2D em TC de crânio (§Riscos, item 2D) — conhecimento de treinamento, **não verificado** nesta sessão. Marcado A6.

---

## Metadata

**Confiança por área:**

| Área | Nível | Razão |
|---|---|---|
| Formato do dataset e `dataset.json` | **ALTA** | Schema e leitores lidos no fonte da 2.8.1 |
| Imposição do split (D-52) | **ALTA** | `do_split` e `_maybe_copy_splits_file` lidos linha a linha, incluindo os 3 modos de falha silenciosa |
| Normalização (D-49) | **ALTA** | Mapeamento de `channel_names`, `CTNormalization` e o extrator de fingerprint lidos |
| Aritmética da D-53 | **ALTA** | `num_epochs=250` e `num_iterations_per_epoch=250` literais no fonte; contagem da U-Net derivada do YAML e do STATE.md |
| Pós-processamento desligado | **ALTA** | Grep exaustivo: não há aplicação em nenhum caminho de treino ou inferência |
| Determinismo (ausência de) | **ALTA** | Grep exaustivo por sementes + `cudnn.benchmark=True` explícito |
| Integração com a Phase 5 | **ALTA** (contrato) / **MÉDIA** (shape exato do `.npz`) | `inferencia.py` lido na íntegra; o formato do `.npz` foi lido em `export_prediction.py` mas não executado |
| VRAM e patch/batch concretos | **BAIXA** | Aritmética do planejador verificada; os **números** são previsão, e a Phase 3 já mostrou que previsão de VRAM erra por 2× |
| Tempo de treino (~10h da D-53) | **BAIXA** | Estimativa herdada do contexto, não medida. Medir antes de lançar |
| Modo de falha de 2D em TC de crânio | **BAIXA** | Conhecimento de treinamento, não verificado |

**Data da pesquisa:** 2026-11-15
**Válido até:** ~2026-12-15 (30 dias). A `nnunetv2` 2.8.1 é a última release; se uma 2.9 sair antes da execução, **revalidar** `do_split`, os nomes das variantes de trainer e os argumentos do planejador — os três já mudaram entre versões 2.x.
