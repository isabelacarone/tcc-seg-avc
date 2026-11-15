# Phase 3: Trilha B — U-Net de Referência · Pesquisa

**Pesquisado:** 2026-11-12
**Domínio:** segmentação binária 2D em TC de crânio; PyTorch 2.14.1+cu130; RTX 2060 6 GB; Windows 11
**Confiança geral:** ALTA — as respostas centrais (VRAM, AMP, determinismo) foram **medidas nesta máquina**, não estimadas

---

## Sumário

A pergunta mais cara desta fase — "cabe em 6 GB?" — foi respondida por medição direta na
RTX 2060 do projeto, com a arquitetura exata da D-31/D-33/D-34 (5 downsamples, base 32,
InstanceNorm afim, entrada 2×512×512, batch 4, AMP ligada): **pico de 1,92 GiB alocados /
2,05 GiB reservados, 20,6 M parâmetros**. Não é marginal — é confortável. Nenhum dos
"alavancadores" previstos na pergunta (channels_last, gradient checkpointing, batch 2 +
acumulação) é necessário; `batch_size: 4` do YAML fica intocado, e há folga até para
`batch_size: 8` se a usuária quiser. Até sem AMP o treino cabe (3,59 GiB alocados / 4,77
reservados), o que dá uma rota de contingência trivial caso a AMP apresente qualquer
instabilidade numérica.

A segunda surpresa boa: **o PyTorch 2.14 já protege o Dice da D-31 contra underflow/overflow
em fp16 sem nenhuma intervenção**. `F.softmax` e `F.cross_entropy` estão na política fp32 do
autocast — medido: dentro de `torch.amp.autocast("cuda")` os logits são `float16` mas a saída
do softmax é `float32`, e a perda Dice sai bit a bit igual à versão fp32 pura. O risco é real
se alguém burlar isso (a soma do mapa de probabilidade em fp16 puro mede `inf`, porque
524.375 > 65.504), mas `PerdaCombinada` **como está escrita** não precisa de nenhuma mudança
nem de ser chamada fora do autocast.

A terceira: **o determinismo da D-42 não restringe a arquitetura**. Com
`torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8` +
`cudnn.deterministic=True`/`benchmark=False`, todas as operações da U-Net — incluindo
`ConvTranspose2d` no **backward** — rodaram sem levantar
`no deterministic implementation`, e duas inferências consecutivas deram arrays byte a byte
idênticos. Logo a escolha entre `ConvTranspose2d` e `Upsample+Conv` é livre e pode ser feita
por outro critério (aqui: ConvTranspose2d, por ser o padrão do nnU-Net 2D e por ter medido
**menos** memória que a interpolação — 1,92 contra 2,14 GiB).

**Recomendação primária:** implementar a U-Net no repositório com `ConvTranspose2d`,
InstanceNorm afim, `bias=False` nas convoluções seguidas de norma, batch 4 com AMP, e
concentrar o esforço de planejamento não na arquitetura (que é barata e já está medida) mas
em três contratos: (a) a **correção do falso bloqueio do 02-06** e a discrepância real do YAML, (b) o **módulo de
métricas compartilhado** com a Phase 5, e (c) o **conteúdo do checkpoint**.

---

<user_constraints>
## Restrições do Usuário (do 03-CONTEXT.md)

### Decisões travadas (D-31 a D-46)

- **D-31:** U-Net escrita no repositório, encoder/decoder clássico (Ronneberger), sem pesos
  pré-treinados. Recusados `segmentation_models_pytorch` e `MONAI UNet`.
- **D-32:** `modelo.canais_entrada` corrigido de 1 para 2 (uma janela por canal, D-28).
- **D-33:** InstanceNorm, não BatchNorm. Recusada GroupNorm.
- **D-34:** 5 níveis de downsampling, base 32 canais (32→64→128→256→512).
- **D-35:** A U-Net treina apenas em `Bleeding` (750 no treino). Filtrar por
  `classe == "Bleeding"`, **não** por `alvo_trilha_b` (que também marca `Ischemia`).
- **D-36:** `Normal` entra no treino em proporção fixa 1:1 com as positivas (750/época),
  sorteadas pelo gerador semeado com 42. A proporção é hiperparâmetro do YAML versionado.
- **D-37:** As Normais são **resorteadas a cada época**, com determinismo preservado via
  gerador derivado da semente do protocolo.
- **D-38:** Validação com papel duplo: **Dice médio nas 162 `Bleeding`** é a métrica de parada
  e de seleção; a **taxa de falso positivo nas 664 `Normal`** é registrada ao lado, **sem**
  entrar no critério de parada. A validação **não** é amostrada.
- **D-39:** Augmentação geométrica conservadora: flip horizontal, rotação ±10°, escala ±10%,
  aplicados ao **par** imagem+máscara pela mesma transformação, máscara por vizinho mais
  próximo. Cada transformação e sua probabilidade vão para o YAML. **Recusada augmentação de
  intensidade** (altera HU, fisicamente calibrado).
- **D-40:** O modelo final é o checkpoint de melhor Dice de validação; `paciencia_parada: 15`.
  A seleção **nunca** usa o teste.
- **D-41:** Dois checkpoints por execução: `melhor.pth` e `ultimo.pth`, em
  `<raiz_saida>/<execucao>/`.
- **D-42:** Determinismo bit a bit **na inferência**, via `torch.use_deterministic_algorithms(True)`
  e cuDNN determinístico, **provado por teste que roda duas vezes e compara byte a byte**.
  **Não** se exige determinismo bit a bit no treino.
- **D-43:** Binarização por limiar de probabilidade calibrado **exclusivamente nas 162
  `Bleeding` da validação**, não por `argmax`.
- **D-44:** O limiar é artefato da execução, não do YAML. Grava-se o limiar escolhido **e a
  curva inteira** junto do checkpoint.
- **D-45:** **Nenhum pós-processamento morfológico** nas máscaras preditas.
- **D-46:** Smoke test de CPU como teste de pytest com marcador próprio: ~8 imagens, 2 épocas,
  `device="cpu"`, percorrendo treino → checkpoint → inferência → máscara.

### Discrição do Claude (planner/researcher decidem)

Agendamento da taxa de aprendizado; inicialização de pesos; upsampling por transposed conv vs.
interpolação+conv; granularidade do `n_workers` no Windows; grade exata de limiares da D-44.

### Ideias deferidas (FORA DE ESCOPO)

Encoder pré-treinado (ImageNet); saída multiclasse; um experimento por janela; lacuna 2 vs. 3
canais (Phase 6); pós-processamento morfológico; determinismo bit a bit no treino.

</user_constraints>

---

<phase_requirements>
## Requisitos da Fase

| ID | Descrição | Suporte da pesquisa |
|----|-----------|---------------------|
| **SEG-01** | U-Net de referência treina na segmentação de hemorragia usando a `PerdaCombinada` já implementada | §Arquitetura (§8 abaixo) fixa a U-Net exata e mede que ela cabe; §AMP prova que a `PerdaCombinada` **não precisa de alteração** sob autocast; §Composição dos lotes resolve D-35/D-36/D-37 |
| **SEG-02** | Loop de treino registra curvas de perda/métricas, salva checkpoints fora do sync e aplica critério de parada | §Registro e colunas novas de `COLUNAS_METRICAS`; §Conteúdo do checkpoint; §Parada antecipada; a infraestrutura da D-13 (`criar_execucao`, `registrar_metricas_da_epoca`) já existe e só precisa ser chamada na ordem certa |
| **SEG-04** | Inferência determinística gera máscaras preditas para validação e teste, prontas para o módulo de avaliação | §Determinismo (receita medida, repetibilidade byte a byte confirmada); §Formato das máscaras preditas; §Métricas compartilhadas com a Phase 5. **Nesta fase a inferência roda só sobre validação** — o teste é da Phase 5, pelo ponto de entrada `avaliacao/` |

</phase_requirements>

---

## ⚠️ Correção do orquestrador: o "bloqueio" não existe (ler antes de planejar)

**Esta seção substitui o bloqueio que a pesquisa reportou.** O pesquisador leu uma árvore de
trabalho desatualizada e concluiu que o plano 02-06 não tinha sido executado. **Foi.** A causa
foi de branch, não de código: a `feature/fase-03-*` nasceu de uma `master` anterior ao merge do
PR #2, então os arquivos da Phase 2 realmente não estavam no disco quando a pesquisa rodou. A
branch foi rebaseada sobre a `master` já mergeada (`354bc50`) e tudo está presente
`[VERIFIED: ls + git ls-tree, 2026-11-13]`:

| Artefato que a Phase 3 consome | Estado real (após o rebase) |
|---|---|
| `04-experimentos/treinamento/dados.py` (`carregar_split`, `RegistroSplit`) | **EXISTE** |
| `04-experimentos/avaliacao/dados_avaliacao.py` | **EXISTE** |
| `02-dados/splits/split_interno.csv` / `split_externo.csv` / `exclusoes.csv` / `estratos.json` | **EXISTEM** (congelados em `6c8aa4b`) |
| Teste AST `test_nenhum_modulo_de_treinamento_importa_avaliacao` | **EXISTE** (`04-experimentos/testes/test_dados.py`) |
| Cache materializado em `tcc-runs/preproc/v1` | **EXISTE** (6.830 imagens) |

**Nada bloqueia a Phase 3.** Onde o resto deste documento disser que um artefato "nasce no
02-06", "ainda vai nascer" ou "bloqueia a fase", leia como **já existente e congelado** — o
planner deve programar contra o arquivo real, não contra a especificação do `02-06-PLAN.md`.

As contagens continuam valendo, e agora são **medidas**, não projeções `[VERIFIED: contagem do
CSV congelado]`: treino 750 `Bleeding` / 791 `Ischemia` / 3.098 `Normal`; validação 162 / 171 /
664; teste 162 / 168 / 664. **Mesmo assim nenhum desses números deve virar constante de
código** — a recomendação original do pesquisador segue correta pelo motivo certo: a contagem
sai do CSV, e um número embutido vira mentira silenciosa se o CSV mudar.

### ⚠️ Discrepância real encontrada na verificação (o planner PRECISA tratar)

`04-experimentos/configuracoes/unet-base.yaml` aponta para dois arquivos que **não existem e
nunca existiram**:

```yaml
dados:
  split_treino: 02-dados/splits/treino.csv        # NÃO EXISTE
  split_validacao: 02-dados/splits/validacao.csv  # NÃO EXISTE
```

A partição congelada é **um arquivo único com coluna `split`** (`split_interno.csv`), não dois
arquivos separados — é exatamente assim que `carregar_split(caminho_csv, split)` foi escrita.

É o mesmo defeito do `canais_entrada: 1` que a D-32 corrigiu, e pela mesma causa: campo escrito
no YAML antes da decisão correspondente, **nunca lido por nenhum código até agora**, porque a
Phase 3 é a primeira consumidora da seção `dados:`. Não invalida nenhum número já produzido.

**Correção a planejar:** substituir as duas chaves por uma só, apontando para
`02-dados/splits/split_interno.csv`, com o rótulo do split (`treino`/`validacao`) passado como
argumento — que é o contrato que `carregar_split` já impõe e que a guarda da D-22 depende. O
planner deve tratar isso como tarefa explícita, não como ajuste incidental: o YAML é artefato
citável do artigo (CLAIM 2024, item 25).

---

## Mapa de Responsabilidade Arquitetural

| Capacidade | Camada primária | Camada secundária | Justificativa |
|------------|-----------------|-------------------|---------------|
| Leitura do cache `.npy` (HU + máscara) | `Dataset` (`treinamento/`) | worker do DataLoader | O cache já está em 512×512; `np.load` com `mmap_mode=None` é ~95× mais barato que o DICOM (medido no 02-05) |
| Janelamento HU → 2 canais | `Dataset`, via `imagem.montar_canais` | — | Janela é parâmetro do YAML (D-28); **não** materializada em disco, por decisão do 02-05 |
| Augmentação geométrica (D-39) | `Dataset`, **sobre HU**, antes de `montar_canais` | — | Ver §Augmentação: interpolar HU é fisicamente definido; interpolar valor já clipado em [0,1] não é |
| Sorteio 1:1 de negativas por época (D-36/D-37) | `Sampler` (`torch.utils.data.Sampler`) | gerador semeado no processo **principal** | O sorteio tem de ocorrer no processo pai, nunca no worker — ver §Sampler |
| Perda | `treinamento/perdas.py` (já pronto) | — | Consumido sem alteração |
| Métricas de validação (Dice por imagem, FP em negativa) | **`treinamento/metricas.py` (novo)** | importado pela Phase 5 | A guarda proíbe `treinamento → avaliacao`; a direção inversa é permitida. Ver §Métricas |
| Registro de curvas/proveniência | `treinamento/registro.py` (já pronto, com colunas novas) | — | D-13/D-14 já implementadas |
| Calibração de limiar (D-43/D-44) | fim do treino, dentro do laço de treino | artefato JSON na pasta da execução | Vê só validação; a Phase 5 lê o valor pronto |
| Inferência determinística (SEG-04) | script/módulo de inferência em `treinamento/` | — | Nesta fase lê apenas `validacao`; a Phase 5 reusa com `dados_avaliacao` |

---

## 1. Orçamento de VRAM — **medido**, não estimado

Medição executada em 2026-11-12 na RTX 2060 do projeto (6,00 GiB totais), com torch
2.14.1+cu130, 2 passos completos de `forward → backward → optimizer.step`, Adam, entrada
`(N, 2, 512, 512)` `[VERIFIED: medição local]`:

| Config | Parâmetros | Pico alocado | Pico reservado |
|---|---|---|---|
| **bs 4, AMP, ConvTranspose2d, 5 níveis** ← o da D-34 | 20,61 M | **1,92 GiB** | 2,05 GiB |
| bs 4, **sem AMP**, ConvTranspose2d, 5 níveis | 20,61 M | 3,59 GiB | 4,77 GiB |
| bs 2, AMP, ConvTranspose2d, 5 níveis | 20,61 M | 1,10 GiB | 1,20 GiB |
| bs 4, AMP, ConvTranspose2d, **channels_last** | 20,61 M | 1,92 GiB | 2,09 GiB |
| bs 4, AMP, **Upsample+Conv1×1**, 5 níveis | 19,30 M | 2,14 GiB | 2,35 GiB |
| bs 4, AMP, ConvTranspose2d, **4 níveis** | 7,76 M | 1,71 GiB | 1,95 GiB |

**Conclusões acionáveis:**

1. **Não há aperto de VRAM.** 1,92 GiB de pico contra 6 GiB disponíveis. Nenhuma das
   alavancas pedidas na pergunta é necessária: **não** usar gradient checkpointing, **não**
   reduzir para batch 2, **não** introduzir acumulação de gradiente. `treino.batch_size: 4`
   permanece como está no YAML — a mudança menos invasiva é mudança nenhuma.
2. **`channels_last` não ajuda aqui** (1,92 → 1,92 GiB; reservado piora marginalmente). É
   ganho de throughput em Tensor Cores, não de memória, e acrescenta uma conversão de layout
   a explicar. Recomendação: **não adotar**, e se a usuária quiser velocidade, medir antes.
3. **Sem AMP também cabe** (3,59 GiB alocados). Isso transforma `usar_amp` numa chave de
   contingência de verdade: se qualquer instabilidade numérica aparecer, `--set
   treino.usar_amp=false` continua rodando na mesma GPU, só mais devagar.
4. **ConvTranspose2d custa menos memória que Upsample+Conv** nesta configuração (1,92 vs.
   2,14 GiB), ao contrário da intuição comum. Mais um argumento para a §8.
5. Há folga para `batch_size: 8` (~3,4 GiB estimados por extrapolação linear do par bs2/bs4)
   `[ASSUMED — extrapolado, não medido]`. **Não** mudar: `batch_size: 4` já está no YAML
   citável e a D-33 justificou a InstanceNorm *por causa* do lote pequeno; mexer agora
   reabriria a D-33 sem ganho.

**Nota para o planner:** o script de medição é reprodutível e vale como tarefa de verificação
do plano 03-02 (medir `torch.cuda.max_memory_allocated()` ao fim da época 1 e registrá-lo no
JSONL de métricas — custo zero e vira dado do artigo).

---

## 2. AMP em torch 2.14 — a API atual e o não-problema do Dice em fp16

### API correta `[VERIFIED: execução local em torch 2.14.1]`

```python
from torch.amp import GradScaler, autocast

escalonador = GradScaler("cuda", enabled=usar_amp)   # NÃO torch.cuda.amp.GradScaler
...
otimizador.zero_grad(set_to_none=True)
with autocast("cuda", enabled=usar_amp):             # NÃO torch.cuda.amp.autocast()
    logits = modelo(entrada)
    perda, termos = criterio(logits, alvo, detalhar=True)
escalonador.scale(perda).backward()
escalonador.step(otimizador)
escalonador.update()
```

`torch.cuda.amp.autocast` / `torch.cuda.amp.GradScaler` estão depreciados desde o 2.4 em favor
de `torch.amp.*` com o device como primeiro argumento `[CITED: pytorch.org/docs/stable/amp.html]`.
O `enabled=` permite que o mesmo código rode no smoke test de CPU da D-46 sem ramificação:
com `enabled=False` o `GradScaler` vira passagem direta.

### O Dice em fp16 **não** subestima — medido

A preocupação é legítima em tese: com lesão mediana de 0,7% da imagem, a soma do mapa de
probabilidade sobre 4×512×512 pixels **estoura** o fp16. Medido com a `DiceLossSuave` exata do
repositório `[VERIFIED: medição local]`:

| Cenário | Resultado |
|---|---|
| `F.softmax(logits.half(), dim=1)[:,1].sum()` em fp16 puro | **`inf`** (524.375 > 65.504, o máximo do fp16) |
| `F.softmax(...)` **dentro** de `autocast("cuda")` | dtype de saída **`float32`** |
| `PerdaCombinada`-equivalente dentro do autocast | `0.999871551990509`, dtype `float32` |
| Mesma perda em fp32 puro | `0.999871551990509` — **idêntico** |

Causa: `softmax` e `cross_entropy` estão na **política fp32 do autocast** do PyTorch (são
operações sensíveis a precisão, autopromovidas) `[CITED: pytorch.org/docs/stable/amp.html
§"CUDA Ops that can autocast to float32"]`. Os logits chegam em `float16` (a convolução é fp16),
o softmax promove para `float32`, e toda a soma do Dice acontece em fp32.

**Portanto:** `PerdaCombinada` **não precisa de alteração** e **não precisa ser chamada fora do
autocast**. O planner não deve inventar um `with autocast(enabled=False)` em volta da perda —
seria código defensivo contra um problema que a biblioteca já resolve, e esconderia a razão.

**O que vale testar mesmo assim** (barato, e é exatamente a classe de regressão que mataria um
resultado em silêncio): um teste que afirme
`F.softmax(logits, dim=1).dtype == torch.float32` dentro do autocast, e que a perda sob AMP
esteja a menos de `1e-5` da perda fp32 para uma lesão de 56 px (a menor da base,
`Bleeding/12817`). Se uma versão futura do torch mudar a política, o teste quebra em vez de o
Dice degradar.

**Pegadinha real da AMP que sobra:** `escalonador.step(otimizador)` pode **pular** o passo
quando detecta `inf`/`nan` nos gradientes. Um contador de passos pulados deve ir para o JSONL
— se vários forem pulados por época, o treino está instável e o número do artigo veio de menos
atualizações do que o log de épocas sugere.

---

## 3. Determinismo (D-42) — receita medida e o que ela **não** restringe

### Receita `[VERIFIED: execução local em torch 2.14.1 + RTX 2060]`

```python
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # ANTES de importar torch
import torch
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

**Restrição dura que o código não mostra:** `CUBLAS_WORKSPACE_CONFIG` é lido pelo cuBLAS na
**inicialização**, como o `PYTHONHASHSEED` já documentado em `sementes.py`. Defini-lo depois de
`import torch` pode não ter efeito e `use_deterministic_algorithms(True)` então levanta
`RuntimeError` em operações que usam cuBLAS `[CITED: pytorch.org/docs/stable/notes/randomness.html]`.
Num **script de inferência** isso é fácil (definir no topo, antes dos imports); num **teste de
pytest** não é — o `torch` já foi importado pelo conftest/coleta. Duas saídas, nesta ordem de
preferência:

1. O teste da D-42 roda a inferência em **subprocesso** (`subprocess.run` do script de
   inferência, duas vezes, comparando os `.npy` byte a byte). É o que prova o critério 3 do
   ROADMAP de verdade: prova o **ponto de entrada**, não uma função.
2. Alternativa, se o custo de subprocesso incomodar: o módulo de inferência expõe uma função
   `fixar_determinismo()` que define a variável **e** verifica
   `os.environ.get("CUBLAS_WORKSPACE_CONFIG")`, levantando `RuntimeError` explicativo se ela
   já estiver com outro valor (falha fechada, D-18).

### O que falha sob determinismo estrito — **nada do que esta U-Net usa**

Testado sob `use_deterministic_algorithms(True)`, forward **e** backward, em CUDA
`[VERIFIED: medição local]`:

| Operação | forward | backward |
|---|---|---|
| `Conv2d` | OK | OK |
| **`ConvTranspose2d`** | OK | **OK** |
| `max_pool2d` | OK | OK |
| `interpolate(mode="nearest")` | OK | OK |
| `interpolate(mode="bilinear")` | OK | OK |
| `InstanceNorm2d(affine=True)` | OK | — |
| `softmax` | OK | — |

E a prova direta: **duas inferências consecutivas do mesmo módulo sobre a mesma entrada deram
arrays byte a byte idênticos** (`np.array_equal(a, b) == True`).

**Consequência para a D-42 e para a §8:** a preocupação de que o determinismo forçasse
`Upsample+Conv` em vez de `ConvTranspose2d` **não se confirma no torch 2.14**. (Historicamente
`ConvTranspose2d` backward era o caso clássico de não-determinismo em cuDNN; `cudnn.deterministic=True`
seleciona o algoritmo determinístico.) A escolha de upsampling fica livre — e como o backward
também é determinístico, nem o treino ficaria impedido, caso a D-42 seja um dia estendida.

**Colisão com `fixar_sementes` (D-15):** `sementes.fixar_sementes` define deliberadamente
`cudnn.benchmark = True` e `cudnn.deterministic = False`, e a docstring do módulo diz em letras
maiúsculas para **não** trocar isso sem reabrir a D-15. O script de inferência precisa então
chamar `fixar_sementes(...)` **e depois** sobrescrever os dois flags, com comentário citando
D-42 vs. D-15. Esconder isso dentro de `sementes.py` seria contradizer a docstring; o lugar
certo é uma função `fixar_determinismo()` no módulo de inferência, explicitamente documentada
como "complementa `fixar_sementes` só na inferência (D-42), não no treino (D-15)".

**Determinismo também depende do DataLoader:** na inferência, usar `shuffle=False`, ordem de
iteração derivada da ordem do CSV (que é ordenada por `(grupo, id)`), e `num_workers=0` ou o
par `worker_init_fn=semear_worker` + `generator=` já exigido por `sementes.py`. Com `shuffle=False`
e sem augmentação, `num_workers>0` não quebra o determinismo (a ordem do `Sampler` sequencial é
preservada pelo DataLoader), mas `num_workers=0` na inferência é mais simples e o custo é
irrelevante numa passada.

---

## 4. Sampler com resorteio por época (D-36/D-37) reprodutível no Windows

### O desenho

```python
class AmostradorBalanceado(Sampler[int]):
    """1:1 positivas/negativas por época, negativas resorteadas (D-36, D-37).

    Determinismo (D-37): a semente de CADA época é derivada da semente do
    protocolo pela regra `semente_base + epoca`, não de um gerador que
    "avança" — assim retomar na época 80 (D-41) reproduz exatamente o mesmo
    sorteio da execução original, que um gerador com estado interno NÃO
    garantiria.
    """
    def __init__(self, indices_positivos, indices_negativos, proporcao, semente_base):
        ...
        self._epoca = 0
    def definir_epoca(self, epoca: int) -> None:
        self._epoca = epoca
    def __iter__(self):
        gerador = np.random.default_rng(self._semente_base + self._epoca)
        n = int(round(len(self._positivos) * self._proporcao))
        if n > len(self._negativos):
            raise ValueError(...)        # falha fechada, D-18
        sorteadas = gerador.choice(len(self._negativos), size=n, replace=False)
        indices = [*self._positivos, *(self._negativos[i] for i in sorted(sorteadas))]
        ordem = gerador.permutation(len(indices))
        return iter([indices[i] for i in ordem])
    def __len__(self):
        return len(self._positivos) + int(round(len(self._positivos) * self._proporcao))
```

### Por que `semente_base + epoca` e não um gerador com estado

O padrão `set_epoch` do `DistributedSampler` existe exatamente por isso `[CITED:
pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler.set_epoch]`.
Com um `torch.Generator` persistente, o sorteio da época N depende de quantos números foram
consumidos antes — e a D-41 prevê **retomar um treino interrompido na época 80**, caso em que
o estado do gerador não seria o mesmo. Derivar da época torna cada época independentemente
reproduzível. O laço de treino chama `amostrador.definir_epoca(epoca)` **antes** de iterar o
DataLoader; esquecer essa chamada congelaria as negativas e silenciosamente violaria a D-37 —
vale um teste (`duas épocas consecutivas produzem conjuntos de negativas diferentes; a mesma
época duas vezes produz o mesmo conjunto`).

### A pegadinha do `num_workers > 0` no Windows (spawn)

`[VERIFIED: pytorch.org/docs/stable/notes/randomness.html + sementes.py §semear_worker]`

- No Windows **cada worker é um processo novo via `spawn`**, não um fork: não herda o estado de
  `random`/`numpy` do pai. `sementes.semear_worker` já resolve isso para a **augmentação**,
  derivando de `torch.initial_seed()` dentro do worker.
- Mas o **Sampler roda no processo principal**, não nos workers — o DataLoader envia índices
  aos workers. Logo o sorteio das negativas é imune ao problema de spawn, desde que use um RNG
  próprio (`np.random.default_rng(...)`) e não o estado global. **Usar `default_rng` local, não
  `np.random.choice` global**, é a diferença entre reprodutível e "reprodutível se nada mais
  consumir o RNG global".
- Consequência oposta para a **augmentação**: ela roda no worker, e com `semear_worker` a
  semente do worker deriva do `generator` do DataLoader, que por sua vez avança a cada época.
  Isso é desejável (augmentação diferente a cada época) **e** reprodutível desde que o
  `generator` venha de `fixar_sementes` e nada fora do DataLoader o consuma.
- **Custo de spawn no Windows:** cada worker reimporta `torch` (~1–3 s) a cada época se
  `persistent_workers=False`. Com ~1.500 amostras/época e 375 lotes, isso é overhead real.
  Recomendação: `persistent_workers=True` e `num_workers=4` (o valor já no YAML), com
  `pin_memory=True`. **Atenção:** com `persistent_workers=True` o `__iter__` do Sampler
  continua sendo chamado no pai a cada época, então a D-37 segue valendo.
- `n_workers` no Windows: 4 é razoável para um Ryzen/i5+ com `np.load` de 512 KiB por amostra.
  **Não** subir sem medir — RAM de spawn × 4 processos × torch não é grátis. Se o treino ficar
  limitado por CPU, medir com `n_workers` em {0, 2, 4, 8} e registrar o tempo por época.

---

## 5. Augmentação (D-39) — hand-rolled com `scipy.ndimage`, **sobre HU**

### Recomendação: hand-rolled com `scipy.ndimage.affine_transform`

| Opção | Veredito |
|---|---|
| **`scipy.ndimage` (hand-rolled)** | **RECOMENDADO.** `scipy==1.18.1` já é dependência direta pinada e já é usado em `imagem.py` (`binary_dilation`, `label`); `geometria.py` já faz reamostragem no mesmo espírito, com `order=1` para a imagem e `order=0` para a máscara, e o projeto já confia nesse comportamento. Zero dependência nova para o CLAIM 23. Determinístico e trivial de testar. |
| `torchvision.transforms.v2` | `torchvision==0.29.1` já está pinado, então o custo de dependência é zero também. Mas: as transformações v2 operam em tensores e usam o RNG global do torch, o que complica o controle de semente por worker; e a API de "mesma transformação para imagem e máscara" exige embrulhar a máscara em `tv_tensors.Mask`, acrescentando um conceito a explicar no artigo. Ganho: nenhum neste caso. |
| MONAI | Recusada pela D-31 pelo mesmo motivo (dependência grande para uma classe). Vale aqui também. |

Esboço (uma única interpolação por amostra, uma única matriz):

```python
def aumentar_par(hu, mascara, *, gerador, p_flip, graus_max, escala_max):
    """Flip + rotação + escala aplicados ao PAR pela MESMA matriz (D-39).

    A máscara usa `order=0` (vizinho mais próximo) pela mesma razão da D-27:
    interpolar rótulo inventa anotação fracionária na borda da lesão.
    O preenchimento da imagem é HU_MINIMO (-1024, ar) e o da máscara é 0,
    espelhando `geometria.redimensionar_par` — preencher com 0 HU colocaria
    líquor na borda, que na janela de parênquima vira tecido cinza.
    """
```

- A rotação+escala viram **uma** `matriz` 2×2 com `offset` centrado, aplicada por
  `scipy.ndimage.affine_transform(..., order=1, mode="constant", cval=HU_MINIMO)` para a
  imagem e `order=0, cval=0` para a máscara. Duas chamadas, **uma** matriz — o erro de 1 px
  que `geometria.py` alerta na docstring é exatamente o que uma matriz por chamada produz.
- O flip horizontal é `np.flip(..., axis=1)` nos dois arrays, antes da afim.
- Probabilidades e limites vão para o YAML: `treino.augmentacao: {p_flip: 0.5, graus_max: 10,
  escala_max: 0.1, p_afim: 0.5}` — nomes sugeridos, a usuária confirma no planejamento.
- `np.ascontiguousarray` depois do `np.flip` (devolve view com stride negativo, que
  `torch.from_numpy` recusa).

### Augmentar **antes** de `montar_canais`, sobre HU — argumento físico

1. **Interpolação em HU é definida; em valor janelado, não.** Depois de `aplicar_janela`, os
   valores estão clipados em [0, 1]. Um pixel de 1.200 HU (osso) e um de 90 HU (sangue) são
   **ambos 1,0** na janela de parênquima; interpolar entre eles perde a informação que
   distinguiria a borda. Em HU a média de 1.200 e 90 é um valor físico real, que depois é
   janelado corretamente.
2. **O preenchimento só tem valor correto em HU.** O `cval` certo é `HU_MINIMO = -1024` (ar),
   que `aplicar_janela` leva a 0,0 nas duas janelas. Augmentando depois do janelamento, o
   `cval` teria de ser escolhido por canal e seria um número sem significado físico — e
   `geometria.redimensionar_par` já documenta em letras claras por que preencher errado
   ensina o modelo a ver tecido no pad.
3. **Custo.** Uma interpolação sobre HU em vez de duas sobre os canais janelados. Metade do
   trabalho no worker, que no Windows é o recurso caro.
4. **Consistência com o cache.** O cache materializado guarda HU e máscara, **não** canais
   janelados (decisão explícita do 02-05). Augmentar em HU mantém o pipeline inteiro na mesma
   ordem: `np.load` → augmentação → `montar_canais` → tensor.

**Ordem canônica do `__getitem__`, a documentar:**
`np.load(hu) + np.load(mascara)` → (treino) `aumentar_par` → `montar_canais(hu, janelas)` →
`torch.from_numpy` → `(2,512,512) float32` + `(512,512) int64`.

---

## 6. Calibração de limiar (D-43/D-44) feita honestamente

**Qual Dice maximizar — a pergunta importa e a resposta vem da AVAL-01.** As duas definições
divergem muito em segmentação com lesões minúsculas:

- **Dice médio por imagem** (`mean_i Dice_i`): cada imagem pesa igual; uma lesão de 56 px vale
  tanto quanto uma de 50.000 px. Favorece limiares **mais baixos** (recuperar a lesão pequena).
- **Dice global/agregado** (`2·Σinter / Σvolumes` sobre todas as imagens): dominado pelas
  lesões grandes. É o que a `DiceLossSuave` otimiza no treino (ela soma sobre o lote inteiro
  antes da razão — ver `perdas.py`).

**AVAL-01 diz literalmente "Dice médio por imagem positiva"**, e a D-38 repete ("Dice médio nas
162 `Bleeding` da validação"). Logo: **maximizar o Dice médio por imagem sobre as `Bleeding` da
validação.** Que isso difira do que a perda otimiza não é incoerência — é precisamente por que
a calibração existe.

**Grade:** `np.arange(0.05, 0.96, 0.01)` — 91 pontos `[ASSUMED — escolha de implementação, não
há padrão canônico]`. Justificativa: passo de 0,01 é mais fino que a resolução estatística de
162 imagens (o erro padrão do Dice médio com n=162 é tipicamente ~0,02), então refinar mais é
teatro; e truncar em [0,05; 0,95] evita os extremos degenerados (0 → imagem toda positiva, 1 →
nada) que poluem a curva. **Empate:** desempatar pelo limiar **mais alto** (mais conservador em
falso positivo) e documentar a regra — sem regra explícita, `argmax` do numpy escolhe o
primeiro e a escolha fica dependente da ordem do array.

**Vazamento a evitar:** a varredura usa as mesmas 162 imagens que selecionaram o checkpoint
(D-40). Isso **é** um pequeno otimismo na validação, e é aceitável porque o número do artigo
vem do **teste congelado** na Phase 5 — mas precisa constar das limitações. Registrar essa
frase no SUMMARY da fase.

**O que persistir junto do checkpoint (D-44):**

```json
{
  "limiar": 0.42,
  "criterio": "dice_medio_por_imagem_positiva",
  "n_imagens_positivas": 162,
  "regra_desempate": "maior limiar",
  "grade": [0.05, 0.06, ...],
  "dice_medio": [...],
  "dice_agregado": [...],
  "taxa_fp_negativas": [...],
  "area_media_predita_px_negativas": [...],
  "epoca_do_checkpoint": 73
}
```

Gravar a curva **inteira** (as 91 linhas) é o ponto da D-44: o revisor vê que não houve
garimpo. Registrar o Dice agregado e a taxa de FP **ao lado**, mesmo não sendo o critério, é
barato e responde de antemão a pergunta "e se você tivesse otimizado a outra métrica?".
Formato: um `calibracao_limiar.json` na pasta da execução **e** o campo `limiar` dentro do
`melhor.pth`, para que a Phase 5 não dependa de dois arquivos casados.

---

## 7. Definições de métrica que a Phase 5 vai reusar — e **onde o módulo mora**

### Onde o código mora

A guarda do 02-06 proíbe `treinamento/` importar `avaliacao/` (teste AST), e **não** proíbe a
direção inversa. Portanto:

> **Criar `04-experimentos/treinamento/metricas.py`** com as funções de métrica puras, e a
> Phase 5 importa `from treinamento.metricas import ...` dentro de `avaliacao/`.

Parece contraintuitivo (código de avaliação num pacote chamado `treinamento`), mas é a única
posição que respeita a guarda sem criar pacote novo, e a D-38 já estabeleceu que estas métricas
são **de treino também** — elas são o critério de parada. Alternativa se o planner preferir
semântica sobre minimalismo: um pacote neutro `04-experimentos/comum/metricas.py`, importado
pelos dois lados (a guarda AST só vigia `avaliacao`, então `treinamento → comum` passa).
**Recomendo `treinamento/metricas.py`** — menos superfície, e a D-38 justifica o nome.

Em qualquer dos dois casos, `metricas.py` tem de ser **puro**: numpy/torch, sem I/O, sem
configuração, sem `Dataset`. É o que permite a Phase 5 reusá-lo sem arrastar o laço de treino.

### Definições

**Dice por imagem (AVAL-01)** — sobre máscaras **binárias já limiarizadas**, não probabilidades:

```
dice_i = 2·|P ∩ G| / (|P| + |G|)
```

Caso-limite a decidir **agora**, porque muda o número: `|P| = |G| = 0` (imagem negativa predita
vazia). Convenção recomendada: **Dice = 1,0** quando ambas são vazias, e **0,0** quando só uma
é. Mas isso **só importa para negativas** — a AVAL-01 é "Dice médio por imagem **positiva**",
e nas positivas `|G| > 0` sempre (a D-26 excluiu as de máscara vazia da Trilha B). Então:
a função expõe o parâmetro, e a métrica reportada filtra por `classe == "Bleeding"`.
**Nenhum epsilon de suavização aqui** — `EPSILON_DICE = 1e-6` é da perda diferenciável, não da
métrica de avaliação; usá-lo na métrica introduziria um viés minúsculo e inexplicável no
artigo.

**Taxa de falso positivo em imagem negativa (AVAL-02)** — a definição honesta, dadas a D-45 e a
base:

> `taxa_fp = (nº de imagens `Normal` com ao menos 1 pixel predito positivo) / (nº de `Normal`)`

Razão de ser "≥ 1 pixel" e não "≥ k pixels" ou "≥ 1 componente conexo de tamanho ≥ k": a **D-45
proíbe pós-processamento morfológico**, com o argumento de que qualquer limiar de tamanho é
arbitrário e apagaria a menor lesão da base (56 px). Uma métrica com limiar de tamanho é esse
mesmo pós-processamento, aplicado na contagem em vez de na máscara — seria a D-45 pela porta
dos fundos. "Qualquer pixel" é a definição mais severa e a menos discutível.

Isso produz uma taxa provavelmente alta, e é por isso que **três números secundários devem
acompanhá-la**, calculados pelo mesmo módulo: área predita mediana em negativas (px e mm²),
nº de componentes conexos por imagem negativa (descritivo, via `scipy.ndimage.label`, **sem**
filtrar nada), e a fração de negativas com área predita acima de 56 px (a fronteira empírica da
base). Juntos, eles separam "o modelo alucina lesões" de "o modelo deixa pixels soltos".

**Erro de área (AVAL-02)**: `|área_predita − área_real|` em mm², usando
`spacing_efetivo_linha × spacing_efetivo_coluna` do CSV de split — **não** 1 px = 1 mm². A base
tem 114 espaçamentos distintos (D-27). A Phase 3 não precisa reportar, mas a função deve nascer
aqui para a Phase 5 não reimplementar.

**Regra inegociável:** a métrica que a D-38 usa como critério de parada e a que a Phase 5
reporta no teste têm de ser **a mesma chamada de função**. Um teste de contrato
(`test_metricas.py`) com máscaras sintéticas de resposta conhecida protege isso.

---

## 8. Detalhes da U-Net que vale fixar

| Detalhe | Recomendação | Justificativa |
|---|---|---|
| **Interpretação da D-34** | 5 estágios de encoder (32, 64, 128, 256, 512), **5 max-pools**, bottleneck com 512 canais (teto), decoder espelhado | 512/2⁵ = 16×16 no bottleneck — campo receptivo cobre a imagem, como a D-34 pede. Medido: 20,61 M parâmetros, 1,92 GiB. A alternativa (4 pools) dá 7,76 M params e foi medida também, mas o bottleneck em 32×32 reduz o campo receptivo contra a intenção explícita da D-34 |
| **Teto de canais em 512** | sim, o bottleneck **não** vai a 1024 | É o default do nnU-Net 2D (`max_num_features=512`), e a D-33 adotou InstanceNorm justamente por comparabilidade com a Phase 4 `[ASSUMED — default do nnU-Net citado de memória; confirmar contra o nnunetv2 2.8.1 instalado na Phase 4, não bloqueia esta fase]` |
| **`InstanceNorm2d(affine=?)`** | **`affine=True`** | O default do PyTorch é `affine=False`, que remove 2 parâmetros aprendíveis por canal e deixa a rede sem capacidade de reescalar a ativação normalizada. O nnU-Net usa `affine=True`. Foi o que medi (1,92 GiB já inclui isso). `track_running_stats=False` (o default) — InstanceNorm em inferência deve usar a estatística da própria imagem, senão o comportamento muda entre treino e inferência e o determinismo da D-42 vira outra coisa |
| **`bias` nas convoluções** | **`bias=False`** nas `Conv2d` seguidas de InstanceNorm; `bias=True` só na `Conv2d` 1×1 de saída | A normalização subtrai a média imediatamente depois; o bias é matematicamente anulado e só gasta parâmetro e memória |
| **Upsampling** | **`ConvTranspose2d(c_in, c_out, 2, stride=2)`** | Medido: menos memória que `Upsample+Conv` (1,92 vs. 2,14 GiB), determinístico no backward sob `use_deterministic_algorithms(True)` (medido), e é o default do nnU-Net 2D — alinha com a D-33. O artefato de tabuleiro, argumento clássico contra, é mitigado por kernel 2 com stride 2 (sem sobreposição) |
| **Padding** | `padding=1` em todas as 3×3, "same" | 512 é divisível por 2⁵ = 32, então nenhum ajuste de shape é necessário em nenhum nível. Mas o cache **garante** 512×512 (D-27); mesmo assim o `Dataset` deve validar o shape e levantar `ValueError` com o shape recebido (D-18) — um `.npy` de outra versão de cache entraria em silêncio |
| **Ativação** | `LeakyReLU(0.01, inplace=True)` | Default do nnU-Net; `inplace=True` economiza ativação, compatível com autograd nesta posição |
| **Inicialização de pesos** | **`kaiming_normal_(w, a=0.01, nonlinearity="leaky_relu")`** nas convoluções, bias zero, parâmetros afins da InstanceNorm em (1, 0) | É o que o nnU-Net aplica, e o `a` tem de casar com a inclinação do LeakyReLU, senão a variância propagada fica errada. Com InstanceNorm a inicialização importa menos que numa rede sem norma, mas declarar é grátis e é item do CLAIM 25 |
| **Agendamento da taxa de aprendizado** | **`ReduceLROnPlateau(mode="max", factor=0.5, patience=7)`** sobre o Dice de validação, com `paciencia_parada: 15` da parada antecipada | Discrição do Claude. `patience` do agendador tem de ser **menor** que a da parada (7 < 15), senão a parada dispara antes de o agendador agir e o agendador é decorativo. Alternativa (poly decay do nnU-Net) foi preterida porque exige nº de épocas fixo e a parada antecipada o torna variável. Vai para o YAML (CLAIM 25) |
| **Otimizador** | `Adam(lr=1e-4)` conforme o YAML; `otimizador: adam` é lido do YAML e um valor desconhecido deve levantar `ValueError` citando o valor recebido | D-18 |

---

## 9. Conteúdo do checkpoint (D-41) e o `weights_only=True`

**Mudança de default do torch 2.6+:** `torch.load` passou a usar `weights_only=True` por
padrão, o que **recusa** desserializar objetos Python arbitrários (dataclasses, enums,
`argparse.Namespace`) e aceita apenas tensores e tipos primitivos/contêineres
`[CITED: pytorch.org/docs/stable/notes/serialization.html]`. Consequência direta e concreta:

> **Nunca serializar o `ConfiguracaoExperimento` (dataclass) dentro do `.pth`.** Serializar
> `configuracao_como_dicionario(config)`, que `registro.py` já usa para gravar o
> `configuracao_efetiva.yaml`. Um checkpoint que exija `weights_only=False` para carregar é um
> checkpoint que a Phase 5 vai ter que abrir com a proteção desligada — e abrir um `.pth` com
> `weights_only=False` é executar código arbitrário.

**Conteúdo mínimo de `melhor.pth`** (tudo em dict/float/int/str/list/tensor):

```python
{
  "estado_modelo": modelo.state_dict(),
  "epoca": 73,
  "melhor_dice_validacao": 0.7412,
  "limiar": 0.42,                       # D-44 — vai junto do modelo, não só no JSON
  "configuracao": configuracao_como_dicionario(config),   # dict puro, recarregável
  "arquitetura": {"canais": [32,64,128,256,512], "canais_entrada": 2, "n_classes": 2,
                  "norma": "instance_affine", "upsampling": "transposta"},
  "versao_torch": torch.__version__,
  "commit_git": "<sha curto>",          # já disponível via proveniencia_git
  "nome_execucao": "<nome do diretório>",
}
```

`ultimo.pth` acrescenta o que a retomada exige e o `melhor.pth` não precisa carregar:
`estado_otimizador`, `estado_escalonador` (o `GradScaler`), `estado_agendador`, `epoca`,
`epocas_sem_ganho` (contador da parada antecipada) e `estado_rng` (o `torch.get_rng_state()` /
`np.random.get_state()` — **opcional**, já que o sampler da §4 deriva da época e dispensa o
estado do RNG para a composição dos lotes; a augmentação não seria idêntica, mas a D-42 não
exige determinismo de treino).

O `arquitetura` explícito é o que elimina adivinhação na Phase 5: construir o modelo a partir
desse dict, não a partir de defaults do código, torna o checkpoint carregável mesmo que a U-Net
ganhe parâmetros depois. **Teste:** carregar `melhor.pth` com `weights_only=True` e reconstruir
o modelo só a partir do checkpoint, sem ler o YAML.

---

## 10. Smoke test de CPU (D-46)

O `conftest.py` já tem o padrão exato: `raiz_base` faz `pytest.skip` quando a base real falta,
e `par_overlay_png_sintetico` / `indice_sintetico` constroem dados sintéticos
**auto-contidos** `[VERIFIED: 04-experimentos/testes/conftest.py]`. A D-46 pede um teste
auto-contido, portanto segue o segundo padrão, **não** o primeiro: **nada de `skip`** — um
smoke test que pula quando o cache falta não protegeria ninguém que acabou de clonar.

**Desenho:**

1. **Fixture `cache_sintetico(tmp_path)`**: grava 8 pares `hu/<grupo>/<id>.npy` (`int16`
   64×64, com um retângulo de ~200 HU simulando sangue) + `mascara/<grupo>/<id>.npy`
   (`uint8`), 4 "Bleeding" e 4 "Normal", mais um `split_interno.csv` sintético com as colunas
   do 02-06. Determinística por construção, como `indice_sintetico`.
2. **Tamanho reduzido:** 64×64 em vez de 512×512. 64 é divisível por 2⁵, então a **mesma**
   U-Net de 5 níveis roda sem ramificação — isso é o que faz o teste provar a arquitetura real
   e não um brinquedo. Com base 32 e 64×64 em CPU, 2 épocas de 8 imagens rodam em poucos
   segundos.
3. **Marcador novo** em `pyproject.toml` (`--strict-markers` derruba a coleta inteira se
   faltar): `smoke: smoke test de CPU do pipeline de treino→inferência (D-46); lento, sem GPU`.
   Alternativa: não marcar, se rodar em < 5 s — mas marcar permite `-m "not smoke"` na
   iteração rápida, e o CLAUDE.md pede a suíte completa antes de merge de qualquer forma.
4. **Caminho exercitado:** `fixar_sementes` → `criar_execucao` (com `tmp_path` como
   `saida.raiz` e o `repositorio_git` da fixture existente) → 2 épocas → `melhor.pth` +
   `ultimo.pth` existem → calibração de limiar produz JSON → inferência carrega `melhor.pth`
   com `weights_only=True` → grava máscara `.npy` com shape e dtype corretos.
5. **`device="cpu"` + `usar_amp=False`** via `--set` (`GradScaler("cuda", enabled=False)`
   funciona em CPU como passagem direta, mas forçar `usar_amp=False` deixa o teste explícito).
   `n_workers=0` — no Windows, `num_workers>0` dentro de pytest com spawn reimporta o módulo de
   teste e é fonte conhecida de travamento.
6. **O teste de determinismo da D-42 é separado** do smoke test e roda em CPU também (o
   determinismo em CPU é trivial, mas prova o contrato do *script*). O teste de determinismo
   **em CUDA** deve ser marcado `gpu` e pular quando `torch.cuda.is_available()` é falso — esse
   sim é legítimo pular.

---

## Validation Architecture

> Esta seção é obrigatória e mapeia cada um dos 4 critérios de sucesso do ROADMAP a uma
> verificação **executável**, distinguindo o que roda sem GPU e sem o cache materializado.

### Framework de teste

| Propriedade | Valor |
|---|---|
| Framework | pytest 9.2.0 (grupo `dev` do `pyproject.toml`) `[VERIFIED: pyproject.toml]` |
| Arquivo de config | `pyproject.toml` → `[tool.pytest.ini_options]`, `pythonpath=["04-experimentos"]`, `testpaths=["04-experimentos/testes"]`, `addopts="-q --strict-markers"` |
| Marcadores existentes | `base` (testes que leem a base real; pulam quando ausente) |
| Marcadores a declarar | `smoke` (D-46, CPU, auto-contido), `gpu` (pula sem CUDA), `cache` (exige o cache materializado) — **declarar em `markers` ou `--strict-markers` derruba a coleta inteira** |
| Comando rápido | `uv run pytest -m "not gpu and not cache"` |
| Suíte completa | `uv run pytest` |

### Critérios do ROADMAP → verificação executável

| # | Critério do ROADMAP | Tipo | Comando / teste | Precisa GPU? | Precisa cache? |
|---|---|---|---|---|---|
| 1 | Treino roda fim a fim em GPU local consumindo apenas treino/validação | integração manual + guarda automática | `uv run python 04-experimentos/treinamento/execucao.py --config ... --set treino.epocas=2` (verificação do plano, não da suíte) **+** `test_carregador_recusa_split_teste` (herdado do 02-06) **+** `test_nenhum_modulo_de_treinamento_importa_avaliacao` (AST) | sim (só a execução manual) | sim (só a execução manual) |
| 1b | *Proxy automatizado do critério 1* | smoke | `uv run pytest -m smoke -k treino_fim_a_fim` — mesma U-Net, 64×64, 8 imagens sintéticas, 2 épocas | **não** | **não** |
| 2 | Curvas registradas e checkpoints fora do sync, com critério de parada aplicado | unit + smoke | `test_colunas_metricas_cobrem_fp_e_termos_separados` (afirma que `COLUNAS_METRICAS` contém `dice_validacao`, `taxa_fp_validacao`, `perda_ce_treino`, `perda_dice_treino`); `test_parada_antecipada_dispara_apos_paciencia` (laço com Dice sintético decrescente, sem rede); `test_smoke_grava_melhor_e_ultimo_pth`; `test_raiz_saida_fora_do_repositorio` (já existe o mecanismo em `configuracao.resolver_raiz_saida`) | **não** | **não** |
| 3 | Inferência gera máscaras reprodutíveis (mesma entrada → mesma saída) | determinismo | `test_inferencia_identica_byte_a_byte_cpu` (duas execuções, `np.array_equal`) **e** `test_inferencia_identica_byte_a_byte_cuda` marcado `gpu`. Preferência: invocar o **script** por `subprocess` duas vezes, porque `CUBLAS_WORKSPACE_CONFIG` precisa anteceder o `import torch` (ver §3) | parcial (versão CPU não; versão CUDA sim, e pula) | **não** (usa o cache sintético) |
| 4 | Smoke test em CPU (subset pequeno) passa | smoke | `uv run pytest -m smoke` — é literalmente o critério 4 (D-46) | **não** | **não** |

### Testes de contrato adicionais (não são critérios do ROADMAP, mas protegem números do artigo)

| Teste | O que protege |
|---|---|
| `test_dice_amp_igual_a_fp32_para_lesao_minima` (marcado `gpu`) | A política fp32 do autocast medida na §2; quebra se uma versão futura do torch mudá-la |
| `test_sampler_resorteia_entre_epocas_e_repete_a_mesma_epoca` | D-37 — pega o `definir_epoca` esquecido |
| `test_sampler_usa_apenas_classe_bleeding_como_positiva` | D-35 — pega a confusão `alvo_trilha_b` vs. `classe == "Bleeding"`, que incluiria 791 `Ischemia` em silêncio |
| `test_augmentacao_aplica_a_mesma_transformacao_ao_par` | D-39/D-27 — desalinhamento de 1 px não quebra shape e derruba o Dice invisivelmente |
| `test_augmentacao_preenche_com_hu_minimo` | §5 — pad com 0 HU ensina líquor na borda |
| `test_metricas_dice_por_imagem_valores_conhecidos` | §7 — contrato com a Phase 5 |
| `test_checkpoint_carrega_com_weights_only_true` | §9 — pega a dataclass serializada |
| `test_modelo_reconstruido_so_do_checkpoint` | §9 — a Phase 5 não deve adivinhar a arquitetura |
| `test_config_modelo_canais_entrada_igual_2` | D-32 — a correção do YAML |

### Lacunas (Wave 0)

- [ ] `04-experimentos/testes/test_modelo.py` — shapes, contagem de parâmetros, `bias=False`, `affine=True`
- [ ] `04-experimentos/testes/test_conjunto_dados.py` — `Dataset`, `Sampler`, augmentação
- [ ] `04-experimentos/testes/test_metricas.py` — contrato com a Phase 5
- [ ] `04-experimentos/testes/test_inferencia.py` — determinismo (D-42)
- [ ] `04-experimentos/testes/test_smoke_cpu.py` — D-46
- [ ] Fixture `cache_sintetico` em `conftest.py` (8 pares 64×64 + CSV de split sintético)
- [ ] Marcadores `smoke`, `gpu`, `cache` declarados em `pyproject.toml`
- [x] `test_dados.py` e o teste AST **já existem** (02-06); esta fase herda os dois, não os reescreve

Nenhuma instalação de framework é necessária — pytest 9.2.0 já está no grupo `dev`.

---

## Pilha Padrão (Standard Stack)

**Nenhuma dependência nova.** Esta é a conclusão mais importante desta seção, e ela decorre da
D-31 (U-Net no repositório), da D-39 (augmentação hand-rolled) e do CLAIM 23.

| Biblioteca | Versão pinada | Papel nesta fase | Já é dependência? |
|---|---|---|---|
| `torch` | 2.14.1+cu130 | modelo, AMP, DataLoader, determinismo | sim `[VERIFIED: pyproject.toml + import local]` |
| `numpy` | 2.5.4 | cache `.npy`, RNG do sampler, métricas | sim |
| `scipy` | 1.18.1 | `ndimage.affine_transform` (augmentação), `ndimage.label` (componentes conexos descritivos) | sim — e já usado em `imagem.py` |
| `pyyaml` | 6.0.3 | config (via `configuracao.py`) | sim |
| `tqdm` | 4.70.1 | barra de progresso do treino | sim |
| `pytest` | 9.2.0 | suíte, smoke test | sim (grupo `dev`) |
| `torchvision` | 0.29.1 | **não usar nesta fase** | pinado, mas sem papel aqui |

### Auditoria de Legitimidade de Pacotes

**Não aplicável:** esta fase **não instala nenhum pacote externo**. Todos os módulos usados já
estão em `pyproject.toml` + `uv.lock` com hashes, instalados e verificados nas Phases 1 e 2.
Não houve, portanto, superfície para `slopcheck`. Se o planner introduzir qualquer dependência
nova, isso reabre a D-31/D-39 e exige checkpoint humano (o padrão do 02-01).

---

## Não Fazer à Mão (Don't Hand-Roll)

| Problema | Não construir | Usar | Por quê |
|---|---|---|---|
| Escala de perda em fp16 | laço manual de detecção de `inf` | `torch.amp.GradScaler("cuda")` | Backoff dinâmico, contagem de passos pulados, interação correta com `optimizer.step` |
| Promoção de precisão por operação | `.float()` espalhado pela perda | `torch.amp.autocast("cuda")` | Medido: a política fp32 já cobre softmax e CE (§2); `.float()` manual esconde a razão e quebra se a política mudar |
| Reamostragem afim com preenchimento | matriz + `map_coordinates` à mão | `scipy.ndimage.affine_transform` | `order`, `mode`, `cval` e o offset de centro corretos; é a mesma família que `geometria.py` já usa |
| Semeadura de worker no Windows | `np.random.seed(id_worker)` | `sementes.semear_worker` (já existe) | Deriva de `torch.initial_seed()`, que já traz a cadeia correta do `generator` do DataLoader |
| Registro de execução, proveniência, CSV/JSONL de métricas | qualquer logger novo | `registro.criar_execucao` / `registrar_metricas_da_epoca` | Já implementa os 4 artefatos da D-13; a D-14 **proíbe** TensorBoard/W&B |
| Carregamento de split com guarda do teste | ler o CSV no `Dataset` | `dados.carregar_split` (já existe, 02-06) | A guarda da D-22 é por construção; um `pd.read_csv` no `Dataset` a contorna |
| Contagem de componentes conexos | flood fill próprio | `scipy.ndimage.label` | Já importado em `imagem.py` |

**Chave:** quase tudo que esta fase precisa de infraestrutura **já existe** nas Phases 1 e 2.
O risco desta fase não é faltar biblioteca — é reimplementar algo que já está testado e
divergir dele em silêncio.

---

## Armadilhas Comuns

### 1. Confundir `alvo_trilha_b` com `classe == "Bleeding"`
**O que dá errado:** 791 imagens de `Ischemia` entram no treino como positivas. **Por que
acontece:** o nome da coluna sugere exatamente isso, e o 03-CONTEXT.md alerta em letras claras.
**Como evitar:** filtrar por `classe`, com teste dedicado. **Sinal de alerta:** o contador de
positivas no log da época 1 não bate com o nº de `Bleeding` do CSV.

### 2. Esquecer `amostrador.definir_epoca(epoca)`
**O que dá errado:** as mesmas 750 negativas em todas as épocas — a D-37 vira a D-36 fixa, sem
erro algum. **Como evitar:** chamá-la logo no topo do laço de época e testar que duas épocas
consecutivas diferem.

### 3. Chamar `criar_execucao` antes de `fixar_sementes`
**O que dá errado:** `RuntimeError` explícito (e essa é a parte boa — `registro.py` já verifica
via `torch.initial_seed()`). **Como evitar:** seguir a ordem de `execucao.py`, que já está
correta.

### 4. `CUBLAS_WORKSPACE_CONFIG` definido depois de `import torch`
**O que dá errado:** `use_deterministic_algorithms(True)` levanta erro em operações cuBLAS, ou
pior, o determinismo não vale. **Como evitar:** subprocesso no teste (§3).

### 5. `np.flip` sem `ascontiguousarray`
**O que dá errado:** `torch.from_numpy` recusa stride negativo com `ValueError` obscuro na
primeira época com flip. **Sinal:** o erro só aparece com `p_flip > 0`.

### 6. `num_workers > 0` dentro do pytest no Windows
**O que dá errado:** spawn reimporta o módulo de teste; travamento ou recursão. **Como evitar:**
`n_workers=0` nos testes, via `--set`.

### 7. Serializar a dataclass de config no `.pth`
**O que dá errado:** a Phase 5 não consegue `torch.load(..., weights_only=True)` e é empurrada a
desligar a proteção. **Como evitar:** `configuracao_como_dicionario` (§9).

### 8. Métrica de parada diferente da métrica reportada
**O que dá errado:** a Phase 5 reporta um número que não é o que o treino otimizou, e ninguém
percebe até o revisor perguntar. **Como evitar:** uma função só, em `metricas.py`, com teste de
contrato (§7).

### 9. Augmentar depois de `montar_canais`
**O que dá errado:** interpolação sobre valores saturados e `cval` sem significado físico (§5).
**Sinal:** o Dice de validação fica sistematicamente melhor que o de treino (o treino está
vendo bordas corrompidas).

### 10. Assumir os números 750/162/664 como constantes
**O que dá errado:** se o código embutir as contagens em vez de lê-las do CSV, ele falha
ou — pior — silenciosamente treina com menos dados. **Como evitar:** contar do CSV, sempre.

---

## Estado da Arte

| Abordagem antiga | Abordagem atual | Quando mudou | Impacto aqui |
|---|---|---|---|
| `torch.cuda.amp.autocast()` / `GradScaler()` | `torch.amp.autocast("cuda")` / `GradScaler("cuda")` | torch 2.4 | Usar a API nova; a antiga emite `FutureWarning` |
| `torch.load(..., weights_only=False)` implícito | `weights_only=True` por padrão | torch 2.6 | Determina o que pode ir no checkpoint (§9) |
| `ConvTranspose2d` backward não-determinístico | determinístico sob `cudnn.deterministic=True` | medido em 2.14.1 | Libera a arquitetura da restrição que a D-42 poderia impor |
| `Dataset` com `__len__` fixo + oversampling por repetição de índices | `Sampler` customizado com `set_epoch` | padrão desde o `DistributedSampler` | Resolve D-36/D-37 limpo |

**Depreciado / não usar:** `torch.cuda.amp.*`; `torch.set_deterministic` (renomeado para
`use_deterministic_algorithms` no 1.8); `nn.Upsample(mode='bilinear')` sem `align_corners`
explícito (emite aviso).

---

## Restrições do Projeto (do CLAUDE.md)

| Diretiva | O que significa para esta fase |
|---|---|
| Português em tudo (código, comentários, docstrings, commits) | Nomes: `ConjuntoBleeding`, `AmostradorBalanceado`, `aumentar_par`, `calibrar_limiar`, `dice_por_imagem`, `taxa_falso_positivo` |
| snake_case em português, constantes UPPER_SNAKE | `GRADE_LIMIARES_PADRAO`, `LADO_ALVO` |
| Estilo de **pipeline**, não o compacto dos scripts de auditoria | `from __future__ import annotations`, type hints, docstrings citando a seção do protocolo e a decisão (D-NN) |
| **Falha fechada (D-18): nenhum `try/except` largo** | Pré-condição violada → exceção específica com o **valor recebido**. Vale especialmente no `Dataset` (shape do `.npy`) e no sampler (negativas insuficientes) |
| Comentários só para o que o código não mostra | Comentar a razão de `bias=False`, de augmentar em HU, da ordem `fixar_sementes` → `criar_execucao` |
| Um commit, uma preocupação; Conventional Commits em português | `feat(treinamento): ...`, `test(treinamento): ...` separados |
| Branch `feature/fase-03-*`, PR para `master`, `git fetch` antes de criar/mergear | A branch já existe: `feature/fase-03-trilha-b-u-net-de-referencia` |
| Suíte completa verde antes de mergear | `uv run pytest` — hoje 166 testes |
| Workflow GSD obrigatório antes de editar arquivos | Execução pelo `/gsd-execute-phase` |

**Project skills:** nenhuma encontrada (`.claude/skills/`, `.agents/skills/` ausentes)
`[VERIFIED: ls]`.

---

## Inventário de Estado em Runtime

Não se aplica — esta é uma fase de construção (greenfield dentro do projeto), sem rename,
refactor ou migração. Nenhum estado de runtime externo é renomeado ou invalidado.

**Exceção parcial, digna de nota:** a D-32 altera `modelo.canais_entrada` de 1 para 2 no YAML
versionado. Verificado: **nenhum código lê esse campo hoje** `[VERIFIED: grep de
`canais_entrada` — aparece só em `configuracao.py` (schema) e no YAML]`, e nenhum artefato
`configuracao_efetiva.yaml` já gravado produziu número citado a partir dele. A correção não
invalida nada, como a D-32 já afirmou.

---

## Disponibilidade do Ambiente

| Dependência | Exigida por | Disponível | Versão | Fallback |
|---|---|---|---|---|
| Python | tudo | ✓ | 3.12.15 (venv em `C:\dev\uvv\tcc-venv\venv-tcc`) | — |
| torch CUDA | treino em GPU | ✓ | 2.14.1+cu130, `cuda.is_available() == True` `[VERIFIED: execução local]` | `device="cpu"` no smoke test |
| GPU | SEG-01/SEG-02 | ✓ | **NVIDIA GeForce RTX 2060, 6,00 GiB** `[VERIFIED: torch.cuda.get_device_properties]` | — (pico medido: 1,92 GiB) |
| scipy | augmentação | ✓ | 1.18.1 pinada | — |
| pytest | suíte | ✓ | 9.2.0 | — |
| Cache materializado | treino real | ✓ | `tcc-runs/preproc/v1`, 6.830 imagens, 5,01 GiB (02-05) | cache sintético nos testes |
| **Splits congelados** (`split_interno.csv`) | **tudo** | **✓** | congelado em `6c8aa4b` | nenhum — artefato pronto, somente leitura |
| **`treinamento/dados.py`** | `Dataset` | **✓** | `carregar_split` + `RegistroSplit` (02-06) | nenhum — consumir como está, não reescrever |

**Dependências faltantes sem fallback:** splits congelados e `dados.py` (plano 02-06, não
executado). **Esta é a única coisa que impede a Phase 3 de começar.**

---

## Registro de Suposições

| # | Suposição | Seção | Risco se errada |
|---|---|---|---|
| A1 | `max_num_features=512` é o default do nnU-Net 2D | §8 | Baixo — a comparabilidade com a Phase 4 fica marginalmente menos direta; a Phase 4 pode confirmar contra o `nnunetv2` instalado |
| A2 | `kaiming_normal_(a=0.01, nonlinearity="leaky_relu")` + bias zero é a init do nnU-Net | §8 | Muito baixo — com InstanceNorm a init importa pouco; precisa constar do YAML de qualquer forma |
| A3 | Grade `arange(0.05, 0.96, 0.01)` e desempate pelo maior limiar | §6 | Baixo — é discrição explícita da usuária; só precisa estar documentada no artigo |
| A4 | `batch_size: 8` caberia (~3,4 GiB) | §1 | Nenhum — recomendo **não** mudar |
| A5 | Os números 750 / 162 / 664 (D-35, D-38) | vários | **Médio** — são projeções anteriores ao split real; nenhum deles pode virar constante de código |
| A6 | `ReduceLROnPlateau(factor=0.5, patience=7)` | §8 | Baixo — discrição do Claude; qualquer agendador com paciência < 15 serve |
| A7 | `persistent_workers=True` com `n_workers=4` é o melhor ponto no Windows | §4 | Baixo — vale medir o tempo por época com {0,2,4,8} e registrar |
| A8 | Dice métrica com `|P|=|G|=0 → 1,0` | §7 | Baixo — não afeta a AVAL-01 (só positivas), mas precisa estar decidido antes da Phase 5 |
| A9 | Marcador `smoke` separado (vs. deixar sem marcador) | §10 | Nenhum |

---

## Questões em Aberto

1. **Os nomes das novas chaves do YAML.**
   - Sabemos: D-36 e D-39 exigem chaves novas (`proporcao_negativas`, bloco `augmentacao`), e a
     D-32 corrige `canais_entrada`.
   - Não sabemos: os nomes exatos que a usuária quer num arquivo que vai para o artigo.
   - Recomendação: o planner propõe o bloco completo numa tarefa com `checkpoint:human-verify`
     — é um artefato citável, não um detalhe de implementação.

2. **`metricas.py` em `treinamento/` ou pacote `comum/` novo?**
   - Sabemos: ambas respeitam a guarda AST; `treinamento/` é a de menor superfície.
   - Recomendação: `treinamento/metricas.py`, decidido pelo planner, revertível depois.

3. **A varredura de limiar usa as mesmas imagens da seleção de checkpoint.**
   - Sabemos: é um otimismo pequeno e conhecido; o número do artigo vem do teste congelado.
   - Recomendação: aceitar e **escrever a frase nas limitações** no SUMMARY da fase. Dividir a
     validação em duas metades (uma para parada, outra para limiar) daria ~81 imagens para cada
     e um limiar com muito mais variância — pior remédio que doença.

4. **Nome do ponto de entrada da inferência.**
   - A D-42 fala em "script de inferência"; `execucao.py` é o ponto de entrada do treino.
   - Recomendação: `04-experimentos/treinamento/inferencia.py` com CLI própria (`--checkpoint`,
     `--split validacao`, `--saida`), para que a Phase 5 a invoque com `dados_avaliacao`
     substituído — e **não** acoplar inferência ao `execucao.py`.

5. **Formato das máscaras preditas (contrato de entrada da Phase 5).**
   - Recomendação: `.npy` `uint8` 512×512 por imagem, em
     `<execucao>/predicoes/<split>/<grupo>/<id>.npy`, mais um `predicoes/<split>/indice.csv`
     com `id, grupo, caminho_predicao, area_predita_px, limiar`. Gravar **também** a
     probabilidade (`float16`) é tentador para a Phase 5 reanalisar o limiar — mas a D-44 diz
     que a Phase 5 **recebe o limiar pronto e não recalibra**, e 826 mapas float16 de 512×512
     são ~430 MiB. Recomendação: **só a máscara binária**, decisão a confirmar com a usuária.

---

## Fontes

### Primárias (ALTA confiança)
- **Medição direta nesta máquina** (torch 2.14.1+cu130, RTX 2060 6 GiB, 2026-11-12): orçamento
  de VRAM em 6 configurações; dtypes de autocast; disponibilidade de kernels determinísticos em
  7 operações (forward e backward); repetibilidade byte a byte da inferência; overflow do
  somatório Dice em fp16 puro.
- **Código do repositório** lido integralmente: `perdas.py`, `sementes.py`, `registro.py`,
  `execucao.py`, `imagem.py`, `geometria.py`, `configuracao.py` (schema), `conftest.py`,
  `materializar.py` (docstring + layout do cache), `unet-base.yaml`, `pyproject.toml`.
- **Documentos de planejamento:** `03-CONTEXT.md`, `02-CONTEXT.md`, `01-CONTEXT.md`,
  `02-06-PLAN.md`, `REQUIREMENTS.md`, `STATE.md`, `CLAUDE.md`.

### Secundárias (MÉDIA confiança)
- `pytorch.org/docs/stable/amp.html` — política fp32 do autocast (corroborada pela medição).
- `pytorch.org/docs/stable/notes/randomness.html` — `CUBLAS_WORKSPACE_CONFIG`, cuDNN,
  `worker_init_fn` (corroborada pela medição e pela docstring de `sementes.py`).
- `pytorch.org/docs/stable/notes/serialization.html` — `weights_only`.
- `pytorch.org/docs/stable/data.html` — `Sampler`, `set_epoch`, `persistent_workers`.

### Terciárias (BAIXA confiança — marcadas `[ASSUMED]` no texto)
- Defaults do nnU-Net 2D (teto de 512 canais, init Kaiming, LeakyReLU 0,01) — conhecimento de
  treino, não verificado contra o `nnunetv2 2.8.1` (que só é instalado na Phase 4).

---

## Metadados

**Confiança por área:**
- Orçamento de VRAM: **ALTA** — medido, 6 configurações, nesta GPU
- AMP e numérica do Dice: **ALTA** — medido, com o caso adverso (lesão de 56 px) explícito
- Determinismo: **ALTA** — medido, forward e backward, com prova de repetibilidade
- Sampler / DataLoader no Windows: **MÉDIA-ALTA** — padrão documentado + docstring do projeto;
  não executado end-to-end por falta dos splits
- Augmentação: **MÉDIA-ALTA** — a biblioteca e o argumento físico são sólidos; os parâmetros
  exatos são discrição a confirmar
- Calibração e métricas: **MÉDIA** — a definição decorre da AVAL-01, mas grade e desempate são
  escolha
- Detalhes do nnU-Net: **BAIXA-MÉDIA** — `[ASSUMED]`, não bloqueiam

**Data da pesquisa:** 2026-11-12
**Válida até:** ~2026-12-12 (as medições só perdem valor se o torch ou a GPU mudarem; as
contagens saem sempre do CSV congelado, nunca de constante no código)
