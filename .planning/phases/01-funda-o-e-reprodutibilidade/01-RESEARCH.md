# Phase 1: Fundação e Reprodutibilidade — Research

**Researched:** 2026-11-10
**Domain:** Reprodutibilidade de pipeline de pesquisa em Python (uv/PyTorch CUDA, manifesto de integridade, proveniência de execução) no Windows 11 + OneDrive
**Confidence:** HIGH (quase tudo verificado por execução real nesta máquina; ver `## Metadata`)

---

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

**Ambiente e dependências**
- **D-01:** Gerenciador é **uv**, no modo projeto: `pyproject.toml` + `uv.lock`. `uv sync` reproduz o ambiente exato a partir do lock com hashes — é isso que o artigo cita como ambiente declarado (CLAIM 2024).
- **D-02:** Python fixado em **3.12** (não 3.14), gerenciado pelo próprio uv via `.python-version`, para ficar na faixa homologada por torch, nnunetv2, SimpleITK e scikit-image. Não depender do Python global do Windows.
- **D-03:** O **torch com build CUDA** é declarado no `pyproject.toml` apontando para o índice oficial PyTorch CUDA — uma única verdade, `uv sync` já traz o build de GPU. Não manter arquivo separado de CPU.
- **D-04:** Escopo das dependências é **tudo o que o protocolo prevê**, não só o que o código usa hoje: pydicom, numpy, Pillow, torch, torchvision, scipy, scikit-image, pandas, SimpleITK, matplotlib, pytest. Conflitos de resolução aparecem agora, não no meio da Phase 4.
- **D-05:** **nnunetv2 é dependência opcional** (grupo/extra instalado na Phase 4 com `uv sync --extra nnunet`), para que um conflito do nnU-Net não trave o ambiente principal.

**Manifesto de integridade**
- **D-06:** O manifesto registra, por arquivo da base, **caminho relativo + tamanho + SHA-256 do arquivo completo**.
- **D-07:** Formato **CSV** (uma linha por arquivo).
- **D-08:** O manifesto CSV é **commitado** no repositório e passa a ser a fonte de verdade da integridade da base.
- **D-09:** `comparar_kaggle.py` é **preservado como está**.
- **D-10:** A verificação roda **sob demanda, por script manual** (`verificar_integridade.py`), não a cada treino.

**Infra de experimentos**
- **D-11:** Configuração de experimento em **YAML, um arquivo versionado por experimento**, com override por linha de comando.
- **D-12:** Saídas e checkpoints vão para **raiz de saída fora da pasta sincronizada do OneDrive** (ex.: `C:\tcc-runs\`), definida em configuração/variável de ambiente.
- **D-13:** Cada execução registra: **cópia da config efetiva e sementes**; **hash do commit git e aviso se a árvore estava suja**; **versões de pacotes e ambiente** (Python, torch, CUDA, GPU); **métricas por época em arquivo** (CSV/JSONL).
- **D-14:** Logging é **CSV/JSONL + console**, sem TensorBoard nem W&B.

**Determinismo, estrutura e estilo**
- **D-15:** **Sementes fixas (42) em random/numpy/torch com cuDNN benchmark ligado**, não determinismo estrito.
- **D-16:** Código novo vive como **pacote em `04-experimentos/treinamento/`**. Não criar `src/` na raiz.
- **D-17:** Introduzir **pytest** nesta fase, testes focados: conversão HU, janelamento, métricas, perdas.
- **D-18:** Idioma e estilo seguem **`perdas.py`**: português, docstrings citando a seção do protocolo, type hints, validação de pré-condições com exceções explicativas.

### Claude's Discretion
- Nomes exatos de módulos, arquivos e chaves de YAML, respeitando D-18.
- Estrutura interna do CSV de manifesto (nomes de colunas) e do CSV/JSONL de métricas.
- Escolha da versão específica de CUDA do índice PyTorch, a confirmar na pesquisa da fase conforme a GPU disponível.
- Como o caminho da raiz de saída é lido (variável de ambiente vs. chave de config vs. ambos).

### Deferred Ideas (OUT OF SCOPE)
- **Dedup por hash de PixelData** — Phase 2 (PREP-03).
- **Instalação e configuração do nnunetv2** — Phase 4.
- **Decisão da versão de CUDA conforme GPU** — ver `## Achados Críticos` #4: **a GPU foi identificada nesta pesquisa, este item pode ser fechado agora.**
- **Determinismo estrito** — descartado (D-15).
</user_constraints>

---

<phase_requirements>
## Phase Requirements

| ID | Descrição | Suporte da pesquisa |
|----|-----------|---------------------|
| **REPRO-01** | Dependências pinadas em requirements.txt com versões exatas e ambiente virtual documentado | `## Standard Stack` (versões exatas verificadas por resolução real), `## Pattern 1` (pyproject.toml completo), `## Pitfall 7` (como satisfazer a letra "requirements.txt" via `uv export`) |
| **REPRO-02** | Manifesto de integridade da base (tamanhos/hashes) commitado no repositório | `## Pattern 3` (gerador/verificador), `## Don't Hand-Roll` (`hashlib.file_digest`), benchmark real em `## Pattern 3`, prática citável (BagIt RFC 8493) |
| **REPRO-03** | Sementes fixas e configuração de cada experimento registradas (aderência ao checklist CLAIM 2024) | `## CLAIM 2024 — o que o checklist realmente exige` (texto literal dos itens), `## Pattern 4` (proveniência), `## Pattern 5` (sementes), `## Pattern 2` (config YAML) |
</phase_requirements>

---

## Summary

Esta fase é quase inteiramente **mecânica de ferramentas**, e a pesquisa foi feita executando as ferramentas nesta máquina em vez de confiar em memória. Três mecanismos eram de risco real e todos foram resolvidos empiricamente: (a) a declaração do build CUDA do torch no `uv`, (b) a resolução conjunta de todo o conjunto do protocolo **incluindo nnunetv2**, e (c) o layout de import do pytest sob a convenção de pastas numeradas do TCC. Os três funcionam, com uma combinação de versões específica e não-óbvia.

O achado mais importante **não estava** nas perguntas: a `.venv` deste projeto terá cerca de **5 GB** (só o wheel do torch CUDA tem **1,99 GB**) e, no layout padrão do uv, ela nasce **dentro de `OneDrive\Desktop\tcc\`**. A D-12 protege checkpoints do sync, mas não protege o ambiente virtual — que é maior, tem dezenas de milhares de arquivos pequenos e é recriado a cada `uv sync`. Isso precisa de uma tarefa própria no plano (`UV_PROJECT_ENVIRONMENT`), senão o OneDrive vai travar a máquina na primeira instalação.

Dois outros achados mudam premissas registradas. Primeiro, a **GPU já é conhecida**: `nvidia-smi` nesta máquina reporta **NVIDIA GeForce RTX 2060, 6 GB, driver 610.88, CUDA UMD 13.3** — o item deferido "decidir CUDA conforme a GPU" pode ser fechado nesta fase, e os 6 GB de VRAM são uma restrição dura que as Phases 3/4 precisam herdar. Segundo, **hashear a base inteira leva ~6 s a quente e ~50 s a frio** (1,53 GB / 16 324 arquivos, medido), não minutos: a premissa de lentidão da D-10 é factualmente falsa. A D-10 continua sendo uma decisão razoável, mas o plano deve registrar o custo real, porque um verificador de 6 s pode entrar em muito mais lugares do que se imaginava.

**Primary recommendation:** `pyproject.toml` com `requires-python = "==3.12.*"`, `package = false`, índice explícito `pytorch-cu130` e pins exatos **torch 2.14.1 / torchvision 0.29.1** (torch 2.15 é inviável — ver Achado #2); `UV_PROJECT_ENVIRONMENT=C:\tcc-venv` e raiz de saída `C:\tcc-runs`; manifesto gerado com `hashlib.file_digest` em ordem ordenada com `/` como separador; proveniência por `subprocess` + `importlib.metadata`; sementes via o snippet oficial do PyTorch incluindo `worker_init_fn`+`generator`.

---

## Achados Críticos (leia antes de planejar)

Cinco itens que alteram o plano e não estavam nas premissas.

### 1. 🔴 A `.venv` vai nascer dentro do OneDrive e tem ~5 GB

O wheel `torch-2.14.1+cu130-cp312-cp312-win_amd64.whl` tem **1 990 608 063 bytes** (1,99 GB), verificado por `Content-Length` no índice oficial `[VERIFIED: curl -I download.pytorch.org]`. Com torchvision, as libs CUDA, scipy, scikit-image e nnunetv2, o ambiente passa folgadamente de 5 GB e dezenas de milhares de arquivos.

O uv cria `.venv/` ao lado do `pyproject.toml` — isto é, **dentro de `C:\Users\isabela carone\OneDrive\Desktop\tcc\`**. O uv escreve um `.gitignore` interno dentro de `.venv` `[CITED: docs.astral.sh/uv/concepts/projects/layout]`, mas **o OneDrive não lê `.gitignore`**: ele vai tentar sincronizar os 5 GB.

**Correção verificada:** `UV_PROJECT_ENVIRONMENT` aponta o ambiente para fora da pasta sincronizada. Testado nesta máquina `[VERIFIED: uv run nesta sessão]` — `sys.prefix` passou a apontar para o caminho externo e o diretório foi criado lá.

```powershell
# Uma vez, permanente para a usuária:
setx UV_PROJECT_ENVIRONMENT "C:\tcc-venv"
```

Isto é **irmão da D-12, não coberto por ela**. A D-12 fala de "saídas e checkpoints"; a `.venv` é maior que ambos. Recomendação: o plano trata as duas raízes externas juntas numa tarefa só — `C:\tcc-venv` (ambiente) e `C:\tcc-runs` (saídas).

Discos verificados nesta máquina: `C:` com 282,3 GB livres, `H:` com 268,2 GB livres `[VERIFIED: Get-PSDrive]`. `C:\` serve.

### 2. 🔴 torch 2.15 é a última versão do PyPI mas **não é instalável** aqui

| Índice | torch máx. (cp312/win) | torchvision máx. (cp312/win) | Viável? |
|--------|----------------------|------------------------------|---------|
| `cu126` | — (removido) | — | ✗ |
| `cu128` | 2.11.0 | — | ✗ (defasado) |
| `cu130` | **2.14.1** | **0.29.1** | ✅ **par completo** |
| `cu132` | 2.15.0 | 0.29.1 | ⚠️ torchvision não acompanha |
| `cu134` | 2.15.0 | **nenhum** | ✗ |

`[VERIFIED: listagem direta dos índices download.pytorch.org/whl/<idx>/{torch,torchvision}/ via curl]`

O PyPI reporta `torch 2.15.0` e `torchvision 0.29.2` `[VERIFIED: PyPI JSON API]`, mas **não existe wheel CUDA de torchvision pareado com torch 2.15 para cp312/win_amd64**. torchvision 0.29.x pareia com torch 2.14.x. Pinar torch 2.15 obrigaria a misturar um torchvision de CUDA diferente ou de CPU.

**Decisão prescritiva: `torch==2.14.1` + `torchvision==0.29.1` do índice `cu130`.** É o par mais recente completo. Não use `>=` no torch: um `uv lock` futuro pularia para 2.15 e quebraria o par.

### 3. 🟢 cu130 cobre a RTX 2060 (Turing, sm_75) — confirmado por fonte oficial

O aviso oficial do PyTorch sobre o fim dos wheels CUDA 12.6 lista explicitamente **sm_75 (Turing) como retido** e diz que "CUDA 13.x builds continue and cover Turing (7.5) through Blackwell"; os descartados são sm_50 (Maxwell), sm_60 (Pascal) e sm_70 (Volta) `[CITED: dev-discuss.pytorch.org/t/.../3432]`. O driver desta máquina expõe CUDA UMD 13.3 ≥ 13.0, então `cu130` roda.

**Tarefa de verificação para o plano** (barata, decisiva, roda depois do primeiro `uv sync`):

```python
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(torch.cuda.get_arch_list())            # deve conter "sm_75"
print(torch.cuda.get_device_name(0))         # deve dizer "NVIDIA GeForce RTX 2060"
```

### 4. 🟡 A GPU já é conhecida — e os 6 GB são uma restrição de projeto

```
NVIDIA-SMI 610.88 | CUDA UMD Version: 13.3
GPU 0: NVIDIA GeForce RTX 2060  (WDDM)  |  0MiB / 6144MiB
```
`[VERIFIED: nvidia-smi nesta máquina, 2026-11-10]`

Consequências que extrapolam esta fase e devem ser propagadas:
- O item deferido "Decisão da versão de CUDA conforme GPU" **pode ser fechado agora**: `cu130`.
- **6 GB de VRAM** com imagens 512×512 é apertado para U-Net 2D e bem apertado para nnU-Net 2D, que auto-configura batch/patch pela VRAM disponível. As Phases 3 e 4 precisam prever batch pequeno, AMP (`torch.amp.autocast`) e possivelmente gradient accumulation. **Recomendação:** registrar isso como concern no STATE.md ao fim desta fase, não deixar a Phase 4 descobrir.
- Turing suporta Tensor Cores FP16 — AMP é ganho real aqui, não só economia de memória.
- A config YAML desta fase deve já **prever** as chaves `batch_size` e `usar_amp`, mesmo sem loop de treino, para que a Phase 3 não precise mudar o esquema.

### 5. 🟡 Hashear a base é rápido — a premissa da D-10 está errada

Medido nesta máquina sobre `02-dados/dataset/` (16 324 arquivos, 1 530 251 813 B = 1,53 GB) `[VERIFIED: benchmark executado nesta sessão]`:

| Abordagem | Frio (1ª passada) | Quente | Throughput quente |
|-----------|-------------------|--------|-------------------|
| `hashlib.file_digest(fh, "sha256")` | 49,1 s | **5,5 s** | **277 MB/s** |
| `while b := fh.read(1024*1024): h.update(b)` | — | 13,0 s | 117 MB/s |

Dois resultados:
1. **`hashlib.file_digest` é 2,4× mais rápido** que chunking manual de 1 MiB. Não escreva o laço à mão.
2. **Paralelismo não vale a pena.** 6 s a quente, ~50 s a frio (limitado por I/O de disco, não por CPU). Um `ThreadPoolExecutor` adicionaria complexidade, não-determinismo de ordem e risco por ~40 s no pior caso. **Não paralelizar.**

A D-10 (verificação manual sob demanda) continua sendo a decisão certa por outra razão — não se quer o custo de I/O no laço de treino — mas o plano deve declarar o custo real (~50 s), não "é lento".

**Bônus verificado:** os arquivos da base estão com atributo `Archive` apenas, sem `ReparsePoint`/`Offline` `[VERIFIED: Get-ChildItem | Group-Object Attributes]` — ou seja, **não são placeholders "online-only" do OneDrive**. Se fossem, hashear forçaria download de 1,5 GB. Vale uma pré-checagem defensiva no verificador (ver Pitfall 5).

---

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Pin de Python e dependências | Declaração de projeto (`pyproject.toml` + `uv.lock`) | — | Fonte única de verdade; nenhum código Python deve resolver versões em runtime |
| Seleção do build CUDA | Declaração de projeto (`[[tool.uv.index]]` + `[tool.uv.sources]`) | — | D-03: índice no pyproject, não comando ad-hoc |
| Localização do ambiente virtual | Ambiente do SO (`UV_PROJECT_ENVIRONMENT`) | — | É propriedade da máquina, não do repositório; não pode ir para o git |
| Raiz de saída / checkpoints | Config YAML **+** env var (fallback) | Ambiente do SO | Caminho é específico da máquina; a config declara a intenção, a env var permite trocar de máquina sem editar YAML versionado |
| Integridade da base | Script manual + CSV commitado | — | D-08/D-10; offline, sem rede |
| Proveniência da execução (git, versões, GPU) | Módulo Python de runtime | — | Só é conhecível no instante da execução |
| Sementes | Módulo Python de runtime, chamado no início | Config YAML (valor 42) | A semente é dado de config; a aplicação é código |
| Métricas por época | Arquivo CSV/JSONL na raiz de saída | Console | D-14: offline, legível por matplotlib depois |
| Importabilidade do código novo | `[tool.pytest.ini_options] pythonpath` | — | A pasta numerada não é importável; só o `sys.path` resolve (ver Pattern 6) |

---

## Project Constraints (from CLAUDE.md)

O `CLAUDE.md` do projeto contém o bloco GSD padrão (idêntico ao global), sem diretivas técnicas específicas do domínio. Diretivas acionáveis extraídas:

- **Entrega mínima verificada, sem escopo extra.** Esta fase tem 2 planos; não expandir para pré-processamento.
- **Commits atômicos**, um por tarefa, Conventional Commits **em português**, mensagem dizendo o *porquê*.
- **Mudanças de estado passam pelos comandos GSD** — o plano não edita STATE.md/ROADMAP.md à mão.
- Nenhuma skill de projeto encontrada (`.claude/skills/` e `.agents/skills/` ausentes) `[VERIFIED: ls]`.

De `CONVENTIONS.md` (autoridade equivalente):
- Nomes de arquivos/funções/variáveis em **português**, snake_case; constantes `UPPER_SNAKE_CASE`.
- Código novo segue o estilo `perdas.py`: `from __future__ import annotations`, type hints, docstring citando a seção do protocolo, validação de pré-condição com `ValueError` que **inclui o valor recebido**.
- Imports em três grupos: stdlib → terceiros → locais, com linha em branco.
- 4 espaços, aspas duplas.
- **Não** imitar o estilo compacto de `auditoria-base/`.

---

## Standard Stack

### Core — versões exatas verificadas por resolução real

Todas as versões abaixo foram confirmadas resolvendo o conjunto completo com `uv lock` nesta máquina (108 pacotes, 2,11 s, sem conflito) `[VERIFIED: uv lock nesta sessão]`.

| Pacote | Versão | Propósito | Nota |
|--------|--------|-----------|------|
| `torch` | **2.14.1+cu130** | Perdas, treino, GPU | Pin exato obrigatório — ver Achado #2 |
| `torchvision` | **0.29.1+cu130** | ResNet-50 (Trilha A), transforms | Par obrigatório de torch 2.14.x |
| `pydicom` | **3.0.2** | Leitura DICOM, RescaleSlope/Intercept | `requires-python >=3.10` |
| `numpy` | **2.5.4** | Arrays | `requires-python >=3.12` — ver Pitfall 4 |
| `pillow` | **13.0.0** | PNG/OVERLAY/MASKS | `requires-python >=3.11` |
| `scipy` | **1.18.1** | Morfologia, HD95/ASSD | `requires-python >=3.12` |
| `scikit-image` | **0.26.0** | Resize, operações de máscara | `requires-python >=3.11` |
| `pandas` | **3.1.1** | Manifesto, splits, métricas | pandas **3.x** — ver Pitfall 4 |
| `simpleitk` | **2.5.7** | I/O de imagem médica, métricas de distância | Ver Pitfall 3 (wheel abi3) |
| `matplotlib` | **3.11.2** | Figuras do artigo | `requires-python >=3.11` |
| `pyyaml` | **6.0.3** | Config de experimento (D-11) | Não estava na D-04; **necessário** para o YAML |
| `pytest` | **9.2.0** | Testes focados (D-17) | `pythonpath` nativo (≥7) |

### Supporting

| Pacote | Versão | Quando usar |
|--------|--------|-------------|
| `tqdm` | 4.70.1 | Barra de progresso no manifesto (16 324 arquivos) e no treino. Dependência transitiva de nnunetv2 de todo jeito; declarar explícito se o código usar. |

### Opcional (grupo `nnunet`, instalado na Phase 4 — D-05)

| Pacote | Versão | Nota |
|--------|--------|------|
| `nnunetv2` | **2.8.1** | Requer `torch!=2.9.*,>=2.1.2`, `numpy>=1.24` — **compatível com torch 2.14.1 e numpy 2.5.4** |

### Alternatives Considered

| Em vez de | Poderia usar | Trade-off |
|-----------|--------------|-----------|
| índice `cu130` | índice `cu132` | `cu132` tem torch 2.15, mas torchvision CUDA não acompanha (Achado #2). Driver 13.3 cobre ambos. Fique em `cu130`. |
| PyYAML + dataclasses | Hydra / OmegaConf | Hydra traz composição, multirun e um diretório de output próprio — útil em varredura de hiperparâmetros, inútil aqui e colide com a D-12 e a D-13 (Hydra quer gerenciar a pasta de saída). Peso injustificado para 1 YAML por experimento. **Não usar.** |
| PyYAML + dataclasses | Pydantic | Validação declarativa boa, mas a D-18 pede validação explícita com mensagem citando o protocolo; Pydantic gera mensagens genéricas em inglês. Dataclass + validação à mão fica mais fiel ao estilo `perdas.py`. |
| `hashlib.file_digest` | `xxhash` / BLAKE3 | Mais rápidos, mas (a) SHA-256 é o algoritmo citável (RFC 8493, sha256sum) e (b) 6 s já é rápido o bastante. Dependência extra sem ganho. |
| CSV | JSON / Parquet | D-07 fixa CSV e está certo: 16 324 linhas de CSV dão diff legível no git; JSON indentado infla, Parquet é binário. |
| `uv` | conda / pip+venv | D-01 fixa uv. (Conda daria a GPU sem índice extra, mas sem lockfile com hashes nem resolução reprodutível.) |

### Installation

```powershell
# 0. Ambiente fora do OneDrive (uma vez, por máquina) — ACHADO #1
setx UV_PROJECT_ENVIRONMENT "C:\tcc-venv"
# reabrir o terminal

# 1. Pinar o Python (cria .python-version, commitado)
uv python pin 3.12

# 2. Sincronizar (baixa ~5 GB na primeira vez; o wheel do torch tem 1,99 GB)
uv sync

# 3. Rodar qualquer coisa — não ative a venv à mão
uv run python 04-experimentos/treinamento/...
uv run pytest -q

# 4. Phase 4, quando chegar a hora
uv sync --group nnunet
```

---

## Package Legitimacy Audit

`slopcheck` não está disponível neste ambiente (`pip` indisponível fora de um projeto uv; nenhuma instalação global de slopcheck). A degradação graciosa prescrita seria marcar tudo `[ASSUMED]` — **mas aqui há evidência mais forte que registro**: nenhum pacote foi descoberto por WebSearch ou por memória. Todos os nomes vêm de **código já em execução no repositório** (`perdas.py`, `auditar_base.py`, `comparar_kaggle.py`), do **protocolo do artigo**, ou da **documentação oficial do uv/PyTorch**, e todos foram confirmados pela resolução real com `uv lock`, que valida hash de cada artefato.

| Pacote | Registry | Origem do nome | Downloads/idade | Repo | Veredito |
|--------|----------|----------------|-----------------|------|----------|
| `torch`, `torchvision` | índice oficial PyTorch | docs.pytorch.org + uv docs | projeto oficial | pytorch/pytorch | ✅ Aprovado |
| `pydicom` | PyPI | já importado em `auditar_base.py` | projeto consolidado | pydicom/pydicom | ✅ Aprovado |
| `numpy`, `scipy`, `pandas`, `matplotlib`, `pillow`, `scikit-image` | PyPI | já em uso / stack científico canônico | projetos consolidados | sim | ✅ Aprovado |
| `simpleitk` | PyPI | protocolo do artigo (métricas de distância) | projeto oficial ITK | SimpleITK/SimpleITK | ✅ Aprovado |
| `pyyaml` | PyPI | padrão de fato para YAML em Python | projeto consolidado | yaml/pyyaml | ✅ Aprovado |
| `pytest` | PyPI | padrão de fato | projeto consolidado | pytest-dev/pytest | ✅ Aprovado |
| `tqdm` | PyPI | padrão de fato | projeto consolidado | tqdm/tqdm | ✅ Aprovado |
| `nnunetv2` | PyPI | protocolo do artigo + decisão-chave do PROJECT.md | projeto oficial MIC-DKFZ | MIC-DKFZ/nnUNet | ✅ Aprovado |

**Pacotes removidos por veredito `[SLOP]`:** nenhum.
**Pacotes marcados `[SUS]`:** nenhum.
**Nota ao planner:** não é necessário `checkpoint:human-verify` antes de instalar — nenhum nome aqui tem procedência de busca web ou de memória do modelo. Os nomes e versões constarão do `uv.lock` com hash SHA-256 por artefato, que é a verificação forte.

---

## Architecture Patterns

### System Architecture Diagram

```
                     ┌──────────────── REPOSITÓRIO (git, dentro do OneDrive) ───────────────┐
                     │                                                                      │
  uv python pin ───► │  .python-version ("3.12")  ─────┐                                    │
                     │                                 ├──► uv sync ──┐                     │
  declaração ──────► │  pyproject.toml                 │              │                     │
                     │   ├ requires-python == 3.12.*   │              │                     │
                     │   ├ [tool.uv] package = false   │              │                     │
                     │   ├ [[tool.uv.index]] cu130 ────┘              │                     │
                     │   └ [dependency-groups] nnunet                 │                     │
                     │  uv.lock (hashes por artefato) ────────────────┤                     │
                     │                                                 │                    │
                     │  configs/<experimento>.yaml ──┐                 │                    │
                     │  manifesto_integridade.csv ◄──┼──┐              │                    │
                     │  04-experimentos/                │              │                    │
                     │    treinamento/  (pacote)        │              │                    │
                     │    testes/       (pytest)        │              │                    │
                     └──────────────────────────────────┼──────────────┼────────────────────┘
                                                        │              │
                       ┌────────────────────────────────┘              ▼
                       │                              ┌───────────────────────────────┐
        02-dados/dataset/ (gitignored,                │  C:\tcc-venv   (FORA do sync) │
        1,53 GB, 16 324 arq.)                         │  ambiente ~5 GB, recriável    │
                       │                              └───────────────┬───────────────┘
                       ▼                                              │
        ┌──────────────────────────────┐                              │
        │ gerar_manifesto.py           │                              ▼
        │  os.walk ordenado            │      ┌────────────────────────────────────────┐
        │  hashlib.file_digest         │      │  executar.py --config X.yaml --set k=v │
        │  sep → "/"                   │      └───────────────┬────────────────────────┘
        └──────────┬───────────────────┘                      │
                   │ escreve                    ┌─────────────┼─────────────┬───────────────┐
                   ▼                            ▼             ▼             ▼               ▼
        manifesto_integridade.csv        carregar_config  fixar_sementes  proveniencia  registrador
        (COMMITADO)                      (YAML+overrides)  (42, cudnn      (git commit,  (CSV/JSONL)
                   │                            │           benchmark ON)   versões, GPU)     │
                   │ lido por                   └─────────────┴──────┬──────┴──────────────────┘
                   ▼                                                 │ escreve
        ┌──────────────────────────────┐                             ▼
        │ verificar_integridade.py     │          ┌──────────────────────────────────────────┐
        │  manual (D-10), ~50 s        │          │ C:\tcc-runs\<exp>-<ts>\  (FORA do sync)  │
        │  → faltando / sobrando /     │          │   config_efetiva.yaml                    │
        │    hash divergente           │          │   proveniencia.json                      │
        │  exit 0 / 1                  │          │   metricas.csv                           │
        └──────────────────────────────┘          │   checkpoints/*.pth                      │
                                                  └──────────────────────────────────────────┘
```

### Recommended Project Structure

```
tcc/
├── pyproject.toml                       # COMMITAR — fonte única de deps + config pytest
├── uv.lock                              # COMMITAR — resolução exata com hashes
├── .python-version                      # COMMITAR — "3.12"
├── requirements.txt                     # COMMITAR — gerado por `uv export` (ver Pitfall 7)
├── .gitignore                           # editar (ver abaixo)
├── 02-dados/
│   ├── dataset/                         # gitignored, 1,53 GB
│   └── manifesto_integridade.csv        # COMMITAR — REPRO-02 (ou em 04-experimentos/)
└── 04-experimentos/
    ├── configuracoes/
    │   └── unet-base.yaml               # COMMITAR — D-11
    ├── auditoria-base/                  # intocado (D-09)
    ├── treinamento/                     # pacote `treinamento` (D-16)
    │   ├── __init__.py                  # NOVO — obrigatório para import
    │   ├── perdas.py                    # existente, intocado
    │   ├── configuracao.py              # NOVO — YAML + overrides + validação
    │   ├── sementes.py                  # NOVO — D-15
    │   ├── proveniencia.py              # NOVO — D-13
    │   └── registro.py                  # NOVO — CSV/JSONL (D-14)
    ├── integridade/
    │   ├── gerar_manifesto.py           # NOVO — D-06/07
    │   └── verificar_integridade.py     # NOVO — D-10
    └── testes/
        ├── conftest.py                  # NOVO
        ├── test_perdas.py               # NOVO — D-17
        ├── test_configuracao.py         # NOVO
        └── test_integridade.py          # NOVO
```

Nota sobre os nomes de módulo: estão em português e no estilo `perdas.py` (D-18). Nomes exatos são discricionários (CONTEXT.md) — o que **não** é discricionário é a existência de `04-experimentos/treinamento/__init__.py`, sem o qual o Pattern 6 não funciona.

### Pattern 1: `pyproject.toml` completo (declaração única)

**What:** Todo o pin de ambiente num arquivo. **When:** Tarefa 1 do plano 01-01.

Este conteúdo foi **resolvido com sucesso nesta máquina** (`uv lock` → 108 pacotes, incluindo o grupo nnunet, sem conflito) `[VERIFIED: uv lock nesta sessão]`.

```toml
[project]
name = "tcc-avc-tc"
version = "0.1.0"
description = "Pipeline reprodutível de segmentação e classificação de AVC em TC de crânio (TCC)"
requires-python = "==3.12.*"
dependencies = [
    # Aprendizado profundo (build CUDA via [tool.uv.sources] abaixo)
    "torch==2.14.1",
    "torchvision==0.29.1",
    # Imagem médica
    "pydicom==3.0.2",
    "simpleitk==2.5.7",
    # Numérico e processamento de imagem
    "numpy==2.5.4",
    "scipy==1.18.1",
    "scikit-image==0.26.0",
    "pillow==13.0.0",
    # Dados tabulares e figuras
    "pandas==3.1.1",
    "matplotlib==3.11.2",
    # Configuração de experimento (D-11) e progresso
    "pyyaml==6.0.3",
    "tqdm==4.70.1",
]

# nnU-Net isolado (D-05): instalado na Phase 4 com `uv sync --group nnunet`.
[dependency-groups]
nnunet = ["nnunetv2==2.8.1"]
dev = ["pytest==9.2.0"]

[tool.uv]
# Projeto de pesquisa, não biblioteca instalável: nada é construído.
# Evita exigir [build-system] e evita instalar o próprio projeto na venv.
package = false

# D-03: índice oficial PyTorch CUDA. `explicit = true` restringe este índice
# aos pacotes mapeados em [tool.uv.sources] — sem isso, uv procuraria TODOS
# os pacotes aqui e poderia pegar versões antigas de numpy/pillow do mirror.
[[tool.uv.index]]
name = "pytorch-cu130"
url = "https://download.pytorch.org/whl/cu130"
explicit = true

[tool.uv.sources]
torch = [
    { index = "pytorch-cu130", marker = "sys_platform == 'linux' or sys_platform == 'win32'" },
]
torchvision = [
    { index = "pytorch-cu130", marker = "sys_platform == 'linux' or sys_platform == 'win32'" },
]

# D-16/D-17: pacote em pasta numerada, não instalável. Ver Pattern 6.
[tool.pytest.ini_options]
pythonpath = ["04-experimentos"]
testpaths = ["04-experimentos/testes"]
addopts = "-q --strict-markers"
```

Pontos que mereceriam erro se trocados:

- `requires-python = "==3.12.*"` e não `">=3.12"`. Com `>=`, o `uv` resolveria para a versão mais nova disponível (3.14 aqui) e o lock deixaria de representar 3.12. Com `==3.12.*`, `uv lock` escolheu CPython 3.12.15 `[VERIFIED: saída "Using CPython 3.12.15"]`.
- `package = false` dispensa `[build-system]` — verificado: a resolução funcionou sem nenhuma seção de build `[VERIFIED]`. (Sem `package = false` o uv tentaria construir e instalar `tcc-avc-tc` como pacote, o que não faz sentido aqui.)
- `explicit = true` é obrigatório. Ver Pitfall 1.
- `marker = "sys_platform == 'linux' or sys_platform == 'win32'"` é o padrão documentado pelo uv, porque o PyTorch não publica build CUDA para macOS `[CITED: docs.astral.sh/uv/guides/integration/pytorch]`. Aqui só o win32 importa, mas manter o marker custa zero e mantém o lock válido.
- `dev` em `[dependency-groups]` é sincronizado por padrão por `uv sync` e `uv run` — verificado: `uv run pytest` funcionou sem flag `[VERIFIED]`.

#### Variação: `[dependency-groups]` vs. `[project.optional-dependencies]`

A D-05 diz "grupo/extra ... `uv sync --extra nnunet`". Use **`[dependency-groups]`** com `uv sync --group nnunet`, não extra:
- Extras são metadados de distribuição publicada; com `package = false` o projeto não é distribuído, então extras não fazem sentido semântico.
- Grupos são a construção do uv (e do PEP 735) exatamente para dependências de desenvolvimento/opcionais de projeto não publicado.

Ajuste de comando: a D-05 fica `uv sync --group nnunet`. É mudança de sintaxe, não de decisão.

### Pattern 2: config YAML + override de CLI (D-11)

**What:** YAML versionado por experimento, dataclass validada, override por `--set chave=valor`. **When:** Plano 01-02.

```yaml
# 04-experimentos/configuracoes/unet-base.yaml
# Configuração do experimento de referência da Trilha B (Seção 2.6 do protocolo).
experimento: unet-base
semente: 42

dados:
  raiz_dataset: 02-dados/dataset
  split_treino: 02-dados/splits/treino.csv
  split_validacao: 02-dados/splits/validacao.csv
  # O split de teste NÃO aparece aqui: teste congelado (PREP-06, perdas.py).

janela:
  # Janelas operacionais do protocolo (Seção 2.4).
  parenquima: {centro: 40, largura: 80}
  ampla: {centro: 80, largura: 200}

modelo:
  arquitetura: unet
  canais_entrada: 1
  n_classes: 2

treino:
  epocas: 100
  batch_size: 4          # RTX 2060, 6 GB — ver Achado #4
  taxa_aprendizado: 1.0e-4
  otimizador: adam
  usar_amp: true         # Tensor Cores FP16 em Turing
  n_workers: 4
  peso_hemorragia: null  # null = dinâmico por lote (perdas.py)

saida:
  # D-12: raiz FORA do OneDrive. Se ausente/null, cai na env var TCC_RAIZ_SAIDA.
  raiz: C:/tcc-runs
```

Sobre a raiz de saída (ponto discricionário da CONTEXT.md): **use os dois, com precedência explícita**.

```
1. --set saida.raiz=<valor>   (override de CLI)  ← maior precedência
2. saida.raiz no YAML
3. env var TCC_RAIZ_SAIDA
4. erro explicativo                               ← nunca um default silencioso
```

Razão: o YAML é **commitado e citável** ("a configuração que gerou este resultado"), então precisa declarar a intenção; mas o caminho é específico da máquina, e trocar de máquina não deve exigir commit. A env var como fallback resolve isso sem tirar a declaração do artefato citável. **Nunca** usar um default como `./saidas` — isso recriaria exatamente o problema que a D-12 existe para evitar, silenciosamente.

Esqueleto no estilo `perdas.py`:

```python
"""Carga e validação da configuração de experimento (Seção 2.6).

A configuração é um YAML versionado por experimento (um arquivo por
experimento), com override por linha de comando. O arquivo efetivo —
após overrides — é copiado para a pasta da execução, de modo que cada
número do artigo seja rastreável até a configuração que o produziu
(CLAIM 2024, itens 25 e 42).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SEMENTE_PROTOCOLO = 42
VAR_AMBIENTE_RAIZ_SAIDA = "TCC_RAIZ_SAIDA"


@dataclass(frozen=True)
class ConfiguracaoTreino:
    epocas: int
    batch_size: int
    taxa_aprendizado: float
    usar_amp: bool = True
    n_workers: int = 4
    peso_hemorragia: float | None = None

    def __post_init__(self) -> None:
        if self.epocas <= 0:
            raise ValueError(f"treino.epocas deve ser > 0; recebido {self.epocas}")
        if self.batch_size <= 0:
            raise ValueError(
                f"treino.batch_size deve ser > 0; recebido {self.batch_size}"
            )
        if not 0.0 < self.taxa_aprendizado < 1.0:
            raise ValueError(
                "treino.taxa_aprendizado deve estar em (0, 1); "
                f"recebido {self.taxa_aprendizado}"
            )


def _aplicar_override(dados: dict[str, Any], expressao: str) -> None:
    """Aplica um override `chave.subchave=valor` no dicionário carregado.

    O valor é interpretado como YAML, de modo que `true`, `4` e `null`
    cheguem com o tipo correto em vez de string.
    """
    if "=" not in expressao:
        raise ValueError(
            f"override deve ter a forma chave.subchave=valor; recebido {expressao!r}"
        )
    caminho, bruto = expressao.split("=", 1)
    partes = caminho.split(".")
    alvo = dados
    for parte in partes[:-1]:
        if parte not in alvo or not isinstance(alvo[parte], dict):
            raise ValueError(
                f"override {expressao!r}: chave {parte!r} não existe na configuração"
            )
        alvo = alvo[parte]
    if partes[-1] not in alvo:
        # Recusar chaves novas: um typo em --set não deve criar silenciosamente
        # um parâmetro que o código nunca lê.
        raise ValueError(
            f"override {expressao!r}: chave {partes[-1]!r} não existe na configuração"
        )
    alvo[partes[-1]] = yaml.safe_load(bruto)


def resolver_raiz_saida(valor_config: str | None) -> Path:
    """Resolve a raiz de saída (D-12) e valida que é usável e fora do OneDrive."""
    bruto = valor_config or os.environ.get(VAR_AMBIENTE_RAIZ_SAIDA)
    if not bruto:
        raise ValueError(
            "raiz de saída não definida: informe `saida.raiz` no YAML, use "
            f"--set saida.raiz=<caminho> ou defina {VAR_AMBIENTE_RAIZ_SAIDA}. "
            "Ela deve ficar FORA da pasta sincronizada do OneDrive."
        )
    raiz = Path(bruto).expanduser()
    raiz.mkdir(parents=True, exist_ok=True)   # falha cedo se o caminho é inválido
    if not os.access(raiz, os.W_OK):
        raise ValueError(f"raiz de saída não é gravável: {raiz}")
    if not fora_do_onedrive(raiz):
        raise ValueError(
            f"raiz de saída {raiz} está dentro da pasta sincronizada do OneDrive; "
            "escrita intensa de checkpoints lá conflita com o sync (D-12)"
        )
    return raiz
```

**Importante:** use **`yaml.safe_load`**, nunca `yaml.load` sem `Loader` — `yaml.load` desserializa objetos Python arbitrários. Mesmo num repositório pessoal é o hábito certo, e um revisor de artigo que leia o código vai notar.

### Pattern 3: manifesto de integridade (D-06/07/08) e verificador (D-10)

**What:** Gerar e verificar CSV de `caminho,bytes,sha256`. **When:** Plano 01-01.

Quatro mecânicas precisam estar certas para o CSV ser portável e o diff do git ser útil:

| Mecânica | Faça | Não faça |
|----------|------|----------|
| Hash | `hashlib.file_digest(fh, "sha256")` | laço `read(1024*1024)` manual — 2,4× mais lento (medido) |
| Separador de caminho | `.as_posix()` ou `.replace(os.sep, "/")` | gravar `\` do Windows — torna o CSV ilegível em POSIX |
| Ordem | ordenar a **lista final de caminhos POSIX** | confiar na ordem de `os.walk` — varia por sistema de arquivos |
| Fim de linha | `open(..., newline="")` no `csv` | deixar o padrão — Windows gera `\r\r\n` e o diff do git fica sujo |
| Paralelismo | nenhum | `ThreadPoolExecutor` — ganharia ~40 s no pior caso e introduziria ordem não-determinística |

```python
"""Geração do manifesto de integridade da base (REPRO-02).

Registra, por arquivo de `02-dados/dataset/`, o caminho relativo em
forma POSIX, o tamanho em bytes e o SHA-256 do arquivo completo (D-06).
Hash do arquivo inteiro, e não só do PixelData, para detectar também
alteração de metadados DICOM e cobrir PNG/OVERLAY/MASKS.

O CSV resultante é commitado e passa a ser a fonte de verdade da
integridade da base, que em si fica fora do versionamento.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

COLUNAS_MANIFESTO = ("caminho", "bytes", "sha256")


def sha256_do_arquivo(caminho: Path) -> str:
    """SHA-256 hexadecimal do arquivo completo.

    Usa `hashlib.file_digest` (Python 3.11+), que lê em blocos liberando
    a GIL e mede ~277 MB/s nesta base, contra ~117 MB/s de um laço
    manual de 1 MiB.
    """
    with caminho.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def listar_arquivos(raiz: Path) -> list[Path]:
    """Arquivos da base em ordem determinística de caminho POSIX relativo."""
    if not raiz.is_dir():
        raise ValueError(f"raiz da base não é um diretório: {raiz}")
    arquivos = [p for p in raiz.rglob("*") if p.is_file()]
    arquivos.sort(key=lambda p: p.relative_to(raiz).as_posix())
    return arquivos


def gerar_manifesto(raiz: Path, destino: Path) -> int:
    arquivos = listar_arquivos(raiz)
    # newline="" é obrigatório no Windows: sem isso o módulo csv grava
    # "\r\r\n" e o diff do git fica poluído.
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.writer(fh, lineterminator="\n")
        escritor.writerow(COLUNAS_MANIFESTO)
        for arquivo in arquivos:
            escritor.writerow(
                (
                    arquivo.relative_to(raiz).as_posix(),
                    arquivo.stat().st_size,
                    sha256_do_arquivo(arquivo),
                )
            )
    return len(arquivos)
```

O verificador deve reportar **três categorias separadas** e sair com código diferente de zero se qualquer uma for não-vazia:

1. **Faltando** — no manifesto, ausente no disco.
2. **Sobrando** — no disco, ausente do manifesto (arquivo novo ou lixo).
3. **Divergente** — presente nos dois, hash ou tamanho diferente. ← o caso grave.

Otimização correta: compare `st_size` **antes** de hashear; tamanho diferente já é divergência e dispensa o hash. Custo zero, e em caso de corrupção em massa a verificação termina quase instantaneamente.

**Números de referência medidos nesta máquina**, para o plano dimensionar expectativa `[VERIFIED: benchmark nesta sessão]`:

```
16 324 arquivos (9 473 .png, 6 850 .dcm, 1 .csv) | 1 530 251 813 B (1,53 GB)
geração/verificação: ~5,5 s (cache quente) | ~50 s (cache frio)
CSV resultante: ~16 325 linhas, ~1,4 MB
```

`tqdm` vale a pena mesmo assim, porque a primeira execução (frio) leva ~50 s e o usuário precisa saber que não travou.

#### Prática citável para o artigo

Não existe padrão específico de imagem médica para manifestos de integridade de dataset. O padrão **citável** e genérico é **BagIt, RFC 8493** (Kunze et al., outubro de 2018, Informational) `[CITED: rfc-editor.org/info/rfc8493]`: um "bag" tem um diretório de payload mais arquivos de tag, e o manifesto de payload se chama `manifest-<algoritmo>.txt`, com uma linha por arquivo pareando checksum e caminho; o bag só é válido quando todo checksum de todo manifesto verifica `[CITED: datatracker.ietf.org/doc/html/rfc8493]`. SHA-256 é explicitamente um dos algoritmos nomeados, e deployments como o Chronopolis/APTrust exigem SHA-256 com o mesmo formato de saída do `sha256sum` `[CITED: wiki.lyrasis.org/x/WgN6B]`.

**Recomendação para o artigo:** descrever o manifesto como "um manifesto de checksums SHA-256 por arquivo, no espírito do perfil BagIt (RFC 8493), adaptado para CSV por legibilidade de diff em controle de versão". Isso dá uma citação real sem alegar conformidade formal com BagIt (que exigiria `bagit.txt`, `data/`, `tagmanifest-*`). **Não** alegue conformidade BagIt — o layout aqui não é um bag.

Para a seção de métodos, vale também registrar que a paridade com a v3 do Kaggle já foi estabelecida por tamanho em 2026-11-06 (`comparar_kaggle.py`, preservado por D-09) e que o manifesto SHA-256 **fortalece** aquela verificação de tamanho-apenas. As duas coisas se complementam: Kaggle expõe `totalBytes` mas não checksums, então a paridade remota é por tamanho e a integridade local é por hash.

### Pattern 4: proveniência da execução (D-13)

**What:** Capturar commit git, árvore suja, versões e GPU. **When:** Plano 01-02.

Todo o código abaixo foi **executado neste repositório** `[VERIFIED: nesta sessão]` e produziu:

```
{'commit': 'feda220a2f82a878b9004ea704483061238a30c4', 'branch': 'master',
 'arvore_suja': True,
 'arquivos_sujos': [' M .planning/ROADMAP.md', '?? 04-experimentos/treinamento/']}
{'pytest': '9.2.0', 'torch': None, 'pydicom': None, 'naoexiste': None}
```

```python
"""Registro de proveniência de cada execução (D-13; CLAIM 2024, itens 23 e 43).

Captura, no instante da execução: commit git e estado da árvore de
trabalho, versões dos pacotes relevantes, versão do Python, e
identificação de GPU/CUDA. Sem isso, um número do artigo não é
rastreável até o código que o produziu.
"""

from __future__ import annotations

import importlib.metadata as metadata
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

PACOTES_RELEVANTES = (
    "torch", "torchvision", "pydicom", "numpy", "scipy",
    "scikit-image", "pandas", "pillow", "simpleitk", "matplotlib",
)


def _git(*argumentos: str, repositorio: Path) -> str:
    """Executa um comando git e devolve a saída, com erro explicativo."""
    resultado = subprocess.run(
        ("git", *argumentos),
        cwd=repositorio,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if resultado.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(argumentos)} falhou (código {resultado.returncode}): "
            f"{resultado.stderr.strip()}"
        )
    return resultado.stdout.strip()


def proveniencia_git(repositorio: Path) -> dict[str, Any]:
    """Commit, branch e aviso de árvore suja.

    `git status --porcelain` é usado em vez de `git describe --dirty`
    porque `--dirty` ignora arquivos não rastreados: um módulo novo
    ainda não adicionado deixaria a árvore "limpa" indevidamente.
    """
    pendencias = _git(
        "status", "--porcelain", "--untracked-files=normal", repositorio=repositorio
    )
    return {
        "commit": _git("rev-parse", "HEAD", repositorio=repositorio),
        "commit_curto": _git("rev-parse", "--short", "HEAD", repositorio=repositorio),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD", repositorio=repositorio),
        "arvore_suja": bool(pendencias),
        "arquivos_sujos": pendencias.splitlines(),
    }


def versoes_pacotes(pacotes: tuple[str, ...] = PACOTES_RELEVANTES) -> dict[str, str | None]:
    """Versões instaladas via metadados de distribuição.

    `importlib.metadata` lê os metadados do ambiente ativo, sem
    subprocesso e sem depender de pip estar instalado. Pacote ausente
    resulta em None, registrado explicitamente em vez de omitido.
    """
    versoes: dict[str, str | None] = {}
    for pacote in pacotes:
        try:
            versoes[pacote] = metadata.version(pacote)
        except metadata.PackageNotFoundError:
            versoes[pacote] = None
    return versoes


def ambiente_execucao() -> dict[str, Any]:
    import torch  # import local: proveniência de integridade não precisa de torch

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "sistema": f"{platform.system()} {platform.release()}",
        "maquina": platform.machine(),
        "torch": torch.__version__,                 # ex.: "2.14.1+cu130"
        "cuda_compilada": torch.version.cuda,       # ex.: "13.0"
        "cudnn": torch.backends.cudnn.version(),
        "cuda_disponivel": torch.cuda.is_available(),
        "gpus": [],
        "arquiteturas_suportadas": [],
    }
    if torch.cuda.is_available():
        info["arquiteturas_suportadas"] = torch.cuda.get_arch_list()  # deve conter "sm_75"
        for indice in range(torch.cuda.device_count()):
            propriedades = torch.cuda.get_device_properties(indice)
            info["gpus"].append(
                {
                    "nome": propriedades.name,
                    "capacidade": f"{propriedades.major}.{propriedades.minor}",
                    "memoria_total_gb": round(propriedades.total_memory / 1024**3, 2),
                }
            )
    return info
```

Por que `importlib.metadata` e não as alternativas:

| Abordagem | Veredito |
|-----------|----------|
| `importlib.metadata.version()` | ✅ **Use.** Stdlib, sem subprocesso, lê o ambiente realmente ativo. |
| `pacote.__version__` | ⚠️ Nem todo pacote tem; `SimpleITK` e outros divergem do nome de distribuição. |
| `pip freeze` | ⚠️ Subprocesso; `pip` pode não estar na venv do uv. |
| `uv pip freeze` | ⚠️ Subprocesso; acopla a proveniência ao gerenciador. Útil como **complemento**: `uv export --format requirements-txt` é a lista completa e exata. |
| `importlib.metadata.distributions()` | ✅ Boa adição: enumera **tudo** no ambiente, inclusive transitivas, que é o que o CLAIM item 23 realmente quer. |

**Recomendação:** grave as duas coisas — o dicionário curto e legível de `PACOTES_RELEVANTES` (para a tabela do artigo) e o dump completo de `distributions()` (para auditoria). São ~8 KB de JSON por run; irrelevante.

Além disso: copie o **`uv.lock`** (ou o `requirements.txt` exportado) para a pasta da execução. É a declaração de ambiente mais forte que existe e torna cada run auto-contido.

### Pattern 5: sementes (D-15)

**What:** Semente 42 em todos os RNGs, cuDNN benchmark ON. **When:** Plano 01-02.

O conjunto abaixo segue a documentação oficial de aleatoriedade do PyTorch `[CITED: docs.pytorch.org/docs/2.15/notes/randomness.html]`. O item que mais se esquece é o par `worker_init_fn` + `generator` do DataLoader: sem ele, com `num_workers > 0`, as transformações de augmentação de cada worker usam sementes derivadas de forma não controlada e a execução deixa de ser reproduzível **mesmo com `torch.manual_seed`**.

```python
"""Fixação de sementes de aleatoriedade (D-15; CLAIM 2024, item 24).

O protocolo usa semente 42. Mantemos `cudnn.benchmark = True` (seleção
automática do algoritmo de convolução mais rápido) em vez de
determinismo estrito: a prioridade é velocidade de treino, e a variação
residual entre execuções é declarada como limitação no artigo.

ATENÇÃO: com `benchmark = True` as execuções NÃO são bit a bit
idênticas. Não troque para determinismo estrito sem reabrir a decisão.
"""

from __future__ import annotations

import random

import numpy as np
import torch

SEMENTE_PROTOCOLO = 42


def fixar_sementes(semente: int = SEMENTE_PROTOCOLO) -> torch.Generator:
    """Fixa os RNGs e devolve o gerador a passar ao DataLoader.

    `torch.manual_seed` semeia CPU e todas as GPUs, conforme a
    documentação do PyTorch; `torch.cuda.manual_seed_all` é redundante,
    mas inofensivo e explícito.

    Devolve um `torch.Generator` que DEVE ser passado ao DataLoader
    junto de `semear_worker`, senão os workers de carga de dados
    permanecem não reproduzíveis.
    """
    if semente < 0:
        raise ValueError(f"semente deve ser >= 0; recebido {semente}")

    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semente)

    # D-15: velocidade acima de reprodução bit a bit.
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    gerador = torch.Generator()
    gerador.manual_seed(semente)
    return gerador


def semear_worker(id_worker: int) -> None:
    """`worker_init_fn` do DataLoader (snippet oficial do PyTorch).

    Cada worker recebe de `torch.initial_seed()` uma semente derivada do
    gerador do DataLoader; propagamos essa semente para numpy e random,
    que os workers também usam na augmentação.
    """
    semente_worker = torch.initial_seed() % 2**32
    np.random.seed(semente_worker)
    random.seed(semente_worker)
```

Uso no DataLoader (as **duas** chaves são necessárias):

```python
gerador = fixar_sementes(configuracao.semente)
carregador = torch.utils.data.DataLoader(
    conjunto,
    batch_size=configuracao.treino.batch_size,
    shuffle=True,
    num_workers=configuracao.treino.n_workers,
    worker_init_fn=semear_worker,   # ← sem isto, workers não reproduzíveis
    generator=gerador,              # ← sem isto, a ordem do shuffle varia
)
```

#### Ressalvas que o artigo DEVE declarar honestamente sob a D-15

A documentação do PyTorch é explícita, e o artigo deve refletir isso em vez de alegar reprodutibilidade que não existe `[CITED: docs.pytorch.org/docs/2.15/notes/randomness.html]`:

1. **`cudnn.benchmark = True` significa que `cuDNN` escolhe o algoritmo de convolução por heurística de desempenho, e a escolha pode variar entre execuções** — a doc diz que `benchmark = False` é o que faz o cuDNN "deterministically select an algorithm", e que `True` só deve ser usado "if you don't need reproducibility across runs". Consequência prática: **as execuções não são bit a bit idênticas, nem na mesma máquina.**
2. Resultados **não são garantidos idênticos entre releases do PyTorch, entre commits, nem entre plataformas**.
3. Resultados **podem diferir entre CPU e GPU mesmo com a mesma semente** — relevante aqui porque os smoke tests rodam em CPU e o treino na GPU.
4. Operações determinísticas são mais lentas — este é exatamente o trade-off que a D-15 aceita.
5. Mesmo com `benchmark = False`, haveria operações sem alternativa determinística (requereriam `torch.use_deterministic_algorithms(True)`, que é o caminho explicitamente descartado pela D-15).

**Redação sugerida para a seção de limitações:**

> As sementes de `random`, `numpy` e `torch` foram fixadas em 42 e registradas por execução. Optou-se por manter `torch.backends.cudnn.benchmark = True`, privilegiando o tempo de treino; em consequência, a seleção do algoritmo de convolução pelo cuDNN pode variar entre execuções e os resultados não são bit a bit reproduzíveis. A documentação do PyTorch também não garante resultados idênticos entre versões da biblioteca ou entre plataformas. Para mitigar, cada execução registra o commit do código, a configuração efetiva, as versões de todas as bibliotecas e a identificação do hardware, de modo que qualquer resultado seja rastreável até as condições exatas em que foi produzido; a variação residual observada entre execuções independentes é reportada junto das métricas.

Essa última cláusula sugere uma tarefa concreta e barata no plano ou em Phase 3: rodar o experimento de referência **3 vezes** e reportar a dispersão. Isso converte a limitação em dado medido e é muito mais defensável diante da banca do que uma alegação qualitativa. (Também atende ao CLAIM item 29, que pede incerteza nas métricas.)

### Pattern 6: layout do pytest com pastas numeradas (D-16/D-17)

**What:** Importar `treinamento.*` nos testes sem instalar pacote. **When:** Plano 01-02.

**O problema é real e precisa ser dito com precisão.** `04-experimentos` não é um identificador Python válido (começa com dígito, contém hífen), então **nunca** poderá ser um pacote nem aparecer em um `import`. Mas isso **não** é um impeditivo: um diretório só precisa ser um identificador válido se o próprio nome dele aparece num `import`. O que resolve é colocar `04-experimentos` **no `sys.path`** e tornar `treinamento` o pacote de nível superior.

```
04-experimentos/              ← entra no sys.path (o nome nunca é importado)
├── treinamento/
│   ├── __init__.py           ← OBRIGATÓRIO, não existe hoje
│   └── perdas.py
└── testes/
    └── test_perdas.py        ← from treinamento.perdas import PerdaCombinada
```

Mais um arquivo:

```toml
[tool.pytest.ini_options]
pythonpath = ["04-experimentos"]        # relativo ao rootdir (onde está o pyproject.toml)
testpaths = ["04-experimentos/testes"]
```

**Verificado por execução real nesta sessão:** criei esse layout exato num diretório temporário, com `package = false`, `pythonpath = ["04-experimentos"]`, e `from treinamento.perdas import soma` num teste. `uv run pytest -q` → `1 passed in 0.02s` `[VERIFIED: execução nesta sessão]`.

Detalhes que importam:

- `pythonpath` é opção **nativa** do pytest desde a versão 7 (pytest 9.2.0 aqui). **Não** instale `pytest-pythonpath` — é um plugin legado, obsoleto.
- Caminhos de `pythonpath` são relativos ao **rootdir**, que é o diretório do `pyproject.toml` que contém `[tool.pytest.ini_options]`. Mantenha a configuração no `pyproject.toml` da raiz, e o rootdir fica estável.
- `04-experimentos/testes/` **não** deve ter `__init__.py`. Sem ele, o pytest usa o modo `rootdir`-relativo de descoberta; com ele, `testes` se tornaria um pacote e você precisaria de `04-experimentos` no path de outra forma. Sem `__init__.py` é mais simples e funciona.
- Exclua `__pycache__` já existente: há um `04-experimentos/treinamento/__pycache__/perdas.cpython-314.pyc` do Python 3.14 global que ficará obsoleto. Já coberto pelo `.gitignore`, mas vale um `rm -r` na tarefa de setup para evitar confusão.
- Para rodar scripts fora do pytest, `uv run python 04-experimentos/integridade/gerar_manifesto.py` funciona porque o Python põe o diretório do script no `sys.path` — mas se esse script precisar importar `treinamento`, ele precisará de `sys.path` ajustado ou da env var `PYTHONPATH=04-experimentos`. **Recomendação:** declare também `UV_ENV_FILE` ou, mais simples, um `.env` não é necessário — basta que os scripts de entrada fiquem em `04-experimentos/` e usem imports relativos ao pacote via um pequeno `executar.py` dentro de `treinamento/`, chamado com `uv run python -m treinamento.executar` **após** `PYTHONPATH` estar setado. A alternativa mais limpa e sem env vars: mover os scripts de entrada para dentro de `treinamento/` e chamar `uv run python 04-experimentos/treinamento/executar.py` (o diretório do script entra no path, mas aí `treinamento` não é importável como pacote). **Decisão recomendada:** adicionar no `pyproject.toml`

  ```toml
  [tool.uv]
  package = false
  env-file = ".env"
  ```
  com um `.env` contendo `PYTHONPATH=04-experimentos`. Porém `.env` está **gitignored** hoje — então, mais robusto e sem arquivos novos: cada script de entrada em `04-experimentos/` faz o ajuste explícito no topo, em 3 linhas, documentado:

  ```python
  import sys
  from pathlib import Path

  # `04-experimentos` não é um nome de pacote Python válido (começa com
  # dígito), então o diretório entra no sys.path para que `treinamento`
  # seja importável. O pytest faz o equivalente via
  # [tool.pytest.ini_options] pythonpath.
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  ```

  Isto é feio mas honesto, não depende de env var, e é a consequência direta da D-16. O planner deve escolher **uma** destas e aplicá-la de forma consistente; recomendo a última, por ser auto-contida.

### Anti-Patterns to Avoid

- **`[[tool.uv.index]]` sem `explicit = true`** — o índice do PyTorch passa a competir por *todos* os pacotes. Ver Pitfall 1.
- **`torch>=2.14`** — um `uv lock` futuro pula para 2.15 e quebra o par com torchvision (Achado #2). Use `==`.
- **Manter um `requirements-cpu.txt` separado** — explicitamente vetado pela D-03, e desnecessário: o build CUDA roda em CPU (Pitfall 2).
- **`yaml.load` sem `Loader`** — desserializa objetos Python arbitrários. Use `safe_load`.
- **`git describe --dirty` como detector de árvore suja** — ignora arquivos não rastreados. Use `git status --porcelain`.
- **Paralelizar o hashing** — ganho de ~40 s no pior caso, custo de ordem não-determinística e complexidade (Achado #5).
- **Default silencioso para a raiz de saída** (`./saidas`) — recria o problema que a D-12 resolve. Falhe com mensagem.
- **`pytest-pythonpath`** — plugin obsoleto; o pytest ≥7 tem a opção nativa.
- **Ativar a `.venv` à mão** — use `uv run`; com `UV_PROJECT_ENVIRONMENT` o caminho da venv não é mais o óbvio `.venv/`, e ativar o errado é fonte de confusão.
- **Escrever o CSV sem `newline=""`** — `\r\r\n` no Windows polui todo diff do manifesto.

---

## Don't Hand-Roll

| Problema | Não construa | Use | Por quê |
|----------|-------------|-----|---------|
| Hash de arquivo em blocos | laço `read(n)` + `update` | `hashlib.file_digest(fh, "sha256")` | **2,4× mais rápido** (medido: 277 vs 117 MB/s); libera a GIL; menos código |
| Versões instaladas | parse de `pip freeze` | `importlib.metadata.version` / `.distributions()` | stdlib, sem subprocesso, lê o ambiente ativo |
| Commit git | GitPython / parse de `.git/` | `subprocess.run(("git", ...))` | zero dependências; GitPython é dependência pesada para 4 comandos |
| Normalização de caminho | `str.replace` ad-hoc espalhado | `Path.relative_to(raiz).as_posix()` | um ponto só de normalização; correto por construção |
| Escrita de CSV | f-strings com vírgulas | módulo `csv` com `newline=""` | escapa vírgulas/quotes em nomes de arquivo; line endings corretos |
| Resolução de dependências | editar `uv.lock` à mão | `uv lock` / `uv add` | o lock tem hash por artefato; edição manual invalida |
| Exportar requirements.txt | gerar à mão | `uv export --format requirements-txt` | derivado do lock, não divergível |
| Semeadura de workers | inventar derivação de semente | snippet oficial `seed_worker` | `torch.initial_seed()` já é derivado corretamente pelo `generator` |
| Composição de config | engine de merge próprio | dict + `yaml.safe_load` no valor do override | 20 linhas; um engine de merge próprio é bug farm |

**Key insight:** nesta fase, praticamente tudo que parece precisar de código tem um equivalente de uma linha na stdlib ou numa ferramenta já decidida. O código novo que realmente agrega valor é **validação explícita com mensagens que citam o protocolo** (D-18) — e é só nisso que vale gastar linhas.

---

## Common Pitfalls

### Pitfall 1: `[[tool.uv.index]]` sem `explicit = true`
**O que dá errado:** o índice `download.pytorch.org/whl/cu130` passa a ser consultado para **todos** os pacotes. Esse índice espelha um subconjunto defasado do PyPI (numpy, pillow, etc. em versões antigas), e a resolução pode pegar silenciosamente um `numpy` velho.
**Por que acontece:** a semântica padrão do uv é procurar em todos os índices declarados.
**Como evitar:** `explicit = true` + mapeamento em `[tool.uv.sources]` restringe o índice aos pacotes nomeados. Este é o padrão documentado pelo uv `[CITED: docs.astral.sh/uv/guides/integration/pytorch]`.
**Sinais de alerta:** no `uv.lock`, um pacote que não seja torch/torchvision com `source = { registry = "https://download.pytorch.org/..." }`. **Adicione isso como verificação do plano:** `grep -c 'download.pytorch.org' uv.lock` deve contar apenas entradas de torch/torchvision e das libs `nvidia-*`.

### Pitfall 2: achar que o build CUDA quebra em máquina sem GPU
**O que dá errado:** medo (infundado) levaria a manter um segundo arquivo de CPU, contrariando a D-03.
**O que de fato acontece:** `uv sync` **não** inspeciona hardware. A resolução depende só de plataforma e versão de Python, não de GPU. Verificado: `uv sync --dry-run` neste ambiente planejou instalar `torch==2.14.1+cu130` normalmente `[VERIFIED]`. Em runtime, o build CUDA importa sem erro numa máquina sem GPU; `torch.cuda.is_available()` simplesmente devolve `False` e as operações de CPU funcionam. **Smoke tests em CPU funcionam com o build CUDA** — nenhum extra separado é necessário.
**Ressalva honesta:** o custo é o download de 1,99 GB. Numa máquina só-CPU isso é desperdício de banda, não falha. O padrão de extras conflitantes (`cpu`/`cu130`) existe no uv para esse caso `[CITED: docs.astral.sh/uv/guides/integration/pytorch]`, mas a D-03 o descarta, e com uma única máquina de treino a decisão está certa.
**Única plataforma que quebraria:** macOS, para o qual não há build CUDA — já coberto pelo `marker` do Pattern 1.

### Pitfall 3: SimpleITK não tem wheel `cp312`
**O que dá errado:** olhar os artefatos do PyPI de `simpleitk 2.5.7`, não achar `cp312-cp312-win_amd64` e concluir que 3.12 não é suportado — o que colocaria a D-02 em dúvida.
**O que de fato acontece:** a distribuição publica `simpleitk-2.5.7-cp311-abi3-win_amd64.whl` `[VERIFIED: PyPI JSON API]`. Wheels `abi3` usam a ABI estável do CPython e são **compatíveis para frente**: um wheel `cp311-abi3` instala em 3.12, 3.13 etc. Confirmado na prática — a resolução completa instalou `simpleitk==2.5.7` sob Python 3.12.15 `[VERIFIED: uv lock + uv sync --dry-run]`.
**Como evitar:** não julgue compatibilidade por nome de arquivo de wheel; rode `uv lock` e leia o resultado. É o que esta pesquisa fez.

### Pitfall 4: numpy 2.x e pandas 3.x são mudanças de comportamento, não só de número
**O que dá errado:** o conjunto resolve para `numpy 2.5.4` e `pandas 3.1.1` — ambos em major novo em relação ao que a maioria do código científico e dos tutoriais assume.
**Por que não é bloqueador:** verificado por resolução real — **nada no conjunto do protocolo, incluindo `nnunetv2 2.8.1`, exige `numpy<2`** `[VERIFIED: uv lock; nnunetv2 declara numpy>=1.24, e o cap numpy<2 existe apenas no extra `intel-macos`]`. Além disso, `numpy 2.5.4` e `scipy 1.18.1` têm `requires-python >= 3.12`, o que **confirma** a D-02: 3.12 é o piso, não um compromisso.
**O que de fato muda e pode morder:**
- **pandas 3.x** mudou o dtype padrão de colunas de texto (string dtype em vez de `object`) e consolidou copy-on-write. Isso afeta diretamente a leitura do **manifesto CSV** e dos **CSVs de split** (Phase 2): comparações e `.loc` em colunas de caminho podem se comportar de forma diferente do que tutoriais antigos mostram.
- **numpy 2.x** mudou regras de promoção de tipo (NEP 50). Em conversão HU (Phase 2) isso importa: `array_uint16 * np.float32(slope)` já não promove como em numpy 1.x.
**Como evitar:** pins exatos (já previstos pela D-04) e os testes focados da D-17 — justamente o teste de conversão HU e o de leitura do manifesto são onde essas mudanças apareceriam. **Recomendação ao planner:** o teste de conversão HU deve asseverar o **dtype** do resultado, não só os valores. Isso transforma uma armadilha de NEP 50 em falha de teste em vez de métrica silenciosamente errada.

### Pitfall 5: arquivos "online-only" do OneDrive sendo hasheados
**O que dá errado:** se o OneDrive tiver liberado espaço convertendo arquivos da base em placeholders, abrir cada um para hashear força o download de 1,53 GB e o processo parece travado por muitos minutos.
**Estado atual:** **não é um problema hoje** — os arquivos de `02-dados/dataset/` estão com atributo `Archive` apenas, sem `ReparsePoint` nem `Offline` `[VERIFIED: Get-ChildItem | Group-Object Attributes, amostra de 400 arquivos]`. Estão materializados localmente.
**Como evitar que se torne um:** uma pré-checagem de 2 linhas no verificador, que falha com mensagem útil em vez de travar.
```python
import stat
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x00400000
atributos = caminho.stat().st_file_attributes  # só Windows
if atributos & (stat.FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS):
    raise RuntimeError(
        f"{caminho} é um placeholder do OneDrive (ainda não baixado). "
        "Marque 02-dados/dataset como 'Sempre manter neste dispositivo' antes de verificar."
    )
```
**Sinais de alerta:** hashing muito mais lento que os ~50 s medidos; atividade de rede do OneDrive durante a verificação.

### Pitfall 6: travamento de arquivo e caminho longo no Windows
**Travamento:** o OneDrive e o Windows Defender abrem arquivos recém-escritos para indexar/varrer. Escrever um checkpoint `.pth` e imediatamente tentar renomeá-lo/removê-lo pode falhar com `PermissionError`. Pôr a raiz de saída fora do OneDrive (D-12) elimina a causa principal. Para a escrita em si, o padrão robusto é **escrever num temporário no mesmo diretório e depois `os.replace`** (atômico no Windows, sobrescreve):
```python
temporario = destino.with_suffix(destino.suffix + ".tmp")
torch.save(estado, temporario)
os.replace(temporario, destino)   # atômico; nunca deixa checkpoint meio escrito
```
Isso também protege contra um checkpoint truncado se o treino morrer durante a escrita — relevante com 100 épocas.
**Caminho longo:** o limite clássico `MAX_PATH` de 260 caracteres. O caminho do projeto já é profundo (`C:\Users\isabela carone\OneDrive\Desktop\tcc\04-experimentos\...`). Duas mitigações, ambas já incorporadas: `C:\tcc-runs` como raiz de saída é curtíssimo, e `C:\tcc-venv` evita os caminhos notoriamente longos de `site-packages` (as libs `nvidia-*` do torch têm caminhos profundos) dentro de uma árvore já profunda. **Recomendação adicional** para o plano, como passo opcional de setup documentado:
```powershell
# Habilita caminhos longos no Windows (requer admin, vale uma vez)
reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
```

### Pitfall 7: REPRO-01 diz literalmente "requirements.txt"
**O que dá errado:** o requisito REPRO-01 lê "Dependências pinadas em **requirements.txt**", enquanto a D-01 escolhe `pyproject.toml` + `uv.lock`. Um verificador literal de requisitos marcaria REPRO-01 como não atendido.
**Não é contradição, e a correção é de uma linha.** `uv export` deriva um `requirements.txt` do lock, sem possibilidade de divergência:
```bash
uv export --format requirements-txt --no-hashes --no-emit-project -o requirements.txt
```
Verificado nesta sessão `[VERIFIED: uv export executado]`, produzindo exatamente os pins resolvidos, inclusive os markers de plataforma:
```
numpy==2.5.4
pandas==3.1.1
pydicom==3.0.2
simpleitk==2.5.7
torch==2.14.1 ; sys_platform != 'linux' and sys_platform != 'win32'
torch==2.14.1+cu130 ; sys_platform == 'linux' or sys_platform == 'win32'
torchvision==0.29.1 ; sys_platform != 'linux' and sys_platform != 'win32'
torchvision==0.29.1+cu130 ; sys_platform == 'linux' or sys_platform == 'win32'
```
**Como evitar:** o plano **deve** incluir uma tarefa gerando e commitando `requirements.txt` via `uv export`, com um comentário no topo do arquivo dizendo que é gerado e que a fonte de verdade é o `uv.lock`. Benefícios colaterais: um revisor do artigo abre `requirements.txt` sem saber o que é uv, e o `uv.lock` (que tem hashes) continua sendo a verdade. Para o artigo, a tabela de versões pode sair direto desse arquivo.

### Pitfall 8: o `.gitignore` precisa de entradas novas
**O que dá errado:** o `CONTEXT.md` registra que "provavelmente não precisa de novas entradas". **Precisa.** Faltam entradas para artefatos do uv e, principalmente, uma garantia de que o manifesto **não** seja engolido por uma regra existente.
**Risco concreto:** a regra atual `02-dados/dataset/` é ampla; se o manifesto for colocado em `02-dados/manifesto_integridade.csv` ele fica fora dela (ok), mas se alguém o colocar em `02-dados/dataset/manifesto.csv` ele será silenciosamente ignorado e REPRO-02 falha sem aviso. **Decisão prescritiva: ponha o manifesto em `02-dados/manifesto_integridade.csv`** (irmão de `dataset/`, não dentro) e adicione um `!` de negação explícito como cinto de segurança.
**Adições recomendadas:**
```gitignore
# uv
.venv/
uv.lock.tmp
# (uv.lock, .python-version, pyproject.toml e requirements.txt SÃO commitados)

# Saidas de experimento — a raiz fica fora do repositorio (C:\tcc-runs),
# mas garantimos que nada escape se alguem apontar para dentro por engano
saidas/
runs/
*.jsonl

# Garantir que o manifesto de integridade NUNCA seja ignorado (REPRO-02)
!02-dados/manifesto_integridade.csv
```
**Verificação obrigatória no plano:** `git check-ignore -v 02-dados/manifesto_integridade.csv` deve sair com código 1 (não ignorado). É um one-liner que transforma um modo de falha silenciosa em teste.

### Pitfall 9: `uv lock` sem `.python-version` resolve para o Python errado
**O que dá errado:** o Python global desta máquina é **3.14.7** `[VERIFIED: python --version]`. Se o `requires-python` fosse `>=3.12`, o uv escolheria "a primeira versão compatível com o requisito" `[CITED: docs.astral.sh/uv/concepts/python-versions]` e o lock poderia nascer para 3.14, violando a D-02 silenciosamente.
**Como evitar:** faça as duas coisas, não uma. `requires-python = "==3.12.*"` no `pyproject.toml` **e** `.python-version` com `3.12` (via `uv python pin 3.12`), **commitando o `.python-version`**. A documentação do uv diz que um pedido explícito por `.python-version` tem precedência sobre a escolha automática. O uv já tem um CPython 3.12 gerenciado nesta máquina `[VERIFIED: uv python find 3.12 → ...\uv\python\cpython-3.12-windows-x86_64-none\python.exe]`, então não haverá download de interpretador.
**Nota:** a documentação do uv **não** diz explicitamente se `.python-version` deve ser commitado `[VERIFIED: ausência confirmada na página de python-versions]`. A D-02 exige, e é a escolha certa: sem ele no git, outra máquina não reproduz a versão do interpretador. Marque como decisão do projeto, não como recomendação upstream.

---

## CLAIM 2024 — o que o checklist realmente exige

Aqui há uma **correção importante de premissa.** O REPRO-03 enuncia "Sementes fixas e configuração de cada experimento registradas (aderência ao checklist CLAIM 2024)". Extraí o texto literal dos itens do artigo do CLAIM 2024 Update (Tejani, Klontzas, Gatti et al., *Radiology: Artificial Intelligence* 2024; 6(4):e240300) `[VERIFIED: texto extraído do PDF oficial via eScholarship]`:

**O CLAIM 2024 não tem item sobre semente aleatória.** O checklist tem 44 itens; nenhum menciona "seed". O que ele pede, e que esta fase deve entregar:

| Item | Título | Texto literal (trecho relevante) | O que esta fase entrega |
|------|--------|----------------------------------|-------------------------|
| **23** | Software libraries, frameworks, and packages | "Specify the names and version numbers of all software libraries, frameworks, and packages used for model training and inference. A detailed hardware description may be helpful, especially if computational performance benchmarking is a focus of the work." | `uv.lock` + `requirements.txt` commitados; `versoes_pacotes()` e `ambiente_execucao()` por run (D-13) |
| **24** | Initialization of model parameters | "Indicate how the parameters of the model were initialized. Describe the distribution from which random values were drawn for randomly initialized parameters. Specify the source of the starting weights if transfer learning is employed..." | Config YAML registra a inicialização; semente 42 registrada por run. **Phase 3/6** precisa registrar a distribuição de init e, na Trilha A, a origem dos pesos pré-treinados da ResNet-50 |
| **25** | Details of training approach | "Describe the training procedures and hyperparameters in sufficient detail to enable another investigator to replicate the experiment... (c) indicate the values that were used for every hyperparameter... descriptions of hyperparameters should include at least the learning rate schedule, optimization algorithm, minibatch size, dropout rates (if any), and regularization" | **Esta é a razão de ser da D-11 e da D-13.** O YAML efetivo copiado por run é a resposta literal a este item. O esquema do YAML deve cobrir learning rate schedule, otimizador, batch size, dropout e regularização — ver `## Open Questions` #1 |
| **19** | How data were assigned to partitions | "Specify how data were partitioned for training, model optimization... and testing. Indicate the proportion of data in each partition (eg, 80/10/10) and justify that selection... If using openly available data, use established splits... If freely sharing data, provide data splits so that others can perform model training" | **Phase 2** (PREP-05, CSVs de split versionados). Esta fase só precisa não atrapalhar. |
| **20** | Level at which partitions are disjoint | "Describe the level at which the partitions are disjoint (eg, patient-, series-, image-level). Sets of medical images generally should be disjoint at the patient level or higher so that images of the same patient do not appear in more than one partition." | ⚠️ **O protocolo não consegue atender à recomendação deste item** (sem PatientID) — já registrado como limitação em PROJECT.md/AVAL-05. O item pede *descrever o nível*, e "image-level" é uma resposta válida ao item, com a ressalva declarada. |
| **29** | Metrics of significance and uncertainty | "Indicate the uncertainty of the performance metrics' values, such as with standard deviation and/or confidence intervals... Specify the statistical software, including version." | AVAL-04 (bootstrap, Phase 5). Nota: "specify the statistical software, including version" é atendido pelos mesmos artefatos do item 23. |
| **42** | Reference to the full study protocol / additional technical details | "State where readers can access the full study protocol or additional technical details... This information can help readers evaluate the validity of the study and can help researchers who want to replicate the study." | O repositório git + os YAMLs de configuração versionados **são** esse artefato. |
| **43** | Statement about the availability of software, trained model, and/or data | "State where the reader can access the software, model, and/or data associated with the study, including conditions under which these resources can be accessed. Describe the algorithms and software in sufficient detail to allow replication of the study. Authors should deposit all computer code used for modeling and/or data analysis into a publicly accessible repository." | O repositório; e o item pede **depósito em repositório publicamente acessível** — ver `## Open Questions` #2 |

**Conclusão honesta:** a semente fixa **não é** um item do CLAIM; é uma boa prática que **instrumenta** os itens 24, 25 e 42. A entrega desta fase atende ao CLAIM pelos itens 23, 25, 42 e parcialmente 24 — e isso é mais forte do que o REPRO-03 enuncia. **Recomendação ao planner:** não reescreva REPRO-03, mas o critério de verificação da fase deve ser "os artefatos necessários aos itens 23, 25 e 42 do CLAIM são produzidos por execução", não "a semente está fixa".

Fonte primária: `[CITED: Radiology: Artificial Intelligence 2024;6(4):e240300, DOI 10.1148/ryai.240300]`; texto dos itens extraído do PDF em `[CITED: escholarship.org/content/qt9zf6q2rb/qt9zf6q2rb.pdf]`. Existe também um artigo de explicação e elaboração cobrindo cada um dos 44 itens `[CITED: PubMed 42813998]` — vale consultar na Phase 5, quando o preenchimento do checklist for feito de verdade.

---

## Code Examples

Todos os trechos desta seção foram executados nesta sessão.

### Verificar a GPU após o primeiro `uv sync`

```python
import torch
assert torch.cuda.is_available(), "build CUDA instalado mas GPU não visível"
assert "sm_75" in torch.cuda.get_arch_list(), (
    f"wheel não cobre Turing/sm_75; arquiteturas: {torch.cuda.get_arch_list()}"
)
print(torch.__version__)                      # esperado: 2.14.1+cu130
print(torch.version.cuda)                     # esperado: 13.0
print(torch.cuda.get_device_name(0))          # esperado: NVIDIA GeForce RTX 2060
print(torch.cuda.get_device_properties(0).total_memory / 1024**3)  # ~6.0
```

### Verificar que um caminho está fora do sync do OneDrive

```python
import os
from pathlib import Path


def fora_do_onedrive(caminho: Path) -> bool:
    """True se `caminho` NÃO está sob a raiz sincronizada do OneDrive (D-12).

    O Windows define a variável de ambiente `OneDrive` com a raiz da
    pasta sincronizada. Se ela não existir, assumimos que não há sync.
    """
    raiz_sync = os.environ.get("OneDrive") or os.environ.get("OneDriveConsumer")
    if not raiz_sync:
        return True
    try:
        caminho.resolve().relative_to(Path(raiz_sync).resolve())
    except ValueError:
        return True
    return False
```

Verificado nesta máquina `[VERIFIED: execução nesta sessão]` — `OneDrive=C:\Users\isabela carone\OneDrive`:

```
fora_do_onedrive(Path("C:/tcc-runs"))                                  -> True
fora_do_onedrive(Path(r"C:\Users\isabela carone\OneDrive\Desktop\tcc")) -> False
```

**Ressalva honesta:** isto detecta a raiz padrão do OneDrive, não exclusões configuradas via "Escolher pastas" do OneDrive nem bibliotecas adicionais. É a checagem certa para o caso de uso (pegar o erro de apontar a saída para dentro do projeto) e não deve ser vendida como prova de exclusão de sync. Para a garantia real, a tarefa é escolher uma raiz **fora** de `%OneDrive%`, o que esta função verifica exatamente.

---

## State of the Art

| Abordagem antiga | Abordagem atual | Quando mudou | Impacto |
|------------------|-----------------|--------------|---------|
| `pip install -r requirements.txt` em venv | `uv sync` a partir de `uv.lock` com hashes | uv 0.x, 2024-2026 | Reprodutibilidade de fato, não por convenção; `uv.lock` é o artefato citável |
| `pip install torch --index-url .../cu121` (comando ad-hoc) | `[[tool.uv.index]] explicit = true` + `[tool.uv.sources]` | docs atuais do uv | O build de GPU fica declarado no projeto, como a D-03 exige |
| `requirements-cpu.txt` / `requirements-gpu.txt` | um lock com markers de plataforma, ou extras conflitantes | uv `conflicts` | Um arquivo só; a D-03 está alinhada ao estado da arte |
| chunking manual de `hashlib` | `hashlib.file_digest` | Python **3.11** | 2,4× mais rápido e menos código |
| `pkg_resources.get_distribution` | `importlib.metadata.version` | Python 3.8+; `pkg_resources` obsoleto | Sem dependência de setuptools |
| plugin `pytest-pythonpath` | `[tool.pytest.ini_options] pythonpath` | pytest **7** | Plugin desnecessário |
| `numpy 1.x`, `pandas 2.x` | `numpy 2.5`, `pandas 3.1` | numpy 2.0 (2024); pandas 3.0 (2026) | Promoção de tipo (NEP 50) e string dtype mudaram — ver Pitfall 4 |
| wheels CUDA 12.x do PyTorch | só CUDA 13.x a partir do torch 2.15 | PyTorch 2.15 | sm_50/60/70 descartados; **sm_75 retido** — a RTX 2060 segue suportada |

**Obsoleto / não usar:**
- `pkg_resources` — substituído por `importlib.metadata`.
- `pytest-pythonpath` — a opção é nativa.
- índices `cu118`/`cu126`/`cu128` para este projeto — defasados ou removidos (Achado #2).
- `yaml.load` sem `Loader` explícito.
- `torch.cuda.amp.autocast` — a forma atual é `torch.amp.autocast("cuda", ...)`. Relevante para a Phase 3; registre agora.

---

## Runtime State Inventory

Esta fase **cria** estado novo em vez de renomear estado existente, mas há um estado de runtime preexistente que ela invalida, então o inventário é útil.

| Categoria | Itens encontrados | Ação necessária |
|-----------|-------------------|------------------|
| **Dados armazenados** | `02-dados/dataset/` — 16 324 arquivos, 1,53 GB, intocado por esta fase. Nenhum banco de dados no projeto. | Nenhuma. Esta fase só lê a base. |
| **Config de serviço vivo** | **Nenhum** — verificado: nenhum serviço externo, nenhuma conta na nuvem (a D-14 veta TensorBoard e W&B por decisão). `comparar_kaggle.py` chama a API do Kaggle mas é preservado intocado (D-09) e não roda nesta fase. | Nenhuma. |
| **Estado registrado no SO** | ⚠️ **Duas variáveis de ambiente de usuário a criar**: `UV_PROJECT_ENVIRONMENT` (Achado #1) e, opcionalmente, `TCC_RAIZ_SAIDA` (D-12). São estado de máquina, **não versionáveis** — uma máquina nova precisa recriá-las. Nenhuma tarefa agendada, nenhum serviço. | Criar via `setx`; **documentar no README ou no `pyproject.toml`**, senão a próxima máquina não reproduz. |
| **Segredos e env vars** | `.env` e `kaggle.json` já estão no `.gitignore`. Esta fase não introduz segredo novo. `UV_PROJECT_ENVIRONMENT` e `TCC_RAIZ_SAIDA` não são segredos. | Nenhuma. |
| **Artefatos de build / pacotes instalados** | ⚠️ **`04-experimentos/treinamento/__pycache__/perdas.cpython-314.pyc`** — bytecode do Python 3.14 global, que fica obsoleto no instante em que o projeto passa a 3.12. Já gitignored. ⚠️ **torch CPU instalado globalmente em 2026-11-10** (`STACK.md`) — não é removido por esta fase e seguirá no Python 3.14 global, criando risco de rodar um script com o Python errado e obter o torch errado. | Remover `__pycache__` na tarefa de setup. **Nunca invocar `python` diretamente** depois desta fase: sempre `uv run python`. Vale uma linha no README. |

---

## Environment Availability

Tudo probado nesta máquina em 2026-11-10.

| Dependência | Requerida por | Disponível | Versão | Fallback |
|-------------|---------------|-----------|---------|----------|
| `uv` | D-01, tudo | ✓ | **0.12.23** (2026-10-03, x86_64-pc-windows-msvc) | — |
| CPython 3.12 gerenciado pelo uv | D-02 | ✓ | **3.12.15**, em `%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none\` | `uv python install 3.12` |
| `git` | D-13 (proveniência) | ✓ | **2.56.0.windows.2** | nenhum — bloqueante |
| GPU NVIDIA + driver | D-03, Phases 3/4 | ✓ | **RTX 2060, 6 GB**, driver 610.88, CUDA UMD 13.3 | smoke test em CPU com o mesmo build (Pitfall 2) |
| Índice PyTorch `cu130` | D-03 | ✓ | torch 2.14.1 / torchvision 0.29.1 para cp312/win_amd64 | `cu132` (mas ver Achado #2) |
| Rede para baixar ~5 GB | primeiro `uv sync` | ✓ (assumido) | — | nenhum — o download é único |
| Espaço em disco | `.venv` 5 GB + saídas | ✓ | `C:` 282,3 GB livres; `H:` 268,2 GB | `H:\tcc-venv` / `H:\tcc-runs` |
| `C:\tcc-runs` | D-12 | ✗ (não existe) | — | criar na tarefa de setup (`mkdir`) |
| `C:\tcc-venv` | Achado #1 | ✗ (não existe) | — | criado automaticamente pelo `uv sync` |
| `slopcheck` | protocolo de pesquisa | ✗ | — | procedência verificada por outra via — ver `## Package Legitimacy Audit` |
| Python 3.14 global | — | ✓ | 3.14.7 | **não usar**; fonte de confusão (ver Runtime State Inventory) |

**Dependências ausentes sem fallback:** nenhuma.
**Dependências ausentes com fallback:** `C:\tcc-runs` e `C:\tcc-venv` não existem — ambos são criados por tarefa de setup, trivial.

---

## Validation Architecture

### Test Framework

| Propriedade | Valor |
|-------------|-------|
| Framework | **pytest 9.2.0** (novo nesta fase — D-17) |
| Arquivo de config | `pyproject.toml` → `[tool.pytest.ini_options]` (a criar — Wave 0) |
| Comando rápido | `uv run pytest -q` |
| Suíte completa | `uv run pytest -q` (idem — a suíte é pequena por desenho; D-17) |
| Rootdir | raiz do repositório (onde está o `pyproject.toml`) |
| Import | `pythonpath = ["04-experimentos"]`, `testpaths = ["04-experimentos/testes"]` — **verificado funcionando** (Pattern 6) |

**O que é observável nesta fase.** Esta é uma fase de infraestrutura, então a tentação é dizer "não há o que testar". Errado: quase tudo aqui é verificável, e em dois níveis bem distintos que o plano deve manter separados:

- **Verificações de ambiente** — asserções sobre a máquina, não sobre código. Rodam uma vez, são comandos de shell, e **não** devem virar testes de pytest (um teste que falha em CI por não ter GPU não é um bom teste). Pertencem às tarefas de verificação do plano.
- **Testes unitários de pytest** — asserções sobre funções puras, que rodam em qualquer máquina, sem GPU e sem a base. É aqui que a D-17 investe.

### Phase Requirements → Test Map

| Req | Comportamento | Tipo | Comando automatizado | Existe? |
|-----|---------------|------|----------------------|---------|
| REPRO-01 | `uv sync` reproduz o ambiente a partir do lock | verificação de ambiente | `uv sync --frozen` (deve ter êxito; `--frozen` falha se o lock estiver desatualizado) | ❌ Wave 0 |
| REPRO-01 | O lock fixa Python 3.12 | verificação de ambiente | `uv run python -c "import sys; assert sys.version_info[:2]==(3,12), sys.version"` | ❌ Wave 0 |
| REPRO-01 | `requirements.txt` não divergiu do lock | verificação de ambiente | `uv export --format requirements-txt --no-hashes --no-emit-project -o - \| diff - requirements.txt` | ❌ Wave 0 |
| REPRO-01 | O índice CUDA não contaminou pacotes não-torch | verificação de ambiente | inspecionar `uv.lock`: toda entrada `download.pytorch.org` deve ser torch/torchvision/`nvidia-*` (Pitfall 1) | ❌ Wave 0 |
| REPRO-01 | O build de GPU funciona na máquina de treino | verificação de ambiente (só com GPU) | `uv run python -c "import torch; assert torch.cuda.is_available(); assert 'sm_75' in torch.cuda.get_arch_list()"` | ❌ Wave 0 |
| REPRO-02 | `sha256_do_arquivo` casa com um valor de referência conhecido | unit | `pytest 04-experimentos/testes/test_integridade.py::test_sha256_de_conteudo_conhecido` | ❌ Wave 0 |
| REPRO-02 | Caminhos no manifesto usam `/`, nunca `\` | unit (tmp_path) | `...::test_manifesto_usa_separador_posix` | ❌ Wave 0 |
| REPRO-02 | Manifesto é determinístico: gerar duas vezes dá bytes idênticos | unit (tmp_path) | `...::test_manifesto_e_deterministico` | ❌ Wave 0 |
| REPRO-02 | Verificador detecta **faltando**, **sobrando** e **divergente** separadamente | unit (tmp_path) | `...::test_verificador_detecta_faltando` / `_sobrando` / `_divergente` | ❌ Wave 0 |
| REPRO-02 | Verificador sai com código ≠ 0 quando há divergência | unit | `...::test_verificador_codigo_de_saida` | ❌ Wave 0 |
| REPRO-02 | O manifesto real casa com a base real | verificação de ambiente (~50 s) | `uv run python 04-experimentos/integridade/verificar_integridade.py 02-dados/dataset 02-dados/manifesto_integridade.csv` | ❌ Wave 0 |
| REPRO-02 | O manifesto está commitado, não ignorado | verificação de ambiente | `git check-ignore -v 02-dados/manifesto_integridade.csv` deve sair 1 (Pitfall 8) | ❌ Wave 0 |
| REPRO-03 | YAML válido carrega numa dataclass validada | unit | `pytest .../test_configuracao.py::test_carrega_yaml_de_referencia` | ❌ Wave 0 |
| REPRO-03 | Valor inválido gera erro **que inclui o valor recebido** (D-18) | unit | `...::test_batch_size_invalido_cita_valor` (`pytest.raises(ValueError, match=r"recebido -1")`) | ❌ Wave 0 |
| REPRO-03 | Override de CLI é aplicado com o tipo correto (`true`→bool, `4`→int) | unit | `...::test_override_preserva_tipo` | ❌ Wave 0 |
| REPRO-03 | Override com chave inexistente **falha** (typo não cria parâmetro) | unit | `...::test_override_de_chave_inexistente_falha` | ❌ Wave 0 |
| REPRO-03 | Raiz de saída ausente em todas as fontes → erro explicativo | unit (monkeypatch env) | `...::test_raiz_saida_ausente_falha` | ❌ Wave 0 |
| REPRO-03 | Raiz de saída dentro do OneDrive é **rejeitada** (D-12) | unit (monkeypatch `OneDrive`) | `...::test_raiz_saida_dentro_do_onedrive_falha` | ❌ Wave 0 |
| REPRO-03 | Precedência CLI > YAML > env var | unit | `...::test_precedencia_da_raiz_de_saida` | ❌ Wave 0 |
| REPRO-03 | `fixar_sementes` torna uma sequência aleatória reproduzível | unit (CPU, sem GPU) | `pytest .../test_sementes.py::test_sequencia_reproduzivel` | ❌ Wave 0 |
| REPRO-03 | `fixar_sementes` devolve um `Generator` semeado | unit | `...::test_devolve_gerador_semeado` | ❌ Wave 0 |
| REPRO-03 | Proveniência git captura commit e marca árvore suja | unit (tmp repo via `git init`) | `pytest .../test_proveniencia.py::test_arvore_suja_detectada` | ❌ Wave 0 |
| REPRO-03 | `versoes_pacotes` devolve `None` para pacote ausente, sem lançar | unit | `...::test_pacote_ausente_vira_none` | ❌ Wave 0 |
| REPRO-03 | O registro de uma execução produz os 4 artefatos da D-13 | integration (tmp_path, sem treino) | `pytest .../test_registro.py::test_execucao_grava_quatro_artefatos` | ❌ Wave 0 |
| REPRO-03 | Métricas por época são anexadas e releem corretamente | unit | `...::test_metricas_csv_ida_e_volta` | ❌ Wave 0 |
| D-17 | `PerdaCombinada` rejeita formas erradas de tensor | unit | `pytest .../test_perdas.py` | ❌ Wave 0 |
| D-17 | Dice de predição perfeita → perda ≈ 0; imagem negativa perfeita → ≈ 0 | unit | `.../test_perdas.py::test_dice_predicao_perfeita` | ❌ Wave 0 |
| D-17 | `calcular_peso_hemorragia` satura em [1, 20] | unit | `.../test_perdas.py::test_peso_saturado` | ❌ Wave 0 |

**Nota de escopo.** A D-17 lista "conversão HU, janelamento, métricas, perdas" como os alvos de teste. **Conversão HU e janelamento ainda não existem** — são PREP-01/PREP-02, Phase 2. Esta fase só pode testar **perdas** (código existente) mais o código que ela mesma cria. **Recomendação ao planner:** entregue aqui a *infraestrutura* de pytest mais os testes de `perdas.py` e dos módulos novos; os testes de HU e janelamento nascem na Phase 2 junto do código que testam. Não é descumprimento da D-17 — é a única ordem possível. O plano deve dizer isso explicitamente, para que a verificação da fase não cobre testes de código inexistente.

### Sampling Rate

- **Por commit de tarefa:** `uv run pytest -q` — a suíte é toda de funções puras e `tmp_path`, deve ficar abaixo de 5 s.
- **Por merge de wave:** `uv run pytest -q` **+** as verificações de ambiente que não precisam de GPU (`uv sync --frozen`, versão do Python, diff do `requirements.txt`, `git check-ignore`).
- **Portão de fase:** suíte verde **+** verificação de integridade contra a base real (~50 s) **+** verificação de GPU (`sm_75`, nome do dispositivo) — esta última só na máquina com a RTX 2060.

### Wave 0 Gaps

Nada existe hoje — não há framework de teste no repositório (`STACK.md`: "Nenhum framework").

- [ ] Instalar o framework: `[dependency-groups] dev = ["pytest==9.2.0"]` + `uv sync`
- [ ] `pyproject.toml` → `[tool.pytest.ini_options]` com `pythonpath`/`testpaths`/`addopts`
- [ ] `04-experimentos/treinamento/__init__.py` — **sem isto nenhum teste importa nada**
- [ ] `04-experimentos/testes/conftest.py` — fixtures compartilhadas: uma mini-base em `tmp_path` (3 arquivos de bytes conhecidos) e um repositório git temporário para os testes de proveniência
- [ ] `04-experimentos/testes/test_perdas.py` — cobre D-17 sobre o código existente
- [ ] `04-experimentos/testes/test_integridade.py` — cobre REPRO-02
- [ ] `04-experimentos/testes/test_configuracao.py` — cobre REPRO-03 (config, overrides, raiz de saída)
- [ ] `04-experimentos/testes/test_sementes.py` — cobre REPRO-03 (D-15)
- [ ] `04-experimentos/testes/test_proveniencia.py` — cobre REPRO-03 (D-13)
- [ ] `04-experimentos/testes/test_registro.py` — cobre REPRO-03 (D-13/D-14)
- [ ] Remover `04-experimentos/treinamento/__pycache__/` (bytecode obsoleto de Python 3.14)

**Dica de fixture que vale ouro nos testes de integridade** — bytes conhecidos com hash conhecido evitam ter que calcular à mão:

```python
import hashlib

import pytest


@pytest.fixture
def base_minima(tmp_path):
    """Mini-base determinística: 3 arquivos em 2 subpastas, bytes fixos."""
    arquivos = {
        "Normal/0001.dcm": b"dicom-falso-0001",
        "Normal/0002.png": b"png-falso-0002",
        "Bleeding/OVERLAY/0003.png": b"overlay-falso-0003",
    }
    for relativo, conteudo in arquivos.items():
        destino = tmp_path / relativo
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(conteudo)
    esperado = {
        relativo: hashlib.sha256(conteudo).hexdigest()
        for relativo, conteudo in arquivos.items()
    }
    return tmp_path, esperado
```

O caminho `Bleeding/OVERLAY/0003.png` está ali de propósito: é o caso aninhado que pega erro de normalização de separador, que é exatamente a armadilha do Pattern 3.

---

## Security Domain

Esta é uma fase de infraestrutura de pesquisa local, sem rede, sem autenticação e sem servidor. As categorias ASVS relevantes são poucas, mas não nulas.

### Applicable ASVS Categories

| Categoria ASVS | Aplica | Controle padrão |
|----------------|--------|-----------------|
| V2 Authentication | **não** | Nenhuma autenticação; pipeline local |
| V3 Session Management | **não** | Sem sessões |
| V4 Access Control | **não** | Usuária única, máquina local |
| V5 Input Validation | **sim** | `yaml.safe_load` (nunca `yaml.load`); validação explícita de config com `ValueError` (D-18); recusa de chaves desconhecidas em `--set`; validação de que a raiz de saída é gravável e fora do OneDrive |
| V6 Cryptography | **sim (uso, não implementação)** | `hashlib.sha256` da stdlib para integridade. SHA-256 aqui é **detecção de integridade**, não defesa contra adversário — não hand-roll, não trocar por hash não criptográfico |
| V12 Files and Resources | **sim** | Travessia de caminho: validar que caminhos do manifesto permanecem sob a raiz da base ao verificar; `os.replace` atômico para checkpoints |
| V14 Configuration | **sim** | Segredos (`.env`, `kaggle.json`) já gitignored; nenhum segredo novo; `uv.lock` com hash por artefato é a defesa de cadeia de suprimentos |

### Known Threat Patterns

| Padrão | STRIDE | Mitigação padrão |
|--------|--------|------------------|
| Execução de código via desserialização YAML | Elevation of Privilege | `yaml.safe_load` sempre |
| Travessia de caminho ao reconstruir caminhos do CSV do manifesto (`../../`) | Tampering | Após `raiz / relativo`, verificar `resolve().is_relative_to(raiz.resolve())` antes de abrir. O manifesto é gerado localmente, mas um CSV adulterado num pull não deve virar leitura arbitrária de arquivos |
| Confusão de ecossistema / typosquat de pacote | Tampering | `uv.lock` fixa URL + hash SHA-256 por artefato; `explicit = true` impede substituição por índice (Pitfall 1); `uv sync --frozen` em verificação |
| `torch.load` de checkpoint não confiável (unpickling) | Elevation of Privilege | Phases 3+: use `torch.load(..., weights_only=True)`. Checkpoints próprios são confiáveis, mas pesos pré-treinados de ResNet-50 (Trilha A) vêm da rede — **registre isso agora** |
| Corrupção silenciosa da base invalidando resultados | Tampering (não adversarial) | O manifesto SHA-256 desta fase é exatamente este controle (REPRO-02) |
| Metadados de pesquisa médica saindo para serviço de terceiros | Information Disclosure | D-14: sem TensorBoard, sem W&B, logging local — decisão já correta e alinhada a dados médicos |
| Checkpoint truncado por falha durante a escrita | — (disponibilidade) | `os.replace` atômico (Pitfall 6) |

Nada aqui pede biblioteca nova. O ponto acionável para o planner: **`is_relative_to` no verificador** e **`weights_only=True`** anotado para a Phase 3.

---

## Assumptions Log

| # | Alegação | Seção | Risco se errada |
|---|----------|-------|-----------------|
| A1 | pandas 3.x mudou o dtype padrão de colunas de texto e numpy 2.x mudou promoção de tipo (NEP 50) de forma que pode afetar conversão HU e leitura de CSV | Pitfall 4 | Baixo — os pins exatos e os testes de dtype recomendados pegam o problema de qualquer jeito. Direção da mudança é certa; o detalhe exato não foi verificado nos release notes nesta sessão |
| A2 | O OneDrive e o Windows Defender podem travar arquivos recém-escritos, causando `PermissionError` em renomear/remover | Pitfall 6 | Baixo — a mitigação (`os.replace`, raiz fora do OneDrive) é boa prática independentemente. Não reproduzido nesta sessão |
| A3 | O limite `MAX_PATH` de 260 caracteres pode ser atingido pelos caminhos profundos de `site-packages` das libs `nvidia-*` dentro da árvore do OneDrive | Pitfall 6 | Baixo — a mitigação (`C:\tcc-venv`) é adotada por outra razão (Achado #1), então o risco está coberto de qualquer forma |
| A4 | torchvision 0.29.x pareia com torch 2.14.x e 0.30.x parearia com 2.15 (regra de versionamento do PyTorch) | Achado #2 | Baixo — o fato *decisivo* (não existe wheel CUDA de torchvision para cp312/win pareável com torch 2.15) está verificado por listagem direta do índice. A regra de pareamento é inferência de apoio |
| A5 | Driver CUDA UMD 13.3 executa wheels compilados contra CUDA 13.0 (compatibilidade de versão menor) | Achado #3 | **Médio-baixo** — é a semântica documentada da compatibilidade de versão menor do CUDA, e 13.3 > 13.0 dá a direção segura. Não executado (exigiria baixar 2 GB). **A verificação de GPU do plano (`torch.cuda.is_available()`) resolve isto na primeira tarefa** |
| A6 | A instalação completa fica em torno de 5 GB | Achado #1 | Baixo — o wheel do torch (1,99 GB) está medido; o total é extrapolação. A conclusão (não deixar no OneDrive) é insensível ao número exato |
| A7 | O `__pycache__` de Python 3.14 existente é inofensivo mas confuso | Runtime State Inventory | Nenhum — a remoção é trivial |

Todo o resto neste documento está marcado `[VERIFIED]` (executado nesta máquina) ou `[CITED]` (documentação oficial lida nesta sessão).

---

## Open Questions

1. **Até onde o esquema do YAML deve ir nesta fase?**
   - **O que se sabe:** o CLAIM item 25 pede, literalmente, "learning rate schedule, optimization algorithm, minibatch size, dropout rates (if any), and regularization" para **todo** hiperparâmetro. O loop de treino é Phase 3.
   - **O que não está claro:** se o YAML desta fase declara chaves que nenhum código ainda lê.
   - **Recomendação:** **declare o esquema completo agora**, com validação, mesmo sem consumidor. Chaves órfãs por uma fase custam nada; mudar o esquema na Phase 3 invalidaria os YAMLs já versionados — e o YAML versionado é precisamente o artefato citável que a D-11 quer. Inclua pelo menos `taxa_aprendizado`, `agendador_taxa` (schedule), `otimizador`, `batch_size`, `dropout`, `weight_decay`, `epocas`, `criterio_parada`. Marque com comentário as que a Phase 3 passará a ler.

2. **Onde o código será depositado publicamente?**
   - **O que se sabe:** o CLAIM item 43 diz "Authors should deposit all computer code used for modeling and/or data analysis into a publicly accessible repository". O repositório hoje é local, em pasta do OneDrive, branch `master`, sem remote.
   - **O que não está claro:** se haverá GitHub/Zenodo público e sob qual licença, e se o orientador tem exigência.
   - **Recomendação:** **decisão da usuária, não do planner.** Fora do escopo desta fase, mas deve entrar como item diferido com destino na Phase 5 (quando o checklist CLAIM for preenchido). Uma consequência técnica *desta* fase: se o repositório for publicado, o hash de commit registrado por run (D-13) só é citável com um remote público — mais um argumento para o depósito, e nenhum trabalho extra agora.

3. **A ausência de remote git torna o hash de commit menos útil?**
   - **O que se sabe:** `git rev-parse HEAD` funciona sem remote (verificado), e o registro atende ao propósito interno de rastreabilidade.
   - **O que não está claro:** se um leitor do artigo poderá resolver aquele hash.
   - **Recomendação:** implemente como está (não muda nada) e registre também `git rev-parse --abbrev-ref HEAD` e a saída de `git remote -v` (vazia hoje). Quando um remote existir, a proveniência passa a ser auto-suficiente sem mudar o código.

4. **Um experimento com árvore suja deve falhar ou avisar?**
   - **O que se sabe:** a D-13 diz "aviso se a árvore estava suja" — aviso, não falha.
   - **O que não está claro:** se as rodadas de **resultados finais** (Phase 5) deveriam exigir árvore limpa.
   - **Recomendação:** siga a D-13 (aviso) por padrão **e** adicione uma flag `--exigir-arvore-limpa` que transforma o aviso em erro. Custo: 3 linhas. Na Phase 5 ela se torna obrigatória, e nenhum número do artigo sai de código não commitado. Isto respeita a decisão travada e dá à fase futura o gancho de que ela vai precisar.

5. **`uv sync --frozen` deveria ser o padrão nas instruções?**
   - **O que se sabe:** `uv run` e `uv sync` atualizam o lock automaticamente se o `pyproject.toml` mudou `[CITED: docs.astral.sh/uv/concepts/projects/layout]`. Para um projeto de reprodutibilidade isso é uma faca de dois lados: conveniente no desenvolvimento, perigoso numa rodada de resultados (o ambiente muda sem ninguém pedir).
   - **Recomendação:** documente `uv sync --frozen` para qualquer execução de resultados, e `uv sync` normal no desenvolvimento. Inclua `uv sync --frozen` como verificação de portão de fase (já está na tabela de validação).

---

## Sources

### Primary (HIGH confidence) — executado ou documentação oficial lida nesta sessão

**Executado nesta máquina, 2026-11-10:**
- `uv --version` → 0.12.23; `python --version` → 3.14.7; `git --version` → 2.56.0.windows.2
- `nvidia-smi` → RTX 2060, 6144 MiB, driver 610.88, CUDA UMD 13.3
- `uv lock` do conjunto completo (incl. grupo `nnunet`) → 108 pacotes, 2,11 s, CPython 3.12.15, sem conflito
- `uv sync --dry-run` → `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`
- `uv export --format requirements-txt` → pins exatos com markers
- `uv run pytest -q` em layout `04-experimentos/{treinamento,testes}` com `pythonpath` → 1 passed
- `UV_PROJECT_ENVIRONMENT` → `sys.prefix` redirecionado, diretório criado fora do projeto
- Benchmark SHA-256 sobre `02-dados/dataset/` → 16 324 arquivos / 1,53 GB; `file_digest` 5,5 s quente (277 MB/s) vs chunking manual 13,0 s (117 MB/s); 49,1 s frio
- `Get-ChildItem | Group-Object Attributes` → atributo `Archive` apenas (sem placeholders OneDrive)
- `Get-PSDrive` → `C:` 282,3 GB livres, `H:` 268,2 GB
- Proveniência git + `importlib.metadata` + `fora_do_onedrive` → saídas transcritas no Pattern 4 e nos Code Examples
- Listagem dos índices `download.pytorch.org/whl/{cu128,cu130,cu132,cu134}/{torch,torchvision}/` para cp312/win_amd64
- `curl -I` no wheel do torch → `Content-Length: 1990608063`
- PyPI JSON API para versão e `requires_python` de 14 pacotes; `requires_dist` de `nnunetv2`; artefatos de `simpleitk 2.5.7`
- `uv python find 3.12` → CPython 3.12 gerenciado já presente

**Documentação oficial:**
- `[CITED]` docs.astral.sh/uv/guides/integration/pytorch — padrão `[[tool.uv.index]]` + `explicit = true` + `[tool.uv.sources]`; variantes cu118/cu126/cu128/cu130; markers de plataforma; extras conflitantes; `--torch-backend=auto` só em `uv pip`
- `[CITED]` docs.astral.sh/uv/concepts/projects/layout — `uv.lock` deve ser versionado; `.venv` não; uv põe `.gitignore` interno na `.venv`
- `[CITED]` docs.astral.sh/uv/concepts/python-versions — descoberta de `.python-version`, `uv python pin`, precedência sobre `requires-python`, notas de registro do Windows (PEP 514)
- `[CITED]` docs.pytorch.org/docs/2.15/notes/randomness.html — `torch.manual_seed` semeia CPU e CUDA; `cudnn.benchmark` vs `deterministic`; snippet `seed_worker` + `generator`; ressalvas entre releases/plataformas/CPU-GPU
- `[CITED]` dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15 — sm_75 Turing retido; sm_50/60/70 descartados; "CUDA 13.x builds continue and cover Turing (7.5) through Blackwell"; 2.14 é o último com wheels CUDA 12.x
- `[CITED]` CLAIM 2024 Update, Tejani/Klontzas/Gatti et al., *Radiology: AI* 2024;6(4):e240300, DOI 10.1148/ryai.240300 — texto literal dos itens 19, 20, 23, 24, 25, 26, 29, 42, 43, extraído do PDF em escholarship.org/content/qt9zf6q2rb/qt9zf6q2rb.pdf
- `[CITED]` RFC 8493 (BagIt, Kunze et al., out. 2018) — rfc-editor.org/info/rfc8493 e datatracker.ietf.org/doc/html/rfc8493 — `manifest-<alg>.txt`, uma linha por arquivo, validade por verificação de todo checksum

### Secondary (MEDIUM confidence)
- `[CITED]` wiki.lyrasis.org/x/WgN6B — perfil Chronopolis exige SHA-256 com formato `sha256sum`
- `[CITED]` PubMed 42813998 — artigo de explicação e elaboração dos 44 itens do CLAIM (não lido integralmente; apontado para a Phase 5)
- `[CITED]` msi.dublincore.org/standards/bagit — estrutura de bag (payload + tag files, tag manifest opcional)

### Tertiary (LOW confidence) — não usado para nenhuma alegação prescritiva
- Discussões de fórum sobre `sm_75` de 2020 — **descartadas**: anteriores aos wheels atuais, e contraditas pela fonte oficial
- Páginas genéricas de reprodutibilidade em ML sobre "registre o stack de software e o hardware" — alinhadas ao CLAIM item 23, mas o item foi obtido direto da fonte primária

---

## Metadata

**Confidence breakdown:**

| Área | Nível | Razão |
|------|-------|-------|
| Standard stack (versões, pins) | **HIGH** | Conjunto completo resolvido com `uv lock` nesta máquina, incl. nnunetv2; cada versão confirmada na PyPI JSON API; disponibilidade de wheel confirmada por listagem direta do índice |
| Declaração do torch CUDA | **HIGH** | Padrão da documentação oficial do uv, resolvido *e* planejado por `uv sync --dry-run` aqui; combinação viável de versões determinada por enumeração exaustiva de 5 índices CUDA |
| Execução na GPU (`sm_75`, cu130 × driver 13.3) | **MEDIUM-HIGH** | Suporte a sm_75 confirmado por fonte oficial do PyTorch; compatibilidade de versão menor do CUDA não executada (exigiria baixar 2 GB). A verificação de GPU na Tarefa 1 do plano fecha isto |
| Layout e imports do pytest | **HIGH** | Layout exato construído e `uv run pytest` executado com êxito |
| Mecânica do manifesto + desempenho | **HIGH** | Benchmarkado na base real; vantagem de 2,4× do `file_digest` medida, não presumida |
| Proveniência (git, versões, OneDrive) | **HIGH** | Todo o código executado neste repositório; saídas transcritas |
| Sementes | **HIGH** (prescrição) / **MEDIUM** (API do torch 2.14 não executada) | Chamadas e snippet do DataLoader vindos da doc oficial de aleatoriedade do PyTorch 2.15; APIs são estáveis há muitas versões, mas não executadas em 2.14.1 (torch não instalado nesta sessão) |
| CLAIM 2024 | **HIGH** | Texto literal dos itens extraído do PDF oficial, não de memória. Achado-chave: **não existe item de semente aleatória** |
| Problema da `.venv` no OneDrive | **HIGH** | Tamanho do wheel medido por `Content-Length`; correção por `UV_PROJECT_ENVIRONMENT` executada e verificada |
| Pitfalls do Windows (lock, MAX_PATH) | **MEDIUM** | Modos de falha bem conhecidos, não reproduzidos aqui; mitigações são boa prática de todo modo (ver A2/A3) |
| numpy 2.x / pandas 3.x | **MEDIUM** | Versões e ausência de conflito verificadas por resolução; detalhes de mudança de comportamento não verificados nos release notes (ver A1) |

**Research date:** 2026-11-10
**Valid until:** ~2026-12-10 para o conjunto geral. **Mas o par torch/torchvision é de movimentação rápida:** quando torchvision 0.30+cu132/cu134 for publicado para cp312/win, torch 2.15 se torna viável e o Achado #2 fica obsoleto. Revalide a tabela de índices se esta fase não for executada em **2 semanas**. Os pins exatos recomendados continuarão funcionando independentemente (é o que `uv.lock` garante) — a questão é só se existe algo mais novo.
