# Phase 1: Fundação e Reprodutibilidade - Context

**Gathered:** 2026-11-10
**Status:** Ready for planning

<domain>
## Phase Boundary

Esta fase entrega a fundação reprodutível sobre a qual todos os experimentos posteriores rodam: ambiente Python isolado e pinado com lockfile, manifesto de integridade da base verificável por hash, e infraestrutura de experimentos (configuração por YAML, sementes, registro de proveniência, saídas fora do sync do OneDrive).

Não entrega: nenhum pré-processamento de imagem, nenhum split, nenhum modelo. Phase 2 em diante consome esta fundação.

Requisitos cobertos: REPRO-01, REPRO-02, REPRO-03.

</domain>

<decisions>
## Implementation Decisions

### Ambiente e dependências
- **D-01:** Gerenciador é **uv**, no modo projeto: `pyproject.toml` + `uv.lock`. `uv sync` reproduz o ambiente exato a partir do lock com hashes — é isso que o artigo cita como ambiente declarado (CLAIM 2024).
- **D-02:** Python fixado em **3.12** (não 3.14), gerenciado pelo próprio uv via `.python-version`, para ficar na faixa homologada por torch, nnunetv2, SimpleITK e scikit-image. Não depender do Python global do Windows.
- **D-03:** O **torch com build CUDA** é declarado no `pyproject.toml` apontando para o índice oficial PyTorch CUDA — uma única verdade, `uv sync` já traz o build de GPU. Não manter arquivo separado de CPU.
- **D-04:** Escopo das dependências é **tudo o que o protocolo prevê**, não só o que o código usa hoje: pydicom, numpy, Pillow, torch, torchvision, scipy, scikit-image, pandas, SimpleITK, matplotlib, pytest. Conflitos de resolução aparecem agora, não no meio da Phase 4.
- **D-05:** **nnunetv2 é dependência opcional** (grupo/extra instalado na Phase 4 com `uv sync --extra nnunet`), para que um conflito do nnU-Net não trave o ambiente principal.

### Manifesto de integridade
- **D-06:** O manifesto registra, por arquivo da base, **caminho relativo + tamanho + SHA-256 do arquivo completo**. Hash do arquivo (não do PixelData) porque detecta qualquer alteração, inclusive de metadados DICOM, e cobre também PNG/OVERLAY/MASKS.
- **D-07:** Formato **CSV** (uma linha por arquivo), por legibilidade de diff no git e facilidade de carregar em pandas — a base tem milhares de arquivos.
- **D-08:** O manifesto CSV é **commitado** no repositório e passa a ser a fonte de verdade da integridade da base (a base em si segue gitignored).
- **D-09:** `comparar_kaggle.py` é **preservado como está** — fica como registro histórico da paridade com a v3 do Kaggle (2026-11-06). Não estendê-lo com hashes; o novo script de integridade é local e não depende de rede.
- **D-10:** A verificação roda **sob demanda, por script manual** (`verificar_integridade.py`), não a cada treino — hashear a base inteira é lento. Usar após mover a base, trocar de máquina ou antes de uma rodada de resultados finais.

### Infra de experimentos
- **D-11:** Configuração de experimento em **YAML, um arquivo versionado por experimento** (ex.: `unet-base.yaml`), com possibilidade de override por linha de comando. O YAML é o artefato citável como "configuração que gerou este resultado".
- **D-12:** Saídas e checkpoints vão para **raiz de saída fora da pasta sincronizada do OneDrive** (ex.: `C:\tcc-runs\`), definida em configuração/variável de ambiente — elimina o conflito entre sync e escrita intensa de checkpoints.
- **D-13:** Cada execução registra, junto da saída: **cópia da config efetiva** (após overrides) **e sementes**; **hash do commit git e aviso se a árvore estava suja**; **versões de pacotes e ambiente** (Python, torch, CUDA, GPU detectada); **métricas por época em arquivo** (CSV/JSONL). Os dois primeiros foram confirmados explicitamente pela usuária após discussão: sem eles, um número do artigo não é rastreável até o código e os hiperparâmetros que o produziram.
- **D-14:** Logging é **CSV/JSONL + console**, sem TensorBoard nem W&B. Figuras do artigo geradas depois com matplotlib a partir dos arquivos de métricas. Offline, sem conta externa, nada de metadados de experimento saindo para a nuvem.

### Determinismo, estrutura e estilo
- **D-15:** Determinismo: **sementes fixas (42) em random/numpy/torch com cuDNN benchmark ligado**, não determinismo estrito. Variação mínima entre execuções é aceitável e declarada; prioridade é velocidade de treino. Semente e versões constam no registro de cada run (D-13).
- **D-16:** Código novo vive como **pacote em `04-experimentos/treinamento/`**, crescendo ao lado de `perdas.py` (ex.: módulos de config, semente, registro, integridade). Mantém a convenção de pastas numeradas do TCC — não criar `src/` na raiz.
- **D-17:** Introduzir **pytest** nesta fase, com testes focados onde erro silencioso corromperia resultados: conversão HU, janelamento, métricas, perdas. Não buscar cobertura ampla.
- **D-18:** Idioma e estilo seguem **`perdas.py`**: nomes, docstrings em português citando a seção do protocolo, type hints, validação de pré-condições com exceções explicativas. Não imitar o estilo compacto dos scripts de `auditoria-base/`.

### Claude's Discretion
- Nomes exatos de módulos, arquivos e chaves de YAML, respeitando D-18 (português, estilo `perdas.py`).
- Estrutura interna do CSV de manifesto (nomes de colunas) e do CSV/JSONL de métricas.
- Escolha da versão específica de CUDA do índice PyTorch, a confirmar na pesquisa da fase conforme a GPU disponível.
- Como o caminho da raiz de saída é lido (variável de ambiente vs. chave de config vs. ambos).

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Contexto do projeto
- `.planning/PROJECT.md` — escopo, Core Value, restrições e decisões-chave do projeto
- `.planning/REQUIREMENTS.md` — requisitos REPRO-01..03 cobertos por esta fase
- `.planning/ROADMAP.md` §Phase 1 — objetivo e critérios de sucesso desta fase

### Codebase mapeado
- `.planning/codebase/STACK.md` — estado atual do ambiente (Python 3.14 global, torch CPU, sem requirements.txt); a fase muda isso
- `.planning/codebase/CONVENTIONS.md` — convenções de nomenclatura, estilo e commits em português; define o estilo do código novo (D-18)
- `.planning/codebase/CONCERNS.md` — riscos que esta fase endereça: dependências não pinadas, dataset sem manifesto de hashes, projeto em pasta OneDrive
- `.planning/codebase/ARCHITECTURE.md` — camadas do repositório e fluxo de dados planejado da Trilha B

### Código existente
- `04-experimentos/treinamento/perdas.py` — estilo de referência para todo código novo de pipeline (docstrings citando o protocolo, type hints, validação explícita)
- `04-experimentos/auditoria-base/comparar_kaggle.py` — compara apenas tamanhos via API do Kaggle; preservar como está (D-09)
- `04-experimentos/auditoria-base/auditar_base.py` — já calcula hashes de PixelData; referência de como percorrer a base
- `.gitignore` — já exclui `02-dados/dataset/`, `*.pth/*.pt/*.ckpt`, `04-experimentos/**/checkpoints/`, `.venv/`

Nenhum ADR ou spec externo — os requisitos estão capturados nas decisões acima e no protocolo do artigo em `03-escrita/`.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `perdas.py`: além de ser o padrão de estilo, já documenta a regra do protocolo de que o teste nunca participa do cálculo de pesos — o módulo de config desta fase deve respeitar e tornar explícita essa separação.
- `auditar_base.py`: a lógica de varredura recursiva da base e cálculo de hash pode inspirar o script de manifesto, embora o manifesto use hash de arquivo completo (D-06), não de PixelData.
- `.gitignore`: já cobre checkpoints e `.venv/`; provavelmente não precisa de novas entradas se a raiz de saída ficar fora do projeto (D-12).

### Established Patterns
- Scripts recebem caminhos por `sys.argv` e imprimem resultado; saídas relevantes são commitadas como arquivo de texto. O manifesto CSV commitado segue essa tradição.
- Dois estilos coexistem no repositório; código desta fase é **código de pipeline**, logo segue o estilo de `perdas.py` (D-18).
- Commits: Conventional Commits em português com escopo e o porquê da mudança.

### Integration Points
- O módulo de config/semente/registro desta fase será importado pelos loops de treino das Phases 3, 4 e 6.
- O manifesto e seu verificador são consumidos antes de rodadas de resultados finais (Phase 5 em diante).
- O `pyproject.toml` desta fase é onde a Phase 4 adiciona o extra `nnunet` (D-05).

</code_context>

<specifics>
## Specific Ideas

- A usuária confirmou explicitamente a inclusão de config efetiva e commit git no registro de cada run depois de o trade-off ser apresentado — tratar isso como requisito firme, não preferência.
- Preferência consistente por ferramentas offline e sem conta externa (logging local, verificação local), coerente com dados médicos e com um protocolo que precisa ser auditável sem serviços de terceiros.
- Preocupação de fundo: os resultados precisam ser defensáveis em 2027/1, quando o artigo for escrito — proveniência e integridade importam mais que conveniência imediata.

</specifics>

<deferred>
## Deferred Ideas

- **Dedup por hash de PixelData** — reaproveita a ideia de hashing, mas pertence à Phase 2 (PREP-03), onde a lista de exclusão é gerada antes do split.
- **Instalação e configuração do nnunetv2** — o extra é declarado aqui (D-05), mas instalar e validar fica na Phase 4.
- **Decisão da versão de CUDA conforme GPU** — depende da GPU efetivamente disponível; a pesquisa desta fase levanta as opções, a instalação ocorre quando a máquina de treino estiver definida.
- **Determinismo estrito** — descartado por ora (D-15); se a banca ou o orientador exigir reprodução bit a bit, reabrir a decisão.

</deferred>

---

*Phase: 1-Fundação e Reprodutibilidade*
*Context gathered: 2026-11-10*
