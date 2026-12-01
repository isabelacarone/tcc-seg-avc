# Pipeline AVC-TC

Pipeline reprodutível do protocolo experimental do TCC sobre o **Brain Stroke CT Dataset v3**
(tomografias de crânio, cortes axiais 2D):

- **Trilha B, eixo principal:** segmentação de hemorragia com uma U-Net de referência e com o
  nnU-Net 2D (`nnunetv2` oficial), comparados nos mesmos splits.
- **Trilha A, secundária:** classificação de AVC com ResNet-50 (detecção binária, ternária e subtipos).

O código existe para produzir os números do artigo de resultados (previsto para 2027/1): Dice,
HD95, ASSD e intervalos de confiança por bootstrap, com o conjunto de teste congelado desde o split.

## Estado

| Fase | Conteúdo | Situação |
|---|---|---|
| 1 | Fundação e reprodutibilidade (ambiente pinado, manifesto de integridade) | concluída |
| 2 | Pré-processamento DICOM → HU → janelas, deduplicação e splits congelados | concluída |
| 3 | Trilha B: U-Net de referência | concluída |
| 4 | Trilha B: nnU-Net 2D | concluída |
| 5 | Avaliação de segmentação (Dice, HD95, ASSD, ICs) | a fazer |
| 6 | Trilha A: classificação com ResNet-50 | em andamento |
| 7 | Análises exploratórias (isquemia, posição da lesão) | a fazer |

O estado detalhado e as decisões de cada fase ficam em [.planning/](.planning/): `ROADMAP.md`,
`STATE.md` e uma pasta por fase.

## Estrutura

```
00-referencias/        proposta e template do artigo
01-ambiente/           AMBIENTE.md, guardas de ambiente, agendamento das rodadas noturnas de GPU
02-dados/              manifesto de integridade e splits versionados (a base em si é gitignored)
03-escrita/            artigo (.docx)
04-experimentos/
  auditoria-base/      scripts descartáveis de auditoria da base
  preprocessamento/    deduplicação, materialização do cache em HU, geração e validação dos splits
  integridade/         geração e verificação do manifesto de hashes
  treinamento/         U-Net: configuração, dados, modelo, perdas, laço, inferência, métricas
  nnunet_trilha_b/     conversão para o formato nnU-Net, splits impostos e exportação das predições
  avaliacao/           leitura das predições para a Fase 5
  configuracoes/       YAML dos experimentos e artefatos citáveis do nnU-Net (plans, fingerprint, logs)
  medicoes/            medições de VRAM que fixam batch_size
  testes/              suíte pytest
05-correcao-orientador/  rodadas de revisão do orientador
```

## Ambiente

- Python 3.12 gerenciado pelo [uv](https://docs.astral.sh/uv/), com dependências pinadas em
  `uv.lock` (CLAIM 2024, item 23). PyTorch com build CUDA (`cu130`).
- GPU de referência: NVIDIA RTX 2060 com 6 GB. Os testes de fumaça rodam em CPU, sem a base.
- O ambiente virtual e as saídas ficam **fora do repositório**, apontados por variáveis de ambiente:

| Variável | Papel |
|---|---|
| `UV_PROJECT_ENVIRONMENT` | ambiente virtual do uv (~5 GB) |
| `TCC_RAIZ_SAIDA` | saídas, checkpoints e registro de cada execução |

Todo comando passa antes pela guarda, que confere essas variáveis e recusa pasta sincronizada:

```bash
source 01-ambiente/guarda_ambiente.sh && uv sync --frozen
source 01-ambiente/guarda_ambiente.sh && uv sync --group nnunet   # só para a Trilha B com nnU-Net
```

Detalhes, backup e justificativas em [01-ambiente/AMBIENTE.md](01-ambiente/AMBIENTE.md).

## Dados

A base não vai para o git pelo tamanho. Ela é colocada em `02-dados/dataset/` e conferida contra o
manifesto versionado:

```bash
source 01-ambiente/guarda_ambiente.sh && uv run python \
    04-experimentos/integridade/verificar_integridade.py \
    02-dados/dataset 02-dados/manifesto_integridade.csv
```

Regras do protocolo que o código impõe:

- O split é **por imagem**, nunca por paciente: os DICOM são anonimizados e não trazem PatientID.
  Isso é declarado como limitação.
- O split é 70/15/15, estratificado, com semente 42. O **teste fica congelado** e só é tocado na
  avaliação final.
- Duplicatas (mesmo hash de PixelData) são removidas antes do split.

## Como rodar

**Testes**

```bash
source 01-ambiente/guarda_ambiente.sh && uv run pytest -q            # suíte completa
source 01-ambiente/guarda_ambiente.sh && uv run pytest -m smoke      # pipeline inteiro em CPU, sem a base
```

Os testes que dependem de uma execução real são opt-in, via `--exigir-execucao`.

**Treino da U-Net (Trilha B)**

```bash
source 01-ambiente/guarda_ambiente.sh && uv run python 04-experimentos/treinamento/execucao.py \
    --config 04-experimentos/configuracoes/unet-base.yaml \
    --exigir-arvore-limpa
```

A configuração vem do YAML versionado. Para trocar um valor sem editar o arquivo, use `--set chave=valor`.
Cada execução grava sua configuração efetiva, as sementes e o commit em `$TCC_RAIZ_SAIDA`.
Nas rodadas que viram resultado, `--exigir-arvore-limpa` garante que nenhum número saia de código
não commitado.

**nnU-Net 2D (Trilha B)**

A conversão, os splits impostos e a exportação das predições estão em `04-experimentos/nnunet_trilha_b/`.
O treino longo roda de madrugada, numa janela de GPU, por tarefa agendada do Windows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente\agendar_rodada_nnunet.ps1 -Data AAAA-MM-DD -Modo inicio
```

## Convenções

- Tudo em português: código, comentários, commits e documentação. As docstrings citam a seção do
  protocolo que implementam.
- Commits em Conventional Commits, com escopo (`feat(06-01): ...`), um assunto por commit.
- A `master` é a linha estável e recebe só merge de `feature/*` por PR.

As regras completas para quem contribui (pessoas e agentes) estão em [CLAUDE.md](CLAUDE.md).
