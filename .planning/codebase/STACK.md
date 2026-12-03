# Technology Stack

**Analysis Date:** 2026-11-10

## Languages

**Primary:**
- Python 3.12 — todos os scripts de análise e o módulo de treinamento; a versão executável é pinada em `pyproject.toml` (`requires-python = "==3.12.*"`) e em `.python-version`, que são a fonte de verdade

**Secondary:**
- Nenhuma. Os demais artefatos do repositório são documentos Word (.docx) do artigo e da proposta.

## Runtime

**Environment** (atualizado em 2026-11-11, após a Phase 1):
- **Python 3.12.15**, fixado por `.python-version` e gerenciado pelo uv (o 3.14.7 global do Windows não é mais usado pelo projeto)
- Ambiente virtual em `C:\tcc-venv\venv-tcc` (~3,4 GB), deliberadamente fora do repositório
- Windows 11. O projeto vive em `C:\tcc` — **fora de pasta sincronizada**; saídas e checkpoints em `C:\tcc-runs`
- `torch 2.14.1+cu130` / `torchvision 0.29.1+cu130`, com CUDA funcional na RTX 2060 (sm_75)

**Package Manager:**
- **uv** em modo projeto: `pyproject.toml` + `uv.lock` (lock com hashes). `requirements.txt` é derivado do lock via `uv export --no-header --frozen`, não editado à mão.
- Todo comando `uv` roda como `source 01-ambiente/guarda_ambiente.sh && uv ...` na mesma invocação de shell — ver `01-ambiente/AMBIENTE.md`.
- `nnunetv2` declarado como grupo opcional `nnunet` (PEP 735), instalado só na Phase 4.

## Frameworks

**Core:**
- PyTorch 2.14.1+cu130 (build CUDA, pinado no lock) — perdas e treinamento em `04-experimentos/treinamento/perdas.py`

**Testing:**
- pytest 9.2.0 (grupo `dev`), suíte em `04-experimentos/testes/` com marcadores `smoke`, `base` e `gpu`; CI num runner self-hosted no WSL2 (ver `codebase/TESTING.md`).

**Build/Dev:**
- Nenhum. Scripts executados diretamente com `python script.py <args>`.

## Key Dependencies

**Critical:**
- `pydicom` — leitura dos DICOM e metadados (RescaleSlope/Intercept) em `04-experimentos/auditoria-base/auditar_base.py`
- `numpy` — operações de array em todos os scripts de auditoria
- `Pillow` (PIL) — leitura de PNG/OVERLAY/MASKS
- `torch` — função de perda combinada (`04-experimentos/treinamento/perdas.py`)

**Planejadas (protocolo, ainda sem código):**
- nnU-Net (modo 2D) para a Trilha B
- torchvision/ResNet-50 para a Trilha A

## Configuration

- Configuração de experimento em **YAML versionado** (`04-experimentos/configuracoes/unet-base.yaml`), carregado por `treinamento/configuracao.py` com override tipado por `--set` (D-11). Os scripts de `auditoria-base/` continuam recebendo caminhos por `sys.argv` — são ferramentas descartáveis, não o padrão do pipeline.
- `.gitignore` exclui dados brutos (`02-dados/dataset/`), checkpoints (`*.pth`, `*.pt`, `*.ckpt`, `*.onnx`), builds de escrita (`03-escrita/build/`) e credenciais (`.env`, `kaggle.json`).

## Notas

- O torch instalado é build **CUDA** (`2.14.1+cu130`), com GPU detectada: NVIDIA GeForce RTX 2060, 6 GB. Os 6 GB de VRAM são restrição dura para as Phases 3 e 4 — batch pequeno e AMP.
- Semente padrão do protocolo: 42. Split estratificado 70/15/15 por imagem axial.
