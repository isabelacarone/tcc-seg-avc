# Technology Stack

**Analysis Date:** 2026-11-10

## Languages

**Primary:**
- Python 3.14 — todos os scripts de análise e o módulo de treinamento (`__pycache__/perdas.cpython-314.pyc` confirma a versão)

**Secondary:**
- Nenhuma. Os demais artefatos do repositório são documentos Word (.docx) do artigo e da proposta.

## Runtime

**Environment:**
- Python 3.14 instalado globalmente no Windows (sem venv no projeto)
- Windows 11, OneDrive sincroniza a pasta do projeto

**Package Manager:**
- pip (global). **Não há** `requirements.txt`, `pyproject.toml` ou lockfile — dependências não estão pinadas.

## Frameworks

**Core:**
- PyTorch (build CPU, instalado em 2026-11-10) — perdas e treinamento em `04-experimentos/treinamento/perdas.py`

**Testing:**
- Nenhum framework. Validação por scripts ad-hoc com `assert` (fora do repositório).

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

- Sem arquivos de configuração de código. Caminhos entram por `sys.argv` nos scripts de auditoria.
- `.gitignore` exclui dados brutos (`02-dados/dataset/`), checkpoints (`*.pth`, `*.pt`, `*.ckpt`, `*.onnx`), builds de escrita (`03-escrita/build/`) e credenciais (`.env`, `kaggle.json`).

## Notas

- O treino real exigirá GPU; o torch instalado é CPU-only (suficiente para desenvolvimento e validação de código).
- Semente padrão do protocolo: 42. Split estratificado 70/15/15 por imagem axial.
