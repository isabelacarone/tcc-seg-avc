"""Medição do pico de VRAM da ResNet-50 a 512 px com AMP (Phase 6, plano 06-01).

Script de medição, não módulo de pipeline: justifica o `batch_size` da Trilha A
no artigo com um número medido na RTX 2060, no mesmo molde do comentário de
`batch_size` do `unet-base.yaml`.

Pior caso: todos os grupos descongelados, entrada sintética `(B, 3, 512, 512)`,
AMP ligada, Adam, 10 passos completos (forward + backward + step) por
`batch_size`. Um `batch_size` que estoure é registrado como `OOM`, sem abortar
a varredura.

Falha fechada (D-18): se a GPU não tiver ao menos 5 GiB livres, aborta. Medir
sobre uma GPU ocupada gravaria no artigo um número errado.

Uso:
    uv run python 04-experimentos/medicoes/medir_vram_resnet50.py [saida.md]
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

BATCH_SIZES: tuple[int, ...] = (4, 8, 12, 16)
LADO: int = 512
PASSOS: int = 10
# mem_get_info() só responde depois de criar o contexto CUDA deste processo (~0,8 GiB no
# Windows/WDDM), então a RTX 2060 ociosa mostra ~4,99 GiB livres e 5,0 nunca passaria.
# 4,5 GiB ainda barra o nnU-Net da Phase 4 rodando junto (~4,5 GiB de pico).
LIVRE_MINIMO_GIB: float = 4.5
MIB: int = 1024**2


def _exigir_gpu_livre() -> None:
    if not torch.cuda.is_available():
        raise ValueError("CUDA indisponível; a medição só faz sentido na GPU de treino")
    livre, total = torch.cuda.mem_get_info()
    livre_gib = livre / 1024**3
    if livre_gib < LIVRE_MINIMO_GIB:
        raise ValueError(
            f"GPU com {livre_gib:.2f} GiB livres (total {total / 1024**3:.2f} GiB); "
            f"a medição exige >= {LIVRE_MINIMO_GIB} GiB — feche o que estiver usando a GPU"
        )


def _medir(batch_size: int) -> tuple[float, float] | None:
    """Devolve (pico alocado, pico reservado) em MiB, ou None em OOM."""
    dispositivo = torch.device("cuda")
    modelo = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    modelo.fc = nn.Linear(2048, 2)
    modelo = modelo.to(dispositivo).train()
    for parametro in modelo.parameters():
        parametro.requires_grad_(True)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=1e-4)
    escalonador = torch.amp.GradScaler("cuda")
    perda_fn = nn.CrossEntropyLoss()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(PASSOS):
            entrada = torch.randn(batch_size, 3, LADO, LADO, device=dispositivo)
            alvo = torch.randint(0, 2, (batch_size,), device=dispositivo)
            otimizador.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                perda = perda_fn(modelo(entrada), alvo)
            escalonador.scale(perda).backward()
            escalonador.step(otimizador)
            escalonador.update()
        torch.cuda.synchronize()
        return (
            torch.cuda.max_memory_allocated() / MIB,
            torch.cuda.max_memory_reserved() / MIB,
        )
    except torch.OutOfMemoryError:
        return None
    finally:
        del modelo, otimizador
        torch.cuda.empty_cache()


def _saida_comando(argumentos: list[str]) -> str:
    try:
        return subprocess.run(
            argumentos, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as erro:
        return f"(indisponível: {erro})"


def main() -> None:
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent / "vram_resnet50_512.md"
    )
    _exigir_gpu_livre()
    smi_antes = _saida_comando(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"]
    )
    linhas = []
    for batch_size in BATCH_SIZES:
        resultado = _medir(batch_size)
        if resultado is None:
            linhas.append(f"| {batch_size} | OOM | OOM | estoura |")
        else:
            alocado, reservado = resultado
            linhas.append(
                f"| {batch_size} | {alocado:.0f} | {reservado:.0f} | cabe |"
            )
        print(linhas[-1], flush=True)
    commit = _saida_comando(["git", "rev-parse", "--short", "HEAD"])
    texto = "\n".join(
        [
            "# Pico de VRAM — ResNet-50 a 512 px com AMP (RTX 2060)",
            "",
            "Gerado por `04-experimentos/medicoes/medir_vram_resnet50.py`. Pior caso:",
            "todos os grupos descongelados, Adam, entrada sintética `(B, 3, 512, 512)`,",
            f"{PASSOS} passos completos por batch_size. Picos de",
            "`torch.cuda.max_memory_allocated()` e `torch.cuda.max_memory_reserved()`,",
            "com `reset_peak_memory_stats()` entre varreduras.",
            "",
            "| batch_size | pico alocado (MiB) | pico reservado (MiB) | veredito |",
            "|---|---|---|---|",
            *linhas,
            "",
            "## Ambiente",
            "",
            f"- GPU: {torch.cuda.get_device_name(0)}",
            f"- torch {torch.__version__}, CUDA {torch.version.cuda}, "
            f"cuDNN {torch.backends.cudnn.version()}",
            f"- commit: {commit}",
            "",
            "`nvidia-smi` antes da medição:",
            "",
            "```",
            smi_antes,
            "```",
            "",
            "## Degraus de recuo (se nenhum batch_size útil couber)",
            "",
            "1. `batch_size` 4 com acumulação de gradiente 2 — declarando que a BN vê 4, não 8.",
            "2. `torch.utils.checkpoint` em `layer3`/`layer4`.",
            "3. Resolução 384. **224 é último recurso**: a menor lesão da base tem 56 px",
            "   e viraria ~11 px.",
            "",
        ]
    )
    destino.write_text(texto, encoding="utf-8")
    print(f"gravado em {destino}")


if __name__ == "__main__":
    main()
