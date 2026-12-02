# Pico de VRAM — ResNet-50 a 512 px com AMP (RTX 2060)

Gerado por `04-experimentos/medicoes/medir_vram_resnet50.py`. Pior caso:
todos os grupos descongelados, Adam, entrada sintética `(B, 3, 512, 512)`,
10 passos completos por batch_size. Picos de
`torch.cuda.max_memory_allocated()` e `torch.cuda.max_memory_reserved()`,
com `reset_peak_memory_stats()` entre varreduras.

| batch_size | pico alocado (MiB) | pico reservado (MiB) | veredito |
|---|---|---|---|
| 4 | 1244 | 1384 | cabe |
| 8 | 2163 | 2376 | cabe |
| 12 | 3050 | 3276 | cabe |
| 16 | 3935 | 4462 | cabe |

## Ambiente

- GPU: NVIDIA GeForce RTX 2060
- torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400
- commit: 6ab148e

`nvidia-smi` antes da medição:

```
name, memory.total [MiB], memory.used [MiB]
NVIDIA GeForce RTX 2060, 6144 MiB, 75 MiB
```

## Degraus de recuo (se nenhum batch_size útil couber)

1. `batch_size` 4 com acumulação de gradiente 2 — declarando que a BN vê 4, não 8.
2. `torch.utils.checkpoint` em `layer3`/`layer4`.
3. Resolução 384. **224 é último recurso**: a menor lesão da base tem 56 px
   e viraria ~11 px.
