"""ResNet-50 da Trilha A: construção, grupos e descongelamento (Seção 2.6; D-62, D-64).

A Trilha A ajusta uma ResNet-50 pré-treinada no ImageNet à classificação de
AVC a partir da entrada de 3 canais da D-62 (parênquima, ampla e a terceira
janela da D-65A), a 512×512. O `AdaptiveAvgPool2d` da ResNet aceita 512
nativamente (`layer4` → `(B, 2048, 16, 16)`), então a resolução do protocolo
chega inteira à rede.

Três armadilhas, escritas em voz alta porque nenhuma delas quebra shape
-----------------------------------------------------------------------
1. **Reconstruir o Adam no descongelamento** perde `exp_avg`/`exp_avg_sq` dos
   grupos que já treinavam e produz um salto de perda na época do
   descongelamento — que depois é lido como "o descongelamento piorou o
   modelo". Por isso `construir_otimizador` é chamado UMA vez, com TODOS os
   `param_groups` já declarados e suas taxas discriminativas; descongelar só
   muda `requires_grad`. O Adam ignora parâmetro cujo `grad` é `None`, então
   os grupos congelados simplesmente não andam.
2. **`requires_grad=False` não congela BatchNorm**: em `train()` as
   estatísticas correntes continuam derivando com os lotes da base nova.
   `preparar_epoca` põe em `eval()` as BN dos grupos congelados quando
   `congelar_bn` está ligado.
3. **`ResNet50_Weights.IMAGENET1K_V1.transforms()`** faz `Resize(256)` +
   `CenterCrop(224)`, e destruiria em silêncio a decisão de 512 (a menor
   lesão da base tem 56 px e viraria ~11 px). A normalização do ImageNet é
   aplicada explicitamente por `normalizar_imagenet`.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from treinamento.configuracao import ConfiguracaoDescongelamento

GRUPOS_RESNET50: tuple[str, ...] = ("conv1", "layer1", "layer2", "layer3", "layer4", "fc")

# Estatísticas do ImageNet (as dos pesos IMAGENET1K_V1). Espelhadas no YAML
# (`classificacao.normalizacao_*`) por teste, para ficarem citáveis.
MEDIA_IMAGENET: tuple[float, float, float] = (0.485, 0.456, 0.406)
DESVIO_IMAGENET: tuple[float, float, float] = (0.229, 0.224, 0.225)

# O "conv1" do protocolo é o tronco inteiro antes do layer1: a convolução e a
# BN que a acompanha.
_PREFIXOS_DO_GRUPO: dict[str, tuple[str, ...]] = {
    "conv1": ("conv1.", "bn1."),
    "layer1": ("layer1.",),
    "layer2": ("layer2.",),
    "layer3": ("layer3.",),
    "layer4": ("layer4.",),
    "fc": ("fc.",),
}


def construir_resnet50(n_classes: int, pesos: str | None) -> nn.Module:
    """ResNet-50 com a cabeça trocada por `Linear(2048, n_classes)`.

    `pesos=None` dá pesos aleatórios — é o que a suíte usa, para não baixar
    nada; o treino real declara `IMAGENET1K_V1` no YAML.
    """
    if n_classes < 2:
        raise ValueError(f"n_classes deve ser >= 2; recebido {n_classes}")
    if pesos is None:
        modelo = resnet50(weights=None)
    else:
        if pesos not in ResNet50_Weights.__members__:
            raise ValueError(
                f"pesos {pesos!r} desconhecidos; válidos: "
                f"{sorted(ResNet50_Weights.__members__)}"
            )
        modelo = resnet50(weights=ResNet50_Weights[pesos])
    modelo.fc = nn.Linear(2048, n_classes)
    return modelo


def _grupo_do_parametro(nome: str) -> str:
    for grupo, prefixos in _PREFIXOS_DO_GRUPO.items():
        if nome.startswith(prefixos):
            return grupo
    raise ValueError(f"parâmetro {nome!r} não pertence a nenhum grupo da ResNet-50")


def grupos_de_parametros(modelo: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Parâmetros por grupo, na ordem de `GRUPOS_RESNET50`. Todo parâmetro tem dono."""
    grupos: dict[str, list[nn.Parameter]] = {grupo: [] for grupo in GRUPOS_RESNET50}
    for nome, parametro in modelo.named_parameters():
        grupos[_grupo_do_parametro(nome)].append(parametro)
    return grupos


def construir_otimizador(
    modelo: nn.Module, taxas_por_grupo: Mapping[str, float]
) -> torch.optim.Adam:
    """Adam criado UMA vez, com todos os grupos e suas taxas discriminativas.

    Ver a armadilha 1 na docstring do módulo: o otimizador nunca é
    reconstruído ao longo do treino.
    """
    faltando = sorted(set(GRUPOS_RESNET50) - set(taxas_por_grupo))
    sobrando = sorted(set(taxas_por_grupo) - set(GRUPOS_RESNET50))
    if faltando or sobrando:
        raise ValueError(
            f"taxas_por_grupo deve declarar exatamente {list(GRUPOS_RESNET50)}; "
            f"faltando {faltando}, desconhecidos {sobrando}"
        )
    grupos = grupos_de_parametros(modelo)
    return torch.optim.Adam(
        [
            {"params": grupos[grupo], "lr": float(taxas_por_grupo[grupo]), "nome": grupo}
            for grupo in GRUPOS_RESNET50
        ]
    )


def grupos_ativos_na_epoca(
    epoca: int, cronograma: Sequence[ConfiguracaoDescongelamento]
) -> set[str]:
    """União cumulativa dos grupos liberados até `epoca` (contando de 0)."""
    ativos: set[str] = set()
    for degrau in cronograma:
        desconhecidos = sorted(set(degrau.grupos) - set(GRUPOS_RESNET50))
        if desconhecidos:
            raise ValueError(
                f"grupo de descongelamento desconhecido; recebido {desconhecidos}; "
                f"válidos: {list(GRUPOS_RESNET50)}"
            )
        if degrau.epoca <= epoca:
            ativos.update(degrau.grupos)
    return ativos


def aplicar_descongelamento(
    modelo: nn.Module, epoca: int, cronograma: Sequence[ConfiguracaoDescongelamento]
) -> set[str]:
    """Liga `requires_grad` só nos grupos ativos em `epoca`; devolve-os.

    Altera APENAS `requires_grad`: o otimizador não é tocado (armadilha 1).
    """
    ativos = grupos_ativos_na_epoca(epoca, cronograma)
    for grupo, parametros in grupos_de_parametros(modelo).items():
        for parametro in parametros:
            parametro.requires_grad_(grupo in ativos)
    return ativos


def _modulos_do_grupo(modelo: nn.Module, grupo: str) -> Iterable[nn.Module]:
    prefixos = tuple(prefixo.rstrip(".") for prefixo in _PREFIXOS_DO_GRUPO[grupo])
    for nome, modulo in modelo.named_modules():
        if nome in prefixos or nome.startswith(tuple(f"{p}." for p in prefixos)):
            yield modulo


def preparar_epoca(
    modelo: nn.Module, grupos_ativos: set[str], *, congelar_bn: bool
) -> None:
    """`train()` no modelo e, se `congelar_bn`, `eval()` nas BN dos grupos congelados.

    Chamada a cada época, depois de `aplicar_descongelamento` (armadilha 2).
    """
    modelo.train()
    if not congelar_bn:
        return
    for grupo in GRUPOS_RESNET50:
        if grupo in grupos_ativos:
            continue
        for modulo in _modulos_do_grupo(modelo, grupo):
            if isinstance(modulo, nn.BatchNorm2d):
                modulo.eval()


def normalizar_imagenet(canais: np.ndarray) -> np.ndarray:
    """`(3, H, W)` em [0, 1] → normalizado por canal pelas estatísticas do ImageNet.

    Explícito de propósito: nunca via `.transforms()` do enum (armadilha 3).
    """
    if canais.ndim != 3 or canais.shape[0] != 3:
        raise ValueError(
            f"normalizar_imagenet espera (3, H, W); recebido shape {canais.shape}"
        )
    media = np.asarray(MEDIA_IMAGENET, dtype=np.float32)[:, None, None]
    desvio = np.asarray(DESVIO_IMAGENET, dtype=np.float32)[:, None, None]
    return ((canais.astype(np.float32) - media) / desvio).astype(np.float32)
