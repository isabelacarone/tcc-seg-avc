"""U-Net de referência da Trilha B (Seção 2.6; D-31, D-33, D-34).

Arquitetura de referência da segmentação de hemorragia: encoder de 5 estágios
com 5 max-pools, bottleneck de 512 canais (teto do nnU-Net 2D) e decoder
espelhado com convolução transposta. A profundidade NÃO é escolha de
implementação: com 5 pools o bottleneck de uma imagem 512×512 fica em 16×16, e
é isso que faz o campo receptivo cobrir a imagem, como a D-34 pede. A
alternativa com 4 pools (7,76 M parâmetros) foi medida e rejeitada por esse
motivo.

Convenções de tensores
----------------------
- entrada: (N, `canais_entrada`, H, W) `float32`. No protocolo, 2 canais — uma
  janela por canal (D-28/D-32) — e H = W = 512.
- saída:   (N, `n_classes`, H, W), **logits CRUS, sem nenhuma ativação**. É o
  contrato que `perdas.PerdaCombinada` já exige: ela aplica a softmax por
  dentro, e uma ativação aqui a aplicaria duas vezes, em silêncio.

Regras do protocolo refletidas aqui
-----------------------------------
- D-34: 5 estágios, canais (32, 64, 128, 256, 512), bottleneck no teto de 512.
  Medido nesta máquina: 20,61 M parâmetros e pico de 1,92 GiB com batch 4 e
  AMP — contra os 6 GiB da RTX 2060, é folga, não é marginal.
- D-33: binário fundo/hemorragia expresso como 2 canais de saída (e não 1 com
  sigmoide), porque a entropia cruzada ponderada da Seção 2.7 pondera CLASSES.
- D-42 (determinismo): `ConvTranspose2d` foi escolhida em vez de
  `Upsample + Conv`, por duas medições: menos memória (1,92 contra 2,14 GiB) e
  backward determinístico sob `torch.use_deterministic_algorithms(True)`.

RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA: `descrever_arquitetura` e
`construir_modelo` só trafegam tipos primitivos. É isso que permite gravar a
arquitetura dentro do checkpoint e recarregá-la na Phase 5 com
`weights_only=True`, sem adivinhar nem redeclarar a rede do lado de lá.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

# Canais de cada estágio do encoder (D-34). O teto de 512 é o default do
# nnU-Net 2D: o bottleneck NÃO vai a 1024 — dobrar ali acrescenta ~14 M
# parâmetros sem aumentar o campo receptivo, e foi contra os 6 GiB de VRAM
# medidos que a escolha foi fechada.
CANAIS_POR_NIVEL: tuple[int, ...] = (32, 64, 128, 256, 512)

# Nº de max-pools do encoder (um por nível): 512 / 2**5 = 16×16 no bottleneck.
N_NIVEIS: int = len(CANAIS_POR_NIVEL)

# Inclinação do LeakyReLU. O mesmo valor entra como `a` na inicialização de
# Kaiming: se os dois divergirem, a variância propagada fica errada.
INCLINACAO_LEAKY: float = 0.01


def _conv3x3(canais_entrada: int, canais_saida: int) -> nn.Conv2d:
    # `bias=False`: a InstanceNorm logo depois subtrai a média do mapa, o que
    # anula o bias matematicamente — mantê-lo seria parâmetro morto.
    return nn.Conv2d(canais_entrada, canais_saida, 3, padding=1, bias=False)


def _norma(canais: int) -> nn.InstanceNorm2d:
    # `affine=True` contra o default do PyTorch (`False`), que removeria 2
    # parâmetros aprendíveis por canal e deixaria a rede sem como reescalar a
    # ativação normalizada; é o que o nnU-Net usa.
    # `track_running_stats=False` para que a inferência use a estatística da
    # própria imagem: com estatística global, o comportamento mudaria entre
    # treino e inferência e o determinismo da D-42 passaria a significar outra
    # coisa.
    return nn.InstanceNorm2d(canais, affine=True, track_running_stats=False)


class BlocoDuploConv(nn.Module):
    """Duas 3×3 com norma e ativação — a unidade repetida da U-Net."""

    def __init__(self, canais_entrada: int, canais_saida: int) -> None:
        super().__init__()
        self.sequencia = nn.Sequential(
            _conv3x3(canais_entrada, canais_saida),
            _norma(canais_saida),
            nn.LeakyReLU(INCLINACAO_LEAKY, inplace=True),
            _conv3x3(canais_saida, canais_saida),
            _norma(canais_saida),
            nn.LeakyReLU(INCLINACAO_LEAKY, inplace=True),
        )

    def forward(self, entrada: torch.Tensor) -> torch.Tensor:
        return self.sequencia(entrada)


class Descida(nn.Module):
    """Max-pool 2×2 seguido do bloco duplo: um nível do encoder."""

    def __init__(self, canais_entrada: int, canais_saida: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.bloco = BlocoDuploConv(canais_entrada, canais_saida)

    def forward(self, entrada: torch.Tensor) -> torch.Tensor:
        return self.bloco(self.pool(entrada))


class Subida(nn.Module):
    """Convolução transposta até o nº de canais do atalho, concatenação e bloco.

    A transposta já leva a `canais_atalho`, e não aos `canais_entrada`: é o que
    mantém a concatenação em 2× `canais_atalho`, o desenho espelhado do encoder
    e a contagem de 20,61 M parâmetros medida.
    """

    def __init__(self, canais_entrada: int, canais_atalho: int) -> None:
        super().__init__()
        self.transposta = nn.ConvTranspose2d(
            canais_entrada, canais_atalho, kernel_size=2, stride=2
        )
        self.bloco = BlocoDuploConv(2 * canais_atalho, canais_atalho)

    def forward(self, entrada: torch.Tensor, atalho: torch.Tensor) -> torch.Tensor:
        subida = self.transposta(entrada)
        return self.bloco(torch.cat([subida, atalho], dim=1))


class UNet(nn.Module):
    """U-Net de referência: logits crus de `n_classes` no shape da entrada."""

    def __init__(
        self,
        *,
        canais_entrada: int = 2,
        n_classes: int = 2,
        canais_por_nivel: Sequence[int] = CANAIS_POR_NIVEL,
    ) -> None:
        super().__init__()
        canais = tuple(int(c) for c in canais_por_nivel)
        if not canais or any(c <= 0 for c in canais):
            raise ValueError(
                f"canais_por_nivel deve ser não-vazio e positivo; recebido {canais}"
            )
        if canais_entrada <= 0 or n_classes <= 0:
            raise ValueError(
                "canais_entrada e n_classes devem ser positivos; recebido "
                f"canais_entrada={canais_entrada} e n_classes={n_classes}"
            )

        self.canais_entrada = canais_entrada
        self.n_classes = n_classes
        self.canais_por_nivel = canais
        # Um max-pool por nível (incluindo o que leva ao bottleneck): é o
        # divisor que o lado da entrada precisa respeitar para que cada
        # concatenação do decoder encontre o atalho no mesmo shape.
        self.divisor_do_lado = 2 ** len(canais)

        self.entrada = BlocoDuploConv(canais_entrada, canais[0])
        self.descidas = nn.ModuleList(
            Descida(canais[i], canais[i + 1]) for i in range(len(canais) - 1)
        )
        # Bottleneck: o último pool mantém o teto de canais em vez de dobrar.
        self.fundo = Descida(canais[-1], canais[-1])
        self.subidas = nn.ModuleList(
            Subida(canais[i + 1] if i + 1 < len(canais) else canais[-1], canais[i])
            for i in reversed(range(len(canais)))
        )
        # Única convolução com bias do modelo: não há norma depois dela.
        self.saida = nn.Conv2d(canais[0], n_classes, kernel_size=1, bias=True)

        self._inicializar_pesos()

    def _inicializar_pesos(self) -> None:
        for modulo in self.modules():
            if isinstance(modulo, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(
                    modulo.weight, a=INCLINACAO_LEAKY, nonlinearity="leaky_relu"
                )
                if modulo.bias is not None:
                    nn.init.zeros_(modulo.bias)
            elif isinstance(modulo, nn.InstanceNorm2d) and modulo.affine:
                nn.init.ones_(modulo.weight)
                nn.init.zeros_(modulo.bias)

    def _validar(self, entrada: torch.Tensor) -> None:
        shape = tuple(entrada.shape)
        if entrada.dim() != 4:
            raise ValueError(
                f"a entrada deve ter 4 dimensões (N, C, H, W); recebido {shape}"
            )
        if shape[1] != self.canais_entrada:
            raise ValueError(
                f"a entrada deve ter {self.canais_entrada} canais; recebido {shape}"
            )
        divisor = self.divisor_do_lado
        if shape[2] % divisor or shape[3] % divisor:
            raise ValueError(
                f"altura e largura devem ser divisíveis por {divisor} "
                f"({len(self.canais_por_nivel)} max-pools); recebido {shape}"
            )

    def forward(self, entrada: torch.Tensor) -> torch.Tensor:
        """(N, canais_entrada, H, W) -> (N, n_classes, H, W), logits crus."""
        self._validar(entrada)
        atalhos = [self.entrada(entrada)]
        for descida in self.descidas:
            atalhos.append(descida(atalhos[-1]))
        ativacao = self.fundo(atalhos[-1])
        for subida, atalho in zip(self.subidas, reversed(atalhos), strict=True):
            ativacao = subida(ativacao, atalho)
        return self.saida(ativacao)


def descrever_arquitetura(modelo: UNet) -> dict[str, Any]:
    """Arquitetura em tipos primitivos, gravável no checkpoint.

    `norma` e `upsampling` são declarativos: não há outra opção implementada
    aqui, e é exatamente por isso que valem — um checkpoint antigo que declare
    outra coisa acusa a divergência em vez de carregar pesos na rede errada.
    """
    return {
        "canais_entrada": int(modelo.canais_entrada),
        "n_classes": int(modelo.n_classes),
        "canais_por_nivel": [int(c) for c in modelo.canais_por_nivel],
        "norma": "instance_affine",
        "upsampling": "transposta",
    }


def construir_modelo(arquitetura: Mapping[str, Any]) -> UNet:
    """Inverso exato de `descrever_arquitetura`."""
    for chave, esperado in (("norma", "instance_affine"), ("upsampling", "transposta")):
        valor = arquitetura.get(chave, esperado)
        if valor != esperado:
            raise ValueError(
                f"arquitetura declara {chave}={valor!r}, mas este módulo só "
                f"implementa {esperado!r}"
            )
    return UNet(
        canais_entrada=int(arquitetura["canais_entrada"]),
        n_classes=int(arquitetura["n_classes"]),
        canais_por_nivel=tuple(int(c) for c in arquitetura["canais_por_nivel"]),
    )
