"""Função de perda combinada para segmentação de hemorragia intracraniana (Seção 2.7).

Perda total = 0,5 * Entropia Cruzada Ponderada + 0,5 * Dice Loss suavizado,
para segmentação binária (fundo vs. hemorragia) na Trilha B do protocolo
(U-Net de referência, Brain Stroke CT Dataset v3).

Convenções de tensores
----------------------
- `logits`: saída crua da rede, forma (N, 2, H, W) — canal 0 = fundo,
  canal 1 = hemorragia. Nenhuma ativação deve ser aplicada antes.
- `alvo`:   máscara binária, forma (N, H, W), dtype inteiro, valores {0, 1}.

Regras do protocolo refletidas aqui
-----------------------------------
- Pesos iguais (50/50) entre os dois termos da perda.
- Suavização do Dice com epsilon = 1e-6 (evita divisão por zero em
  imagens sem hemorragia).
- Peso do fundo na entropia cruzada fixo em 1.
- Peso da hemorragia = razão (pixels de fundo / pixels de hemorragia),
  calculado dinamicamente por lote OU fixado a partir do conjunto de
  TREINO, sempre limitado ao intervalo [1, 20]. O conjunto de teste
  jamais participa desse cálculo (teste congelado).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Limites do peso da classe hemorragia definidos no protocolo.
PESO_HEMORRAGIA_MIN = 1.0
PESO_HEMORRAGIA_MAX = 20.0

# Epsilon de suavização do Dice definido no protocolo.
EPSILON_DICE = 1e-6


def calcular_peso_hemorragia(
    n_pixels_fundo: float, n_pixels_hemorragia: float
) -> float:
    """Razão fundo/hemorragia limitada a [1, 20].

    Usar com contagens agregadas do conjunto de TREINO quando se optar
    pelo peso fixo (parametrizado). Com zero pixels de hemorragia a razão
    satura no limite superior; nesse caso o peso é irrelevante para a CE
    (não há pixels da classe 1 a ponderar), mas mantemos um valor finito.
    """
    if n_pixels_hemorragia <= 0:
        return PESO_HEMORRAGIA_MAX
    razao = n_pixels_fundo / n_pixels_hemorragia
    return float(min(max(razao, PESO_HEMORRAGIA_MIN), PESO_HEMORRAGIA_MAX))


class DiceLossSuave(nn.Module):
    """Dice Loss diferenciável para a classe hemorragia (canal 1).

    Usa a probabilidade softmax da classe positiva (versão "soft" do
    Dice), agregada sobre o lote inteiro: somas de interseção e de
    volumes são acumuladas antes da razão, o que estabiliza o gradiente
    em lotes com imagens negativas (sem hemorragia).
    """

    def __init__(self, epsilon: float = EPSILON_DICE) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, logits: torch.Tensor, alvo: torch.Tensor) -> torch.Tensor:
        # Probabilidade da classe hemorragia, forma (N, H, W).
        prob_hemorragia = F.softmax(logits, dim=1)[:, 1]
        alvo_float = alvo.float()

        intersecao = (prob_hemorragia * alvo_float).sum()
        soma_volumes = prob_hemorragia.sum() + alvo_float.sum()

        # Epsilon no numerador e no denominador: com imagem negativa
        # perfeita (predição ~0 e alvo 0), o Dice tende a 1 e a perda a 0.
        dice = (2.0 * intersecao + self.epsilon) / (soma_volumes + self.epsilon)
        return 1.0 - dice


class EntropiaCruzadaPonderada(nn.Module):
    """Entropia cruzada com peso 1 para o fundo e peso dinâmico ou fixo
    para a hemorragia, limitado a [1, 20].

    - `peso_hemorragia=None` (padrão): o peso é recalculado a cada lote
      como razão (pixels de fundo / pixels de hemorragia) do próprio lote.
    - `peso_hemorragia=<float>`: peso fixo, tipicamente derivado das
      contagens do conjunto de treino via `calcular_peso_hemorragia`.
    """

    def __init__(self, peso_hemorragia: float | None = None) -> None:
        super().__init__()
        if peso_hemorragia is not None:
            peso_hemorragia = float(
                min(max(peso_hemorragia, PESO_HEMORRAGIA_MIN), PESO_HEMORRAGIA_MAX)
            )
        self.peso_hemorragia = peso_hemorragia

    def _peso_do_lote(self, alvo: torch.Tensor) -> torch.Tensor:
        n_hemorragia = alvo.sum().float()
        n_fundo = alvo.numel() - n_hemorragia
        if n_hemorragia == 0:
            # Lote só com imagens negativas: peso irrelevante para a CE
            # (nenhum pixel da classe 1); satura no limite superior.
            return torch.tensor(PESO_HEMORRAGIA_MAX, device=alvo.device)
        razao = n_fundo / n_hemorragia
        return razao.clamp(PESO_HEMORRAGIA_MIN, PESO_HEMORRAGIA_MAX)

    def forward(self, logits: torch.Tensor, alvo: torch.Tensor) -> torch.Tensor:
        if self.peso_hemorragia is not None:
            peso_hem = torch.tensor(self.peso_hemorragia, device=logits.device)
        else:
            peso_hem = self._peso_do_lote(alvo)

        pesos = torch.stack(
            [torch.ones_like(peso_hem), peso_hem]  # [fundo=1, hemorragia]
        ).to(dtype=logits.dtype)
        return F.cross_entropy(logits, alvo.long(), weight=pesos)


class PerdaCombinada(nn.Module):
    """Perda da Seção 2.7: 0,5 * CE ponderada + 0,5 * Dice suavizado.

    Exemplo de uso no laço de treinamento:
        criterio = PerdaCombinada()                      # peso dinâmico por lote
        criterio = PerdaCombinada(peso_hemorragia=14.3)  # peso fixo do treino

        perda = criterio(logits, mascara)   # escalares prontos para .backward()

    `forward` também aceita `detalhar=True` para registrar os termos
    separados (útil nas curvas de treino exigidas pelo CLAIM 2024).
    """

    def __init__(
        self,
        peso_hemorragia: float | None = None,
        peso_ce: float = 0.5,
        peso_dice: float = 0.5,
        epsilon: float = EPSILON_DICE,
    ) -> None:
        super().__init__()
        self.peso_ce = peso_ce
        self.peso_dice = peso_dice
        self.ce = EntropiaCruzadaPonderada(peso_hemorragia)
        self.dice = DiceLossSuave(epsilon)

    def forward(
        self, logits: torch.Tensor, alvo: torch.Tensor, detalhar: bool = False
    ):
        if logits.ndim != 4 or logits.shape[1] != 2:
            raise ValueError(
                f"logits deve ter forma (N, 2, H, W); recebido {tuple(logits.shape)}"
            )
        if alvo.shape != (logits.shape[0], *logits.shape[2:]):
            raise ValueError(
                f"alvo deve ter forma (N, H, W) compatível com logits; "
                f"recebido {tuple(alvo.shape)}"
            )

        perda_ce = self.ce(logits, alvo)
        perda_dice = self.dice(logits, alvo)
        total = self.peso_ce * perda_ce + self.peso_dice * perda_dice

        if detalhar:
            return total, {"ce": perda_ce.detach(), "dice": perda_dice.detach()}
        return total
