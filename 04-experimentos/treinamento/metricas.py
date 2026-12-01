"""Métricas de segmentação da Trilha B (AVAL-01; D-38, D-43, D-44).

Módulo **puro**: numpy/scipy, sem I/O, sem configuração. Recebe máscaras e
devolve números — nada aqui lê arquivo, nada aqui lê YAML.

O CONTRATO COM A PHASE 5
------------------------
A Phase 5 (`avaliacao/`) **importa daqui**; a direção inversa é proibida pela
D-22, e o teste AST que varre `treinamento/*.py` já inclui este arquivo
automaticamente (nenhum import de `avaliacao`). A razão de este módulo existir
é a que `geometria.spacing_efetivo` já enuncia: *há duas formas de obter o
valor, nunca duas contas*. O Dice que para o treino (03-05) e o Dice que o
artigo reporta (Phase 5) são **esta mesma chamada de função**. Se divergissem,
ninguém perceberia até o revisor perguntar.

Definições que mudam o número e por isso estão escritas
-------------------------------------------------------
- **Dice sobre máscaras binárias já limiarizadas**, nunca sobre
  probabilidades. Dice "soft" é da perda, não da avaliação.
- **Nenhum epsilon de suavização.** `perdas.EPSILON_DICE = 1e-6` existe para a
  perda diferenciável não dividir por zero. Reutilizá-lo aqui faria o Dice
  perfeito valer 0,999999 e colocaria um viés minúsculo e inexplicável no
  artigo. O caso degenerado (predita e referência vazias) é resolvido por um
  valor **declarado** (`vazio_vazio`), não por aritmética.
- **Falso positivo = "≥ 1 pixel predito"**, não "≥ k pixels" nem "componente
  conexo ≥ k". Um limiar de tamanho seria a D-45 pela porta dos fundos,
  aplicado na contagem em vez de na máscara, e apagaria justamente a menor
  lesão da base (56 px). `componentes_conexos` é **descritivo**: conta, não
  filtra.
- **Dice médio por imagem** é a métrica da AVAL-01 e da D-38 — é ela que
  escolhe o checkpoint e é ela que o artigo reporta. `dice_agregado` existe
  para ser registrado ao lado: é o que a `DiceLossSuave` otimiza, e a
  divergência entre os dois é precisamente a razão de a calibração existir.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage

# Grade da calibração de limiar (D-44), materializada aqui porque é invariante
# do protocolo; o YAML a declara (inicio/fim/passo) só para ficar citável, e o
# teste de espelho exige igualdade entre os dois lados.
# 91 pontos de 0,05 a 0,95, passo 0,01: mais fino que a resolução estatística
# de 162 imagens de validação, e truncado nas pontas para evitar os extremos
# degenerados (limiar ~0 prediz tudo, limiar ~1 não prediz nada).
GRADE_LIMIARES_PADRAO: tuple[float, ...] = tuple(
    round(0.05 + 0.01 * i, 2) for i in range(91)
)

# Sem regra explícita, `argmax` do numpy escolheria o PRIMEIRO máximo e o
# limiar passaria a depender da ordem do array. O maior limiar é o conservador:
# entre dois limiares de mesmo Dice, ele prediz menos pixel espúrio.
REGRA_DESEMPATE: str = "maior limiar"

# Critério maximizado pela calibração, gravado no resultado para que o artigo
# não precise confiar na memória de ninguém.
CRITERIO_CALIBRACAO: str = "dice_medio_por_imagem"


def _binaria(mascara: np.ndarray) -> np.ndarray:
    arranjo = np.asarray(mascara)
    if arranjo.dtype == bool:
        return arranjo
    return arranjo.astype(bool)


def componentes_do_dice(predita: np.ndarray, referencia: np.ndarray) -> tuple[int, int]:
    """Numerador `2|P∩R|` e denominador `|P| + |R|` do Dice de uma imagem.

    Exposto para a Phase 5: o IC do Dice agregado (`bootstrap.ic_de_razao`)
    reamostra estes dois inteiros por imagem e recalcula a razão de somas em
    cada réplica. `dice_binario` e `dice_agregado` são construídos sobre esta
    mesma função — se o par viesse de uma conta à parte, o IC cercaria um
    número diferente do que `dice_agregado` publica. Inteiros, sem epsilon:
    o caso 0/0 é de quem divide, por valor declarado.
    """
    p = _binaria(predita)
    r = _binaria(referencia)
    if p.shape != r.shape:
        raise ValueError(
            f"predita e referência devem ter o mesmo shape; recebido "
            f"{tuple(p.shape)} e {tuple(r.shape)}"
        )
    return 2 * int(np.logical_and(p, r).sum()), int(p.sum()) + int(r.sum())


def dice_binario(
    predita: np.ndarray, referencia: np.ndarray, *, vazio_vazio: float = 1.0
) -> float:
    """Dice de duas máscaras binárias já limiarizadas.

    `vazio_vazio` é o valor devolvido quando as DUAS estão vazias — caso em que
    o Dice é 0/0. O default 1,0 lê "acertou a ausência de lesão"; a Phase 5
    pode pedir outro, mas tem de pedir explicitamente.
    """
    numerador, soma = componentes_do_dice(predita, referencia)
    if soma == 0:
        return float(vazio_vazio)
    return float(numerador / soma)


def _validar_pares(
    preditas: Sequence[np.ndarray], referencias: Sequence[np.ndarray]
) -> None:
    if len(preditas) != len(referencias):
        raise ValueError(
            "preditas e referências devem ter o mesmo comprimento; recebido "
            f"{len(preditas)} e {len(referencias)}"
        )


def dice_medio_por_imagem(
    preditas: Sequence[np.ndarray],
    referencias: Sequence[np.ndarray],
    *,
    vazio_vazio: float = 1.0,
) -> float:
    """Média aritmética do Dice por imagem — a métrica da AVAL-01/D-38."""
    _validar_pares(preditas, referencias)
    if not preditas:
        return 0.0
    valores = [
        dice_binario(p, r, vazio_vazio=vazio_vazio)
        for p, r in zip(preditas, referencias, strict=True)
    ]
    return float(np.mean(valores))


def dice_agregado(
    preditas: Sequence[np.ndarray],
    referencias: Sequence[np.ndarray],
    *,
    vazio_vazio: float = 1.0,
) -> float:
    """Dice de um volume só: somas acumuladas antes da razão.

    Registrado ao lado do médio por imagem, nunca no lugar dele: é dominado
    pelas lesões grandes, que é exatamente o viés que a AVAL-01 evita.

    `vazio_vazio` existe aqui pelo mesmo motivo de `dice_binario`, e com o
    MESMO default: o cabeçalho deste módulo declara que o caso 0/0 é resolvido
    por um valor **declarado**, nunca por aritmética — e esta função o embutia.
    Se a Phase 5 reportasse o Dice por imagem com `vazio_vazio=0.0` (escolha
    legítima), as duas métricas publicadas lado a lado passariam a usar
    convenções opostas para o mesmo caso degenerado, sem nada no artefato
    denunciando. O default não muda: nenhum número já medido se move.
    """
    _validar_pares(preditas, referencias)
    numerador = 0
    soma = 0
    for predita, referencia in zip(preditas, referencias, strict=True):
        n, d = componentes_do_dice(predita, referencia)
        numerador += n
        soma += d
    if soma == 0:
        return float(vazio_vazio)
    return float(numerador / soma)


def area_predita_px(predita: np.ndarray) -> int:
    """Nº de pixels preditos como hemorragia."""
    return int(_binaria(predita).sum())


def taxa_falso_positivo(preditas: Sequence[np.ndarray]) -> float:
    """Fração das imagens (presumidamente negativas) com ≥ 1 px predito."""
    if not preditas:
        return 0.0
    return float(
        sum(1 for predita in preditas if area_predita_px(predita) > 0) / len(preditas)
    )


def area_media_predita_px(preditas: Sequence[np.ndarray]) -> float:
    """Área média predita, em pixels. Descritiva, acompanha a taxa de FP."""
    if not preditas:
        return 0.0
    return float(np.mean([area_predita_px(p) for p in preditas]))


def componentes_conexos(predita: np.ndarray) -> int:
    """Nº de componentes conexos da máscara predita (conectividade 4).

    DESCRITIVA: nenhum componente é removido aqui. Filtrar por tamanho seria
    pós-processamento não declarado (ver D-45).
    """
    _, n = ndimage.label(_binaria(predita))
    return int(n)


def erro_de_area_mm2(
    predita: np.ndarray,
    referencia: np.ndarray,
    *,
    spacing_linha: float,
    spacing_coluna: float,
) -> float:
    """Erro de área em mm², **com sinal** (predita − referência).

    1 px não é 1 mm²: a área física é o nº de pixels vezes o produto dos dois
    espaçamentos efetivos (`geometria.ResultadoGeometria`). O sinal é
    informação — superestimar e subestimar a lesão não são o mesmo erro
    clínico — e por isso não há `abs` aqui.
    """
    area_px = spacing_linha * spacing_coluna
    return float((area_predita_px(predita) - area_predita_px(referencia)) * area_px)


@dataclass(frozen=True)
class ResultadoCalibracao:
    """Limiar escolhido **e a curva inteira** que o escolheu (D-43/D-44).

    Devolver só o limiar esconderia a forma da curva: um pico estreito e um
    platô largo levam ao mesmo número e significam coisas diferentes sobre a
    robustez do modelo. A curva vai para o diretório da execução e é o que
    permite reproduzir a escolha sem reexecutar a validação.
    """

    limiar: float
    criterio: str
    regra_desempate: str
    n_imagens_positivas: int
    n_imagens_negativas: int
    grade: tuple[float, ...]
    dice_medio: tuple[float, ...]
    dice_agregado: tuple[float, ...]
    taxa_fp_negativas: tuple[float, ...]
    area_media_predita_px_negativas: tuple[float, ...]

    def como_dicionario(self) -> dict[str, Any]:
        """Dicionário com tipos primitivos, serializável em JSON puro."""
        bruto = asdict(self)
        return {
            chave: (
                [float(v) for v in valor] if isinstance(valor, tuple) else valor
            )
            for chave, valor in bruto.items()
        }


def calibrar_limiar(
    prob_positivas: Sequence[np.ndarray],
    referencias: Sequence[np.ndarray],
    *,
    prob_negativas: Sequence[np.ndarray] = (),
    grade: Sequence[float] = GRADE_LIMIARES_PADRAO,
) -> ResultadoCalibracao:
    """Varre a grade na VALIDAÇÃO e devolve o limiar e a curva inteira.

    D-43: a binarização da inferência é por limiar calibrado, não por `argmax`
    — com classes desbalanceadas, `argmax` equivale a um limiar fixo de 0,5,
    que não é o ótimo e nem sequer é declarado.
    D-44: o limiar é artefato da execução, não do YAML; o que o YAML declara é
    a grade varrida.

    O critério é o Dice **médio por imagem** sobre as positivas. As negativas
    entram só como diagnóstico (taxa de FP e área média preditas por limiar):
    se participassem do critério, o ótimo migraria para o extremo da grade em
    qualquer base desbalanceada, porque não predizer nada tem FP zero.
    """
    _validar_pares(prob_positivas, referencias)
    grade_ordenada = tuple(float(v) for v in grade)
    if not grade_ordenada:
        raise ValueError("a grade de limiares não pode ser vazia")

    dice_medio: list[float] = []
    dice_agreg: list[float] = []
    taxa_fp: list[float] = []
    area_media: list[float] = []

    for limiar in grade_ordenada:
        preditas = [np.asarray(p) >= limiar for p in prob_positivas]
        dice_medio.append(dice_medio_por_imagem(preditas, referencias))
        dice_agreg.append(dice_agregado(preditas, referencias))
        negativas = [np.asarray(p) >= limiar for p in prob_negativas]
        taxa_fp.append(taxa_falso_positivo(negativas))
        area_media.append(area_media_predita_px(negativas))

    melhor = max(dice_medio)
    # Desempate pelo MAIOR limiar — pelo VALOR, não pela posição: uma grade
    # fora de ordem não pode mudar a escolha.
    indice = max(
        (i for i, v in enumerate(dice_medio) if v == melhor),
        key=lambda i: grade_ordenada[i],
    )

    return ResultadoCalibracao(
        limiar=grade_ordenada[indice],
        criterio=CRITERIO_CALIBRACAO,
        regra_desempate=REGRA_DESEMPATE,
        n_imagens_positivas=len(prob_positivas),
        n_imagens_negativas=len(prob_negativas),
        grade=grade_ordenada,
        dice_medio=tuple(dice_medio),
        dice_agregado=tuple(dice_agreg),
        taxa_fp_negativas=tuple(taxa_fp),
        area_media_predita_px_negativas=tuple(area_media),
    )
