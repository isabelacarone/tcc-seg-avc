"""Camada de dados do treino da Trilha B (Seção 2.7; D-35, D-36, D-37, D-39).

Entrega o que o laço de treino consome: a augmentação geométrica do par
imagem+máscara, o `Dataset` sobre o cache materializado pela Phase 2 e o
`Sampler` que monta cada época com proporção controlada entre imagens com e sem
hemorragia. As três peças moram no mesmo módulo porque compartilham a mesma
regra: nada que separe imagem de máscara, e nada que leia o CSV por conta
própria.

Convenções de arrays
--------------------
- `hu`:      (H, W) `float32`, em unidades Hounsfield, como gravado no cache.
- `mascara`: (H, W) `uint8` em {0,1}.
- amostra devolvida pelo `Dataset`: `(2, H, W) float32` (canal 0 = parênquima,
  canal 1 = ampla, contrato de `imagem.montar_canais`) e `(H, W) int64`.

Regras do protocolo refletidas aqui
-----------------------------------
- D-35: positiva da Trilha B é `classe == "Bleeding"`, **nunca**
  `alvo_trilha_b` — essa coluna marca "tem máscara anotada", o que também vale
  para as isquêmicas.
- D-36/D-37: todas as positivas em toda época; negativas sorteadas sem
  reposição e **resorteadas a cada época**, por semente derivada da época.
- D-39: uma probabilidade por transformação; rotação e escala compostas numa
  única matriz afim, com uma única interpolação (D-27).
- D-22: o módulo nunca lê o CSV. Recebe os `RegistroSplit` já filtrados por
  `dados.carregar_split`, que recusa `"teste"` por construção.
- D-48: nenhuma contagem de imagem literal; tudo derivado dos registros.

Por que `scipy.ndimage.affine_transform` aqui não contradiz `geometria.py`
--------------------------------------------------------------------------
`geometria.py` rejeita `scipy.ndimage.zoom` e usa `skimage.transform.resize`
por um defeito específico: `zoom` calcula o shape de saída por arredondamento
interno e pode divergir em 1 px entre duas chamadas. `affine_transform` recebe
o shape de saída **explicitamente** (aqui, o mesmo da entrada), então o defeito
que motivou aquela rejeição simplesmente não se aplica. A regra que vale nos
dois módulos é a mesma e continua valendo: `order=1` para a imagem, `order=0`
para a máscara, uma matriz só para o par.

Falha fechada (D-18)
--------------------
Sem `try/except` largo. Shape inesperado, máscara fora de {0,1} ou negativas
insuficientes para a proporção pedida levantam `ValueError` citando o valor
recebido. Um `.npy` de outra versão de cache ou um split com menos negativas do
que a D-36 exige entrariam em silêncio e só apareceriam como um número pior no
artigo.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import affine_transform
from torch.utils.data import Dataset, Sampler

from treinamento.configuracao import (
    ConfiguracaoAugmentacao,
    ConfiguracaoJanelas,
    resolver_contido,
)
from treinamento.dados import RegistroSplit
from treinamento.imagem import HU_MINIMO, montar_canais

# Classe que define a positiva da Trilha B (D-35). Constante nomeada, e não
# literal espalhado: o erro desta fase é filtrar por `alvo_trilha_b`, e um nome
# faz a regra aparecer no diff de quem tentar trocá-la.
CLASSE_POSITIVA: str = "Bleeding"
CLASSE_NEGATIVA: str = "Normal"


def _validar_par(hu: np.ndarray, mascara: np.ndarray) -> None:
    if hu.ndim != 2 or mascara.ndim != 2:
        raise ValueError(
            "imagem e máscara devem ser 2D; recebido hu com shape "
            f"{hu.shape} e máscara com shape {mascara.shape}"
        )
    if hu.shape != mascara.shape:
        raise ValueError(
            "imagem e máscara devem ter o mesmo shape; recebido hu com shape "
            f"{hu.shape} e máscara com shape {mascara.shape}"
        )
    valores = np.unique(mascara)
    if not set(valores.tolist()).issubset({0, 1}):
        raise ValueError(
            f"máscara deve ser binária em {{0, 1}}; valores recebidos {valores.tolist()}"
        )


def aumentar_par(
    hu: np.ndarray,
    mascara: np.ndarray,
    *,
    gerador: np.random.Generator,
    p_flip: float,
    p_rotacao: float,
    graus_max: float,
    p_escala: float,
    escala_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Flip, rotação e escala aplicados ao PAR pela MESMA matriz (D-39, D-27).

    Os argumentos são keyword-only pelo mesmo motivo escrito em
    `geometria.redimensionar_par`: não existe — e não se deve criar — função
    pública que transforme a máscara isoladamente. Duas matrizes diferentes
    desalinham o par em 1 px sem quebrar shape nenhum, sem disparar asserção
    alguma, e derrubam o Dice de forma invisível.

    Uma probabilidade POR transformação (D-39)
    ------------------------------------------
    `p_rotacao` e `p_escala` são sorteadas **independentemente**, mas a rotação
    e a escala continuam compostas numa ÚNICA matriz afim, aplicada com UMA
    única interpolação. A componente não sorteada entra na matriz como 0° ou
    fator 1,0. Reamostrar duas vezes degradaria a imagem e mudaria a geometria
    de que HD95 e ASSD dependem — é o que a docstring de
    `ConfiguracaoAugmentacao` proíbe em voz alta.

    Interpolação e preenchimento
    ----------------------------
    - Imagem: `order=1`, `cval=HU_MINIMO` (-1024, ar).
    - Máscara: `order=0`, `cval=0`. Interpolar rótulo inventaria anotação
      fracionária na borda da lesão (mesma regra da D-27).
    Preencher a imagem com 0 HU seria errado pelo argumento físico já escrito
    em `geometria.redimensionar_par`: 0 HU é água/líquor e, na janela de
    parênquima ([0, 80] HU), o pad viraria uma borda cinza que o modelo aprende
    como tecido.

    O `gerador` é injetado (nunca `np.random` global) para que o sorteio seja o
    mesmo independente de quanto do RNG global já foi consumido — o idioma de
    `conftest.amostra_deterministica`.

    Os arrays devolvidos são contíguos: `np.flip` devolve uma view com stride
    negativo, que `torch.from_numpy` recusa.
    """
    _validar_par(hu, mascara)
    hu_saida = np.ascontiguousarray(hu, dtype=np.float32)
    mascara_saida = np.ascontiguousarray(mascara, dtype=np.uint8)

    if gerador.random() < p_flip:
        hu_saida = np.ascontiguousarray(np.flip(hu_saida, axis=1))
        mascara_saida = np.ascontiguousarray(np.flip(mascara_saida, axis=1))

    graus = (
        float(gerador.uniform(-graus_max, graus_max))
        if gerador.random() < p_rotacao
        else 0.0
    )
    fator = (
        float(gerador.uniform(1.0 - escala_max, 1.0 + escala_max))
        if gerador.random() < p_escala
        else 1.0
    )
    if graus == 0.0 and fator == 1.0:
        return hu_saida, mascara_saida

    # `affine_transform` mapeia coordenada de SAÍDA para coordenada de ENTRADA,
    # então a matriz é a inversa da transformação desejada: girar o objeto em
    # +graus e escalá-lo por `fator` equivale a amostrar a entrada com
    # R(-graus)/fator. Uma matriz, duas chamadas.
    radianos = np.deg2rad(graus)
    cosseno, seno = np.cos(-radianos), np.sin(-radianos)
    matriz = np.array([[cosseno, -seno], [seno, cosseno]], dtype=np.float64) / fator
    centro = (np.asarray(hu_saida.shape, dtype=np.float64) - 1.0) / 2.0
    deslocamento = centro - matriz @ centro

    hu_saida = affine_transform(
        hu_saida,
        matriz,
        offset=deslocamento,
        output_shape=hu_saida.shape,
        order=1,
        mode="constant",
        cval=float(HU_MINIMO),
    ).astype(np.float32)
    mascara_saida = affine_transform(
        mascara_saida,
        matriz,
        offset=deslocamento,
        output_shape=mascara_saida.shape,
        order=0,
        mode="constant",
        cval=0,
    ).astype(np.uint8)
    return np.ascontiguousarray(hu_saida), np.ascontiguousarray(mascara_saida)


def indices_por_classe(
    registros: Sequence[RegistroSplit], *, classe_positiva: str = CLASSE_POSITIVA
) -> tuple[list[int], list[int]]:
    """Índices das positivas e das negativas, por `classe` (D-35).

    O filtro é `classe == "Bleeding"`, **nunca** `alvo_trilha_b`. A coluna
    `alvo_trilha_b` marca "esta imagem tem máscara de segmentação anotada", o
    que é verdade também para as isquêmicas da base — usá-la como filtro
    arrastaria 791 isquemias para dentro da Trilha B sem levantar erro nenhum,
    sem mudar shape nenhum, e só apareceria como um Dice pior no artigo.

    Negativas são `classe == "Normal"`: imagens de outras classes com lesão não
    são nem positivas (não são hemorragia) nem negativas (não são sadias), e
    por isso ficam de fora das duas listas.
    """
    positivos = [i for i, reg in enumerate(registros) if reg.classe == classe_positiva]
    negativos = [i for i, reg in enumerate(registros) if reg.classe == CLASSE_NEGATIVA]
    return positivos, negativos


class ConjuntoSegmentacao(Dataset):
    """`Dataset` sobre o cache materializado pela Phase 2 (D-32, D-28).

    Ordem canônica do `__getitem__`, e o porquê de cada passo:

    `np.load(hu)` + `np.load(mascara)` → (treino) `aumentar_par` →
    `montar_canais(hu, janelas)` → `torch.from_numpy`.

    A augmentação vem **antes** do janelamento, sobre HU, por argumento físico
    (03-RESEARCH §5): depois de `aplicar_janela` os valores estão clipados em
    [0, 1], e 1.200 HU (osso) e 90 HU (sangue) são **ambos** 1,0 na janela de
    parênquima — interpolar ali perde exatamente a informação que distingue a
    borda, e o `cval` deixa de ter significado físico. Em HU a média de dois
    valores é um número real, que depois é janelado corretamente.

    O caminho de cada arquivo vem de `registro.caminho_hu` / `.caminho_mascara`
    relativos a `raiz_cache` — remontar `hu/<grupo>/<id>.npy` à mão criaria uma
    segunda fonte de verdade do layout do cache.

    `multiplo_de_lado` é INJETADO, não importado. O divisor é propriedade da
    arquitetura (`2 ** modelo.N_NIVEIS`), e importar `modelo` aqui criaria
    dependência entre dois planos que rodam em paralelo; redeclarar o valor
    criaria duas fontes de verdade. Quem conhece os dois lados é o laço de
    treino, e é ele que passa `multiplo_de_lado=2 ** modelo.N_NIVEIS`. Validar
    contra o parâmetro recebido, em vez de fixar 512, é também o que faz o
    smoke test de 64×64 exercitar o MESMO caminho de código do treino real.

    O conjunto nunca lê o CSV (D-22): recebe os `RegistroSplit` já carregados
    por `dados.carregar_split`, que recusa `"teste"` por construção.
    """

    def __init__(
        self,
        registros: Sequence[RegistroSplit],
        raiz_cache: Path,
        janelas: ConfiguracaoJanelas,
        *,
        multiplo_de_lado: int,
        augmentacao: ConfiguracaoAugmentacao | None = None,
    ) -> None:
        if multiplo_de_lado <= 0 or multiplo_de_lado & (multiplo_de_lado - 1) != 0:
            raise ValueError(
                "multiplo_de_lado deve ser potência de 2 positiva (2 ** n_niveis); "
                f"recebido {multiplo_de_lado}"
            )
        if not registros:
            raise ValueError("conjunto vazio: nenhum registro de split recebido")
        self._registros = list(registros)
        self._raiz_cache = Path(raiz_cache)
        self._janelas = janelas
        self._multiplo_de_lado = int(multiplo_de_lado)
        self._augmentacao = augmentacao

    def __len__(self) -> int:
        return len(self._registros)

    def _validar_forma(self, arranjo: np.ndarray, caminho: Path) -> None:
        """Falha fechada (D-18): um `.npy` de outra versão de cache entraria em
        silêncio e só apareceria como número pior no artigo."""
        if arranjo.ndim != 2 or arranjo.shape[0] != arranjo.shape[1]:
            raise ValueError(
                f"esperado array 2D quadrado em {caminho}; recebido shape {arranjo.shape}"
            )
        if arranjo.shape[0] % self._multiplo_de_lado != 0:
            raise ValueError(
                f"lado deve ser múltiplo de {self._multiplo_de_lado} em {caminho}; "
                f"recebido shape {arranjo.shape}"
            )

    def __getitem__(self, indice: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Devolve `(2, H, W) float32` e `(H, W) int64`."""
        registro = self._registros[indice]
        # `caminho_hu`/`caminho_mascara` vêm do CSV, cujo caminho é parâmetro
        # de linha de comando: um valor absoluto ou com `..` leria fora do
        # cache. Mesma guarda de `preprocessamento.versao_cache`.
        caminho_hu = resolver_contido(
            self._raiz_cache,
            registro.caminho_hu,
            descricao=f"caminho_hu do registro {registro.id!r}",
        )
        caminho_mascara = resolver_contido(
            self._raiz_cache,
            registro.caminho_mascara,
            descricao=f"caminho_mascara do registro {registro.id!r}",
        )
        hu = np.load(caminho_hu).astype(np.float32)
        mascara = np.load(caminho_mascara).astype(np.uint8)
        self._validar_forma(hu, caminho_hu)
        self._validar_forma(mascara, caminho_mascara)
        if hu.shape != mascara.shape:
            raise ValueError(
                f"imagem e máscara do registro {registro.id!r} discordam; recebido "
                f"hu com shape {hu.shape} e máscara com shape {mascara.shape}"
            )

        if self._augmentacao is not None:
            hu, mascara = aumentar_par(
                hu,
                mascara,
                gerador=self._gerador(indice),
                p_flip=self._augmentacao.p_flip,
                p_rotacao=self._augmentacao.p_rotacao,
                graus_max=self._augmentacao.graus_max,
                p_escala=self._augmentacao.p_escala,
                escala_max=self._augmentacao.escala_max,
            )

        canais = montar_canais(hu, self._janelas)
        return (
            torch.from_numpy(np.ascontiguousarray(canais)),
            torch.from_numpy(np.ascontiguousarray(mascara.astype(np.int64))),
        )

    def _gerador(self, indice: int) -> np.random.Generator:
        """RNG da augmentação: derivado da semente do worker, nunca global.

        `torch.initial_seed()` dentro do worker já traz uma semente derivada do
        `generator` do DataLoader — é o mesmo valor que `sementes.semear_worker`
        propaga —, e ele avança a cada época, que é justamente o que faz a
        augmentação variar entre épocas sem deixar de ser reprodutível. O
        `indice` entra na entropia para que duas amostras do mesmo lote não
        recebam a mesma transformação.

        RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA: com `num_workers=0` o
        `torch.initial_seed()` do processo principal não avança entre épocas, e
        a augmentação se repete época após época. É aceitável no smoke test,
        que roda uma época; o treino real usa `num_workers > 0` com
        `worker_init_fn=sementes.semear_worker`.
        """
        return np.random.default_rng([torch.initial_seed() % 2**32, indice])


class AmostradorBalanceado(Sampler[int]):
    """Época com proporção controlada entre positivas e negativas (D-36, D-37).

    Todas as positivas entram em TODA época; as negativas são sorteadas sem
    reposição, em número `round(positivas × proporcao_negativas)`, e
    **resorteadas a cada época**. A ordem final é uma permutação do mesmo
    gerador — ordenar positivas e negativas em blocos faria o lote inteiro ser
    de uma classe só.

    Semente derivada da época, não gerador com estado
    -------------------------------------------------
    A semente de cada época é `semente_base + epoca`, e não o estado de um
    gerador que avança. A D-41 prevê retomar um treino interrompido na época
    80: com um gerador persistente, o sorteio daquela época dependeria de
    quantos números foram consumidos antes, e a retomada NÃO reproduziria a
    execução original. É o mesmo motivo de existir o `set_epoch` do
    `DistributedSampler` do PyTorch.

    RNG local, nunca global: `np.random.default_rng(...)` em vez de
    `np.random.choice`, pelo motivo já escrito em
    `conftest.amostra_deterministica` — a amostra precisa ser a mesma
    independente de quanto do RNG global já foi consumido. O `Sampler` roda no
    processo principal (os workers só recebem índices), então o sorteio é imune
    ao `spawn` do Windows.

    RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA: O LAÇO DE TREINO TEM DE CHAMAR
    `definir_epoca(epoca)` ANTES DE ITERAR O DATALOADER A CADA ÉPOCA. Esquecer
    essa chamada congela o conjunto de negativas no sorteio da época 0 pelo
    treino inteiro — a D-37 passa a ser violada sem erro, sem aviso e sem
    mudança de shape, e o único sintoma é um número pior no artigo.
    """

    def __init__(
        self,
        indices_positivos: Sequence[int],
        indices_negativos: Sequence[int],
        *,
        proporcao_negativas: float,
        semente_base: int,
    ) -> None:
        if proporcao_negativas <= 0.0:
            raise ValueError(
                "proporcao_negativas deve ser > 0; "
                f"recebido {proporcao_negativas}"
            )
        if not indices_positivos:
            raise ValueError("nenhuma positiva recebida; a época seria só de negativas")
        self._positivos = list(indices_positivos)
        self._negativos = list(indices_negativos)
        self._proporcao = float(proporcao_negativas)
        self._semente_base = int(semente_base)
        self._epoca = 0

    def definir_epoca(self, epoca: int) -> None:
        """Define a época do próximo sorteio (ver a restrição na docstring)."""
        self._epoca = int(epoca)

    def _quantidade_de_negativas(self) -> int:
        return int(round(len(self._positivos) * self._proporcao))

    def __len__(self) -> int:
        return len(self._positivos) + self._quantidade_de_negativas()

    def __iter__(self) -> Iterator[int]:
        quantidade = self._quantidade_de_negativas()
        if quantidade > len(self._negativos):
            # Falha fechada (D-18) com os dois valores na mensagem, idioma de
            # `criar_execucao`: o erro é da relação entre eles.
            raise ValueError(
                f"negativas insuficientes para proporcao_negativas={self._proporcao}: "
                f"{len(self._positivos)} positivas exigem {quantidade} negativas, "
                f"e o split traz {len(self._negativos)}"
            )
        gerador = np.random.default_rng(self._semente_base + self._epoca)
        sorteadas = gerador.choice(len(self._negativos), size=quantidade, replace=False)
        indices = [*self._positivos, *(self._negativos[i] for i in sorted(sorteadas))]
        ordem = gerador.permutation(len(indices))
        return iter([indices[i] for i in ordem])


# ---------------------------------------------------------------------------
# Trilha A — classificação (D-60, D-62). Irmãos de `ConjuntoSegmentacao`; nada
# acima desta linha foi alterado pela Phase 6.
# ---------------------------------------------------------------------------

TAREFAS: tuple[str, ...] = ("binaria", "ternaria", "subtipo")

_MAPAS_DA_TAREFA: dict[str, dict[str, int]] = {
    "ternaria": {"Normal": 0, "Ischemia": 1, "Bleeding": 2},
    # D-60: subtipo é isquemia vs. hemorragia; Normal não entra.
    "subtipo": {"Ischemia": 0, "Bleeding": 1},
}


def rotulos_da_tarefa(
    registros: Sequence[RegistroSplit], tarefa: str
) -> tuple[list[RegistroSplit], list[int], tuple[str, ...]]:
    """Registros, rótulos e nomes de classe de uma tarefa da Trilha A. Pura.

    Os três saem JUNTOS de propósito: a tarefa `subtipo` REMOVE registros
    (D-60), e separar o filtro da rotulagem os deixaria desalinhados por um
    descuido de índice — sem erro, com rótulos trocados.

    - `binaria`: todos; o rótulo é o `rotulo` 0/1 do CSV; classes `(Normal, AVC)`.
    - `ternaria`: todos; `Normal=0, Ischemia=1, Bleeding=2`.
    - `subtipo`: só `Ischemia` e `Bleeding`; `Ischemia=0, Bleeding=1`.
    """
    if tarefa not in TAREFAS:
        raise ValueError(f"tarefa deve ser uma de {list(TAREFAS)}; recebido {tarefa!r}")
    if tarefa == "binaria":
        selecionados = list(registros)
        return selecionados, [int(reg.rotulo) for reg in selecionados], ("Normal", "AVC")
    mapa = _MAPAS_DA_TAREFA[tarefa]
    ignoradas = {CLASSE_NEGATIVA} if tarefa == "subtipo" else set()
    desconhecidas = sorted({reg.classe for reg in registros} - set(mapa) - ignoradas)
    if desconhecidas:
        raise ValueError(f"classes fora do mapa da tarefa {tarefa!r}; recebido {desconhecidas}")
    selecionados = [reg for reg in registros if reg.classe in mapa]
    return selecionados, [mapa[reg.classe] for reg in selecionados], tuple(mapa)


def pesos_de_classe(rotulos_de_treino: Sequence[int], n_classes: int) -> list[float]:
    """Pesos inversos à frequência, normalizados para média 1.

    Recebe SÓ os rótulos de treino: calcular sobre a base inteira vazaria o
    teste congelado para dentro do treino (regra registrada em `perdas.py`).
    Uma classe ausente do treino é erro — o peso seria infinito.
    """
    contagens = np.bincount(
        np.asarray(rotulos_de_treino, dtype=np.int64), minlength=n_classes
    )
    if contagens.shape[0] != n_classes or (contagens == 0).any():
        raise ValueError(
            f"toda classe precisa aparecer no treino; contagens recebidas {contagens.tolist()}"
        )
    inversos = contagens.sum() / (n_classes * contagens.astype(np.float64))
    return (inversos / inversos.mean()).tolist()


class ConjuntoClassificacao(Dataset):
    """`Dataset` da Trilha A: canais normalizados + alvo escalar, sem máscara.

    Ordem do `__getitem__`: `np.load(hu)` → (treino) `aumentar_par` →
    `montar_canais(hu, janelas)` → `normalizar` → tensor. Mesma justificativa
    física de `ConjuntoSegmentacao` para aumentar sobre HU.

    `aumentar_par` exige uma máscara e não é alterado; passamos uma máscara
    nula e a descartamos. A máscara do cache NUNCA é lida.

    A normalização é INJETADA (`normalizar`), não importada de
    `modelo_classificacao`: este módulo não passa a depender de torchvision.
    O conjunto nunca lê o CSV (D-22): recebe registros de `carregar_split`.
    """

    def __init__(
        self,
        registros: Sequence[RegistroSplit],
        rotulos: Sequence[int],
        raiz_cache: Path,
        janelas: ConfiguracaoJanelas,
        *,
        normalizar: Callable[[np.ndarray], np.ndarray],
        augmentacao: ConfiguracaoAugmentacao | None = None,
    ) -> None:
        if not registros:
            raise ValueError("conjunto vazio: nenhum registro de split recebido")
        if len(registros) != len(rotulos):
            raise ValueError(
                f"registros e rótulos desalinhados; recebido {len(registros)} e {len(rotulos)}"
            )
        self._registros = list(registros)
        self._rotulos = [int(r) for r in rotulos]
        self._raiz_cache = Path(raiz_cache)
        self._janelas = janelas
        self._normalizar = normalizar
        self._augmentacao = augmentacao

    def __len__(self) -> int:
        return len(self._registros)

    def _validar_forma(self, arranjo: np.ndarray, caminho: Path) -> None:
        """Falha fechada (D-18), como na irmã de segmentação."""
        if arranjo.ndim != 2 or arranjo.shape[0] != arranjo.shape[1]:
            raise ValueError(
                f"esperado array 2D quadrado em {caminho}; recebido shape {arranjo.shape}"
            )

    def __getitem__(self, indice: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Devolve `(C, H, W) float32` e alvo `int64` escalar."""
        registro = self._registros[indice]
        caminho_hu = resolver_contido(
            self._raiz_cache,
            registro.caminho_hu,
            descricao=f"caminho_hu do registro {registro.id!r}",
        )
        hu = np.load(caminho_hu).astype(np.float32)
        self._validar_forma(hu, caminho_hu)
        if self._augmentacao is not None:
            hu, _ = aumentar_par(
                hu,
                np.zeros(hu.shape, dtype=np.uint8),
                gerador=self._gerador(indice),
                p_flip=self._augmentacao.p_flip,
                p_rotacao=self._augmentacao.p_rotacao,
                graus_max=self._augmentacao.graus_max,
                p_escala=self._augmentacao.p_escala,
                escala_max=self._augmentacao.escala_max,
            )
        canais = self._normalizar(montar_canais(hu, self._janelas))
        return (
            torch.from_numpy(np.ascontiguousarray(canais, dtype=np.float32)),
            torch.tensor(self._rotulos[indice], dtype=torch.int64),
        )

    def _gerador(self, indice: int) -> np.random.Generator:
        """Mesmo RNG derivado do worker de `ConjuntoSegmentacao._gerador`."""
        return np.random.default_rng([torch.initial_seed() % 2**32, indice])
