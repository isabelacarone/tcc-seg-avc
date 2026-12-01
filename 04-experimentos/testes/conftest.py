"""Fixtures compartilhadas da suíte (D-17).

Os testes desta fase são puros: só `tmp_path`, sem GPU e sem a base real. Um
teste que falha por falta de GPU seria um teste ruim — as verificações de
ambiente vivem nas tarefas de verificação do plano, não aqui.
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Raiz do repositorio deduzida deste arquivo (04-experimentos/testes/), nao do
# diretorio de trabalho: pytest pode ser chamado de qualquer pasta.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

# Semente do protocolo (D-15), repetida aqui de proposito: a amostra de teste
# nao pode mudar porque o modulo de sementes mudou.
SEMENTE_AMOSTRA = 42


@pytest.fixture
def base_minima(tmp_path):
    """Mini-base determinística: 3 arquivos em 2 subpastas, bytes fixos.

    O caminho aninhado `Bleeding/OVERLAY/0003.png` é deliberado: é o caso que
    pega bugs de normalização de separador de caminho no Windows. Os digests
    são calculados aqui, não escritos à mão, para que a fixture não possa
    discordar de si mesma.
    """
    arquivos = {
        "Normal/0001.dcm": b"dicom-falso-0001",
        "Normal/0002.png": b"png-falso-0002",
        "Bleeding/OVERLAY/0003.png": b"overlay-falso-0003",
    }
    for relativo, conteudo in arquivos.items():
        destino = tmp_path / relativo
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(conteudo)
    esperado = {
        relativo: hashlib.sha256(conteudo).hexdigest()
        for relativo, conteudo in arquivos.items()
    }
    return tmp_path, esperado


@pytest.fixture
def repositorio_git(tmp_path_factory):
    """Repositorio git temporario com um arquivo commitado e arvore limpa.

    Existe para que os testes de proveniencia NUNCA leiam o repositorio real:
    o estado da arvore de trabalho do projeto varia conforme o trabalho em
    andamento, e um teste de "arvore suja" que o lesse passaria ou falharia por
    motivo sem relacao com o que ele verifica.

    `user.email`/`user.name` sao gravados no escopo local e `commit.gpgsign` e
    desligado: sem isso o commit depende da configuracao global da maquina e o
    teste falharia em outro ambiente.
    """
    raiz = tmp_path_factory.mktemp("repositorio")

    def git(*argumentos):
        return subprocess.run(
            ("git", *argumentos),
            cwd=raiz,
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )

    git("init", "--initial-branch=principal")
    git("config", "user.email", "teste@exemplo.invalid")
    git("config", "user.name", "Teste Automatizado")
    git("config", "commit.gpgsign", "false")
    (raiz / "rastreado.txt").write_text("conteudo inicial\n", encoding="utf-8")
    git("add", "rastreado.txt")
    git("commit", "-m", "chore: commit inicial da fixture")
    return raiz


@pytest.fixture
def raiz_base():
    """Raiz da base real, ou `skip` quando ela não está presente.

    A base é gitignored (D-08): quem clona o repositório não a tem. Se os
    testes que a leem falhassem em vez de pular, a suíte ficaria vermelha por
    um motivo que não é defeito do código, e o sinal de teste se tornaria
    inútil exatamente para quem acabou de clonar.
    """
    raiz = RAIZ_REPOSITORIO / "02-dados" / "dataset" / "Brain_Stroke_CT_Dataset"
    if not raiz.is_dir():
        pytest.skip(f"base real ausente em {raiz} (gitignored, ver D-08)")
    return raiz


@pytest.fixture
def amostra_deterministica(raiz_base):
    """Fábrica de amostras reprodutíveis de DICOM, `n_por_grupo` por grupo.

    Sorteia com um `default_rng(42)` **próprio**, e não com o estado global
    fixado por `fixar_sementes`: a amostra precisa ser a mesma independente de
    quanto do RNG global já foi consumido por outro teste ou por outra ordem
    de coleta. O sorteio é feito sobre a lista ordenada de caminhos, porque a
    ordem de `os.scandir` não é garantida pelo sistema de arquivos.
    """

    def sortear(n_por_grupo: int) -> list[Path]:
        if n_por_grupo < 1:
            raise ValueError(f"n_por_grupo deve ser >= 1, recebido: {n_por_grupo}")
        gerador = np.random.default_rng(SEMENTE_AMOSTRA)
        escolhidos: list[Path] = []
        for grupo in sorted(p.name for p in raiz_base.iterdir() if p.is_dir()):
            pasta_dicom = raiz_base / grupo / "DICOM"
            if not pasta_dicom.is_dir():
                continue
            candidatos = sorted(
                (p for p in pasta_dicom.iterdir() if p.is_file()),
                key=lambda caminho: caminho.name,
            )
            if not candidatos:
                continue
            quantidade = min(n_por_grupo, len(candidatos))
            indices = gerador.choice(len(candidatos), size=quantidade, replace=False)
            escolhidos.extend(candidatos[i] for i in sorted(indices))
        return escolhidos

    return sortear


@pytest.fixture
def par_overlay_png_sintetico(tmp_path):
    """Par PNG/OVERLAY sintético com um retângulo de lesão em posição conhecida.

    Existe para que a derivação de máscara (D-25) e a geometria (D-27) possam
    ser testadas sem a base real e sem depender de anotação humana: aqui a
    resposta certa é conhecida por construção, e qualquer divergência é
    defeito do código, não do dado.

    O fundo é cinza (R=G=B) e o retângulo tem salto de 255 em um único canal,
    para que a regra "qualquer pixel onde OVERLAY difere de PNG" tenha um
    resultado exato e não dependa de tolerância.
    """
    base = np.full((512, 512, 4), 90, dtype=np.uint8)
    base[..., 3] = 255
    linha_inicial, linha_final = 120, 168
    coluna_inicial, coluna_final = 200, 290

    overlay = base.copy()
    overlay[linha_inicial:linha_final, coluna_inicial:coluna_final, 0] = 255

    caminho_png = tmp_path / "0001.png"
    caminho_overlay = tmp_path / "0001_overlay.png"
    Image.fromarray(base, mode="RGBA").save(caminho_png)
    Image.fromarray(overlay, mode="RGBA").save(caminho_overlay)

    retangulo = {
        "linha_inicial": linha_inicial,
        "linha_final": linha_final,
        "coluna_inicial": coluna_inicial,
        "coluna_final": coluna_final,
        "pixels": (linha_final - linha_inicial) * (coluna_final - coluna_inicial),
    }
    return caminho_png, caminho_overlay, retangulo


@pytest.fixture
def indice_sintetico():
    """Índice de imagens com estratos de contagem deliberadamente "feia".

    As contagens (17, 23, 11, 29, 40) foram escolhidas para que 70/15/15 caia
    em fração não trivial em mais de um estrato — é o caso que exercita o
    maior-resto do split (D-21). Contagens múltiplas de 20 passariam mesmo com
    um arredondamento errado, e o teste não valeria nada.
    """
    estratos = (
        ("Normal", 0, 40),
        ("Ischemia", 1, 17),
        ("Ischemia", 2, 23),
        ("Bleeding", 1, 11),
        ("Bleeding", 3, 29),
    )
    registros: list[dict] = []
    identificador = 0
    for grupo, tercil, quantidade in estratos:
        for _ in range(quantidade):
            identificador += 1
            registros.append(
                {
                    "id": f"{identificador:05d}",
                    "grupo": grupo,
                    "area_mm2": 0.0 if tercil == 0 else float(tercil) * 125.0,
                    "spacing_linha": 0.44,
                    "spacing_coluna": 0.44,
                    "linhas": 512,
                    "colunas": 512,
                }
            )
    return registros


# --- Wave 0 da Phase 3: infraestrutura do smoke test (D-46) -------------------

# Lado do par sintetico. 64 e divisivel por 2**5, entao a MESMA U-Net de 5
# niveis do protocolo roda sobre ele sem ramificacao de codigo — e isso que faz
# o smoke test provar a arquitetura real, e nao uma versao reduzida dela.
LADO_SINTETICO = 64

# Moldura de ar em volta do cranio: a borda precisa existir para que um defeito
# de janelamento que ignore HU_MINIMO tenha onde aparecer.
BORDA_AR_SINTETICA = 6

HU_PARENQUIMA_SINTETICO = 30
HU_LESAO_SINTETICA = 200

# Espacamento deliberadamente != 1,0 nas duas direcoes, e diferente entre elas:
# a base tem 114 espacamentos distintos, e "1 px == 1 mm2" e falso por contrato
# (D-27). Fixture com spacing 1,0 deixaria passar codigo que confunde px e mm2.
SPACING_SINTETICO_LINHA = 0.43
SPACING_SINTETICO_COLUNA = 0.47

VERSAO_CACHE_SINTETICO = "v-sintetico"


@dataclass(frozen=True)
class CacheSintetico:
    """Cache materializado falso, no layout EXATO que a CLI de treino espera.

    `raiz_saida` e `versao` sao devolvidos separados de `raiz_cache` de
    proposito: sao eles que viram `--set saida.raiz=...` e
    `--set preprocessamento.versao_cache=...` no smoke test, sem que nenhum
    caminho especial de codigo precise existir so para o teste.
    """

    raiz_saida: Path
    versao: str
    raiz_cache: Path
    caminho_csv: Path
    esperado: dict


@pytest.fixture
def cache_sintetico(tmp_path):
    """Cache de 8 pares 64x64 + `split_interno.csv`, sem a base real e sem GPU.

    Existe por causa da D-46: o smoke test do pipeline treino->inferencia
    precisa ser auto-contido. Sem esta fixture, todo teste da fase dependeria
    do cache real de 5 GiB e da base gitignored, e a suite ficaria vermelha na
    maquina de quem acabou de clonar o repositorio por um motivo que nao e
    defeito do codigo.

    Construcao de cada dado, e o porque:

    - **8 pares, 64x64.** 64 e divisivel por 2**5 (ver `LADO_SINTETICO`).
    - **3 `Bleeding` + 1 `Ischemia` com lesao, 4 `Normal` sem lesao.** A linha
      de `Ischemia` tem `alvo_trilha_b=true`: e exatamente a armadilha da D-35,
      em que filtrar o treino por `alvo_trilha_b` em vez de
      `classe == "Bleeding"` arrastaria as isquemicas para dentro da Trilha B
      em silencio. Sem essa linha, o teste do 03-03 que cobre a D-35 passaria
      vazio.
    - **`hu/<grupo>/<id>.npy` em `int16`**, com moldura em `HU_MINIMO`, miolo de
      parenquima e, nas imagens com lesao, um retangulo de ~200 HU. Os lados do
      retangulo sao "feios" (17x23, 13x19, ...), no espirito de
      `indice_sintetico`: area redonda passaria mesmo com conta errada.
    - **`mascara/<grupo>/<id>.npy` em `uint8`**, 1 exatamente sobre o retangulo.
    - **`split_interno.csv`** com as 19 colunas reais de `RegistroSplit`, na
      mesma ordem, e `split` distribuido entre `treino` e `validacao` com pelo
      menos uma `Bleeding` e uma `Normal` em cada.
    - **Layout** composto por `materializar.raiz_do_cache`, nunca escrito a mao:
      se o layout do cache mudar, a fixture muda junto, em vez de divergir em
      silencio da CLI.
    - **`esperado` e calculado** da geometria dos retangulos, nunca literal — a
      fixture nao pode discordar de si mesma.
    """
    # (id, grupo, classe, rotulo, split, retangulo) — retangulo None = sem lesao.
    # Lados feios de proposito; area redonda nao prova conta nenhuma.
    especificacao = (
        ("90001", "Bleeding", "Bleeding", 1, "treino", (13, 30, 21, 44)),
        ("90002", "Bleeding", "Bleeding", 1, "treino", (9, 22, 33, 52)),
        ("90003", "Bleeding", "Bleeding", 1, "validacao", (25, 44, 11, 28)),
        ("90004", "Ischemia", "Ischemia", 1, "treino", (17, 34, 17, 36)),
        ("90005", "Normal", "Normal", 0, "treino", None),
        ("90006", "Normal", "Normal", 0, "treino", None),
        ("90007", "Normal", "Normal", 0, "validacao", None),
        ("90008", "Normal", "Normal", 0, "validacao", None),
    )

    return _construir_cache_sintetico(tmp_path, especificacao)


def _construir_cache_sintetico(tmp_path, especificacao):
    """Materializa o cache sintetico descrito por `especificacao` (ver `cache_sintetico`)."""
    from preprocessamento.materializar import raiz_do_cache
    from treinamento.dados import RegistroSplit
    from treinamento.imagem import HU_MINIMO

    raiz_saida = tmp_path / "saida"
    raiz_cache = raiz_do_cache(raiz_saida, VERSAO_CACHE_SINTETICO)
    raiz_cache.mkdir(parents=True, exist_ok=True)

    area_do_pixel_mm2 = SPACING_SINTETICO_LINHA * SPACING_SINTETICO_COLUNA
    total_de_pixels = LADO_SINTETICO * LADO_SINTETICO
    pixels_por_id: dict[str, int] = {}
    linhas: list[dict[str, object]] = []

    for identificador, grupo, classe, rotulo, split, retangulo in especificacao:
        hu = np.full((LADO_SINTETICO, LADO_SINTETICO), HU_MINIMO, dtype=np.int16)
        borda = BORDA_AR_SINTETICA
        hu[borda:-borda, borda:-borda] = HU_PARENQUIMA_SINTETICO
        mascara = np.zeros((LADO_SINTETICO, LADO_SINTETICO), dtype=np.uint8)
        if retangulo is not None:
            linha_inicial, linha_final, coluna_inicial, coluna_final = retangulo
            hu[linha_inicial:linha_final, coluna_inicial:coluna_final] = (
                HU_LESAO_SINTETICA
            )
            mascara[linha_inicial:linha_final, coluna_inicial:coluna_final] = 1

        # Area CALCULADA da geometria gravada, nunca literalizada.
        area_px = int(mascara.sum())
        pixels_por_id[identificador] = area_px

        caminho_hu = f"hu/{grupo}/{identificador}.npy"
        caminho_mascara = f"mascara/{grupo}/{identificador}.npy"
        for relativo, arranjo in ((caminho_hu, hu), (caminho_mascara, mascara)):
            destino = raiz_cache / relativo
            destino.parent.mkdir(parents=True, exist_ok=True)
            np.save(destino, arranjo)

        com_lesao = area_px > 0
        tercil = 1 if com_lesao else 0
        linhas.append(
            {
                "id": identificador,
                "grupo": grupo,
                "classe": classe,
                "rotulo": rotulo,
                "caminho_hu": caminho_hu,
                "caminho_mascara": caminho_mascara,
                "split": split,
                "tercil": tercil,
                "estrato": f"{classe}_t{tercil}",
                "area_px": area_px,
                "area_mm2": area_px * area_do_pixel_mm2,
                "fracao_area": area_px / total_de_pixels,
                "linhas_validas": LADO_SINTETICO,
                "colunas_validas": LADO_SINTETICO,
                "spacing_efetivo_linha": SPACING_SINTETICO_LINHA,
                "spacing_efetivo_coluna": SPACING_SINTETICO_COLUNA,
                # D-35: `alvo_trilha_b` e verdadeiro em TODA imagem com lesao
                # anotada, inclusive nas isquemicas. E por isso que ele nao
                # serve de filtro da Trilha B.
                "alvo_trilha_b": "true" if com_lesao else "false",
                "avaliacao_trilha_b": "true" if com_lesao else "false",
                "sha256_pixeldata": hashlib.sha256(hu.tobytes()).hexdigest(),
            }
        )

    caminho_csv = raiz_cache / "split_interno.csv"
    colunas = [campo.name for campo in fields(RegistroSplit)]
    # `newline=""` + `lineterminator="\n"` como em `gerar_splits`: no Windows o
    # padrao gravaria `\r\n`, e o CSV sintetico deixaria de ser comparavel byte
    # a byte com o real.
    with caminho_csv.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)

    esperado = {
        "lado": LADO_SINTETICO,
        "pares": len(especificacao),
        "pixels_por_id": pixels_por_id,
        "pixels_lesao": sum(pixels_por_id.values()),
        "com_lesao": sum(1 for valor in pixels_por_id.values() if valor > 0),
        "sem_lesao": sum(1 for valor in pixels_por_id.values() if valor == 0),
        "area_do_pixel_mm2": area_do_pixel_mm2,
        "ids_por_split": {
            nome: [linha["id"] for linha in linhas if linha["split"] == nome]
            for nome in ("treino", "validacao")
        },
    }
    return CacheSintetico(
        raiz_saida=raiz_saida,
        versao=VERSAO_CACHE_SINTETICO,
        raiz_cache=raiz_cache,
        caminho_csv=caminho_csv,
        esperado=esperado,
    )



@pytest.fixture
def cache_sintetico_classificacao(tmp_path):
    """Cache sintetico da Trilha A: 2 imagens de cada classe em treino e em validacao.

    Mesmo principio da `cache_sintetico` — compoe o mesmo construtor, nunca o
    layout a mao. As tres classes aparecem nos DOIS splits porque a AUC de
    validacao (criterio de parada da Trilha A) nao existe se faltar uma classe,
    e a tarefa de subtipo precisa de Ischemia e Bleeding em cada lado.
    """
    especificacao = (
        ("91001", "Normal", "Normal", 0, "treino", None),
        ("91002", "Normal", "Normal", 0, "treino", None),
        ("91003", "Ischemia", "Ischemia", 1, "treino", (17, 34, 17, 36)),
        ("91004", "Ischemia", "Ischemia", 1, "treino", (11, 26, 29, 47)),
        ("91005", "Bleeding", "Bleeding", 1, "treino", (13, 30, 21, 44)),
        ("91006", "Bleeding", "Bleeding", 1, "treino", (9, 22, 33, 52)),
        ("91007", "Normal", "Normal", 0, "validacao", None),
        ("91008", "Normal", "Normal", 0, "validacao", None),
        ("91009", "Ischemia", "Ischemia", 1, "validacao", (19, 37, 15, 33)),
        ("91010", "Ischemia", "Ischemia", 1, "validacao", (21, 40, 23, 41)),
        ("91011", "Bleeding", "Bleeding", 1, "validacao", (25, 44, 11, 28)),
        ("91012", "Bleeding", "Bleeding", 1, "validacao", (15, 31, 27, 49)),
    )
    return _construir_cache_sintetico(tmp_path, especificacao)


@pytest.fixture
def flags_torch_restaurados():
    """Salva e restaura o estado global de determinismo do torch.

    Mora aqui, e nao no modulo de teste de inferencia, porque a protecao
    precisa estar disponivel para o 03-06 **e** para o smoke do 03-07, que sao
    planos diferentes — e porque `conftest.py` tem um dono unico nesta fase.

    RESTRICAO QUE O CODIGO NAO MOSTRA: chamar `inferencia.principal`
    in-process liga `use_deterministic_algorithms(True)` para a sessao INTEIRA
    do pytest. A D-15 exige que o treino rode SEM determinismo estrito, entao o
    vazamento faria um teste de GPU posterior falhar — ou, pior, passar — por
    um motivo invisivel no proprio teste.
    """
    import torch

    deterministico = torch.are_deterministic_algorithms_enabled()
    cudnn_deterministico = torch.backends.cudnn.deterministic
    cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministico)
        torch.backends.cudnn.deterministic = cudnn_deterministico
        torch.backends.cudnn.benchmark = cudnn_benchmark


def pytest_collection_modifyitems(config, items):
    """Aplica o pulo do marcador `gpu` quando CUDA está ausente (IN-03).

    A descrição do marcador no `pyproject.toml` promete "pulados quando
    `torch.cuda.is_available()` é falso", mas o pulo estava escrito à mão
    dentro de cada teste. O próximo teste marcado `gpu` que esquecesse as duas
    linhas falharia numa máquina sem CUDA, por um motivo que o marcador dizia
    cobrir — e a promessa do marcador é o contrato que quem clona o repositório
    lê primeiro.

    O `import torch` é local de propósito: no nível do módulo ele custaria
    segundos em toda coleta, inclusive na de testes que não tocam o torch.
    """
    import torch

    if torch.cuda.is_available():
        return
    pular = pytest.mark.skip(reason="CUDA ausente (marcador `gpu`)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(pular)


# --- Phase 4: mini-dataset no formato nnU-Net ---------------------------------


@dataclass(frozen=True)
class DatasetNnunetSintetico:
    """Dataset nnU-Net convertido a partir do `cache_sintetico`.

    `registros` sao os RegistroSplit EFETIVAMENTE convertidos, devolvidos
    separados para que um teste possa confrontar o NIfTI gravado com o `.npy`
    de origem sem reparsear nome de arquivo.
    """

    cache: CacheSintetico
    pasta_dataset: Path
    registros: list
    convertidos: int


@pytest.fixture
def dataset_nnunet_sintetico(cache_sintetico, tmp_path):
    """Mini-dataset nnU-Net, sem GPU e sem a base real.

    Mesma regra da `cache_sintetico`: a fixture **compoe** as funcoes reais de
    caminho e de selecao (`caminhos.pasta_dataset`, `conversao.selecionar_casos`,
    `conversao.converter`) em vez de escrever o layout a mao. Uma fixture que
    montasse `imagesTr/` por conta propria poderia discordar do codigo, e o
    teste passaria descrevendo um layout que a CLI nao produz.
    """
    from nnunet_trilha_b import caminhos
    from nnunet_trilha_b.conversao import converter, selecionar_casos
    from treinamento.dados import carregar_split

    pasta_dataset = caminhos.pasta_dataset(tmp_path / "nnunet" / "raw")
    convertidos = converter(
        caminho_csv=cache_sintetico.caminho_csv,
        raiz_cache=cache_sintetico.raiz_cache,
        pasta_dataset=pasta_dataset,
    )
    registros = selecionar_casos(
        carregar_split(cache_sintetico.caminho_csv, "treino"),
        carregar_split(cache_sintetico.caminho_csv, "validacao"),
    )
    return DatasetNnunetSintetico(
        cache=cache_sintetico,
        pasta_dataset=pasta_dataset,
        registros=registros,
        convertidos=convertidos,
    )


# --- Phase 4: modo estrito dos testes de artefato ----------------------------


def pytest_addoption(parser):
    """`--exigir-execucao`: transforma o pulo dos testes de artefato em ERRO.

    Por que a opção existe: os testes que conferem a execução real do nnU-Net
    (plano 04-03) precisam pular numa máquina sem `tcc-runs`, senão a suíte
    ficaria vermelha para quem clona o repositório. Só que um `verify` que não
    distingue "passou" de "não rodou" **não é verificação** — e uma suíte de
    100% de skips fica verde. Com esta flag ligada, na máquina da pesquisadora
    e depois do treino, a ausência do artefato vira falha ruidosa citando a
    variável de ambiente e o caminho procurado.
    """
    parser.addoption(
        "--exigir-execucao",
        action="store_true",
        default=False,
        help=(
            "exige que a execução real do nnU-Net exista: o pulo dos testes de "
            "artefato vira erro (plano 04-03)"
        ),
    )


@pytest.fixture
def exigir_execucao(request) -> bool:
    return bool(request.config.getoption("--exigir-execucao"))


# --- Phase 5: distâncias de superfície (AVAL-03) -----------------------------


@pytest.fixture
def par_mascaras_bordas_assimetricas():
    """Lesão pequena contida numa grande: |S(A)| = 8 e |S(B)| = 40 pixels de borda.

    Grade 15×15, `sampling=(1.0, 1.0)`. A é o quadrado 3×3 em `[3:6, 3:6]`;
    B é o quadrado 11×11 em `[2:13, 2:13]`, que contém A encostado num canto.
    Com bordas de tamanhos diferentes as convenções concorrentes de
    agregação **divergem**, e é só por isso que este par existe: num par de
    bordas do mesmo tamanho (o deslocamento de 1 px, por exemplo) as duas
    convenções coincidem e um teste verde não distingue a convenção de um bug.

    Valores esperados, conferidos executando scipy.ndimage com a borda interna
    de conectividade 1:

    - HD95, percentil 95 do vetor concatenado `d(A→B) ∪ d(B→A)` (convenção
      implementada, medpy/nnU-Net): **9,003518**
    - HD95, máximo dos percentis 95 por sentido (convenção concorrente):
      **9,219544**
    - ASSD, média das duas médias (convenção implementada, medpy):
      **3,417411**
    - ASSD, média agrupada dos 48 valores (convenção concorrente):
      **4,695685** — pesa 40/48 a borda maior, que é a mais distante
    """
    lado = 15
    pequena = np.zeros((lado, lado), dtype=bool)
    pequena[3:6, 3:6] = True
    grande = np.zeros((lado, lado), dtype=bool)
    grande[2:13, 2:13] = True
    esperado = {
        "n_borda_pequena": 8,
        "n_borda_grande": 40,
        "hd95_concatenado": 9.003518,
        "hd95_maximo_por_sentido": 9.219544,
        "assd_media_das_medias": 3.417411,
        "assd_agrupada": 4.695685,
    }
    return pequena, grande, esperado
