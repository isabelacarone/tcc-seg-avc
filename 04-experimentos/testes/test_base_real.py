"""Testes que leem a base real: decodificação e equivalência de plugins (D-29).

Estes dois testes existem porque o bloqueador da Phase 2 passou despercebido
pela Phase 1 inteira: 15 DICOMs em `JPEG Lossless, Non-Hierarchical,
First-Order Prediction (Process 14 SV1)` levantavam `RuntimeError` em
`pixel_array`, e nada na suíte tocava a base real para perceber.

Nenhum `try/except` largo aqui, por D-18: engolir erro de decodificação é
exatamente o modo de falha que estes testes existem para prevenir.
"""

from __future__ import annotations

import warnings
from collections import defaultdict

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.pixels import get_decoder, pixel_array

from treinamento.imagem import (
    amostrar_ar,
    converter_para_hu,
    ler_bruto,
    moda_do_parenquima,
)
from treinamento.mascaras import derivar_mascara

# Sintaxes de transferencia conhecidas da base, medidas na auditoria de
# 2026-11-11: 6.835 arquivos em J2K Lossless e 15 em P14 SV1.
JPEG_2000_LOSSLESS = "1.2.840.10008.1.2.4.90"
JPEG_LOSSLESS_P14_SV1 = "1.2.840.10008.1.2.4.70"

# Minimo de arquivos da amostra que precisam ser efetivamente comparados entre
# os dois decodificadores. Abaixo disso o teste estaria passando por nao ter
# comparado nada, que e o jeito mais facil de um teste de equivalencia mentir.
FRACAO_MINIMA_COMPARADA = 0.8

# Tolerancias dos ancoras fisicos, medidas em 319 imagens desta base (ar:
# -1025..-957; parenquima: 15..61), com ~25 HU de folga em cada ponta.
AR_HU_MINIMO = -1050.0
AR_HU_MAXIMO = -930.0
PARENQUIMA_HU_MINIMO = 10.0
PARENQUIMA_HU_MAXIMO = 70.0

# Abaixo disto o campo de visao e justo demais para a estatistica do ar valer.
PIXELS_DE_AR_MINIMO = 500

# Minimo de imagens da amostra que precisam ser efetivamente verificadas. Sem
# ele o teste poderia degenerar para uma imagem e seguir verde.
FRACAO_MINIMA_VERIFICADA = 0.5

# Fracao MINIMA da imagem que precisa cair na faixa de parenquima [10, 70] HU
# para que a moda do parenquima seja um ancora aplicavel. Abaixo disso a fatia
# nao tem cerebro suficiente para a moda significar alguma coisa, e a imagem e
# classificada INDETERMINADA -- nao violacao, nao exclusao.
#
# Criterio de APLICABILIDADE, nao tolerancia estatistica. A diferenca importa:
# um teto de "ate X% podem divergir" aceita qualquer divergencia ate o teto,
# inclusive real; este criterio diz em que condicao a medida tem sentido, e
# dentro dessa condicao a exigencia e integral.
#
# Derivado de medicao: numa amostra de 160 imagens desta base (semente 42),
# a menor fracao observada foi 5,68% -- e essa imagem tem moda 33 HU, normal.
# `Normal/DICOM/14113.dcm`, a unica que destoava, tem 3,8%: mediana de tecido
# em 145 HU e p75 em 857 HU, isto e, fatia dominada por OSSO (base de cranio ou
# vertice), com apenas 3,8% de parenquima contra ~20% de uma fatia tipica. O ar
# dela esta em -969 HU, dentro da faixa, entao a CONVERSAO esta certa: o que
# nao se aplica e a medida. Excluir a imagem seria descartar dado valido por
# limitacao da heuristica -- ausencia de medida nao e evidencia de defeito.
FRACAO_MINIMA_PARENQUIMA = 0.05


def _dicoms_da_base(raiz_base):
    """Todos os DICOM da base em ordem determinística de caminho relativo."""
    arquivos = [
        caminho
        for caminho in raiz_base.rglob("*.dcm")
        if caminho.is_file() and not caminho.is_symlink()
    ]
    arquivos.sort(key=lambda caminho: caminho.relative_to(raiz_base).as_posix())
    if not arquivos:
        raise ValueError(f"nenhum DICOM encontrado sob {raiz_base}")
    return arquivos


@pytest.mark.base
def test_toda_sintaxe_de_transferencia_da_base_e_decodificavel(raiz_base):
    """Cada sintaxe presente na base tem decodificador que funciona de fato.

    Varre a base lendo só metadados (barato), agrupa por sintaxe e decoda um
    exemplar de **cada** sintaxe distinta encontrada. É o teste que teria
    pegado o bloqueador de D-29 antes de ele custar uma fase.
    """
    exemplares: dict[str, list] = defaultdict(list)
    for caminho in _dicoms_da_base(raiz_base):
        conjunto = pydicom.dcmread(caminho, stop_before_pixels=True)
        exemplares[str(conjunto.file_meta.TransferSyntaxUID)].append(caminho)

    encontradas = set(exemplares)
    assert JPEG_2000_LOSSLESS in encontradas, (
        f"sintaxe JPEG 2000 Lossless ausente; encontradas: {sorted(encontradas)}"
    )
    assert JPEG_LOSSLESS_P14_SV1 in encontradas, (
        "sintaxe JPEG Lossless P14 SV1 ausente, mas a auditoria contou 15 "
        f"arquivos nela; encontradas: {sorted(encontradas)}"
    )

    for sintaxe, caminhos in sorted(exemplares.items()):
        decodificador = get_decoder(sintaxe)
        assert decodificador.available_plugins, (
            f"sintaxe {sintaxe} ({len(caminhos)} arquivos) sem nenhum plugin "
            "de decodificacao disponivel no ambiente"
        )
        vetor = pixel_array(str(caminhos[0]))
        assert vetor.ndim >= 2 and vetor.size > 0, (
            f"decodificacao de {caminhos[0]} em {sintaxe} devolveu array vazio"
        )

    # Todos os 15 de P14 SV1 decodificam, nao so o primeiro: sao poucos e sao
    # justamente os que falhavam.
    for caminho in exemplares[JPEG_LOSSLESS_P14_SV1]:
        assert pixel_array(str(caminho)).size > 0, f"falha em {caminho}"


@pytest.mark.base
def test_plugins_de_decodificacao_sao_equivalentes(amostra_deterministica):
    """Pillow e pylibjpeg devolvem o mesmo pixel data, bit a bit.

    O cache de pré-processamento dos planos seguintes é materializado uma vez
    e alimenta todo número do artigo. Se os dois decodificadores divergissem,
    o resultado dependeria de qual plugin estava instalado no dia — defeito
    silencioso e irrecuperável depois do congelamento.

    Arquivos cuja sintaxe o Pillow não suporta (os de P14 SV1) são contados e
    seguidos com `continue`, nunca com `pytest.skip`: `skip` dentro do laço
    encerraria o teste inteiro na primeira ocorrência e a comparação pararia
    antes de olhar o resto da amostra.
    """
    amostra = amostra_deterministica(n_por_grupo=25)
    assert len(amostra) >= 100, f"amostra pequena demais: {len(amostra)} arquivos"

    comparados = 0
    sem_suporte_no_pillow: list[str] = []

    with warnings.catch_warnings():
        # UserWarning do pydicom durante decodificacao vira falha: e assim que
        # ele avisa de pixel data suspeito, e aviso ignorado aqui viraria
        # numero errado no artigo.
        warnings.simplefilter("error", UserWarning)
        for caminho in amostra:
            conjunto = pydicom.dcmread(caminho, stop_before_pixels=True)
            sintaxe = str(conjunto.file_meta.TransferSyntaxUID)
            if "pillow" not in get_decoder(sintaxe).available_plugins:
                sem_suporte_no_pillow.append(caminho.name)
                continue
            por_pillow = pixel_array(str(caminho), decoding_plugin="pillow")
            por_pylibjpeg = pixel_array(str(caminho), decoding_plugin="pylibjpeg")
            assert np.array_equal(por_pillow, por_pylibjpeg), (
                f"pillow e pylibjpeg divergem em {caminho} (sintaxe {sintaxe})"
            )
            comparados += 1

    minimo = int(len(amostra) * FRACAO_MINIMA_COMPARADA)
    assert comparados >= minimo, (
        f"so {comparados} de {len(amostra)} arquivos foram comparados "
        f"(minimo {minimo}); sem suporte no pillow: {sem_suporte_no_pillow}"
    )


@pytest.mark.base
def test_ancoras_fisicas_da_conversao_hu(amostra_deterministica):
    """Ar ~ -1000 HU e parenquima ~ 20-45 HU na base real (PREP-01, D-17).

    E a prova de PREP-01 sobre o dado de verdade: a conversao pode estar
    sintaticamente certa e fisicamente errada, e so os ancoras pegam isso.

    Tolerancias (-1050..-930 para a mediana do ar; 10..70 para a moda do
    parenquima) vem de **medicao em 319 imagens desta base** (ar -1025..-957,
    parenquima 15..61), nao de literatura. Sao ~25 HU de margem em cada ponta:
    frouxas o bastante para nao dar falso alarme, apertadas o bastante para
    pegar erro real -- um intercepto perdido desloca >= 1024 HU.

    **Mediana, nunca media**: a mesa do tomografo e o suporte de cabeca caem na
    regiao extracraniana e aparecem com HU ate +350 (p95 do ar chega a +349 em
    alguns arquivos, enquanto a mediana nunca passou de -957).

    Nenhum `pytest.skip` dentro do laco: `skip` encerraria o teste INTEIRO na
    primeira ocorrencia, e bastaria uma fatia de campo de visao justo logo no
    comeco para a prova de PREP-01 virar "pulado" sem ninguem notar. As imagens
    sem ar suficiente ou sem parenquima suficiente sao acumuladas como
    indeterminadas, as demais sao verificadas, e o teste exige um MINIMO de
    imagens efetivamente verificadas -- sem esse minimo ele poderia degenerar
    para uma imagem verificada e continuar verde. A contagem de indeterminadas
    alimenta o veredito `indeterminado` do plano 02-05.

    Ar e parenquima nao sao julgados com o mesmo rigor, de proposito. O AR e o
    ancora direto da conversao e nao admite nenhuma violacao. O PARENQUIMA
    depende do conteudo da fatia, e uma imagem com ar correto e parenquima
    baixo nao refuta a conversao: ela e candidata a `exclusoes.csv` com motivo
    `hu_implausivel` no plano 02-04 (D-26). Por isso ele admite ate 2% de
    divergentes, sempre nomeados na mensagem -- acima disso e padrao, e padrao
    e erro sistematico.
    """
    amostra = amostra_deterministica(n_por_grupo=40)
    assert amostra, "amostra vazia: nenhum DICOM sorteado"

    verificadas = 0
    indeterminadas: list[str] = []
    violacoes: list[str] = []

    for caminho in amostra:
        hu = converter_para_hu(*ler_bruto(caminho))
        ar = amostrar_ar(hu)
        if ar.size < PIXELS_DE_AR_MINIMO:
            indeterminadas.append(f"{caminho.name}: so {ar.size} px de ar")
            continue
        fracao_parenquima = float(np.mean((hu >= PARENQUIMA_HU_MINIMO) & (hu <= PARENQUIMA_HU_MAXIMO)))
        if fracao_parenquima < FRACAO_MINIMA_PARENQUIMA:
            indeterminadas.append(
                f"{caminho.name}: so {fracao_parenquima * 100:.1f}% da imagem na "
                f"faixa de parenquima (minimo {FRACAO_MINIMA_PARENQUIMA * 100:.0f}%) "
                "-- fatia sem cerebro suficiente para o ancora ser aplicavel"
            )
            continue
        try:
            parenquima = moda_do_parenquima(hu)
        except ValueError as erro:
            indeterminadas.append(f"{caminho.name}: {erro}")
            continue

        mediana_ar = float(np.median(ar))
        if not AR_HU_MINIMO <= mediana_ar <= AR_HU_MAXIMO:
            violacoes.append(
                f"{caminho.name}: mediana do ar {mediana_ar:.1f} HU fora de "
                f"[{AR_HU_MINIMO}, {AR_HU_MAXIMO}]"
            )
        if not PARENQUIMA_HU_MINIMO <= parenquima <= PARENQUIMA_HU_MAXIMO:
            violacoes.append(
                f"{caminho.name}: moda do parenquima {parenquima:.1f} HU fora "
                f"de [{PARENQUIMA_HU_MINIMO}, {PARENQUIMA_HU_MAXIMO}] "
                f"(mediana do ar {mediana_ar:.1f} HU, "
                f"{fracao_parenquima * 100:.1f}% de parenquima)"
            )
        verificadas += 1

    # Exigencia INTEGRAL: dentro da condicao de aplicabilidade nao ha cota de
    # divergencia tolerada. Imagem onde o ancora nao se aplica ja saiu como
    # indeterminada acima; o que sobrou tem de passar.
    assert not violacoes, (
        f"{len(violacoes)} violacao(oes) dos ancoras fisicos em {verificadas} "
        f"imagens verificadas ({len(indeterminadas)} indeterminadas):\n"
        + "\n".join(violacoes[:20])
    )
    minimo = int(len(amostra) * FRACAO_MINIMA_VERIFICADA)
    assert verificadas >= minimo, (
        f"so {verificadas} de {len(amostra)} imagens foram efetivamente "
        f"verificadas (minimo {minimo}); indeterminadas: "
        f"{len(indeterminadas)}\n" + "\n".join(indeterminadas[:20])
    )


# A External_Test e o unico grupo com MASKS dos autores: 200 imagens, das
# quais 63 tem anotacao nao vazia. O minimo abaixo existe para que uma mudanca
# na base, ou um bug de travessia, nao transforme este teste em verde vazio
# sobre zero imagens -- que e a forma mais facil de uma prova de equivalencia
# mentir.
PARES_ANOTADOS_MINIMO = 63


def _binarizar_referencia(caminho):
    """MASK dos autores em booleano, com o alfa descartado (mesmo motivo de D-25)."""
    vetor = np.array(Image.open(caminho))
    if vetor.ndim == 3:
        vetor = vetor[..., :3].max(axis=-1)
    return vetor > 0


@pytest.mark.base
def test_dice_referencia_da_mascara_derivada_contra_as_masks(raiz_base):
    """Dice 1,0 contra as MASKS dos autores nas anotadas da External_Test.

    Este e o UNICO teste da fase que valida a derivacao de mascara (D-25)
    contra uma referencia **independente** -- tudo o mais e sintetico e
    confirma apenas que o codigo faz o que o codigo diz. E ele que sustenta
    PREP-04 diante de um revisor: a anotacao da Trilha B inteira e derivada de
    OVERLAY-PNG, e um erro aqui corromperia o alvo de todo o treino sem
    aparecer em metrica nenhuma.

    Exatamente 1,0, nao "aproximadamente": a medicao existente e 1,0 em todas
    as 63 anotadas, entao qualquer desvio e regressao de codigo, nao ruido de
    dado.

    As 137 imagens com MASK vazia tambem sao verificadas, no sentido oposto: a
    derivacao nao pode inventar lesao onde os autores nao anotaram nada.
    """
    pasta = raiz_base / "External_Test"
    mascaras_referencia = sorted(
        caminho
        for caminho in (pasta / "MASKS").iterdir()
        if caminho.is_file() and not caminho.is_symlink()
    )
    assert mascaras_referencia, f"nenhuma MASK encontrada em {pasta / 'MASKS'}"

    anotados = 0
    vazios = 0
    divergencias: list[str] = []

    for caminho_mascara in mascaras_referencia:
        referencia = _binarizar_referencia(caminho_mascara)
        overlay = np.array(Image.open(pasta / "OVERLAY" / caminho_mascara.name))
        png = np.array(Image.open(pasta / "PNG" / caminho_mascara.name))
        derivada = derivar_mascara(overlay, png)

        if not referencia.any():
            vazios += 1
            if derivada.any():
                divergencias.append(
                    f"{caminho_mascara.name}: MASK de referencia vazia, mas a "
                    f"derivacao achou {int(derivada.sum())} px de lesao"
                )
            continue

        anotados += 1
        intersecao = int(np.logical_and(derivada, referencia).sum())
        dice = 2.0 * intersecao / float(derivada.sum() + referencia.sum())
        if dice != 1.0:
            divergencias.append(
                f"{caminho_mascara.name}: Dice {dice:.6f} "
                f"(derivada {int(derivada.sum())} px, "
                f"referencia {int(referencia.sum())} px)"
            )

    assert not divergencias, (
        f"{len(divergencias)} divergencia(s) contra a referencia dos autores "
        f"em {anotados} anotadas e {vazios} vazias:\n"
        + "\n".join(divergencias[:20])
    )
    assert anotados >= PARES_ANOTADOS_MINIMO, (
        f"so {anotados} pares anotados comparados (minimo "
        f"{PARES_ANOTADOS_MINIMO}); a travessia encontrou "
        f"{len(mascaras_referencia)} MASKS, das quais {vazios} vazias"
    )


# ---------------------------------------------------------------------------
# Cache materializado e aferição de HU (plano 02-05)
# ---------------------------------------------------------------------------
#
# Estes testes leem os ARTEFATOS COMMITADOS (`afericao_hu.csv`,
# `candidatas_hu_implausivel.csv`, `exclusoes.csv`) e a base. O índice do cache
# vive fora do repositório (D-12) e por isso é opcional: sua ausência pula o
# teste que o lê, em vez de deixar a suíte vermelha em quem acabou de clonar.

import csv  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

from preprocessamento.materializar import (  # noqa: E402
    NOME_INDICE,
    VEREDITO_INDETERMINADO,
    VEREDITOS_CANDIDATOS,
    imagens_a_materializar,
    raiz_do_cache,
)
from treinamento.configuracao import (  # noqa: E402
    ConfiguracaoPreprocessamento,
    VAR_AMBIENTE_RAIZ_SAIDA,
    resolver_raiz_saida,
)

RAIZ_REPOSITORIO_BASE = Path(__file__).resolve().parents[2]
PREPROCESSAMENTO = RAIZ_REPOSITORIO_BASE / "04-experimentos" / "preprocessamento"
AFERICAO_CSV = PREPROCESSAMENTO / "afericao_hu.csv"
CANDIDATAS_CSV = PREPROCESSAMENTO / "candidatas_hu_implausivel.csv"
EXCLUSOES_CSV = RAIZ_REPOSITORIO_BASE / "02-dados" / "splits" / "exclusoes.csv"
MOTIVO_HU = "hu_implausivel"


def _ler_csv(caminho):
    if not caminho.is_file():
        pytest.skip(f"artefato ausente: {caminho} (gere com materializar.py)")
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _indice_do_cache():
    """Índice do cache materializado, ou `skip` quando ele não foi gerado aqui."""
    if not os.environ.get(VAR_AMBIENTE_RAIZ_SAIDA):
        pytest.skip(f"{VAR_AMBIENTE_RAIZ_SAIDA} não definida (D-12)")
    versao = ConfiguracaoPreprocessamento().versao_cache
    caminho = raiz_do_cache(resolver_raiz_saida(None), versao) / NOME_INDICE
    if not caminho.is_file():
        pytest.skip(f"cache não materializado em {caminho}")
    return _ler_csv(caminho)


@pytest.mark.base
def test_afericao_cobre_todas_as_materializadas(raiz_base):
    """Cobertura, não amostragem (PREP-01).

    O conjunto aferido é DECLARADO: a base menos as exclusões de
    `escopo = total`. O teste exige a igualdade exata dos dois conjuntos —
    "quase todas" é indistinguível de "as fáceis", e é sobre este número que o
    artigo afirma que a conversão está correta na base inteira.
    """
    aferidas = {(linha["grupo"], int(linha["id"])) for linha in _ler_csv(AFERICAO_CSV)}
    esperadas = {
        (caminho.parent.parent.name, int(caminho.stem))
        for caminho in imagens_a_materializar(raiz_base, EXCLUSOES_CSV)
    }
    faltando = esperadas - aferidas
    sobrando = aferidas - esperadas
    assert not faltando and not sobrando, (
        f"{len(faltando)} imagem(ns) materializada(s) sem aferição e "
        f"{len(sobrando)} aferição(ões) sem imagem; faltando: "
        f"{sorted(faltando)[:10]}; sobrando: {sorted(sobrando)[:10]}"
    )


@pytest.mark.base
def test_indeterminado_nao_vira_candidata():
    """Ausência de medida não é evidência de defeito (T-02-10).

    `indeterminado` existe porque as tolerâncias foram medidas em 319 imagens e
    a base tem 6.850, com fatias de vértice e de base de crânio sem referência
    medível. Promovê-las a candidatas mudaria o pool de um split irreversível.
    """
    afericao = _ler_csv(AFERICAO_CSV)
    candidatas = {linha["id"] for linha in _ler_csv(CANDIDATAS_CSV)}
    indeterminadas = {
        linha["id"] for linha in afericao if linha["veredito"] == VEREDITO_INDETERMINADO
    }
    intrusas = indeterminadas & candidatas
    assert not intrusas, f"indeterminadas propostas para exclusão: {sorted(intrusas)[:20]}"

    # A recíproca: toda candidata tem um veredito de violação, nunca outro.
    vereditos = {linha["id"]: linha["veredito"] for linha in afericao}
    for id_candidata in candidatas:
        assert vereditos[id_candidata] in VEREDITOS_CANDIDATOS, (
            f"candidata {id_candidata} com veredito {vereditos[id_candidata]!r}"
        )


@pytest.mark.base
def test_hu_implausivel_so_vem_de_candidata_com_aprovacao():
    """Toda exclusão por HU é rastreável a uma candidata aprovada pela usuária.

    Deliberadamente NÃO se afirma "zero linhas `hu_implausivel`": isso passaria
    agora e quebraria no minuto seguinte ao aprovado do checkpoint, que é
    justamente quando as linhas entram. O que o teste trava é a procedência —
    nenhuma exclusão por HU pode nascer de execução de script.
    """
    aprovadas = {
        linha["id"]
        for linha in _ler_csv(CANDIDATAS_CSV)
        if linha["aprovada"].strip().lower() == "sim"
    }
    excluidas = {
        linha["id"] for linha in _ler_csv(EXCLUSOES_CSV) if linha["motivo"] == MOTIVO_HU
    }
    sem_aprovacao = excluidas - aprovadas
    assert not sem_aprovacao, (
        f"exclusões por HU sem candidata aprovada: {sorted(sem_aprovacao)}. "
        "Nenhuma linha hu_implausivel pode entrar em exclusoes.csv sem decisão "
        "explícita da usuária."
    )


@pytest.mark.base
def test_indice_tem_sha256_pixeldata_por_imagem():
    """O hash de `PixelData` em TODAS as linhas, não só nas duplicadas.

    É o que permite ao plano 02-06 detectar duplicata entre splits por
    conteúdo. `sha256_origem` não serve: cópias com pixels idênticos têm
    cabeçalho DICOM diferente, logo o hash do arquivo difere e a verificação
    passaria sempre, por construção.
    """
    linhas = _indice_do_cache()
    vazios = [linha["id"] for linha in linhas if not linha["sha256_pixeldata"].strip()]
    assert not vazios, f"{len(vazios)} linha(s) sem sha256_pixeldata: {vazios[:20]}"
    assert len({len(linha["sha256_pixeldata"]) for linha in linhas}) == 1
    # Os dois hashes são grandezas diferentes e não podem coincidir em linha
    # nenhuma: se coincidissem, um dos dois estaria sendo calculado errado.
    iguais = [l["id"] for l in linhas if l["sha256_pixeldata"] == l["sha256_origem"]]
    assert not iguais, f"sha256_pixeldata igual ao do arquivo em {iguais[:10]}"


@pytest.mark.base
def test_rotulo_externo_vem_do_labels_csv(raiz_base):
    """O rótulo da `External_Test` é o do `labels.csv`, imagem a imagem.

    A `External_Test` traz rótulo **binário**, sem subtipo: não há como saber
    se uma positiva é isquêmica ou hemorrágica. É propriedade da base e limita
    o que a validação externa pode afirmar no artigo.
    """
    rotulos = {}
    with (raiz_base / "External_Test" / "labels.csv").open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        for linha in csv.DictReader(fh):
            rotulos[int(linha["image_id"])] = int(linha["Stroke"])
    assert set(rotulos.values()) == {0, 1}, (
        f"labels.csv deixou de ser binário: valores {sorted(set(rotulos.values()))}"
    )

    divergentes = [
        linha["id"]
        for linha in _indice_do_cache()
        if linha["grupo"] == "External_Test"
        and int(linha["rotulo"]) != rotulos[int(linha["id"])]
    ]
    assert not divergentes, f"rótulo externo divergente do labels.csv: {divergentes[:20]}"


@pytest.mark.base
def test_validar_splits_na_base_real():
    """Roda o validador do critério 4 do ROADMAP sobre os CSVs REALMENTE gerados.

    A lógica do split já é coberta por fixture em `test_splits.py`. O que este
    teste acrescenta — e é o que importa num artefato congelado — é a
    conferência do arquivo que de fato vai para o repositório: uma fixture
    verde com um CSV real errado seria o pior resultado possível aqui.
    """
    from preprocessamento.validar_splits import validar

    pasta = RAIZ_REPOSITORIO_BASE / "02-dados" / "splits"
    interno = pasta / "split_interno.csv"
    externo = pasta / "split_externo.csv"
    if not (interno.is_file() and externo.is_file()):
        pytest.skip(f"splits ainda não gerados em {pasta}")

    passou, relatorio = validar(interno, externo, pasta / "exclusoes.csv")
    assert passou, "\n".join(relatorio)


@pytest.mark.base
def test_regeneracao_dos_splits_reais_e_byte_identica(tmp_path):
    """Regerar a partição real precisa devolver os mesmos bytes (PREP-05).

    Se a regeneração divergisse, o "congelamento" seria ficção: ninguém
    conseguiria auditar a partição que produziu os números do artigo.
    """
    from preprocessamento.gerar_splits import gerar_splits

    pasta = RAIZ_REPOSITORIO_BASE / "02-dados" / "splits"
    indice = Path(os.environ.get("TCC_RAIZ_SAIDA", "")) / "preproc" / "v1" / "indice_cache.csv"
    if not (indice.is_file() and (pasta / "split_interno.csv").is_file()):
        pytest.skip(f"cache ou splits ausentes ({indice})")

    gerar_splits(
        indice,
        pasta / "exclusoes.csv",
        PREPROCESSAMENTO / "afericao_hu.csv",
        tmp_path,
    )
    for arquivo in ("split_interno.csv", "split_externo.csv", "estratos.json"):
        assert (tmp_path / arquivo).read_bytes() == (pasta / arquivo).read_bytes(), arquivo
