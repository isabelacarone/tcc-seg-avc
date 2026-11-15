"""Testes do laço de treino (`treinamento.laco`) — D-13, D-37, D-38, D-40, D-44.

Nenhum teste aqui exige GPU nem a base real: a fixture `cache_sintetico` traz
8 pares 64x64 e o `split_interno.csv` correspondente, e a rede é encolhida por
`modelo.canais_por_nivel` para que uma época custe milissegundos. É o mesmo
caminho de código do treino real — o divisor do lado é derivado da
arquitetura, não fixado em 32.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

from treinamento import laco
from treinamento.configuracao import (
    aplicar_overrides,
    carregar_yaml,
    construir_configuracao,
)
from treinamento.conjunto_dados import AmostradorBalanceado
from treinamento.dados import carregar_split
from treinamento.modelo import construir_modelo
from treinamento.registro import criar_execucao, ler_metricas
from treinamento.sementes import SEMENTE_PROTOCOLO, fixar_sementes

YAML_REFERENCIA = (
    Path(__file__).resolve().parents[1] / "configuracoes" / "unet-base.yaml"
)


@pytest.fixture
def construir_config(cache_sintetico):
    """Configuração de referência encolhida para o cache sintético.

    `canais_por_nivel=(4, 8)` dá divisor 4, que divide os 64 do cache; CPU,
    sem AMP e sem workers, porque o teste roda na máquina de quem clonou.
    """

    def construir(_set=(), **overrides):
        # `_set` recebe as MESMAS strings que a CLI passaria em `--set`, para
        # que os testes das chaves declarativas exercitem o caminho do
        # override, e não só o YAML de referência.
        dados = aplicar_overrides(carregar_yaml(YAML_REFERENCIA), list(_set))
        dados["saida"]["raiz"] = str(cache_sintetico.raiz_saida)
        dados["preprocessamento"]["versao_cache"] = cache_sintetico.versao
        dados["preprocessamento"]["caminho_split_interno"] = str(
            cache_sintetico.caminho_csv
        )
        dados["modelo"]["canais_por_nivel"] = [4, 8]
        dados["treino"].update(
            {
                "epocas": 1,
                "batch_size": 2,
                "n_workers": 0,
                "usar_amp": False,
                "device": "cpu",
                "paciencia_parada": 15,
            }
        )
        dados["treino"]["agendador"]["paciencia"] = 1
        for chave, valor in overrides.items():
            if chave in dados["treino"]:
                dados["treino"][chave] = valor
            else:
                dados[chave] = valor
        return construir_configuracao(dados)

    return construir


@pytest.fixture
def treinar_sintetico(cache_sintetico, construir_config, repositorio_git):
    """Executa um treino completo sobre o cache sintético e devolve o par
    `(resultado, execucao)`."""
    contador = {"n": 0}

    def executar(**overrides):
        contador["n"] += 1
        config = construir_config(**overrides)
        config = construir_configuracao(
            {
                **_como_dicionario(config),
                "nome_experimento": f"teste-{contador['n']}",
            }
        )
        gerador = fixar_sementes(config.semente)
        execucao = criar_execucao(config, repositorio=repositorio_git)
        resultado = laco.treinar(
            config,
            execucao,
            registros_treino=carregar_split(cache_sintetico.caminho_csv, "treino"),
            registros_validacao=carregar_split(
                cache_sintetico.caminho_csv, "validacao"
            ),
            raiz_cache=cache_sintetico.raiz_cache,
            gerador=gerador,
            device=config.treino.device,
        )
        return resultado, execucao

    return executar


def _como_dicionario(config):
    from treinamento.configuracao import configuracao_como_dicionario

    return configuracao_como_dicionario(config)


# --------------------------------------------------------------------------
# Parada antecipada: provável sem rede nenhuma, que é a razão de `deve_parar`
# ser um símbolo separado (D-40).
# --------------------------------------------------------------------------


def test_parada_antecipada_dispara_apos_paciencia():
    paciencia = 3
    # Sobe até o pico na posição 2 e depois só cai.
    historico = [0.10, 0.40, 0.70]
    assert laco.deve_parar(historico, paciencia) is False

    for queda in (0.65, 0.60):
        historico.append(queda)
        assert laco.deve_parar(historico, paciencia) is False

    historico.append(0.55)  # exatamente `paciencia` épocas depois do pico
    assert laco.deve_parar(historico, paciencia) is True


def test_parada_reinicia_a_contagem_quando_ha_novo_melhor():
    historico = [0.10, 0.09, 0.08, 0.50]
    assert laco.deve_parar(historico, 3) is False


def test_parada_dispara_em_plato():
    """WR-01: empate é "sem ganho", então um platô tem de esgotar a paciência.

    A referência é a PRIMEIRA ocorrência do máximo. Tomando a última, cada
    época empatada reiniciaria a contagem e a parada nunca dispararia — um
    treino travado atravessaria as 100 épocas inteiras sem que nada notasse.
    """
    assert laco.deve_parar([0.42] * 50, 15) is True
    # O platô começa a contar da primeira ocorrência, não do início da lista:
    # com o pico no índice 1, passaram-se 2 épocas, não 3.
    assert laco.deve_parar([0.10, 0.42, 0.42, 0.42], 2) is True
    assert laco.deve_parar([0.10, 0.42, 0.42, 0.42], 3) is False


def test_parada_concorda_com_a_escolha_do_checkpoint_no_empate():
    """A época que `deve_parar` chama de melhor é a que guarda o checkpoint.

    A seleção troca o melhor só com `>` estrito, logo fica na primeira do
    empate. Se `deve_parar` olhasse a última, as duas discordariam sobre qual
    época é a melhor lendo exatamente o mesmo histórico.
    """
    historico = [0.10, 0.42, 0.42, 0.42]
    melhor = max(historico)
    escolhida_pelo_checkpoint = next(
        indice for indice, valor in enumerate(historico) if valor == melhor
    )
    assert escolhida_pelo_checkpoint == 1
    # Com paciência 2 a contagem a partir da posição 1 já se esgotou.
    assert laco.deve_parar(historico, 2) is True


def test_avaliar_recusa_contagem_de_positivas_divergente():
    """WR-02: uma positiva de máscara vazia não pode sumir do denominador.

    `avaliar` separa positiva de negativa pela máscara de referência, o que só
    equivale a separar por classe enquanto nenhuma `Bleeding` tiver máscara
    vazia — invariante do split congelado (D-26), não desta função. Se ele
    quebrar, a imagem sai do Dice e a métrica que escolhe o checkpoint infla
    sem erro. Aqui a divergência tem de ser ruidosa.
    """

    class ModeloFalso(torch.nn.Module):
        def forward(self, entradas):
            n, _, altura, largura = entradas.shape
            return torch.zeros(n, 2, altura, largura)

    # Dois alvos: um com lesão, um vazio. A classe diria 2 positivas.
    alvos = torch.zeros(2, 1, 8, 8, dtype=torch.long)
    alvos[0, 0, 2:4, 2:4] = 1
    entradas = torch.zeros(2, 2, 8, 8)
    carregador = [(entradas, alvos.squeeze(1))]

    with pytest.raises(RuntimeError, match="inflaria"):
        laco.avaliar(
            ModeloFalso(),
            carregador,
            laco.PerdaCombinada(),
            device="cpu",
            limiar=0.5,
            n_positivas_esperadas=2,
        )


def test_parada_com_paciencia_invalida_e_erro():
    with pytest.raises(ValueError, match="paciencia"):
        laco.deve_parar([0.1, 0.2], 0)


# --------------------------------------------------------------------------
# Chaves declarativas: um YAML que peça outra coisa acusa a divergência em vez
# de treinar algo diferente do que o artigo declara.
# --------------------------------------------------------------------------


def test_arquitetura_nao_implementada_e_recusada(treinar_sintetico):
    """WR-04: `treinar` instancia `UNet` incondicionalmente.

    Sem esta guarda, `--set modelo.arquitetura=vnet` passava a validação, ia
    para `configuracao_efetiva.yaml` e para dentro do checkpoint, e uma U-Net
    treinava do mesmo jeito — proveniência falsa a custo zero. O override é o
    caminho exercitado de propósito: é por ele que a divergência entra.
    """
    with pytest.raises(ValueError) as erro:
        treinar_sintetico(_set=["modelo.arquitetura=vnet"])
    mensagem = str(erro.value)
    assert "vnet" in mensagem
    assert laco.ARQUITETURA_IMPLEMENTADA in mensagem


@pytest.mark.parametrize(
    "override",
    [
        "treino.grade_limiares.passo=0.05",
        "treino.grade_limiares.inicio=0.1",
        "treino.grade_limiares.fim=0.9",
    ],
)
def test_override_da_grade_de_limiares_e_recusado(treinar_sintetico, override):
    """WR-05: `calibrar_limiar` é chamada sem `grade=`, logo varre sempre
    `GRADE_LIMIARES_PADRAO`.

    O espelho existia, mas só no teste e só sobre o YAML de REFERÊNCIA: a
    configuração efetiva da execução nunca era conferida. Assim,
    `--set treino.grade_limiares.passo=0.05` era aceito, gravado em
    `configuracao_efetiva.yaml` e dentro do checkpoint, e a calibração varria
    outra grade — o descasamento que o teste de espelho dizia impedir.
    """
    with pytest.raises(ValueError) as erro:
        treinar_sintetico(_set=[override])
    assert "grade_limiares" in str(erro.value)


def test_grade_do_yaml_de_referencia_passa_a_guarda():
    """A guarda não pode barrar a própria referência: se barrasse, o treino
    real não rodaria e o espelho estaria quebrado do outro lado."""
    config = construir_configuracao(carregar_yaml(YAML_REFERENCIA))
    laco.exigir_grade_declarada(config.treino.grade_limiares)


def test_arquitetura_do_yaml_de_referencia_e_a_implementada():
    """Espelho do lado do YAML: se a referência mudar, o treino para de rodar
    por esta guarda, e não por uma rede silenciosamente diferente."""
    config = construir_configuracao(carregar_yaml(YAML_REFERENCIA))
    assert config.modelo.arquitetura == laco.ARQUITETURA_IMPLEMENTADA


# --------------------------------------------------------------------------
# D-37: a época do amostrador tem de ser redefinida a cada volta do laço.
# --------------------------------------------------------------------------


def test_laco_chama_definir_epoca_em_toda_epoca(monkeypatch, treinar_sintetico):
    """Esquecer `definir_epoca` congela as negativas sem erro algum (D-37)."""
    epocas_vistas: list[int] = []

    class AmostradorEspiao(AmostradorBalanceado):
        def definir_epoca(self, epoca: int) -> None:
            epocas_vistas.append(int(epoca))
            super().definir_epoca(epoca)

    monkeypatch.setattr(laco, "AmostradorBalanceado", AmostradorEspiao)
    resultado, _ = treinar_sintetico(epocas=3)

    assert resultado.epocas_executadas == 3
    assert len(epocas_vistas) == 3
    assert len(set(epocas_vistas)) == 3


# --------------------------------------------------------------------------
# D-38: o limiar da validação por época vem do YAML, nunca do código.
# --------------------------------------------------------------------------


def test_limiar_de_validacao_vem_do_yaml(treinar_sintetico):
    fonte = (
        Path(laco.__file__).read_text(encoding="utf-8")
    )
    assert "limiar_validacao" in fonte
    assert "0.5" not in fonte, "limiar embutido no código é hiperparâmetro não declarado"

    _, execucao_alto = treinar_sintetico(limiar_validacao=0.99)
    _, execucao_baixo = treinar_sintetico(limiar_validacao=0.01)

    dice_alto = float(ler_metricas(execucao_alto)[0]["dice_validacao"])
    dice_baixo = float(ler_metricas(execucao_baixo)[0]["dice_validacao"])
    assert dice_alto != dice_baixo


# --------------------------------------------------------------------------
# Checkpoints (D-13, T-03-10).
# --------------------------------------------------------------------------


def test_checkpoint_sem_calibracao_tem_limiar_nulo(treinar_sintetico):
    """`ultimo.pth` nunca é recalibrado: é o checkpoint de treino interrompido."""
    resultado, _ = treinar_sintetico()
    ckpt = torch.load(resultado.caminho_ultimo, weights_only=True)
    assert ckpt["limiar"] is None


def test_checkpoint_carrega_com_weights_only_true(treinar_sintetico):
    resultado, _ = treinar_sintetico()
    for caminho in (resultado.caminho_melhor, resultado.caminho_ultimo):
        ckpt = torch.load(caminho, weights_only=True)
        assert set(ckpt) >= {
            "estado_modelo",
            "epoca",
            "melhor_dice_validacao",
            "limiar",
            "configuracao",
            "arquitetura",
            "versao_torch",
            "commit_git",
            "nome_execucao",
        }


def test_ultimo_checkpoint_carrega_o_estado_da_retomada(treinar_sintetico):
    resultado, _ = treinar_sintetico()
    ckpt = torch.load(resultado.caminho_ultimo, weights_only=True)
    assert set(ckpt) >= {
        "estado_otimizador",
        "estado_escalonador",
        "estado_agendador",
        "epocas_sem_ganho",
    }


def test_modelo_reconstruido_so_do_checkpoint(treinar_sintetico):
    resultado, _ = treinar_sintetico()
    ckpt = torch.load(resultado.caminho_melhor, weights_only=True)

    modelo = construir_modelo(ckpt["arquitetura"])
    modelo.load_state_dict(ckpt["estado_modelo"])
    entrada = torch.zeros(1, ckpt["arquitetura"]["canais_entrada"], 64, 64)
    with torch.no_grad():
        saida = modelo(entrada)
    assert saida.shape == (1, ckpt["arquitetura"]["n_classes"], 64, 64)


def test_raiz_saida_fora_do_repositorio(treinar_sintetico, cache_sintetico):
    resultado, execucao = treinar_sintetico()
    raiz = cache_sintetico.raiz_saida.resolve()
    repositorio = Path(__file__).resolve().parents[2]
    for caminho in (resultado.caminho_melhor, resultado.caminho_ultimo):
        assert caminho.is_file()
        assert raiz in caminho.resolve().parents
        assert repositorio not in caminho.resolve().parents
        assert caminho.parent == execucao.diretorio


def test_metricas_da_epoca_trazem_as_colunas_novas(treinar_sintetico):
    _, execucao = treinar_sintetico()
    linha = ler_metricas(execucao)[0]
    for coluna in (
        "perda_treino",
        "perda_validacao",
        "dice_validacao",
        "taxa_fp_validacao",
        "perda_ce_treino",
        "perda_dice_treino",
    ):
        assert linha[coluna] != ""


def test_diagnosticas_da_epoca_vao_para_o_jsonl(treinar_sintetico):
    """D-48: positivas e negativas contadas do lote iterado, nunca de constante."""
    _, execucao = treinar_sintetico()
    registros = [
        json.loads(linha)
        for linha in execucao.metricas_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    primeira = registros[0]
    assert primeira["n_positivas_epoca"] == 2  # as duas Bleeding de treino
    assert primeira["n_negativas_epoca"] == 2  # proporcao_negativas = 1.0
    for chave in ("passos_pulados", "segundos", "taxa_aprendizado"):
        assert chave in primeira


def test_perda_nao_finita_interrompe_o_treino(monkeypatch, treinar_sintetico):
    """CR-01: um treino divergido não pode produzir artefato publicável (D-18).

    Sem esta guarda o `nan` entra nos pesos, `softmax(nan)` zera toda predição,
    o Dice vira 0,0 em vez de `nan` e a rodada inteira termina com
    `melhor.pth`, limiar calibrado e máscaras vazias perfeitamente válidas.
    """
    from treinamento.perdas import PerdaCombinada

    class PerdaDivergente(PerdaCombinada):
        def forward(self, logits, alvo, detalhar=False):
            resultado = super().forward(logits, alvo, detalhar=detalhar)
            if detalhar:
                total, termos = resultado
                return total * float("nan"), termos
            return resultado

    monkeypatch.setattr(laco, "PerdaCombinada", PerdaDivergente)
    with pytest.raises(RuntimeError, match="não-finita"):
        treinar_sintetico()


def test_treino_nao_captura_excecao_larga():
    """Falha fechada (D-18): nada de `except Exception` engolindo OOM ou nan."""
    fonte = Path(laco.__file__).read_text(encoding="utf-8")
    assert "except Exception" not in fonte
    assert "except:" not in fonte


def test_laco_nao_importa_avaliacao_nem_servico_remoto():
    """D-14/D-22 lidas nos imports, não no texto: a docstring cita `torch.cuda.amp`
    justamente para registrar que ele está depreciado e não é usado."""
    fonte = Path(laco.__file__).read_text(encoding="utf-8")
    arvore = ast.parse(fonte)
    modulos: list[str] = []
    for no in ast.walk(arvore):
        if isinstance(no, ast.Import):
            modulos.extend(alias.name for alias in no.names)
        elif isinstance(no, ast.ImportFrom) and no.module:
            modulos.append(no.module)
    for proibido in ("avaliacao", "tensorboard", "wandb", "torch.cuda.amp"):
        assert not any(modulo.startswith(proibido) for modulo in modulos)
    assert "from torch.amp import" in fonte


def test_sementes_do_protocolo_sao_as_do_teste():
    assert SEMENTE_PROTOCOLO == 42


# --------------------------------------------------------------------------
# Calibração do limiar (D-43, D-44; T-03-11, T-03-12).
# --------------------------------------------------------------------------


def test_calibracao_usa_apenas_validacao(treinar_sintetico, cache_sintetico):
    """O teste congelado é inalcançável: a validação tem 1 Bleeding e 2 Normal."""
    resultado, _ = treinar_sintetico()
    calibracao = resultado.calibracao

    assert calibracao is not None
    assert calibracao.n_imagens_positivas == 1
    assert calibracao.n_imagens_negativas == 2
    # Nenhum registro de teste é alcançável: `carregar_split` recusa "teste".
    with pytest.raises(ValueError, match="carregar_split"):
        carregar_split(cache_sintetico.caminho_csv, "teste")


def test_json_de_calibracao_traz_a_grade_inteira(treinar_sintetico):
    from treinamento.metricas import GRADE_LIMIARES_PADRAO

    resultado, execucao = treinar_sintetico()
    caminho = execucao.diretorio / laco.ARQUIVO_CALIBRACAO
    conteudo = json.loads(caminho.read_text(encoding="utf-8"))

    assert len(conteudo["grade"]) == len(GRADE_LIMIARES_PADRAO) == 91
    for serie in ("dice_medio", "dice_agregado", "taxa_fp_negativas"):
        assert len(conteudo[serie]) == 91
    assert conteudo["limiar"] in conteudo["grade"]
    # `\n` explícito: no Windows o padrão gravaria `\r\n` e o artefato ficaria
    # sujo para diff. Lido em bytes, porque `Path.read_text` do 3.12 não aceita
    # `newline=` e a leitura em texto traduziria a quebra de linha.
    assert b"\r" not in caminho.read_bytes()


def _calibracao_com(dice_medio):
    """`ResultadoCalibracao` montado à mão, para provar o critério sem treinar."""
    from treinamento.metricas import (
        CRITERIO_CALIBRACAO,
        GRADE_LIMIARES_PADRAO,
        REGRA_DESEMPATE,
        ResultadoCalibracao,
    )

    grade = GRADE_LIMIARES_PADRAO[: len(dice_medio)]
    return ResultadoCalibracao(
        limiar=grade[-1],
        criterio=CRITERIO_CALIBRACAO,
        regra_desempate=REGRA_DESEMPATE,
        n_imagens_positivas=10,
        n_imagens_negativas=10,
        grade=grade,
        dice_medio=tuple(dice_medio),
        dice_agregado=tuple(dice_medio),
        taxa_fp_negativas=(0.0,) * len(dice_medio),
        area_media_predita_px_negativas=(0.0,) * len(dice_medio),
    )


def test_calibracao_com_curva_plana_e_recusada():
    """WR-03: curva constante -> o limiar é só a regra de desempate.

    O caso típico é o modelo que não prediz nada: o Dice fica `0.0` nos 91
    pontos, o desempate pelo maior limiar devolve `0.95` e o resultado fica
    indistinguível de uma calibração legítima — que iria para dentro de
    `melhor.pth` e para o artigo.
    """
    with pytest.raises(RuntimeError) as erro:
        laco.exigir_calibracao_nao_degenerada(_calibracao_com([0.0] * 91))
    # Constante em 0,0 é o caso do modelo que não prediz nada, e a mensagem
    # tem de dizer isso: é o diagnóstico que o CR-01 descreve passo a passo.
    assert "degenerada" in str(erro.value)
    assert "não prediz lesão" in str(erro.value)

    # Plana em valor alto também é plana: não há nada a calibrar.
    with pytest.raises(RuntimeError, match="degenerada"):
        laco.exigir_calibracao_nao_degenerada(_calibracao_com([0.7] * 91))


def test_calibracao_com_pico_passa():
    """A guarda não pode barrar uma curva legítima."""
    laco.exigir_calibracao_nao_degenerada(_calibracao_com([0.1, 0.4, 0.7, 0.3]))


def test_limiar_calibrado_vive_dentro_do_melhor_checkpoint(treinar_sintetico):
    """A Phase 5 não depende de dois arquivos casados."""
    resultado, execucao = treinar_sintetico()
    conteudo = json.loads(
        (execucao.diretorio / laco.ARQUIVO_CALIBRACAO).read_text(encoding="utf-8")
    )
    ckpt = torch.load(resultado.caminho_melhor, weights_only=True)

    assert ckpt["limiar"] is not None
    assert ckpt["limiar"] == pytest.approx(conteudo["limiar"])
    assert ckpt["limiar"] == pytest.approx(resultado.calibracao.limiar)


# --------------------------------------------------------------------------
# `execucao.py` treinando de verdade.
# --------------------------------------------------------------------------


def test_split_relativo_resolve_contra_o_repositorio(
    construir_config, monkeypatch, tmp_path
):
    from treinamento import execucao as modulo_execucao

    monkeypatch.chdir(tmp_path)
    config = construir_config()
    absoluto = modulo_execucao.resolver_caminho_split(config)
    assert absoluto == Path(config.preprocessamento.caminho_split_interno)

    relativo = construir_configuracao(
        {
            **_como_dicionario(config),
            "preprocessamento": {
                **_como_dicionario(config)["preprocessamento"],
                "caminho_split_interno": "02-dados/splits/split_interno.csv",
            },
        }
    )
    esperado = (
        modulo_execucao.RAIZ_REPOSITORIO / "02-dados/splits/split_interno.csv"
    )
    assert modulo_execucao.resolver_caminho_split(relativo) == esperado


def test_execucao_treina_ponta_a_ponta(cache_sintetico, tmp_path, capsys):
    import yaml

    from treinamento import execucao as modulo_execucao
    from treinamento.registro import ARTEFATOS_D13

    dados = carregar_yaml(YAML_REFERENCIA)
    dados["nome_experimento"] = "ponta-a-ponta"
    dados["saida"]["raiz"] = str(cache_sintetico.raiz_saida)
    dados["preprocessamento"]["versao_cache"] = cache_sintetico.versao
    dados["preprocessamento"]["caminho_split_interno"] = str(
        cache_sintetico.caminho_csv
    )
    dados["modelo"]["canais_por_nivel"] = [4, 8]
    dados["treino"].update(
        {"batch_size": 2, "n_workers": 0, "usar_amp": False, "device": "cpu"}
    )
    dados["treino"]["agendador"]["paciencia"] = 1
    caminho_yaml = tmp_path / "config.yaml"
    caminho_yaml.write_text(
        yaml.safe_dump(dados, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    assert modulo_execucao.principal(
        ["--config", str(caminho_yaml), "--set", "treino.epocas=1"]
    ) == 0

    diretorios = sorted(cache_sintetico.raiz_saida.glob("ponta-a-ponta-*"))
    assert len(diretorios) == 1
    diretorio = diretorios[0]
    for nome in (
        *ARTEFATOS_D13,
        laco.ARQUIVO_MELHOR,
        laco.ARQUIVO_ULTIMO,
        laco.ARQUIVO_CALIBRACAO,
    ):
        assert (diretorio / nome).is_file(), nome
    assert "não implementado" not in capsys.readouterr().out
