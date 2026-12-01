"""Carga e validação da configuração de experimento (Seção 2.6; D-11, D-12, REPRO-03).

A configuração é um YAML versionado por experimento (um arquivo por
experimento), com override por linha de comando. O arquivo efetivo — após os
overrides — é copiado para o diretório da execução, de modo que cada número do
artigo seja rastreável até a configuração que o produziu (CLAIM 2024, itens 25
e 42).

Regras do protocolo refletidas aqui
-----------------------------------
- O conjunto de **teste é congelado** desde o split e jamais participa de
  treino ou de cálculo de pesos (ver `perdas.py`, linhas 19-22). Desde a D-47
  o schema não tem campo de split algum: o caminho do split interno mora em
  `preprocessamento.caminho_split_interno`, fonte única, e o rótulo
  (`treino`/`validacao`) é argumento de `carregar_split`, não chave de
  configuração. Ver a docstring de `ConfiguracaoDados` para onde foi parar a
  garantia estrutural contra o teste.
- A semente canônica vive em `treinamento.sementes` e é **importada** aqui,
  nunca redefinida.

Falha explícita em vez de default silencioso
--------------------------------------------
- Override de chave inexistente **levanta erro**: um typo em `--set` não pode
  criar um parâmetro novo que o código nunca lê, mudando o experimento sem
  registro.
- A raiz de saída segue a precedência `--set` > YAML > `TCC_RAIZ_SAIDA` >
  **erro**. Nunca um default do tipo `./saidas`, que recriaria exatamente o
  problema que a D-12 existe para evitar.
- A carga usa `yaml.safe_load`, nunca `yaml.load`: um YAML de configuração é
  **dado**, não código, e `yaml.load` instancia objetos Python arbitrários.

Limite conhecido da rejeição de raiz sincronizada
-------------------------------------------------
A recusa de uma raiz cujo caminho resolvido contenha `OneDrive` é uma
**heurística** para a configuração padrão do Windows — ela não detecta uma
pasta sincronizada com nome arbitrário. É cinto de segurança, não prova.

Exemplo de uso
--------------
    from treinamento.configuracao import carregar_configuracao

    config = carregar_configuracao(
        "04-experimentos/configuracoes/unet-base.yaml",
        overrides=["treino.batch_size=2", "treino.usar_amp=false"],
    )
    raiz = resolver_raiz_saida(config.saida.raiz)
"""

from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Sequence, Union, get_args, get_origin, get_type_hints

import yaml

from treinamento.sementes import LIMITE_SEMENTE, SEMENTE_PROTOCOLO

# Nome canônico da variável de ambiente que carrega a raiz de saída (D-12).
# Fixado em 01-ambiente/AMBIENTE.md; não criar nome alternativo.
VAR_AMBIENTE_RAIZ_SAIDA = "TCC_RAIZ_SAIDA"

# Heurística de pasta sincronizada do Windows (ver docstring do módulo).
MARCADOR_PASTA_SINCRONIZADA = "onedrive"

# Sonda de escrita da raiz de saída: `os.access` não serve no Windows.
ARQUIVO_SONDA_ESCRITA = ".tcc-escrita-ok"

# Literais aceitos como booleano em `--set`, em português e em inglês.
_VERDADEIROS = frozenset({"true", "1", "sim", "yes"})
_FALSOS = frozenset({"false", "0", "nao", "não", "no"})
_NULOS = frozenset({"null", "none", "nulo", "~", ""})


@dataclass(frozen=True)
class ConfiguracaoDados:
    """Raiz da base bruta (PREP-05). Sem campo de split algum, por regra (D-47).

    A GARANTIA ESTRUTURAL CONTRA O TESTE MUDOU DE LUGAR — e isto está escrito
    em voz alta de propósito, porque quem conhece a versão anterior deste
    schema procuraria a garantia onde ela não está mais.

    Antes, a garantia era a **ausência da chave** `split_teste` ao lado de
    `split_treino` e `split_validacao`: por configuração, nenhum laço de treino
    conseguia nomear o teste. Essas duas chaves, porém, apontavam para
    `treino.csv` e `validacao.csv`, arquivos que nunca existiram — o split real
    é um arquivo único, `02-dados/splits/split_interno.csv`, com o rótulo numa
    coluna. Mantê-las seria preservar uma segunda fonte de verdade falsa em
    nome de uma garantia simbólica.

    Agora a garantia é a guarda de `carregar_split` (D-22), que recusa o rótulo
    de teste no caminho de treino e é **verificada por teste**. É mais forte,
    não mais fraca: a versão anterior dependia de alguém não acrescentar uma
    chave; esta depende de código executado, com falha observável.

    O lado declarativo da guarda continua aqui e continua testado
    (`test_config_rejeita_chave_de_split_teste`): `--set dados.split_teste=...`
    é erro de chave inexistente.
    """

    raiz_dataset: str

    def __post_init__(self) -> None:
        if not str(self.raiz_dataset).strip():
            raise ValueError(
                "dados.raiz_dataset deve ser um caminho não vazio; "
                f"recebido {self.raiz_dataset!r}"
            )


@dataclass(frozen=True)
class Janela:
    """Janela de visualização em unidades Hounsfield (Seção 2.4)."""

    centro: int
    largura: int

    def __post_init__(self) -> None:
        if self.largura <= 0:
            raise ValueError(f"janela.largura deve ser > 0; recebido {self.largura}")


@dataclass(frozen=True)
class ConfiguracaoJanelas:
    parenquima: Janela
    ampla: Janela
    # `None` = 2 canais (Trilha B, D-28); preenchida = 3 canais (Trilha A,
    # D-62). Sem default de valor: a terceira janela é escolha de protocolo
    # (D-63/D-65A), e um valor aqui seria hiperparâmetro escondido no código.
    terceira: Janela | None = None


@dataclass(frozen=True)
class ConfiguracaoModelo:
    """Arquitetura da U-Net de referência (D-32).

    `canais_entrada` vale 2 no YAML do protocolo — uma janela por canal
    (parênquima e ampla, D-28) —, mas o construtor valida apenas `> 0`: travar
    o valor em 2 aqui impediria o estudo de sensibilidade com uma janela só,
    que é experimento legítimo. O espelho com o protocolo é responsabilidade do
    teste (`test_config_modelo_canais_entrada_igual_2`), não do construtor.

    `canais_por_nivel` é DECLARATIVA, no molde das três chaves declarativas de
    `preprocessamento`: a fonte de verdade operacional será
    `modelo.CANAIS_POR_NIVEL`, e ela aparece no YAML para ficar citável
    (CLAIM 2024, item 25). O teste de espelho nasce com o módulo, no 03-04.
    """

    arquitetura: str
    canais_entrada: int
    n_classes: int
    # Default presente pelo mesmo motivo dos blocos novos de `treino`: as
    # configurações montadas por dicionário nos testes existentes não podem
    # deixar de ser válidas porque o schema cresceu.
    canais_por_nivel: tuple[int, ...] = (32, 64, 128, 256, 512)

    def __post_init__(self) -> None:
        # O YAML entrega lista; a configuração é imutável por contrato.
        object.__setattr__(self, "canais_por_nivel", tuple(self.canais_por_nivel))
        if not self.canais_por_nivel:
            raise ValueError(
                "modelo.canais_por_nivel deve ter ao menos um nível; "
                f"recebido {self.canais_por_nivel!r}"
            )
        if any(canais <= 0 for canais in self.canais_por_nivel):
            raise ValueError(
                "modelo.canais_por_nivel só aceita valores > 0; "
                f"recebido {self.canais_por_nivel!r}"
            )
        if self.canais_entrada <= 0:
            raise ValueError(
                f"modelo.canais_entrada deve ser > 0; recebido {self.canais_entrada}"
            )
        if self.n_classes < 2:
            raise ValueError(f"modelo.n_classes deve ser >= 2; recebido {self.n_classes}")


@dataclass(frozen=True)
class ConfiguracaoAugmentacao:
    """Augmentação de treino (D-39): uma probabilidade POR transformação.

    A D-39 pede que "cada transformação e sua probabilidade" constem do YAML, e
    por isso rotação e escala têm probabilidades separadas em vez de uma
    `p_afim` única — um número só esconderia duas transformações.

    Isto NÃO autoriza duas interpolações encadeadas. Rotação e escala continuam
    compostas numa ÚNICA matriz afim, com UMA única interpolação (D-27): o que
    é sorteado independentemente é cada componente, e a não sorteada entra na
    matriz como 0° ou fator 1,0. Reamostrar duas vezes degradaria a imagem e
    mudaria a geometria de que HD95 e ASSD dependem.
    """

    p_flip: float = 0.5
    p_rotacao: float = 0.5
    graus_max: float = 10.0
    p_escala: float = 0.5
    escala_max: float = 0.1

    def __post_init__(self) -> None:
        for nome in ("p_flip", "p_rotacao", "p_escala"):
            valor = float(getattr(self, nome))
            if not 0.0 <= valor <= 1.0:
                raise ValueError(
                    f"treino.augmentacao.{nome} deve estar em [0, 1]; recebido {valor}"
                )
        for nome in ("graus_max", "escala_max"):
            valor = float(getattr(self, nome))
            if valor < 0.0:
                raise ValueError(
                    f"treino.augmentacao.{nome} deve ser >= 0; recebido {valor}"
                )


@dataclass(frozen=True)
class ConfiguracaoAgendador:
    """Agendador da taxa de aprendizado.

    Não vem de decisão registrada: é discrição de implementação, declarada aqui
    porque um agendador escondido no código seria hiperparâmetro não declarado
    (CLAIM 2024, item 25). A relação `paciencia < treino.paciencia_parada` é
    validada em `ConfiguracaoTreino`, onde os dois valores são visíveis.
    """

    tipo: str = "reduce_lr_on_plateau"
    fator: float = 0.5
    paciencia: int = 7

    def __post_init__(self) -> None:
        if not str(self.tipo).strip():
            raise ValueError(
                f"treino.agendador.tipo deve ser não vazio; recebido {self.tipo!r}"
            )
        if not 0.0 < float(self.fator) < 1.0:
            raise ValueError(
                "treino.agendador.fator deve estar em (0, 1); "
                f"recebido {float(self.fator)}"
            )
        if self.paciencia <= 0:
            raise ValueError(
                f"treino.agendador.paciencia deve ser > 0; recebido {self.paciencia}"
            )


@dataclass(frozen=True)
class ConfiguracaoGradeLimiares:
    """Grade de limiares da calibração de inferência (D-44).

    DECLARATIVA: a fonte de verdade operacional será
    `metricas.GRADE_LIMIARES_PADRAO`, e o teste de espelho nasce com o módulo,
    no plano 03-04. Nada a ver com `treino.limiar_validacao`, que binariza a
    validação de cada época.
    """

    inicio: float = 0.05
    fim: float = 0.95
    passo: float = 0.01

    def __post_init__(self) -> None:
        for nome in ("inicio", "fim"):
            valor = float(getattr(self, nome))
            if not 0.0 < valor < 1.0:
                raise ValueError(
                    f"treino.grade_limiares.{nome} deve estar em (0, 1); "
                    f"recebido {valor}"
                )
        if float(self.inicio) >= float(self.fim):
            raise ValueError(
                "treino.grade_limiares.inicio deve ser < fim; recebido "
                f"inicio={float(self.inicio)} e fim={float(self.fim)}"
            )
        largura = float(self.fim) - float(self.inicio)
        if not 0.0 < float(self.passo) <= largura:
            raise ValueError(
                "treino.grade_limiares.passo deve estar em (0, fim - inicio]; "
                f"recebido {float(self.passo)}"
            )


@dataclass(frozen=True)
class ConfiguracaoTreino:
    """Hiperparâmetros exigidos literalmente pelo item 25 do CLAIM 2024."""

    epocas: int
    batch_size: int
    taxa_aprendizado: float
    otimizador: str
    usar_amp: bool = True
    n_workers: int = 4
    paciencia_parada: int = 15
    peso_hemorragia: float | None = None
    # Todos os campos abaixo nascem COM default, pelo mesmo motivo já escrito
    # para `ConfiguracaoExperimento.preprocessamento`: as configurações
    # montadas por dicionário nos testes existentes não podem deixar de ser
    # válidas porque o schema cresceu.
    device: str = "cuda"
    proporcao_negativas: float = 1.0
    limiar_validacao: float = 0.5
    augmentacao: ConfiguracaoAugmentacao = ConfiguracaoAugmentacao()
    agendador: ConfiguracaoAgendador = ConfiguracaoAgendador()
    grade_limiares: ConfiguracaoGradeLimiares = ConfiguracaoGradeLimiares()

    def __post_init__(self) -> None:
        if self.epocas <= 0:
            raise ValueError(f"treino.epocas deve ser > 0; recebido {self.epocas}")
        if self.batch_size <= 0:
            raise ValueError(f"treino.batch_size deve ser > 0; recebido {self.batch_size}")
        if not 0.0 < self.taxa_aprendizado < 1.0:
            raise ValueError(
                "treino.taxa_aprendizado deve estar em (0, 1); "
                f"recebido {self.taxa_aprendizado}"
            )
        if self.n_workers < 0:
            raise ValueError(f"treino.n_workers deve ser >= 0; recebido {self.n_workers}")
        if self.paciencia_parada <= 0:
            raise ValueError(
                f"treino.paciencia_parada deve ser > 0; recebido {self.paciencia_parada}"
            )
        if not str(self.device).strip():
            raise ValueError(
                f"treino.device deve ser não vazio; recebido {self.device!r}"
            )
        if float(self.proporcao_negativas) <= 0.0:
            raise ValueError(
                "treino.proporcao_negativas deve ser > 0; "
                f"recebido {float(self.proporcao_negativas)}"
            )
        if not 0.0 < float(self.limiar_validacao) < 1.0:
            raise ValueError(
                "treino.limiar_validacao deve estar em (0, 1); "
                f"recebido {float(self.limiar_validacao)}"
            )
        # A relação é validada aqui, e não em `ConfiguracaoAgendador`, porque é
        # o único ponto em que os dois valores são visíveis ao mesmo tempo. Um
        # agendador tão paciente quanto a parada antecipada nunca chega a agir.
        if self.agendador.paciencia >= self.paciencia_parada:
            raise ValueError(
                "treino.agendador.paciencia deve ser < treino.paciencia_parada; "
                f"recebido paciencia={self.agendador.paciencia} e "
                f"paciencia_parada={self.paciencia_parada}"
            )


@dataclass(frozen=True)
class ConfiguracaoPreprocessamento:
    """Parâmetros do pré-processamento (PREP-01..PREP-04; D-25, D-27).

    Duas naturezas de chave convivem aqui, e a diferença é deliberada:

    - **Ajustáveis**: `versao_cache`, `lado_alvo`, `caminho_exclusoes` e
      `caminho_split_interno`. São lidos daqui pelo código que os consome.
    - **Declarativas (espelho validado)**: `limiar_diferenca`, `hu_minimo` e
      `hu_maximo`. A fonte de verdade operacional continua sendo a constante
      de módulo (`mascaras.LIMIAR_DIFERENCA`, `imagem.HU_MINIMO/HU_MAXIMO`),
      porque são invariantes do protocolo, não ajustes — as funções que as
      usam não as recebem por parâmetro. Elas aparecem no YAML para ficarem
      **citáveis** no artigo (CLAIM 2024, item 25), e
      `test_config_espelha_as_constantes_do_modulo` exige igualdade entre os
      dois lados. Mudar um lado só faz a suíte acusar, em vez de criar uma
      segunda fonte de verdade que diverge em silêncio.

      O espelho também vale para a configuração EFETIVA (WR-05 estendido):
      `__post_init__` recusa qualquer valor diferente da constante. Sem isso,
      um `--set` dentro da faixa válida era aceito, gravado na proveniência e
      não mudava nada — o artigo citaria um valor que não foi usado.
    """

    versao_cache: str = "v1"
    lado_alvo: int = 512
    limiar_diferenca: int = 32
    hu_minimo: int = -1024
    hu_maximo: int = 3071
    caminho_exclusoes: str = "02-dados/splits/exclusoes.csv"
    caminho_split_interno: str = "02-dados/splits/split_interno.csv"

    def __post_init__(self) -> None:
        if not str(self.versao_cache).strip():
            raise ValueError(
                "preprocessamento.versao_cache deve ser não vazia; "
                f"recebido {self.versao_cache!r}"
            )
        # O valor compõe `<raiz_saida>/preproc/<versao>/`: separador ou `..`
        # escreveria fora da raiz resolvida por `resolver_raiz_saida` (T-02-18).
        if any(parte in str(self.versao_cache) for parte in ("/", "\\", "..")):
            raise ValueError(
                "preprocessamento.versao_cache não pode conter separador de caminho "
                f"nem '..'; recebido {self.versao_cache!r}"
            )
        if self.lado_alvo <= 0:
            raise ValueError(
                f"preprocessamento.lado_alvo deve ser > 0; recebido {self.lado_alvo}"
            )
        # [1, 63] é exatamente a faixa medida como equivalente em 563 pares
        # (ver mascaras.LIMIAR_DIFERENCA). Fora dela a máscara muda, e isso
        # tem de ser decisão explícita, não um override distraído.
        if not 1 <= self.limiar_diferenca <= 63:
            raise ValueError(
                "preprocessamento.limiar_diferenca deve estar em [1, 63]; "
                f"recebido {self.limiar_diferenca}"
            )
        if self.hu_minimo >= self.hu_maximo:
            raise ValueError(
                "preprocessamento.hu_minimo deve ser < hu_maximo; recebido "
                f"hu_minimo={self.hu_minimo} e hu_maximo={self.hu_maximo}"
            )
        # Import local: `treinamento.imagem` importa este módulo (ciclo).
        from treinamento.imagem import HU_MAXIMO, HU_MINIMO
        from treinamento.mascaras import LIMIAR_DIFERENCA

        operacionais = {
            "limiar_diferenca": LIMIAR_DIFERENCA,
            "hu_minimo": HU_MINIMO,
            "hu_maximo": HU_MAXIMO,
        }
        for nome, operacional in operacionais.items():
            recebido = getattr(self, nome)
            if recebido != operacional:
                raise ValueError(
                    f"preprocessamento.{nome} é declarativa: o pré-processamento usa "
                    f"a constante de módulo, que vale {operacional}. Recebido "
                    f"{recebido}. Um override aqui não mudaria o cache, só a "
                    "proveniência — o artigo citaria um valor que não foi usado."
                )
        for nome in ("caminho_exclusoes", "caminho_split_interno"):
            valor = getattr(self, nome)
            if not str(valor).strip():
                raise ValueError(
                    f"preprocessamento.{nome} deve ser um caminho não vazio; "
                    f"recebido {valor!r}"
                )


@dataclass(frozen=True)
class ConfiguracaoSaida:
    """Raiz de saída declarada no YAML; `None` delega a `TCC_RAIZ_SAIDA` (D-12)."""

    raiz: str | None = None


TAREFAS_CLASSIFICACAO: tuple[str, ...] = ("binaria", "ternaria", "subtipo")
# Número de classes que cada tarefa da Trilha A define (D-60): a de subtipo é
# isquemia vs. hemorragia, sem Normal, e por isso tem 2 classes, não 3.
N_CLASSES_POR_TAREFA: dict[str, int] = {"binaria": 2, "ternaria": 3, "subtipo": 2}


@dataclass(frozen=True)
class ConfiguracaoDescongelamento:
    """Um degrau do cronograma de descongelamento progressivo (D-64).

    `epoca` conta a partir de 0 e é a época em que `grupos` passam a treinar;
    o cronograma é CUMULATIVO — um grupo liberado nunca volta a congelar.
    """

    epoca: int
    grupos: list[str]

    def __post_init__(self) -> None:
        if self.epoca < 0:
            raise ValueError(
                f"classificacao.descongelamento.epoca deve ser >= 0; recebido {self.epoca}"
            )
        if not self.grupos:
            raise ValueError(
                "classificacao.descongelamento.grupos deve ter ao menos um grupo; "
                f"recebido {self.grupos!r}"
            )


@dataclass(frozen=True)
class ConfiguracaoClassificacao:
    """Bloco da Trilha A (D-60 a D-65A). Ausente na Trilha B.

    `normalizacao_media`/`normalizacao_desvio` são DECLARATIVAS, no molde das
    chaves de `preprocessamento`: a fonte de verdade operacional é
    `modelo_classificacao.MEDIA_IMAGENET`/`DESVIO_IMAGENET`, e um teste de
    espelho exige igualdade.

    `grade_limiares` só tem significado nas tarefas de DUAS classes (binária,
    subtipo), cuja decisão é um limiar sobre a probabilidade da positiva. Na
    ternária a decisão é `argmax`; declarar uma grade ali seria um número sem
    semântica viajando até o artigo, e por isso é erro.

    `pesos_classe`: `"inversa"` (inversa da frequência, calculada só sobre o
    treino), lista explícita de `n_classes` pesos, ou `None` (sem ponderação,
    declarada e não esquecida).
    """

    tarefa: str
    pesos: str | None
    n_classes: int
    congelar_bn: bool
    descongelamento: list[ConfiguracaoDescongelamento]
    taxas_por_grupo: dict[str, float]
    pesos_classe: str | list[float] | None = None
    grade_limiares: ConfiguracaoGradeLimiares | None = None
    normalizacao_media: tuple[float, ...] = (0.485, 0.456, 0.406)
    normalizacao_desvio: tuple[float, ...] = (0.229, 0.224, 0.225)

    def __post_init__(self) -> None:
        object.__setattr__(self, "normalizacao_media", tuple(self.normalizacao_media))
        object.__setattr__(self, "normalizacao_desvio", tuple(self.normalizacao_desvio))
        if self.tarefa not in TAREFAS_CLASSIFICACAO:
            raise ValueError(
                f"classificacao.tarefa deve ser uma de {list(TAREFAS_CLASSIFICACAO)}; "
                f"recebido {self.tarefa!r}"
            )
        esperado = N_CLASSES_POR_TAREFA[self.tarefa]
        if self.n_classes != esperado:
            raise ValueError(
                f"classificacao.n_classes da tarefa {self.tarefa!r} deve ser {esperado}; "
                f"recebido {self.n_classes}"
            )
        if self.tarefa == "ternaria" and self.grade_limiares is not None:
            raise ValueError(
                "classificacao.grade_limiares não se aplica à tarefa 'ternaria' "
                "(decisão por argmax, sem limiar); recebido "
                f"{self.grade_limiares!r}"
            )
        if self.tarefa != "ternaria" and self.grade_limiares is None:
            raise ValueError(
                f"classificacao.grade_limiares é obrigatória na tarefa {self.tarefa!r}: "
                "o limiar de decisão é calibrado na validação, nunca 0,5 implícito; "
                "recebido None"
            )
        if isinstance(self.pesos_classe, str):
            if self.pesos_classe != "inversa":
                raise ValueError(
                    "classificacao.pesos_classe deve ser 'inversa', lista ou null; "
                    f"recebido {self.pesos_classe!r}"
                )
        elif self.pesos_classe is not None:
            pesos = [float(p) for p in self.pesos_classe]
            if len(pesos) != self.n_classes or any(p <= 0 for p in pesos):
                raise ValueError(
                    f"classificacao.pesos_classe deve ter {self.n_classes} pesos > 0; "
                    f"recebido {self.pesos_classe!r}"
                )
        if not self.descongelamento:
            raise ValueError(
                "classificacao.descongelamento deve ter ao menos um degrau; recebido []"
            )
        epocas = [degrau.epoca for degrau in self.descongelamento]
        if epocas[0] != 0 or epocas != sorted(set(epocas)):
            raise ValueError(
                "classificacao.descongelamento deve começar na época 0 e ter épocas "
                f"estritamente crescentes; recebido {epocas}"
            )
        for grupo, taxa in self.taxas_por_grupo.items():
            if not 0.0 < float(taxa) < 1.0:
                raise ValueError(
                    f"classificacao.taxas_por_grupo.{grupo} deve estar em (0, 1); "
                    f"recebido {taxa}"
                )
        for nome in ("normalizacao_media", "normalizacao_desvio"):
            if len(getattr(self, nome)) != 3:
                raise ValueError(
                    f"classificacao.{nome} deve ter 3 valores; recebido {getattr(self, nome)!r}"
                )


@dataclass(frozen=True)
class ConfiguracaoExperimento:
    nome_experimento: str
    semente: int
    dados: ConfiguracaoDados
    janela: ConfiguracaoJanelas
    modelo: ConfiguracaoModelo
    treino: ConfiguracaoTreino
    saida: ConfiguracaoSaida = ConfiguracaoSaida()
    # Default presente de propósito: as configurações montadas por dicionário
    # nos testes e nos scripts da Phase 1 não precisam declarar o bloco novo
    # para continuarem válidas.
    preprocessamento: ConfiguracaoPreprocessamento = ConfiguracaoPreprocessamento()
    # Trilha A (D-60): `None` na Trilha B, que continua válida sem declarar nada.
    classificacao: ConfiguracaoClassificacao | None = None

    def __post_init__(self) -> None:
        if (
            self.classificacao is not None
            and self.classificacao.n_classes != self.modelo.n_classes
        ):
            raise ValueError(
                "classificacao.n_classes deve ser igual a modelo.n_classes; recebido "
                f"{self.classificacao.n_classes} e {self.modelo.n_classes}"
            )
        if not str(self.nome_experimento).strip():
            raise ValueError(
                f"nome_experimento deve ser não vazio; recebido {self.nome_experimento!r}"
            )
        # Mesma faixa de `fixar_sementes`: a configuração não pode aceitar uma
        # semente que o módulo de sementes recusaria depois (WR-02).
        if not 0 <= self.semente < LIMITE_SEMENTE:
            raise ValueError(
                f"semente deve estar em [0, {LIMITE_SEMENTE}); recebido {self.semente}"
            )


def _tipo_do_campo(classe: type, partes: Sequence[str], expressao: str) -> Any:
    """Tipo declarado do campo alcançado pelo caminho pontuado.

    Percorre as dataclasses aninhadas, de modo que `--set` seja convertido para
    o tipo do campo e não para `str`. Uma parte que não corresponda a um campo
    declarado levanta erro: é o que impede um typo de criar parâmetro novo.
    """
    atual: Any = classe
    for indice, parte in enumerate(partes):
        if not (isinstance(atual, type) and is_dataclass(atual)):
            raise ValueError(
                f"override {expressao!r}: {'.'.join(partes[:indice])!r} não tem subchaves"
            )
        declarados = get_type_hints(atual)
        nomes = {campo.name for campo in fields(atual)}
        if parte not in nomes:
            raise ValueError(
                f"override {expressao!r}: chave {parte!r} não existe na configuração; "
                f"chaves válidas neste nível: {sorted(nomes)}"
            )
        atual = declarados[parte]
        # Bloco opcional (ex.: `classificacao`): o override atravessa o
        # `Optional` para chegar às subchaves, como `_construir` faz na carga.
        if get_origin(atual) in (Union, UnionType) and indice < len(partes) - 1:
            alternativas = [arg for arg in get_args(atual) if arg is not type(None)]
            if len(alternativas) == 1:
                atual = alternativas[0]
    return atual


def _converter_valor(bruto: str, tipo: Any, expressao: str) -> Any:
    """Converte o texto de `--set` para o tipo declarado no campo."""
    if get_origin(tipo) in (Union, UnionType):
        alternativas = [arg for arg in get_args(tipo) if arg is not type(None)]
        if bruto.strip().lower() in _NULOS:
            return None
        tipo = alternativas[0]

    if isinstance(tipo, type) and is_dataclass(tipo):
        raise ValueError(
            f"override {expressao!r}: {tipo.__name__} é um bloco de configuração; "
            "informe a subchave concreta, por exemplo treino.batch_size=4"
        )

    if tipo is bool:
        texto = bruto.strip().lower()
        if texto in _VERDADEIROS:
            return True
        if texto in _FALSOS:
            return False
        raise ValueError(f"override {expressao!r} deve ser booleano; recebido {bruto!r}")

    try:
        if tipo is int:
            return int(bruto)
        if tipo is float:
            return float(bruto)
    except ValueError as erro:
        raise ValueError(
            f"override {expressao!r} deve ser {tipo.__name__}; recebido {bruto!r}"
        ) from erro

    return bruto


def carregar_yaml(caminho: str | Path) -> dict[str, Any]:
    """Lê o YAML com `safe_load` e devolve o dicionário cru, sem validar."""
    caminho = Path(caminho)
    if not caminho.is_file():
        raise ValueError(f"configuração não é um arquivo legível; recebido {caminho}")
    with caminho.open("r", encoding="utf-8") as fh:
        dados = yaml.safe_load(fh)
    if not isinstance(dados, dict):
        raise ValueError(
            f"configuração {caminho} deve ser um mapeamento YAML; "
            f"recebido {type(dados).__name__}"
        )
    return dados


def aplicar_overrides(
    dados: dict[str, Any], overrides: Sequence[str] = ()
) -> dict[str, Any]:
    """Aplica overrides `chave.subchave=valor` sobre o dicionário carregado.

    Devolve um dicionário novo; o original não é mutado. O valor é convertido
    para o tipo declarado no campo da dataclass correspondente, e chave
    inexistente é erro — nunca um parâmetro novo criado em silêncio.
    """
    # Cópia profunda por `copy.deepcopy`, não por round-trip de YAML: o
    # round-trip falha com qualquer objeto não representável e pode devolver
    # tipo diferente do que entrou (datetime, "on", "1.0e-4"). Num módulo cujo
    # proposito é "a configuração gravada é idêntica à usada", transformar
    # valores em silêncio é o risco errado a correr por uma cópia (WR-03).
    efetivo = copy.deepcopy(dados) if dados else {}
    for expressao in overrides:
        if "=" not in expressao:
            raise ValueError(
                f"override deve ter a forma chave.subchave=valor; recebido {expressao!r}"
            )
        caminho, bruto = expressao.split("=", 1)
        partes = [parte for parte in caminho.strip().split(".") if parte]
        if not partes:
            raise ValueError(f"override sem chave antes do '='; recebido {expressao!r}")

        tipo = _tipo_do_campo(ConfiguracaoExperimento, partes, expressao)
        valor = _converter_valor(bruto, tipo, expressao)

        alvo = efetivo
        for parte in partes[:-1]:
            proximo = alvo.get(parte)
            if not isinstance(proximo, dict):
                proximo = {}
                alvo[parte] = proximo
            alvo = proximo
        alvo[partes[-1]] = valor
    return efetivo


def _construir(classe: type, dados: Any, prefixo: str) -> Any:
    """Instancia recursivamente a árvore de dataclasses a partir do dicionário."""
    if not isinstance(dados, dict):
        raise ValueError(
            f"{prefixo or 'configuração'} deve ser um mapeamento; "
            f"recebido {type(dados).__name__}"
        )
    declarados = get_type_hints(classe)
    nomes = {campo.name for campo in fields(classe)}
    desconhecidas = sorted(set(dados) - nomes)
    if desconhecidas:
        raise ValueError(
            f"{prefixo or 'configuração'} tem chaves desconhecidas {desconhecidas}; "
            f"chaves válidas: {sorted(nomes)}"
        )

    argumentos: dict[str, Any] = {}
    for campo in fields(classe):
        if campo.name not in dados:
            continue
        tipo = declarados[campo.name]
        valor = dados[campo.name]
        # `_converter_valor` já desembrulhava `Union`; esta função não, e a
        # assimetria deixava `Janela | None` (D-62) chegar como `dict` cru. O
        # mesmo buraco valia para `list[Dataclass]`, a forma do cronograma de
        # descongelamento da D-64 (plano 06-02). Optional antes de lista, para
        # que `list[X] | None` também funcione.
        if get_origin(tipo) in (Union, UnionType):
            alternativas = [arg for arg in get_args(tipo) if arg is not type(None)]
            if len(alternativas) == 1:
                tipo = alternativas[0]
        if valor is None:
            argumentos[campo.name] = valor
            continue
        if get_origin(tipo) is list:
            argumentos_lista = get_args(tipo)
            if (
                len(argumentos_lista) == 1
                and isinstance(argumentos_lista[0], type)
                and is_dataclass(argumentos_lista[0])
            ):
                if not isinstance(valor, list):
                    raise ValueError(
                        f"{prefixo}{campo.name} deve ser uma lista; "
                        f"recebido {type(valor).__name__}"
                    )
                valor = [
                    _construir(
                        argumentos_lista[0], item, f"{prefixo}{campo.name}[{indice}]."
                    )
                    for indice, item in enumerate(valor)
                ]
        elif isinstance(tipo, type) and is_dataclass(tipo):
            valor = _construir(tipo, valor, f"{prefixo}{campo.name}.")
        argumentos[campo.name] = valor
    return classe(**argumentos)


def construir_configuracao(dados: dict[str, Any]) -> ConfiguracaoExperimento:
    """Valida o dicionário efetivo e devolve a configuração tipada."""
    dados = dict(dados)
    dados.setdefault("semente", SEMENTE_PROTOCOLO)
    return _construir(ConfiguracaoExperimento, dados, "")


def carregar_configuracao(
    caminho: str | Path, overrides: Sequence[str] = ()
) -> ConfiguracaoExperimento:
    """Carrega o YAML, aplica os overrides e valida — o caminho usual da CLI."""
    return construir_configuracao(aplicar_overrides(carregar_yaml(caminho), overrides))


def configuracao_como_dicionario(config: ConfiguracaoExperimento) -> dict[str, Any]:
    """Configuração efetiva serializável, para a cópia gravada por execução (D-13)."""
    return asdict(config)


def resolver_raiz_saida(valor_config: str | None) -> Path:
    """Resolve a raiz de saída (D-12), com precedência declarada e sem default.

    `valor_config` já traz o resultado de `--set` > YAML, porque o override é
    aplicado ao dicionário antes da construção da dataclass. Só então a
    variável de ambiente é consultada, e a ausência das três fontes é erro.
    """
    bruto = valor_config or os.environ.get(VAR_AMBIENTE_RAIZ_SAIDA)
    if not bruto:
        raise ValueError(
            "raiz de saída não definida: informe `saida.raiz` no YAML, use "
            f"--set saida.raiz=<caminho> ou defina {VAR_AMBIENTE_RAIZ_SAIDA}. "
            "Ela deve ficar FORA de qualquer pasta sincronizada (D-12). "
            "Nenhum default é assumido de propósito."
        )

    # `resolve()` antes de testar o marcador: um caminho RELATIVO
    # (`--set saida.raiz=runs`) nunca contém "onedrive" no valor cru e passaria
    # pela heurística mesmo com o cwd dentro da pasta sincronizada, que é o
    # cenário padrão desta máquina. Também normaliza junction e nome 8.3.
    # `strict=False` é o padrão, logo caminho inexistente é válido aqui.
    raiz = Path(bruto).expanduser().resolve()
    # A heurística roda ANTES de criar o diretório: recusar depois de escrever
    # já teria colocado uma pasta de experimento dentro do sync.
    if MARCADOR_PASTA_SINCRONIZADA in raiz.as_posix().lower():
        raise ValueError(
            "raiz de saída está dentro da pasta sincronizada do OneDrive; "
            f"recebido {raiz}. Escrita intensa de checkpoints lá conflita com "
            "o sync (D-12)."
        )

    raiz.mkdir(parents=True, exist_ok=True)
    # RESTRIÇÃO DA PLATAFORMA: `os.access(..., W_OK)` em diretório retorna
    # True praticamente sempre no Windows (ignora ACLs), conforme o CPython
    # documenta — seria verificação morta no único ambiente declarado. A
    # tentativa de escrita é o único teste confiável aqui, e falhar agora é
    # muito melhor que falhar horas depois, no primeiro checkpoint.
    sonda = raiz / ARQUIVO_SONDA_ESCRITA
    try:
        sonda.write_bytes(b"")
        sonda.unlink()
    except OSError as erro:
        raise ValueError(
            f"raiz de saída não é gravável; recebido {raiz}: {erro}"
        ) from erro
    return raiz


def resolver_contido(raiz: Path, relativo: str, *, descricao: str) -> Path:
    """`raiz / relativo` resolvido e validado como CONTIDO em `raiz`.

    Mesma guarda de `resolver_diretorio_execucao` e de
    `preprocessamento.versao_cache`, aplicada ao terceiro lugar em que um
    caminho é montado a partir de dado externo: os campos do `split_interno.csv`
    (`id`, `grupo`, `caminho_hu`, `caminho_mascara`). O CSV real é versionado,
    mas o caminho dele é parâmetro de linha de comando
    (`--set preprocessamento.caminho_split_interno=...`), então o conteúdo não é
    confiável por construção — um `id` como `../../melhor` ou um `caminho_hu`
    absoluto leria ou escreveria fora da raiz pretendida, e quem grava cria os
    diretórios no caminho.

    `descricao` entra na mensagem para que o erro diga QUAL campo escapou, e
    não só que algum caminho escapou.
    """
    raiz_resolvida = Path(raiz).resolve()
    destino = (raiz_resolvida / relativo).resolve()
    if destino == raiz_resolvida or raiz_resolvida not in destino.parents:
        raise ValueError(
            f"{descricao} escaparia da raiz; recebido {relativo!r}, que resolve "
            f"para {destino} fora de {raiz_resolvida}"
        )
    return destino


def resolver_diretorio_execucao(raiz: Path, nome: str) -> Path:
    """Caminho da execução, validado como contido na raiz configurada.

    Resolve o caminho e exige contenção: um `nome_experimento` com `..` ou com
    caminho absoluto escreveria fora da raiz, o que faria a D-12 valer apenas
    no caso bem-comportado.
    """
    if not str(nome).strip():
        raise ValueError(f"nome do diretório de execução deve ser não vazio; recebido {nome!r}")

    raiz_resolvida = Path(raiz).resolve()
    destino = (raiz_resolvida / nome).resolve()
    if destino == raiz_resolvida or raiz_resolvida not in destino.parents:
        raise ValueError(
            "diretório de execução escaparia da raiz de saída configurada; "
            f"recebido {nome!r}, que resolve para {destino} fora de {raiz_resolvida}"
        )
    return destino
