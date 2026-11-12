"""Carga e validação da configuração de experimento (Seção 2.6; D-11, D-12, REPRO-03).

A configuração é um YAML versionado por experimento (um arquivo por
experimento), com override por linha de comando. O arquivo efetivo — após os
overrides — é copiado para o diretório da execução, de modo que cada número do
artigo seja rastreável até a configuração que o produziu (CLAIM 2024, itens 25
e 42).

Regras do protocolo refletidas aqui
-----------------------------------
- O conjunto de **teste é congelado** desde o split e jamais participa de
  treino ou de cálculo de pesos (ver `perdas.py`, linhas 19-22). Por isso o
  schema tem `split_treino` e `split_validacao` e **não tem** `split_teste`:
  a ausência da chave é a garantia estrutural de que nenhum laço de treino
  consegue, por configuração, enxergar o teste.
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
    """Caminhos da base e dos splits (PREP-05). Sem `split_teste`, por regra."""

    raiz_dataset: str
    split_treino: str
    split_validacao: str

    def __post_init__(self) -> None:
        for nome in ("raiz_dataset", "split_treino", "split_validacao"):
            valor = getattr(self, nome)
            if not str(valor).strip():
                raise ValueError(f"dados.{nome} deve ser um caminho não vazio; recebido {valor!r}")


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


@dataclass(frozen=True)
class ConfiguracaoModelo:
    arquitetura: str
    canais_entrada: int
    n_classes: int

    def __post_init__(self) -> None:
        if self.canais_entrada <= 0:
            raise ValueError(
                f"modelo.canais_entrada deve ser > 0; recebido {self.canais_entrada}"
            )
        if self.n_classes < 2:
            raise ValueError(f"modelo.n_classes deve ser >= 2; recebido {self.n_classes}")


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

    def __post_init__(self) -> None:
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
        if isinstance(tipo, type) and is_dataclass(tipo):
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
