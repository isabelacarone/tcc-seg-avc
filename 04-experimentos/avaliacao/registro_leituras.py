"""Registro global de leituras do teste e guarda de split do checkpoint (D-80, D-91, D-92).

POR QUE EXISTE
--------------
O protocolo diz que o teste e o externo são lidos UMA vez por modelo. Até a
Phase 06.1 isso valia por `--destino`: a trava de cada CLI olhava o diretório de
saída, então quem relia o teste com OUTRO `--destino` passava (WR-01 do
05-REVIEW, o furo achado na auditoria do 06-04), e a CLI que relê predições já
gravadas não tinha trava nenhuma. Aqui a trava passa a ser do SPLIT lido e do
MODELO que o lê, não do diretório onde o resultado cai: um registro global em
`<raiz_saida>/registro-leituras/`, um arquivo por chave, criado de forma atômica
ANTES de qualquer leitura.

A CHAVE (D-91)
--------------
(versão do split, split, sha256 do checkpoint, etapa):

- **versão do split** é o sha256 do CSV efetivamente lido, e não o rótulo da
  pasta (`v1`/`v2`): copiar o CSV para outro lugar não abre uma chave nova, e
  editá-lo abre (o que é correto, porque seria outro split). O rótulo legível e
  o caminho vão no corpo do JSON.
- **split** é `teste` ou `externo`; treino e validação não passam por aqui.
- **sha256 do checkpoint** identifica o MODELO, não o caminho do `.pth`.
- **etapa** distingue a inferência da releitura das predições já gravadas pela
  CLI de avaliação (`inferencia`, `conversao`, `avaliacao`,
  `inferencia+avaliacao`): são CLIs diferentes sobre o mesmo checkpoint, e cada
  uma lê o teste por um caminho próprio.

A CRIAÇÃO É ATÔMICA
-------------------
`os.open(..., O_CREAT | O_EXCL | O_WRONLY)` falha com `FileExistsError` se o
arquivo existe, e essa verificação é do sistema de arquivos, não do Python:
dois processos que tentam a mesma chave ao mesmo tempo terminam com exatamente
um vencedor. Checar `exists()` e depois criar deixaria uma janela entre as duas
chamadas, e é exatamente a janela que um segundo terminal aberto "só para
conferir" encontraria. Um arquivo VAZIO (queda entre a criação e a escrita)
conta como reserva: a dúvida resolve-se contra a releitura.

ORDEM OBRIGATÓRIA NAS CLIs
--------------------------
1. validações baratas (split permitido, árvore limpa, checkpoint, tarefa);
2. `exigir_checkpoint_treinado_neste_split` (D-92);
3. `reservar_leitura`;
4. só então a leitura do teste (o carregador de split de avaliação).

Um erro de pré-condição (passos 1 e 2) NÃO consome a reserva: corrigir o
comando e repetir é legítimo. Uma falha DEPOIS da reserva (falta de memória,
Ctrl-C) mantém a reserva — o teste pode ter sido tocado, e o protocolo não tem
como distinguir. Reabrir a leitura é apagar o arquivo do registro à mão, ato
deliberado e visível da pesquisadora; de propósito, não existe argumento que
faça isso, nem nesta função nem em nenhuma CLI (a lição do `--forçar` que o
WR-01 apontou: uma opção que libera a trava é uma trava que não existe).

A GUARDA DA D-92
----------------
As checagens de compatibilidade entre checkpoint e `--config` ignoram de
propósito o caminho do split (`caminho_split_interno` está fora da comparação,
porque trocar o split muda QUAIS imagens são inferidas, não o pré-processamento).
Sem uma guarda própria, um checkpoint treinado no split v1 leria o teste v2 sem
erro algum — e o modelo já teria visto, no treino, imagens que o v2 põe no
teste. `exigir_checkpoint_treinado_neste_split` é ADICIONAL àquelas checagens:
os checkpoints v1 continuam legíveis pelo caminho v1.

SEMEADURA RETROATIVA (D-91)
---------------------------
As leituras v1 (U-Net, nnU-Net, três ResNets e o externo da binária) foram
feitas ANTES do registro existir, então "o teste v1 não é relido" só valia por
disciplina. `semear` cria, a posteriori, a reserva de cada uma, com origem
`retroativa`. Ela só HASHEIA arquivos (o CSV do split e o checkpoint): nunca abre
imagem nem chama o carregador de split, então semear não lê o teste. O registro
mora em `tcc-runs` (fora do git); o que fica versionado é a tabela no SUMMARY.

Linha de comando (`--raiz-registro` ausente usa `<TCC_RAIZ_SAIDA>/registro-leituras`;
sem a variável de ambiente é erro, nenhum default é assumido, D-12):

    uv run python 04-experimentos/avaliacao/registro_leituras.py semear \\
        --caminho-split 02-dados/splits/split_interno.csv --split teste \\
        --checkpoint <melhor.pth> --etapa inferencia --descricao "leitura v1 do 05-01"
    uv run python 04-experimentos/avaliacao/registro_leituras.py listar

`--sha256-checkpoint <hex>` substitui `--checkpoint` quando o `.pth` já não está
no disco (os dois são mutuamente exclusivos: dois critérios de identidade do
modelo poderiam discordar sem ninguém notar).

IMPORTS
-------
Só biblioteca padrão. Este módulo não traz torch nem importa as CLIs de
avaliação: a inferência fixa `CUBLAS_WORKSPACE_CONFIG` na importação, e quem só
quer reservar uma leitura (ou listar o registro numa máquina sem GPU) não pode
herdar esse efeito. `treinamento` não importa `avaliacao` (D-22), então a
direção é de cá para lá, nunca o contrário.
"""

# Quem lê o teste chama, nesta ordem: validações → `exigir_checkpoint_treinado_neste_split`
# → `reservar_leitura` → `carregar_split_de_avaliacao`. A ligação nas quatro CLIs é o 06.1-04.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SUBPASTA_REGISTRO = "registro-leituras"
# Mesmo nome de `treinamento.configuracao.VAR_AMBIENTE_RAIZ_SAIDA`, redeclarado de
# propósito: importar aquele módulo traria o torch por `treinamento.sementes`.
VAR_AMBIENTE_RAIZ_SAIDA = "TCC_RAIZ_SAIDA"

# Só estes dois splits passam pelo registro: treino e validação são lidos à
# vontade (D-22), o teste e o externo uma vez por modelo.
SPLITS_REGISTRADOS = frozenset({"teste", "externo"})
ETAPAS = frozenset({"inferencia", "conversao", "avaliacao", "inferencia+avaliacao"})

ORIGEM_CLI = "cli"
# Leituras v1 anteriores ao registro, semeadas sem ler o teste (T-06.1-07).
ORIGEM_RETROATIVA = "retroativa"
ORIGENS = frozenset({ORIGEM_CLI, ORIGEM_RETROATIVA})

# Campos que o registro grava por conta própria: o `contexto` do chamador não
# pode sobrescrevê-los, senão a reserva descreveria uma leitura que não é a dela.
CAMPOS_RESERVADOS = (
    "sha256_split",
    "split",
    "sha256_checkpoint",
    "etapa",
    "caminho_split",
    "origem",
    "instante",
)

_PADRAO_SHA256 = re.compile(r"[0-9a-f]{64}")
# Prefixo do sha256 que entra no nome do arquivo: 16 hex (64 bits) bastam para
# nomear e o JSON guarda o hash completo.
_TAMANHO_PREFIXO_HASH = 16

# O registro de uma reserva sem conteúdo legível ainda é uma reserva: quem
# consulta precisa de um valor verdadeiro (`if consultar_leitura(...)`).
MARCADOR_RESERVA_VAZIA = "reserva_vazia"
MARCADOR_RESERVA_ILEGIVEL = "reserva_ilegivel"


class LeituraJaRegistrada(ValueError):
    """A chave (split, modelo, etapa) já foi reservada: o teste não é relido (D-80)."""


class CheckpointDeOutroSplit(ValueError):
    """O checkpoint foi treinado num split diferente do que a leitura usaria (D-92)."""


def sha256_de_arquivo(caminho: Path) -> str:
    """sha256 em blocos de 1 MiB: CSVs e checkpoints não cabem de uma vez na memória."""
    resumo = hashlib.sha256()
    with Path(caminho).open("rb") as fh:
        for bloco in iter(lambda: fh.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def raiz_do_registro(raiz_saida: Path) -> Path:
    """Diretório do registro, dentro da raiz de saída (`tcc-runs`, fora do git)."""
    return Path(raiz_saida) / SUBPASTA_REGISTRO


def _exigir_hash(nome: str, valor: str) -> None:
    if not isinstance(valor, str) or not _PADRAO_SHA256.fullmatch(valor):
        raise ValueError(
            f"{nome} precisa ser um sha256 em hexadecimal minúsculo de 64 "
            f"caracteres; recebido {valor!r}"
        )


def chave_de_leitura(
    *, sha256_split: str, split: str, sha256_checkpoint: str, etapa: str
) -> str:
    """Nome do arquivo de reserva para (versão do split, split, checkpoint, etapa) (D-91).

    A "versão do split" é a identidade de CONTEÚDO do CSV lido (sha256), não o
    rótulo da pasta: copiar o CSV não abre uma chave nova.
    """
    if split not in SPLITS_REGISTRADOS:
        raise ValueError(
            f"split {split!r} não passa pelo registro; esperado um de "
            f"{sorted(SPLITS_REGISTRADOS)} (treino e validação não são lidos uma vez)"
        )
    if etapa not in ETAPAS:
        raise ValueError(f"etapa {etapa!r} desconhecida; esperada uma de {sorted(ETAPAS)}")
    _exigir_hash("sha256_split", sha256_split)
    _exigir_hash("sha256_checkpoint", sha256_checkpoint)
    # `+` não é proibido num nome de arquivo, mas é feio e quebra glob/URL.
    return (
        f"{split}__{etapa.replace('+', '-')}"
        f"__split-{sha256_split[:_TAMANHO_PREFIXO_HASH]}"
        f"__ckpt-{sha256_checkpoint[:_TAMANHO_PREFIXO_HASH]}.json"
    )


def _ler_reserva(caminho: Path) -> dict[str, Any]:
    """Conteúdo de uma reserva existente; vazia ou ilegível vira marcador, nunca exceção."""
    try:
        texto = caminho.read_text(encoding="utf-8")
    except OSError:
        return {MARCADOR_RESERVA_ILEGIVEL: True}
    if not texto.strip():
        return {MARCADOR_RESERVA_VAZIA: True}
    try:
        corpo = json.loads(texto)
    except json.JSONDecodeError:
        return {MARCADOR_RESERVA_ILEGIVEL: True}
    return corpo if isinstance(corpo, dict) else {MARCADOR_RESERVA_ILEGIVEL: True}


def _resumo_da_reserva(corpo: dict[str, Any]) -> str:
    if corpo.get(MARCADOR_RESERVA_VAZIA):
        return "reserva vazia (queda entre criação e escrita)"
    if corpo.get(MARCADOR_RESERVA_ILEGIVEL):
        return "reserva com conteúdo ilegível"
    partes = [
        f"{campo}: {corpo[campo]}"
        for campo in ("destino", "descricao", "instante", "origem")
        if campo in corpo
    ]
    return ", ".join(partes) if partes else "sem contexto gravado"


def reservar_leitura(
    raiz_registro: Path,
    *,
    caminho_split: Path,
    split: str,
    sha256_checkpoint: str,
    etapa: str,
    contexto: dict[str, Any],
    origem: str = ORIGEM_CLI,
) -> Path:
    """Reserva a leitura de `split` por este checkpoint nesta etapa, de forma atômica (D-80).

    Devolve o caminho do arquivo de reserva. Levanta `LeituraJaRegistrada` se a
    chave já existe — mesmo com outro `--destino` —, citando a reserva anterior.
    Deve ser chamada DEPOIS das validações baratas e da guarda da D-92 e ANTES
    de qualquer leitura do split: uma falha depois dela mantém a reserva.
    """
    if origem not in ORIGENS:
        raise ValueError(f"origem {origem!r} desconhecida; esperada uma de {sorted(ORIGENS)}")
    colidem = [campo for campo in CAMPOS_RESERVADOS if campo in contexto]
    if colidem:
        raise ValueError(
            f"o contexto da reserva não pode redefinir campos do registro: {colidem}"
        )

    sha256_split = sha256_de_arquivo(Path(caminho_split))
    nome = chave_de_leitura(
        sha256_split=sha256_split,
        split=split,
        sha256_checkpoint=sha256_checkpoint,
        etapa=etapa,
    )
    corpo = {
        "sha256_split": sha256_split,
        "split": split,
        "sha256_checkpoint": sha256_checkpoint,
        "etapa": etapa,
        "caminho_split": Path(caminho_split).as_posix(),
        "origem": origem,
        "instante": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **contexto,
    }
    # O JSON é montado ANTES de criar o arquivo: um contexto que não serializa
    # falha aqui, e não depois de ter deixado uma reserva vazia.
    texto = json.dumps(corpo, ensure_ascii=False, indent=2, default=str) + "\n"

    raiz_registro = Path(raiz_registro)
    raiz_registro.mkdir(parents=True, exist_ok=True)
    caminho = raiz_registro / nome
    # O_BINARY (só no Windows) impede o CRT de traduzir `\n` em `\r\n`: o
    # `newline="\n"` do fdopen abaixo só vale se o descritor também for binário.
    sinalizadores = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    try:
        descritor = os.open(caminho, sinalizadores, 0o644)
    except FileExistsError as erro:
        anterior = _resumo_da_reserva(_ler_reserva(caminho))
        raise LeituraJaRegistrada(
            f"o split {split!r} já foi lido por este checkpoint na etapa {etapa!r}: "
            f"reserva existente em {caminho} ({anterior}). Não há opção de forçar: "
            "reabrir a leitura é apagar esse arquivo à mão, ato deliberado da "
            "pesquisadora."
        ) from erro
    with os.fdopen(descritor, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(texto)
        fh.flush()
        os.fsync(fh.fileno())
    return caminho


def consultar_leitura(
    raiz_registro: Path,
    *,
    sha256_split: str,
    split: str,
    sha256_checkpoint: str,
    etapa: str,
) -> dict[str, Any] | None:
    """Conteúdo da reserva da chave, ou `None` se não existe. Só leitura.

    Não cria o diretório do registro. Reserva vazia ou ilegível devolve um
    dicionário com marcador (verdadeiro), porque ela ainda é uma reserva.
    """
    caminho = Path(raiz_registro) / chave_de_leitura(
        sha256_split=sha256_split,
        split=split,
        sha256_checkpoint=sha256_checkpoint,
        etapa=etapa,
    )
    if not caminho.is_file():
        return None
    return _ler_reserva(caminho)


def caminho_split_do_checkpoint(ckpt: dict[str, Any]) -> str:
    """Caminho do split de treino gravado no checkpoint (`configuracao.preprocessamento`).

    É o campo que o laço de treino grava com a configuração efetiva (D-13); um
    checkpoint de versão anterior pode não tê-lo, e então a guarda da D-92 não
    teria o que comparar — erro ruidoso, não passe livre.
    """
    atual: Any = ckpt
    percurso = ("configuracao", "preprocessamento", "caminho_split_interno")
    for nivel, campo in enumerate(percurso):
        if not isinstance(atual, dict) or campo not in atual:
            gravado = ".".join(percurso[:nivel]) or "o checkpoint"
            raise ValueError(
                f"o checkpoint não grava {'.'.join(percurso)}: falta {campo!r} em "
                f"{gravado}. Sem o split de treino não há como provar que o "
                "modelo não viu o teste deste split; foi produzido por outra "
                "versão do laço."
            )
        atual = atual[campo]
    if not isinstance(atual, str) or not atual.strip():
        raise ValueError(
            f"o checkpoint grava {'.'.join(percurso)} vazio ou inválido ({atual!r}); "
            "sem o split de treino a guarda da D-92 não tem o que comparar."
        )
    return atual


def _resolver_contra_repositorio(caminho: Path | str, repositorio: Path) -> Path:
    resolvido = Path(caminho)
    if not resolvido.is_absolute():
        resolvido = Path(repositorio) / resolvido
    return resolvido.resolve()


def exigir_checkpoint_treinado_neste_split(
    *,
    caminho_split_config: Path | str,
    caminho_split_checkpoint: Path | str,
    repositorio: Path,
    descricao: str = "checkpoint",
) -> None:
    """Recusa um checkpoint cujo split de treino difere do split que o `--config` leria (D-92).

    Caminhos relativos resolvem contra `repositorio` (nunca contra o cwd: o
    mesmo comando rodado de outra pasta não pode mudar a resposta) e a
    comparação é entre caminhos resolvidos, então relativo e absoluto do mesmo
    arquivo passam. Roda ANTES de `reservar_leitura`: recusa de pré-condição não
    consome reserva. É adicional às checagens de compatibilidade de
    pré-processamento, que ignoram o caminho do split de propósito.
    """
    do_config = _resolver_contra_repositorio(caminho_split_config, repositorio)
    do_checkpoint = _resolver_contra_repositorio(caminho_split_checkpoint, repositorio)
    if do_config != do_checkpoint:
        raise CheckpointDeOutroSplit(
            f"o {descricao} foi treinado com outro split que o do --config; o "
            "modelo viu, no treino, imagens que este split pode pôr no teste, e "
            "o número lido assim não se defende."
            f"\n  no checkpoint:  {Path(caminho_split_checkpoint).as_posix()}"
            f"\n  no --config:    {Path(caminho_split_config).as_posix()}"
        )


def listar_reservas(raiz_registro: Path) -> list[tuple[str, dict[str, Any]]]:
    """Todas as reservas do registro, ordenadas pelo nome do arquivo. Só leitura."""
    raiz_registro = Path(raiz_registro)
    if not raiz_registro.is_dir():
        return []
    return [(arquivo.name, _ler_reserva(arquivo)) for arquivo in sorted(raiz_registro.glob("*.json"))]


def _linha_da_reserva(nome: str, corpo: dict[str, Any]) -> str:
    if corpo.get(MARCADOR_RESERVA_VAZIA) or corpo.get(MARCADOR_RESERVA_ILEGIVEL):
        return f"{nome}  ({_resumo_da_reserva(corpo)})"
    linha = (
        f"{corpo.get('split', '?'):<8} {corpo.get('etapa', '?'):<22} "
        f"{corpo.get('origem', '?'):<11} "
        f"split={str(corpo.get('sha256_split', '?'))[:_TAMANHO_PREFIXO_HASH]} "
        f"ckpt={str(corpo.get('sha256_checkpoint', '?'))[:_TAMANHO_PREFIXO_HASH]} "
        f"{corpo.get('caminho_split', '?')}"
    )
    quem = corpo.get("descricao") or corpo.get("destino")
    return f"{linha} | {quem}" if quem else linha


def _raiz_do_registro_da_cli(valor: Path | None) -> Path:
    if valor is not None:
        return valor
    bruto = os.environ.get(VAR_AMBIENTE_RAIZ_SAIDA)
    if not bruto:
        raise ValueError(
            f"raiz do registro não definida: informe --raiz-registro ou defina "
            f"{VAR_AMBIENTE_RAIZ_SAIDA}. Nenhum default é assumido de propósito (D-12)."
        )
    return raiz_do_registro(Path(bruto).expanduser())


def _construir_analisador() -> argparse.ArgumentParser:
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subcomandos = analisador.add_subparsers(dest="comando", required=True)

    semear = subcomandos.add_parser(
        "semear",
        help="registra, sem ler o teste, uma leitura anterior ao registro (origem retroativa)",
    )
    semear.add_argument(
        "--raiz-registro", type=Path, default=None,
        help="diretório do registro; na ausência usa <TCC_RAIZ_SAIDA>/registro-leituras",
    )
    semear.add_argument(
        "--caminho-split", type=Path, required=True,
        help="CSV do split que foi lido (só o sha256 dele é calculado)",
    )
    semear.add_argument("--split", choices=sorted(SPLITS_REGISTRADOS), required=True)
    modelo = semear.add_mutually_exclusive_group(required=True)
    modelo.add_argument("--checkpoint", type=Path, help=".pth do modelo que fez a leitura (só hasheado)")
    modelo.add_argument("--sha256-checkpoint", help="sha256 do .pth, quando o arquivo não está mais no disco")
    semear.add_argument("--etapa", choices=sorted(ETAPAS), required=True)
    semear.add_argument("--descricao", required=True, help="que leitura foi esta (plano, CLI, data)")

    listar = subcomandos.add_parser("listar", help="uma linha por reserva do registro")
    listar.add_argument(
        "--raiz-registro", type=Path, default=None,
        help="diretório do registro; na ausência usa <TCC_RAIZ_SAIDA>/registro-leituras",
    )
    return analisador


def principal(argumentos: list[str] | None = None) -> int:
    parsed = _construir_analisador().parse_args(argumentos)
    try:
        raiz_registro = _raiz_do_registro_da_cli(parsed.raiz_registro)
        if parsed.comando == "listar":
            for nome, corpo in listar_reservas(raiz_registro):
                print(_linha_da_reserva(nome, corpo))
            return 0

        contexto: dict[str, Any] = {"descricao": parsed.descricao}
        if parsed.checkpoint is not None:
            sha256_checkpoint = sha256_de_arquivo(parsed.checkpoint)
            contexto["caminho_checkpoint"] = parsed.checkpoint.as_posix()
        else:
            sha256_checkpoint = parsed.sha256_checkpoint.strip().lower()
        caminho = reservar_leitura(
            raiz_registro,
            caminho_split=parsed.caminho_split,
            split=parsed.split,
            sha256_checkpoint=sha256_checkpoint,
            etapa=parsed.etapa,
            contexto=contexto,
            origem=ORIGEM_RETROATIVA,
        )
    except (ValueError, OSError) as erro:
        # LeituraJaRegistrada é um ValueError: a recusa sai como mensagem e código 1,
        # sem traceback — é o resultado esperado de uma releitura, não um defeito.
        print(f"erro: {erro}", file=sys.stderr)
        return 1
    print(f"reserva retroativa gravada: {caminho}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
