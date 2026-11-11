---
quick_id: 261111-ou9
slug: backup-ssd
date: 2026-11-11
type: quick
files_modified:
  - 01-ambiente/backup-ssd.ps1
  - 01-ambiente/AMBIENTE.md
---

# Quick: versionar o backup para SSD e registrar a estratégia de três pernas

## Por que

A saída do OneDrive (commit `237fe53`) eliminou o risco de sync concorrendo com escrita de
checkpoints, mas trocou um risco por outro: o único backup fora da máquina passou a ser o
remoto git, que não contém a base de 1,5 GB. A usuária resolveu isso conectando um SSD
externo e pedindo três cópias: máquina, GitHub privado e SSD.

O script que faz esse backup nasceu fora do repositório, num diretório temporário de
sessão. Script de infraestrutura de reprodutibilidade que vive em pasta temporária é
script que não existe na próxima máquina nem no próximo semestre — e este projeto executa
em 2027/1. Por isso ele é versionado junto da guarda de ambiente, que cumpre papel análogo.

Além disso, o checkpoint humano da Task 5 do plano 01-01 pedia confirmação visual de que
as raízes de escrita não são sincronizadas. A confirmação foi obtida por evidência do
registro do Windows, que é mais forte que inspeção visual e precisa ficar registrada —
senão a dúvida volta na próxima revisão.

## Tarefas

1. Versionar o script como `01-ambiente/backup-ssd.ps1`.
2. Reescrever a seção de backup do `AMBIENTE.md`: substituir "o backup off-machine agora é
   só o git" pela estratégia de três pernas, com o que cada uma cobre, o que nenhuma
   cobre, e a evidência de registro sobre o sync.

## Critérios

- O script está versionado e sua sintaxe é válida (`Parser::ParseFile` sem erros).
- O `AMBIENTE.md` descreve as três pernas, nomeia o comando de backup e declara
  explicitamente o risco residual (as três cópias no mesmo local físico).
- A evidência de registro (raiz única do OneDrive) está no documento, com a chave citada,
  para ser reconferível.
