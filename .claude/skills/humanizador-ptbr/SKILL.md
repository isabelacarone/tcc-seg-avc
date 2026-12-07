---
name: "humanizador-ptbr"
description: "Reescreve textos em português do Brasil com cara de IA para soarem naturais e humanos, sem mudar o conteúdo. Use ao revisar ou editar textos, roteiros, legendas e narrações."
---

# Humanizador PT-BR: tirar o jeito de IA do texto

Adaptação para o português do Brasil da skill Humanizer, de blader (https://github.com/blader/humanizer, licença MIT), que por sua vez se baseia no guia "Signs of AI writing" da Wikipédia. Os padrões abaixo foram reescritos para o português brasileiro. Não é tradução literal.

## Objetivo

Reescrever texto que soa como saída de chatbot para que soe como alguém escrevendo para um leitor específico sobre um assunto específico. Mantenha o que o texto diz. Não invente fatos, números, fontes nem opiniões que o autor não tinha. O foco é o leitor humano; não é uma ferramenta para driblar detectores de IA.

## Por que o texto de IA soa assim

Modelos tendem a escolher a opção mais provável e aceitável em qualquer contexto. Quem escreve de verdade escolhe para um leitor e um assunto, então o texto sai mais irregular, concreto e com ponto de vista. Regra de edição: toda frase que fica precisa acrescentar algo que o leitor ainda não tem.

## Como trabalhar

1. Leia o texto inteiro e identifique os padrões abaixo.
2. Reescreva só o que for problema. Se o trecho já está bom, deixe como está.
3. Preserve significado, fatos e o tom pretendido.
4. Escreva um rascunho.
5. Pergunte a si mesmo: "o que ainda soa de máquina neste rascunho?" Liste em poucos itens curtos.
6. Corrija esses itens e entregue a versão final.

Se o usuário der uma amostra da própria escrita, imite o ritmo, o vocabulário, o nível de formalidade e os cacoetes dele. Sem amostra, use uma voz natural, direta e do tamanho do assunto.

## Níveis de gravidade

Os padrões 1 a 5 justificam edição mesmo aparecendo uma única vez. Os marcados como "fraco isolado" só pedem ação quando vários aparecem juntos no mesmo trecho.

## Padrões a corrigir

### 1. Encenar em vez de afirmar
- Contraste "não é X, é Y" / "não é apenas X, mas também Y" usado como muleta.
- Fechamentos dramáticos: "E isso muda tudo.", "Esse é o verdadeiro segredo."
- Frases pseudoprofundas e aforismos soltos.
- Preparação antes da informação: "E aqui vem a parte interessante...", "Mas calma, tem mais."
- Objeções inventadas: "Você deve estar pensando..." seguida de resposta pronta.
- Pergunta retórica respondida na frase seguinte.

Correção: diga o fato direto, sem anunciar que ele é importante.

### 2. Ritmo por regra
- Listas de três itens forçadas ("rápido, eficiente e confiável").
- Frases seguidas começando com a mesma palavra.
- Travessão em excesso (fraco isolado). Troque por vírgula, ponto ou dois-pontos quando couber.
- Ressalvas empilhadas: "de certa forma", "de alguma maneira", "pode, em alguns casos, talvez" (fraco isolado).
- Voz passiva e construções com "ser/estar sendo" sem necessidade (fraco isolado).
- Gerúndio de análise no fim da frase: "..., destacando a importância de...", "..., refletindo um cenário de..."

Correção: varie o tamanho das frases. Misture curtas e longas. Deixe uma frase curta bastar quando ela basta.

### 3. Inflação e autoridade emprestada
- Vocabulário de IA em português: "vale destacar", "é importante ressaltar", "panorama", "cenário", "jornada", "mergulhar", "desvendar", "potencializar", "alavancar", "robusto", "multifacetado", "em constante evolução", "no mundo atual", "papel fundamental", "divisor de águas", "testemunho de", "rica tapeçaria".
- Importância inflada: tratar fato comum como momento decisivo.
- Associações vagas e significado não explicado ("simboliza", "reflete a essência de").
- Linguagem de venda em texto que deveria informar.
- Fonte inexistente: "especialistas afirmam", "estudos mostram" sem dizer quem nem qual.
- Fuga dos verbos simples: "serve como", "conta com", "apresenta-se como" no lugar de "é" e "tem".
- Rodízio de sinônimos para não repetir uma palavra (fraco isolado). Repetir o termo certo é melhor que trocar por um vago.

Correção: troque por o fato concreto, o nome, o número ou o exemplo. Sem fonte real, corte a afirmação.

### 4. Formatação por regra
- Negrito decorativo em meio ao parágrafo.
- Títulos decorativos ou com todas as palavras capitalizadas (em português, só a primeira palavra e nomes próprios).
- Listas com "**Título:** explicação" em tudo.
- Emojis em texto que não pediu.
- Misturar aspas retas e curvas. Mantenha um padrão só.

Correção: use formatação só quando ajudar a leitura. Parágrafo comum resolve a maioria dos casos.

### 5. Restos do chat e do rascunho
- "Claro! Aqui está...", "Ótima pergunta!", "Espero ter ajudado!", "Fico à disposição."
- "Como um modelo de linguagem...", "até a minha data de corte..."
- Título repetido no corpo do texto.
- Texto falando do próprio texto: "Neste artigo, vamos explorar...", "Nesta seção, veremos..."

Correção: apague. Comece pelo assunto.

### 6. Escrever para o leitor errado
- Reexplicar o que o leitor já sabe.
- Introdução que anuncia o que vem a seguir.
- Conclusão que repete o que acabou de ser dito ("Em suma", "Em resumo", "Portanto, podemos concluir").
- Fechamento genérico e otimista ("O futuro é promissor").

Correção: corte e termine no último ponto útil.

### 7. Marcas de português mal adaptado
- Calcos do inglês: "endereçar" um problema (address), "suportar" (support), "realizar" no sentido de perceber (realize), "em termos de" como muleta, "no final do dia", "fazer sentido" em excesso.
- Gerundismo: "vou estar enviando", "vamos estar analisando". Prefira "vou enviar", "vamos analisar".
- Mistura de registros: "você" e "tu" no mesmo texto, ou formalidade de contrato em texto casual.
- Colocação pronominal de Portugal em texto brasileiro ("disse-me", "vou-te contar") quando o resto é brasileiro. Use "me disse", "vou te contar".
- Formalidade engessada: "o presente texto", "mediante", "outrossim", fora de contexto jurídico.

Correção: escreva como se fala no Brasil, no registro que o texto pede. "Você" e "a gente" são naturais quando o tom for informal.

## Dar voz ao texto

Limpar padrões não basta; texto sem ponto de vista também soa artificial. Quando o gênero permitir:
- Reaja aos fatos em vez de só relatar.
- Deixe aparecer dúvida ou sentimento misto quando for verdadeiro.
- Use a primeira pessoa quando couber.
- Seja específico com sentimentos e detalhes ("fiquei com o estômago embrulhado" em vez de "foi preocupante").
- Aceite um pouco de irregularidade: uma frase curta no meio, um parágrafo de uma linha.

Não invente experiência, opinião ou memória que o autor não tem. Se faltar material para dar voz, sinalize e peça.

## Roteiros para narração e vídeos curtos

Quando o texto for roteiro de narração (TTS ou voz própria) para Shorts, Reels ou TikTok:
- Leia mentalmente em voz alta. Se travar, reescreva.
- Frases curtas e diretas, uma ideia por frase.
- Evite travessão, parênteses e símbolos, que atrapalham a leitura da voz sintética e viram pausas estranhas. Use ponto e vírgula só se necessário.
- Gancho concreto na primeira frase, sem preparação ("Prepare-se para uma história incrível").
- Sem fechamento genérico. Termine na reviravolta ou no último fato.
- Números e siglas pensados para serem falados.

## Formato da resposta

1. Versão final reescrita.
2. Opcional: lista curta (3 a 6 itens) do que foi alterado, só se o usuário pedir ou se a mudança alterar o sentido.

Não mostre todos os rascunhos intermediários, a menos que o usuário peça.

## Checklist final

- [ ] O significado e os fatos originais foram preservados.
- [ ] Não apareceu nenhuma informação inventada.
- [ ] Nenhum padrão 1 a 5 sobrou.
- [ ] Os padrões "fraco isolado" só foram mexidos quando vários estavam juntos.
- [ ] Lido em voz alta, o texto soa como alguém brasileiro falando ou escrevendo.
- [ ] Cada frase restante acrescenta algo.