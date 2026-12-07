# Phase 7: Análises Exploratórias - Context

**Gathered:** 2026-12-07 (decisões tomadas pela pesquisadora em 2026-12-06 sobre as perguntas abertas do `07-RESEARCH.md`)
**Status:** Ready for planning

<domain>
## Phase Boundary

Esta fase executa e documenta as duas análises exploratórias do protocolo:

- **EXP-01:** isquemia;
- **EXP-02:** posição da lesão.

Ela trabalha sobre o split v2, que agrupa por pseudo-paciente, e tudo nela é rotulado como **exploratório**.

A fase tem duas partes:
1. **Descritiva:** usa só treino e validação v2. Não depende de modelo nem do teste, roda em CPU e
   pode ser executada a qualquer momento.
2. **Desempenho por estrato** (posição e tamanho):
   - **Fonte:** as saídas da leitura única do teste v2, que é o plano 06.1-16. **Este ponto é
     bloqueado pelo 06.1-16**: nenhuma análise da Fase 7 lê o teste v2 por conta própria.
   - **Como lê:** usa as predições e as tabelas que o 06.1-16 gravou, ou as CLIs de avaliação com
     o registro de leituras.
   - **Modelos:** Trilha B (U-Net e nnU-Net, só hemorragia) e Trilha A (ResNets ternária e
     subtipo, para isquemia).

Ao fim, os resultados entram no relatório consolidado (06.1-17) com rótulo "exploratório".
</domain>

<decisions>
## Implementation Decisions

### Escopo
- **D-93:** a segmentação isquêmica (protocolo 8.2) **não entra na Fase 7**.
  - Fica **adiada** para uma fase posterior, depois que a trilha de hemorragia estiver concluída.
    Não foi descartada.
  - A Fase 7 declara esse adiamento no documento exploratório.
  - A isquemia aqui é analisada só pela classificação (ResNets) e pelas máscaras de referência derivadas.
- **D-94:** a Fase 7 **espera a leitura única do teste v2 (06.1-16)**. O desempenho por estrato faz
  parte da fase, ou seja, a fase não fecha só com a parte descritiva.
  - A parte descritiva pode ser planejada e executada antes, em onda separada.
  - Os planos que usam o teste dependem do 06.1-16.
- **D-98:** o **Grad-CAM** das ResNets para isquemia fica como **trabalho futuro**, junto com a
  segmentação isquêmica. Ele é declarado no documento e não é executado.

### Orientação e posição
- **D-95:** a orientação anatômica **não é confirmável**.
  - Verificação feita em 2026-12-06, em modo de só leitura: nenhum dos 6.850 DICOM traz
    `ImageOrientationPatient` nem `PatientPosition`.
  - A análise fala **só em "metade esquerda/direita da imagem"** e nunca em lado do paciente nem em
    hemisfério (protocolo, seção 10). O documento registra o resultado dessa verificação.
- **D-96:** a categoria de posição segue o protocolo (opção B da pesquisa): **esquerda / direita /
  bilateral / central**.
  - **"Central"** é a máscara contida inteiramente numa **faixa vertical de 20% da largura**,
    centrada no meio da imagem.
  - **Sem grade 3x3.**
  - Pré-registrar a definição operacional antes de calcular, num arquivo versionado commitado antes
    de qualquer resultado. Ela fixa:
    - o centro da área válida, não o da matriz 512 com padding;
    - a regra de bilateral;
    - o caso da lesão que cruza a faixa central.
  - Centroide e mapa de frequência por classe (opções A e D da pesquisa) são descritivos e
    complementares à categoria, não substitutos dela.

### Amostras
- **D-97:** a posição e o perfil descritivos usam **só treino e validação v2**.
  - O código filtra `split` explicitamente.
  - Um teste unitário falha se o módulo de análise ler linhas `teste`.
  - A posição no teste só entra depois do 06.1-16, pelas saídas dele ou pelas CLIs de avaliação com
    o registro de leituras.

### Imagens com as duas lesões
- **D-99:** as imagens com as duas lesões são **só contadas, se for possível**.
  - O protocolo pede para explicitá-las.
  - O documento declara que não é possível separar as lesões, porque a máscara derivada não é tipada.
  - Se nem a contagem for viável (o OVERLAY não distingue tipos e cada imagem está numa pasta só de
    uma classe), declarar isso como limitação.
  - Não inventar um método de separação.

### Estatística
- **D-100:** o **IC principal é por pseudo-paciente** (`avaliacao/bootstrap.py`, `grupos=`, D-79).
  - O **IC por imagem** entra como análise de sensibilidade, igual às tabelas v2.
  - Estratos por imagem (posição, tercil) **não podem** ser usados em `estratificar_por`, porque a
    função exige estrato constante no grupo. Usar `grupos` sem estratificação por estrato, ou
    estratificar pela classe do grupo, e cobrir isso com teste.
  - Reportar o N de cada célula.
  - Sem p-valor de "melhor posição".
  - Não selecionar só os resultados favoráveis (protocolo 9.3).

### Claude's Discretion
- Estrutura do código (a pesquisa sugere `04-experimentos/analises/` com funções puras e uma CLI),
  nomes de arquivos e formato das tabelas, seguindo o molde `resultados.json/.csv` + `TABELA.md`
  das fases 5 e 6.
- Figuras (mapa de frequência), desde que o matplotlib esteja no lock. Senão, a fase fica só com tabelas.
- Divisão em planos. O ROADMAP prevê 07-01 (isquemia) e 07-02 (posição); dá para separar a parte
  dependente do 06.1-16 em onda ou plano próprio.
</decisions>

<canonical_refs>
## Canonical References

- `.planning/phases/07-analises-exploratorias/07-RESEARCH.md`: opções de método, riscos, artefatos
  reutilizáveis e estrutura sugerida.
- `.planning/REQUIREMENTS.md`: EXP-01 e EXP-02.
- `.planning/ROADMAP.md`: Phase 7 e os critérios de sucesso.
- `.planning/phases/06.1-protocolo-v2-split-agrupado-por-pseudo-paciente/06.1-CONTEXT.md`:
  regras do teste congelado, pseudo-pacientes e D-79 (IC por grupo).
- `.planning/phases/06.1-protocolo-v2-split-agrupado-por-pseudo-paciente/06.1-16-PLAN.md`: o que a
  leitura do teste v2 grava e onde, que é a fonte da onda dependente.
- `.planning/phases/06.1-protocolo-v2-split-agrupado-por-pseudo-paciente/06.1-17-PLAN.md`: o
  relatório consolidado em que os resultados exploratórios são integrados.
- `02-dados/splits/v2/` (`split_interno.csv`, `pseudo_pacientes.csv`), `02-dados/README.md`.
- `04-experimentos/avaliacao/bootstrap.py`, `mapa_pseudo_pacientes.py`, `registro_leituras.py`.
- Protocolo: `05-correcao-orientador/Artigo_AVC_Protocolo_Revisado_CBIS2026.docx`, seções 1, 5, 8.2, 9.3 e 10.
</canonical_refs>

<specifics>
## Specific Ideas

- Todo documento e tabela da fase leva o rótulo "EXPLORATÓRIO".
- Máscaras de isquemia são derivadas (OVERLAY - PNG). A fase não faz nenhuma alegação clínica.
- O pool v2 perdeu 11,73% das hemorragias na exclusão por contaminação do externo. Mencionar isso ao
  comparar distribuições com o v1.
- Tudo em CPU: `map_location="cpu"`, e nada que inicialize a CUDA, porque a GPU pode estar ocupada.
</specifics>

<deferred>
## Deferred Ideas

- Segmentação isquêmica exploratória com a U-Net (protocolo 8.2): fase posterior, depois da hemorragia (D-93).
- Grad-CAM das ResNets em isquemia (D-98).
- Grade 3x3 e regiões por atlas: descartadas (D-96; a pesquisa desaconselha o atlas).
</deferred>
