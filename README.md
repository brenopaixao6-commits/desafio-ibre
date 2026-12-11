# Desafio Técnico — Ciência de Dados (FGV IBRE)

Mini motor de **busca semântica** e **classificador de temas** para 63 notícias econômicas fictícias.

```
noticias_brutas.json → [1. Limpeza] ┬→ [2. Embeddings] → [3. Busca semântica]
                                     └→ [4. Classificação TF-IDF]
```

## Como rodar

Requer Python 3.10+. Não usa APIs pagas nem chaves de acesso. Na primeira execução, o `sentence-transformers` baixa o modelo (~1,1 GB) do Hugging Face e depois ele fica em cache local.

```bash
git clone <este-repositório>
cd <pasta>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # versão só CPU (evita baixar CUDA)
pip install -r requirements.txt    # versões fixadas: as mesmas que geraram os resultados abaixo

python main.py                     # roda as 4 etapas em sequência (~2 min em CPU, sem contar o download)
```

Cada etapa também roda sozinha:

```bash
python src/limpeza.py                          # Etapa 1 → dados/noticias_limpas.{json,csv}
python src/embeddings.py                       # Etapa 2 → embeddings/embeddings.npy
python src/busca.py                            # Etapa 3 → queries de validação → resultados/busca_semantica.md
python src/busca.py "juros altos e crédito"    # Etapa 3 → busca livre (top-3)
python src/classificacao.py                    # Etapa 4 → previsoes.csv + resultados/classificacao.md
```

Para trocar o modelo de embeddings: `python main.py --modelo sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

## Estrutura

```
├── main.py                         # orquestra o pipeline
├── src/
│   ├── limpeza.py                  # Etapa 1
│   ├── embeddings.py               # Etapa 2
│   ├── busca.py                    # Etapa 3 (+ baseline lexical TF-IDF)
│   ├── classificacao.py            # Etapa 4 (+ bônus: n-gramas de caracteres e embeddings)
│   └── stopwords_pt.py             # stopwords embutidas (evita download do NLTK)
├── dados/
│   ├── noticias_brutas.json        # entrada original
│   ├── noticias_limpas.json        # ← saída da Etapa 1 (todas as 63, com colunas de controle)
│   └── noticias_limpas.csv
├── previsoes.csv                   # ← entregável da Etapa 4 (cópia em resultados/)
├── resultados/
│   ├── busca_semantica.md / .json  # saída completa das queries
│   ├── classificacao.md            # métricas, matriz de confusão, erros
│   └── metricas_classificacao.json
└── requirements.txt
```

`embeddings/` não está versionado (está no `.gitignore`), porque é regenerado em segundos pelo script da Etapa 2.

---

## Etapa 1 — Limpeza

### O que encontrei nos dados

Inspecionei os 63 textos um a um antes de escrever as regras. Os problemas encontrados:

| Problema | Ocorrência | Exemplo |
|---|---|---|
| Tags HTML (`p`, `br`, `span`, `strong`, `em`, `a`, `div`, `script`) | quase todos | `segundo o <strong>IBGE</strong>` |
| Entidades HTML misturadas com acentos literais | 51 textos | `infla&ccedil;&atilde;o`, `&nbsp;`, `&ndash;` |
| Espaços múltiplos e quebras de linha irregulares | todos | `doze meses   até setembro` |
| Cabeçalho de data/autoria, em **7 formatos diferentes** | maioria | `Publicado em: 14/11/2024 às 16h40`, `[20/03/2024 14:40]`, `30/10/2024 – Nota à Imprensa`, `Por Redação \| 1 de novembro de 2024`… |
| Links "Leia também" com o **título de outra notícia** | 34 links | `Leia também: Dólar tem semana de forte oscilação…` (10×), `…cálculo do IPCA` (5×) |
| Assinatura `Fonte: …` repetindo o campo `fonte` | vários | `Fonte: Jornal do Comércio Digital` |
| Rodapés (publicidade, newsletter, compartilhamento, direitos) | 22 | `Compartilhe: Facebook \| X \| WhatsApp` |
| Comentários HTML | 12 | `<!-- espaço de publicidade -->` |
| Scripts de rastreamento | 11 | `<script>window.dataLayer = …</script>` |
| **Notícias duplicadas** (republicadas) | 2 pares | id 52 = id 9 (gasolina); id 32 = id 55 (volume de serviços) — fonte `Replicado de …` |
| Registro sem conteúdo | 1 | id 47: título "Nota curta", texto `Dólar.`, fonte "Desconhecida" |

Também conferi a data que aparece no cabeçalho de cada texto contra o campo `data`: **não há divergências**.

O ponto mais traiçoeiro é o **"Leia também"**. Ele não é só ruído visual: injeta vocabulário de *outro* tema no texto. Dez notícias (de Política Monetária, Mercado de Trabalho, Inflação, Contas Públicas…) carregam a frase "Dólar tem semana de forte oscilação com o cenário externo", e cinco carregam "IPCA". Sem limpar, a query "valorização do dólar…" e o classificador seriam puxados por esses links. Por exemplo, numa busca TF-IDF sobre o texto bruto, a notícia da gasolina (id 9) aparece no top-5 da query do dólar só por causa do link.

### Decisões de tratamento (`src/limpeza.py`)

1. **HTML → texto** com BeautifulSoup. Antes, removo `<script>`, comentários, `div.rodape` e `span.data-publicacao`. Tags de bloco (`p`, `br`, `div`) viram quebra de parágrafo. Tags inline (`strong`, `em`, `a`) são removidas mantendo o texto. As entidades são decodificadas.
2. **Remoção de boilerplate por parágrafo**, com regex: cabeçalhos de data nos 7 formatos e parágrafos que começam com `Leia também:`, `Fonte:`, `Publicidade`, `Compartilhe:`, `Receba as notícias` ou `Todos os direitos reservados`. As regras são explícitas e foram escritas a partir dos padrões observados, para não apagar frases de conteúdo.
3. **Normalização**: Unicode NFC, `&nbsp;` → espaço, espaços colapsados. **Mantive maiúsculas, acentos, números e pontuação** no `texto_limpo`. O modelo de embeddings se beneficia do texto natural, e cada etapa aplica a normalização de que precisa (o TF-IDF faz *lowercase*, remove acentos e ignora números).
4. **Duplicatas**: detectadas por título igual ou similaridade de texto ≥ 0,90. Mantenho a versão original (não "Replicado de") e marco a cópia com `duplicata_de`. Isso é essencial na Etapa 4: se a mesma notícia caísse no treino e no teste, a avaliação ficaria inflada. Na busca, a mesma notícia ocuparia duas das três posições.
5. **Texto insuficiente**: o id 47 (`Dólar.`, 1 palavra; o próximo menor texto tem 45) é marcado e excluído da busca e do classificador.
6. **Campos derivados**: `texto_completo` = título + corpo. O título é a frase mais informativa de uma notícia e é ela que os modelos usam. `fonte_original` separa o prefixo "Replicado de".

**Nada é apagado do arquivo de saída.** As 63 notícias ficam em `dados/noticias_limpas.json`/`.csv` com as colunas `usar` e `motivo_exclusao`, para que a decisão seja auditável. Resultado: **60 notícias válidas**, sendo **48 rotuladas** (exatamente 8 por classe) e **12 sem categoria**. Os textos limpos têm de 45 a 75 palavras (mediana 60).

---

## Etapa 2 — Embeddings

**Modelo escolhido: [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base)** (278M parâmetros, vetores de 768 dimensões).

Por quê:

- **Treinado para busca (*retrieval*)**, não só para similaridade de paráfrases. Os modelos E5 usam prefixos diferentes para consulta (`query:`) e documento (`passage:`). Isso combina com o nosso caso assimétrico: consultas curtas contra parágrafos de notícia. O código aplica os prefixos automaticamente.
- **Multilíngue, com português no treino.** Modelos só em inglês (como `all-MiniLM-L6-v2`) tokenizam mal o português e perdem muito. Modelos em português sem ajuste para similaridade de sentenças (como o BERTimbau puro) geram embeddings ruins para busca.
- **Roda na máquina de quem avalia**: é aberto (licença MIT), não precisa de chave e usa só CPU. Codificar 60 notícias leva poucos segundos.
- **Equilíbrio entre qualidade e custo.** Considerei o `paraphrase-multilingual-MiniLM-L12-v2` (mais leve, ~470 MB, mas treinado para paráfrase simétrica e com contexto de 128 tokens) e o `BAAI/bge-m3` (mais forte, mas ~2,2 GB e mais lento). O E5-base fica no meio, e o modelo é um parâmetro (`--modelo`) para quem quiser comparar.

Os vetores são normalizados (norma L2 = 1), então o produto escalar é a similaridade de cosseno.

Nenhum texto é truncado: com o tokenizer do E5, os textos (já com o prefixo `passage:`) têm de 88 a 139 tokens, bem abaixo do limite de 512. Vale notar que 139 passa do limite de 128 tokens do MiniLM, mais um motivo para não usá-lo aqui.

---

## Etapa 3 — Busca semântica

`MotorBusca.buscar(consulta, k=3)` gera o embedding da consulta (com prefixo `query:`), calcula o cosseno contra as 60 notícias e devolve as *k* mais próximas com o score. Para ter um ponto de comparação, o relatório inclui também um **baseline lexical** (TF-IDF + cosseno), que só encontra notícias que compartilham palavras com a consulta.

### Resultados (top-3, score = cosseno)

**"déficit fiscal e endividamento do governo"**

| # | Score | id | Categoria | Título |
|---|---|---|---|---|
| 1 | 0,8588 | 57 | Contas Públicas | Governo bloqueia R$ 15 bilhões do Orçamento para cumprir meta fiscal |
| 2 | 0,8551 | 40 | Contas Públicas | Governo central tem déficit primário de R$ 18,4 bilhões em maio |
| 3 | 0,8521 | 39 | Contas Públicas | Projeção de déficit primário para 2025 sobe para 0,7% do PIB… |

Faz sentido: as três são de Contas Públicas. O TF-IDF devolve as mesmas três (em outra ordem), porque a query compartilha *déficit* e *governo* com elas. É a query fácil.

**"queda da atividade industrial"**

| # | Score | id | Categoria | Título |
|---|---|---|---|---|
| 1 | 0,8855 | 48 | Atividade Econômica | Produção industrial recua 0,9% em abril e interrompe sequência de altas |
| 2 | 0,8744 | 63 | Mercado de Trabalho | Indústria fecha vagas em dois meses seguidos, mostram dados do Caged |
| 3 | 0,8501 | 42 | — | IPA agropecuário recua e reduz pressão sobre os preços ao consumidor |

O 1º lugar é exatamente a notícia certa, e o 2º (a indústria fecha vagas) é uma leitura razoável de "queda da atividade industrial", mesmo estando rotulada como Trabalho. O 3º é o resultado **surpreendente**: uma notícia de preços agrícolas, que entra pelo sentido de "recuo/queda" e não pelo de "indústria". O TF-IDF acerta o 1º (id 48) e traz o IBC-Br (id 43) e a queda das importações de bens de capital (id 38), que casam com *atividade* e *queda*.

**"valorização do dólar e impacto nas exportações"**

| # | Score | id | Categoria | Título |
|---|---|---|---|---|
| 1 | 0,8401 | 6 | Setor Externo e Câmbio | Real tem a maior desvalorização entre moedas emergentes em 2024 |
| 2 | 0,8348 | 22 | — | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior |
| 3 | 0,8303 | 24 | Setor Externo e Câmbio | Balança comercial tem superávit de US$ 8,3 bilhões em agosto |

Aqui aparece o ganho semântico: o 1º lugar fala de **desvalorização do real**, que é o mesmo fenômeno da "valorização do dólar" dito com outras palavras, e o TF-IDF não o encontra. Os três são de Setor Externo e Câmbio (o id 22 não tem rótulo, mas é claramente do tema). O TF-IDF acha o id 22 pela palavra *dólar* e o id 18 (exportações de petróleo) por *exportações*, e completa com as reservas internacionais (id 7), que pouco têm a ver.

**"poder de compra do salário do brasileiro"** (query própria)

| # | Score | id | Categoria | Título |
|---|---|---|---|---|
| 1 | 0,8270 | 49 | Mercado de Trabalho | Rendimento médio real dos trabalhadores atinge o maior valor da série |
| 2 | 0,8253 | 29 | — | Número de trabalhadores por aplicativo passa de 1,7 milhão, aponta IBGE |
| 3 | 0,8208 | 7 | Setor Externo e Câmbio | Reservas internacionais sobem para US$ 361 bilhões após leilões do Banco Central |

Escolhi uma consulta **sem nenhuma palavra em comum** com a notícia que deveria aparecer, que fala em "rendimento médio real". O modelo passou no teste principal: o 1º lugar é essa notícia. O TF-IDF falha por completo e devolve gastos previdenciários (id 17), taxa de investimento (id 44) e reservas (id 7), casando palavras soltas. Mas o resto do top-3 semântico é fraco: o id 29 é do tema trabalho, mas não de salário, e o id 7 (reservas) não tem relação nenhuma. A notícia de reajustes salariais acima da inflação (id 23), que seria uma boa 2ª resposta, ficou de fora.

**Sobre a escala dos scores.** Todos os cossenos ficam entre 0,82 e 0,89, e a diferença entre o 1º e o 3º lugar é de poucos centésimos. Isso é característico do E5: os embeddings ocupam uma região estreita do espaço, então até notícias sem relação têm cosseno alto (o id 7, irrelevante, tem 0,82). **O que importa é a ordem, não o valor absoluto.** Um corte fixo como "score > 0,8 = relevante" não funcionaria. Os scores do TF-IDF (0,09 a 0,27) estão em outra escala e não são comparáveis com os do E5.

A avaliação acima é por inspeção: são só 4 consultas, julgadas por uma pessoa. Serve de orientação, não de benchmark. As tabelas completas, com o baseline TF-IDF, estão em `resultados/busca_semantica.md`.

---

## Etapa 4 — Classificação de temas

### Desenho da avaliação

- **Dados**: 48 notícias rotuladas e únicas, 6 classes com 8 exemplos cada. As duplicatas foram removidas *antes* da validação para não vazar a mesma notícia entre treino e teste.
- **Validação cruzada estratificada repetida (4 folds × 20 repetições = 80 avaliações).** Com 48 exemplos, um único *train/test split* teria 10–12 notícias de teste e o resultado dependeria da sorte do sorteio. Com 4 folds estratificados, cada teste tem exatamente 2 notícias por classe e o treino tem 6 por classe. Repetir 20 vezes com embaralhamentos diferentes estabiliza a média. Reporto a média e o desvio entre folds, que mostra o quanto o resultado oscila.
- **Validação cruzada aninhada para escolher o modelo.** A busca em grade (SVM linear × Regressão Logística × Complement Naive Bayes, regularização e n-gramas 1 ou 1–2) roda **só dentro do treino** de cada fold externo. A nota do fold externo mede, portanto, o *procedimento completo* de escolha + treino, sem o otimismo de escolher o melhor modelo olhando o próprio teste. **Essa é a estimativa que considero honesta.**
- **Métricas**: **F1-macro** como principal, porque dá o mesmo peso a todas as classes e penaliza o modelo que acerta bem as fáceis e ignora uma difícil. Também reporto a acurácia (as classes estão balanceadas, então ela é interpretável), precisão/recall por classe e a matriz de confusão. Um **baseline** (prever sempre a mesma classe) mostra o piso: 16,7% de acurácia.
- **Pré-processamento do TF-IDF**: minúsculas, sem acentos, stopwords em português (lista embutida, mais termos de "linguagem de agência" como *segundo*, *informou*), só tokens alfabéticos (números como "0,5%" ou "2024" não definem tema) e `sublinear_tf`.

### Resultados

| Modelo | F1-macro (média ± dp entre folds) | Acurácia |
|---|---|---|
| Baseline (classe mais frequente) | 0,048 ± 0,000 | 0,167 |
| TF-IDF + Complement Naive Bayes | 0,789 ± 0,110 | 0,803 |
| TF-IDF + Regressão Logística | 0,793 ± 0,106 | 0,805 |
| TF-IDF + SVM linear | 0,790 ± 0,108 | 0,802 |
| TF-IDF (1–2 gramas) + SVM linear | 0,793 ± 0,112 | 0,807 |
| **Busca em grade com CV aninhada (estimativa final)** | **0,776 ± 0,112** | **0,792** |

**Bônus — outras representações** (mesma CV estratificada 4 × 20, mesmos folds):

| Modelo | F1-macro (média ± dp entre folds) | Acurácia |
|---|---|---|
| TF-IDF de caracteres (3–5) + SVM linear | 0,793 ± 0,116 | 0,810 |
| **Embeddings E5 (Etapa 2) + Regressão Logística (C=10)** | **0,908 ± 0,094** | **0,915** |

Os n-gramas de caracteres empatam com o TF-IDF de palavras: capturar radicais não ajuda. Já os **embeddings do E5 sobem o F1-macro de ~0,79 para 0,91**, com desvio menor. Como eles chegaram bem acima, não foi preciso testar escalonamento ou outro C. Dois cuidados na leitura: (1) a comparação justa é com as linhas de hiperparâmetro fixo (0,79), e não com a CV aninhada (0,78), porque o C=10 dos embeddings não passou por seleção; (2) a diferença (~0,11) é da ordem de um desvio-padrão entre folds, então é um sinal forte, mas não uma prova com 48 notícias. Faz sentido que os embeddings ajudem: eles já "sabem" que *IBC-Br*, *PIB* e *produção industrial* são do mesmo campo, enquanto o TF-IDF precisa ver cada palavra no treino, o que com 8 exemplos por classe raramente acontece. Mantive o TF-IDF como modelo entregue porque era o pedido da Etapa 4 e porque é interpretável (os termos de peso explicam cada erro). A seguir, uso os embeddings como segunda opinião.

**Leitura**: o classificador acerta **cerca de 4 em cada 5 notícias**, muito acima do acaso (1 em 6). Os quatro modelos lineares empatam: as diferenças (0,79 × 0,79) são muito menores que o desvio entre folds (±0,11). Por isso a busca em grade alterna entre eles conforme o fold, e não faz sentido dizer que um é "o melhor". A estimativa aninhada fica um pouco abaixo (0,78) justamente porque desconta o otimismo da seleção. O modelo final, ajustado pela mesma busca em grade nas 48 notícias, é uma **Regressão Logística (C=1) com unigramas**.

### Onde o modelo erra

Desempenho por classe (CV aninhada, previsões somadas nas 20 repetições):

| Classe | Precisão | Recall | F1 |
|---|---|---|---|
| Política Monetária | 0,83 | 0,97 | 0,90 |
| Contas Públicas | 0,92 | 0,86 | 0,89 |
| Setor Externo e Câmbio | 0,94 | 0,78 | 0,85 |
| Mercado de Trabalho | 0,82 | 0,82 | 0,82 |
| Inflação | 0,70 | 0,88 | 0,78 |
| **Atividade Econômica** | **0,53** | **0,43** | **0,48** |

Matriz de confusão (linhas = real, colunas = previsto; soma das 20 repetições, 160 previsões por classe):

| real \ previsto | Atividade | Contas | Inflação | Trabalho | Pol. Mon. | Externo |
|---|---|---|---|---|---|---|
| Atividade Econômica | **69** | 6 | 40 | 19 | 19 | 7 |
| Contas Públicas | 16 | **138** | 0 | 3 | 2 | 1 |
| Inflação | 16 | 0 | **141** | 3 | 0 | 0 |
| Mercado de Trabalho | 9 | 0 | 19 | **131** | 1 | 0 |
| Política Monetária | 0 | 3 | 0 | 1 | **156** | 0 |
| Setor Externo e Câmbio | 20 | 3 | 0 | 3 | 9 | **125** |

Notícias que o modelo erra sistematicamente (% de vezes em que foram classificadas errado ao cair no teste):

| id | % erro | Real → Previsto | Título | Por que erra |
|---|---|---|---|---|
| 23 | 100% | Trabalho → Inflação | Reajustes salariais… superam a **inflação**… | O texto fala de INPC, inflação e "pressões salariais na inflação de serviços". O tema é ambíguo de verdade. |
| 43 | 100% | Atividade → Pol. Monetária | IBC-Br indica expansão… | O IBC-Br é "do **Banco Central**", e o texto cita "autoridade monetária" e "juros elevados". |
| 38 | 100% | Externo → Atividade | Importações de bens de capital caem… | Fala de "indústria de transformação" e "parque industrial". |
| 48 | 100% | Atividade → Inflação | Produção industrial recua 0,9%… | Texto curto, e os verbos de variação ("recua", "queda", "altas") são o vocabulário mais comum das notícias de preços. |
| 35 | 85% | Contas → Atividade | Reforma tributária… | O vocabulário (IBS, CBS, alíquota, Senado) não aparece em nenhuma outra notícia do treino. |
| 55, 44 | 80% | Atividade → Inflação / Trabalho | Volume de serviços; Taxa de investimento | Mesmo problema da classe Atividade descrito abaixo. |

O padrão é claro: **"Atividade Econômica" é uma classe "guarda-chuva"**. Ela reúne PIB, indústria, serviços, varejo, safra agrícola, investimento e índices de confiança, e com 8 exemplos não há vocabulário próprio que a defina (os termos de maior peso são *pib*, *indústria*, *capacidade*, *produção*). Ela absorve e cede erros para todas as outras classes. Já Política Monetária (*selic*, *copom*) e Contas Públicas (*primário*, *déficit*, *tesouro*) têm termos quase exclusivos e são acertadas com facilidade. Parte dos "erros" também reflete **ambiguidade real dos rótulos**: uma notícia sobre reajuste salarial acima da inflação poderia, com razão, estar em Inflação.

### Previsões (`previsoes.csv`)

| id | Título | Categoria prevista | Confiança* | Margem* |
|---|---|---|---|---|
| 4 | Vendas no varejo avançam 0,7% em julho… | Atividade Econômica | 0,20 | 0,02 |
| 16 | Juros futuros sobem após fala de dirigente do BC | Política Monetária | 0,30 | 0,15 |
| 22 | Dólar fecha acima de R$ 5,50… | Setor Externo e Câmbio | 0,24 | 0,08 |
| 27 | Tesouro capta R$ 31 bilhões em leilão de títulos… | Contas Públicas | 0,24 | 0,09 |
| 29 | Trabalhadores por aplicativo passam de 1,7 milhão | Mercado de Trabalho | 0,27 | 0,11 |
| 31 | Confiança do comércio cai pelo segundo mês… | Atividade Econômica | 0,21 | 0,01 |
| 33 | Taxa de desocupação cai para 6,6%… | Mercado de Trabalho | 0,27 | 0,07 |
| 37 | Fed mantém juros e Copom avalia impacto… | Política Monetária | 0,29 | 0,13 |
| 41 | INCC-M sobe 0,62%… | Inflação | 0,25 | 0,08 |
| 42 | IPA agropecuário recua… | Inflação | 0,25 | 0,10 |
| 60 | Dívida bruta do governo geral sobe para 78,1% do PIB | Contas Públicas | 0,24 | 0,05 |
| 61 | BC faz leilão de linha de US$ 2 bi para conter volatilidade do câmbio | Setor Externo e Câmbio | 0,24 | 0,05 |
| 47 | Nota curta ("Dólar.") | — (não classificada: texto insuficiente) | — | — |

\* *Confiança* é a probabilidade da classe prevista e *margem* é a diferença para a segunda colocada. Os valores absolutos são baixos (~0,2–0,3 entre 6 classes) porque a Regressão Logística com C=1 é bem regularizada para 48 exemplos e **não está calibrada**: não há dados para calibrar. Use esses números só para **ordenar** a confiança entre as previsões, não como probabilidade real.

**Segunda opinião com embeddings.** Treinei também o classificador de embeddings do bônus nas 48 notícias e comparei as previsões dos dois (coluna `modelos_concordam` do `previsoes.csv`). Eles **concordam em 9 das 12**. As 3 divergências são justamente casos de margem baixa no TF-IDF:

| id | TF-IDF (margem) | Embeddings |
|---|---|---|
| 4 (vendas no varejo) | Atividade Econômica (0,02) | Inflação |
| 31 (confiança do comércio) | Atividade Econômica (0,01) | Inflação |
| 61 (leilão de linha do BC) | Setor Externo e Câmbio (0,05) | Política Monetária |

Para os ids 4 e 31, considero o TF-IDF correto: varejo e confiança são Atividade. Os embeddings repetem ali a confusão Atividade → Inflação vista na matriz. O id 61 é ambíguo de verdade, como discuto abaixo.

### O quanto confio nessas previsões

- **Confio razoavelmente no conjunto.** Conferi as 12 previsões lendo as notícias, e todas são classificações que um analista defenderia. Isso é coerente com a taxa de acerto estimada (~80%), mas, com 12 casos, o número de erros esperado é de 2 a 3, então a conferência manual também não prova muito.
- **As de menor confiança são exatamente as previsíveis**: ids 4 (varejo) e 31 (confiança do comércio), ambos previstos como Atividade Econômica, a classe mais fraca, com margem quase zero sobre a 2ª opção. Os ids 60 e 61 também têm margem pequena. O 61 (intervenção do BC no câmbio) é genuinamente ambíguo entre Setor Externo e Política Monetária. No acervo rotulado, porém, uma notícia parecida (id 7, leilões e reservas) está em Setor Externo, o que apoia a previsão.
- **Não confiaria nesse modelo sem revisão humana em produção.** A variância entre folds é alta (±0,11), cada classe tem só 8 exemplos e uma classe inteira (Atividade) acerta menos da metade. O uso que eu daria hoje é de **sugestão de tema para um revisor**, priorizando a revisão pelas previsões de menor margem.

---

## Avaliação crítica

**O que funcionou**

- A inspeção manual antes do código: encontrou o vazamento do "Leia também", as duplicatas e o registro vazio, três problemas que teriam distorcido a busca e a avaliação sem gerar nenhum erro visível.
- Avaliação robusta para poucos dados: CV estratificada repetida com validação aninhada e baseline deixa claro o tamanho real do ganho e da incerteza.
- O TF-IDF com modelo linear já resolve bem as classes com vocabulário próprio (Política Monetária, Contas Públicas, Setor Externo).
- A busca semântica encontra notícias pelo sentido, sem depender das palavras: "valorização do dólar" → "desvalorização do real", e "poder de compra do salário" → "rendimento médio real", onde o TF-IDF falha.
- Como representação para classificar, os embeddings do E5 superam o TF-IDF (F1-macro 0,91 × 0,79), e a discordância entre os dois modelos aponta as previsões que pedem revisão.

**O que não funcionou / limitações**

- A classe **Atividade Econômica** (F1 ≈ 0,48) não tem vocabulário próprio suficiente com 8 exemplos.
- **Escolher entre modelos é impossível com esse volume**: as diferenças entre NB, SVM e Regressão Logística estão dentro do ruído.
- Os scores de confiança não são probabilidades calibradas.
- As regras de limpeza foram escritas para os padrões *deste* conjunto. Uma fonte nova com outro formato de cabeçalho passaria sem ser tratada (por isso as regras ficam centralizadas e são fáceis de estender).
- Na busca, os scores do E5 são comprimidos (0,82–0,89): notícias irrelevantes têm cosseno quase igual ao das relevantes (o id 7 aparece no top-3 da query de salário). Não dá para usar um limiar fixo de relevância, e o 2º e o 3º lugares às vezes são ruído.
- A avaliação da busca é qualitativa: 4 consultas julgadas por uma pessoa, sem métricas de ranking.

**O que eu faria com mais tempo**

1. **Mais dados rotulados**, priorizando Atividade Econômica, ou rever a taxonomia (separar "Indústria", "Serviços e Comércio" e "Agro", por exemplo). Acrescentaria ainda *active learning*: rotular primeiro as notícias de menor margem.
2. **Classificação multirrótulo**: várias notícias pertencem legitimamente a dois temas (salário × inflação, IBC-Br × política monetária).
3. **Busca híbrida** (BM25 + embeddings com fusão de rankings) e *re-ranking* com um *cross-encoder*, avaliados com um pequeno conjunto de consultas com relevância anotada (MRR, nDCG@3) em vez de só inspeção visual.
4. Testar ***few-shot* com embeddings** (SetFit) e um modelo de embeddings maior (bge-m3), além de **calibrar** as probabilidades quando houver dados suficientes.
5. Testes automatizados para as regras de limpeza (um caso para cada padrão de boilerplate).
