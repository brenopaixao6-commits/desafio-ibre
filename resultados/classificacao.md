# Resultados da classificação

Validação: StratifiedKFold 4 folds × 20 repetições (80 avaliações; cada teste = 12 notícias, 2 por classe).

## Comparação de modelos

| Modelo | F1-macro (média ± dp) | Acurácia |
|---|---|---|
| Baseline (classe mais frequente) | 0.048 ± 0.000 | 0.167 |
| TF-IDF + Complement Naive Bayes | 0.789 ± 0.110 | 0.803 |
| TF-IDF + Regressão Logística | 0.793 ± 0.106 | 0.805 |
| TF-IDF + SVM linear | 0.790 ± 0.108 | 0.802 |
| TF-IDF (1-2 gramas) + SVM linear | 0.793 ± 0.112 | 0.807 |
| TF-IDF caracteres + SVM linear [bônus] | 0.793 ± 0.116 | 0.810 |
| **Busca em grade, CV aninhada (estimativa final)** | **0.776 ± 0.112** | **0.792** |
| [bônus] Embeddings (Etapa 2) + Regressão Logística | 0.908 ± 0.094 | 0.915 |

Modelo final: **LogisticRegression (C=1), TF-IDF ngram=(1, 1)**

Escolhas da busca em grade nos folds externos: ComplementNB, ngram=(1, 2): 27, ComplementNB, ngram=(1, 1): 23, LinearSVC, ngram=(1, 2): 12, LogisticRegression, ngram=(1, 2): 8, LinearSVC, ngram=(1, 1): 6, LogisticRegression, ngram=(1, 1): 4

## Desempenho por classe (CV aninhada, previsões agregadas)

| Classe | Precisão | Recall | F1 |
|---|---|---|---|
| Atividade Econômica | 0.53 | 0.43 | 0.48 |
| Contas Públicas | 0.92 | 0.86 | 0.89 |
| Inflação | 0.70 | 0.88 | 0.78 |
| Mercado de Trabalho | 0.82 | 0.82 | 0.82 |
| Política Monetária | 0.83 | 0.97 | 0.90 |
| Setor Externo e Câmbio | 0.94 | 0.78 | 0.85 |

## Matriz de confusão (linhas = real, colunas = previsto; soma das 20 repetições)

| real \ previsto | Atividade | Contas | Inflação | Mercado | Política | Setor |
|---|---|---|---|---|---|---|
| Atividade Econômica | 69 | 6 | 40 | 19 | 19 | 7 |
| Contas Públicas | 16 | 138 | 0 | 3 | 2 | 1 |
| Inflação | 16 | 0 | 141 | 3 | 0 | 0 |
| Mercado de Trabalho | 9 | 0 | 19 | 131 | 1 | 0 |
| Política Monetária | 0 | 3 | 0 | 1 | 156 | 0 |
| Setor Externo e Câmbio | 20 | 3 | 0 | 3 | 9 | 125 |

## Notícias mais confundidas

| id | % erro | Real | Confundida com | Título |
|---|---|---|---|---|
| 23 | 100% | Mercado de Trabalho | Inflação | Reajustes salariais em negociações coletivas superam a inflação pelo décimo mês seguido |
| 38 | 100% | Setor Externo e Câmbio | Atividade Econômica | Importações de bens de capital caem 5% e refletem juros elevados |
| 43 | 100% | Atividade Econômica | Política Monetária | IBC-Br indica expansão de 0,3% da atividade econômica em setembro |
| 48 | 100% | Atividade Econômica | Inflação | Produção industrial recua 0,9% em abril e interrompe sequência de altas |
| 35 | 85% | Contas Públicas | Atividade Econômica | Câmara aprova regulamentação da reforma tributária e define alíquota de referência |
| 55 | 80% | Atividade Econômica | Inflação | Volume de serviços sobe 0,5% em agosto e atinge patamar recorde |
| 44 | 80% | Atividade Econômica | Mercado de Trabalho | Taxa de investimento atinge 17,8% do PIB e acende otimismo sobre a oferta |
| 6 | 75% | Setor Externo e Câmbio | Política Monetária | Real tem a maior desvalorização entre moedas emergentes em 2024 |
| 8 | 75% | Inflação | Atividade Econômica | Expectativa de inflação dos consumidores recua em setembro, aponta sondagem |
| 34 | 35% | Atividade Econômica | Contas Públicas | Safra recorde de soja eleva a projeção de crescimento do PIB agropecuário |
| 19 | 30% | Atividade Econômica | Inflação | Confiança da indústria sobe 1,6 ponto em outubro, aponta FGV IBRE |
| 62 | 25% | Mercado de Trabalho | Atividade Econômica | Desemprego entre mulheres é 2,8 pontos percentuais maior do que entre homens |

## Termos de maior peso por classe (modelo final)

- **Atividade Econômica**: pib, industria, capacidade, nivel, trimestre, producao, cresceu, instalada
- **Contas Públicas**: primario, deficit, governo, bilhoes, despesas, arrecadacao, tesouro, federal
- **Inflação**: precos, ipca, indice, inflacao, consumidor, alimentos, consumidores, alta
- **Mercado de Trabalho**: vagas, trabalho, trabalhadores, formais, caged, mil, salariais, saldo
- **Política Monetária**: selic, copom, expectativas, monetaria, banco, politica, central, ciclo
- **Setor Externo e Câmbio**: us, bilhoes, pais, exportacoes, importacoes, principais, petroleo, acumulado

## Previsões

|   id | categoria_prevista     |   confianca |   margem_2a_classe | titulo                                                                                | previsao_embeddings    | modelos_concordam   | observacao                           |
|-----:|:-----------------------|------------:|-------------------:|:--------------------------------------------------------------------------------------|:-----------------------|:--------------------|:-------------------------------------|
|    4 | Atividade Econômica    |       0.199 |              0.023 | Vendas no varejo avançam 0,7% em julho com impulso do comércio de supermercados       | Inflação               | False               |                                      |
|   16 | Política Monetária     |       0.302 |              0.153 | Juros futuros sobem após fala de dirigente do Banco Central                           | Política Monetária     | True                |                                      |
|   22 | Setor Externo e Câmbio |       0.24  |              0.075 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior                          | Setor Externo e Câmbio | True                |                                      |
|   27 | Contas Públicas        |       0.244 |              0.088 | Tesouro capta R$ 31 bilhões em leilão de títulos públicos com alta nas taxas          | Contas Públicas        | True                |                                      |
|   29 | Mercado de Trabalho    |       0.268 |              0.113 | Número de trabalhadores por aplicativo passa de 1,7 milhão, aponta IBGE               | Mercado de Trabalho    | True                |                                      |
|   31 | Atividade Econômica    |       0.205 |              0.009 | Confiança do comércio cai pelo segundo mês seguido, aponta sondagem                   | Inflação               | False               |                                      |
|   33 | Mercado de Trabalho    |       0.265 |              0.066 | Taxa de desocupação cai para 6,6% no trimestre encerrado em abril                     | Mercado de Trabalho    | True                |                                      |
|   37 | Política Monetária     |       0.293 |              0.126 | Fed mantém juros nos EUA e Copom avalia impacto sobre a política monetária brasileira | Política Monetária     | True                |                                      |
|   41 | Inflação               |       0.25  |              0.081 | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra               | Inflação               | True                |                                      |
|   42 | Inflação               |       0.252 |              0.095 | IPA agropecuário recua e reduz pressão sobre os preços ao consumidor                  | Inflação               | True                |                                      |
|   47 |                        |             |                    | Nota curta                                                                            |                        |                     | não classificada: texto_insuficiente |
|   60 | Contas Públicas        |       0.236 |              0.045 | Dívida bruta do governo geral sobe para 78,1% do PIB                                  | Contas Públicas        | True                |                                      |
|   61 | Setor Externo e Câmbio |       0.242 |              0.049 | Banco Central faz leilão de linha de US$ 2 bilhões para conter volatilidade do câmbio | Política Monetária     | False               |                                      |