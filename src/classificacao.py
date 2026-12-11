"""Etapa 4 — Classificação de temas com TF-IDF + scikit-learn.

Desenho da avaliação (detalhado no README):
  * 48 notícias rotuladas e únicas (duplicatas removidas na Etapa 1 para não
    vazar a mesma notícia entre treino e teste), 8 por classe, 6 classes.
  * Validação cruzada estratificada repetida (4 folds x 20 repetições):
    cada teste tem 12 notícias (2 por classe) e a média de 80 avaliações
    reduz a variância de um conjunto tão pequeno.
  * Métrica principal: F1-macro (todas as classes pesam igual). Também
    reportamos acurácia e um baseline (DummyClassifier) para referência.
  * Validação cruzada ANINHADA para a escolha de modelo/hiperparâmetros:
    a busca em grade roda só dentro do treino de cada fold externo, então
    a nota final não é inflada pela própria escolha do modelo.

Saídas:
  resultados/previsoes.csv              id, categoria_prevista, confianca, ...
  resultados/metricas_classificacao.json
  resultados/classificacao.md            relatório (tabelas, matriz de confusão, erros)
"""
from __future__ import annotations

import json
import warnings
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from limpeza import RAIZ, carregar_limpos
from stopwords_pt import STOPWORDS_PT

warnings.filterwarnings("ignore", category=UserWarning)  # avisos de stop_words do sklearn

SEED = 42
N_SPLITS, N_REPEATS = 4, 20
DIR_RES = RAIZ / "resultados"


# ---------------------------------------------------------------------------
# Representações e modelos
# ---------------------------------------------------------------------------
def tfidf_palavras(ngram=(1, 1)) -> TfidfVectorizer:
    return TfidfVectorizer(
        strip_accents="unicode", lowercase=True, stop_words=sorted(STOPWORDS_PT),
        token_pattern=r"(?u)\b[^\W\d_]{2,}\b",  # só palavras: números (0,5%, 2024) não definem tema
        ngram_range=ngram, sublinear_tf=True, min_df=1,
    )


def tfidf_caracteres() -> TfidfVectorizer:
    # n-gramas de caracteres capturam radicais (inflação/inflacionária, export/exportações)
    return TfidfVectorizer(strip_accents="unicode", lowercase=True, analyzer="char_wb",
                           ngram_range=(3, 5), sublinear_tf=True, min_df=2)


def candidatos() -> dict[str, Pipeline]:
    """Pipelines com hiperparâmetros 'razoáveis' — comparados em CV simples."""
    return {
        "Baseline (classe mais frequente)": Pipeline([("tfidf", tfidf_palavras()),
                                                      ("clf", DummyClassifier(strategy="most_frequent"))]),
        "TF-IDF + Complement Naive Bayes": Pipeline([("tfidf", tfidf_palavras()),
                                                     ("clf", ComplementNB(alpha=0.3))]),
        "TF-IDF + Regressão Logística": Pipeline([("tfidf", tfidf_palavras()),
                                                  ("clf", LogisticRegression(C=10, max_iter=5000))]),
        "TF-IDF + SVM linear": Pipeline([("tfidf", tfidf_palavras()),
                                         ("clf", LinearSVC(C=1.0))]),
        "TF-IDF (1-2 gramas) + SVM linear": Pipeline([("tfidf", tfidf_palavras((1, 2))),
                                                      ("clf", LinearSVC(C=1.0))]),
        "TF-IDF caracteres + SVM linear [bônus]": Pipeline([("tfidf", tfidf_caracteres()),
                                                            ("clf", LinearSVC(C=1.0))]),
    }


def busca_em_grade() -> GridSearchCV:
    """Espaço de busca usado DENTRO da validação aninhada e no ajuste final."""
    pipe = Pipeline([("tfidf", tfidf_palavras()), ("clf", LinearSVC())])
    grade = [
        {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf": [LinearSVC()], "clf__C": [0.1, 1, 10]},
        {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf": [LogisticRegression(max_iter=5000)],
         "clf__C": [1, 10, 100]},
        {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf": [ComplementNB()], "clf__alpha": [0.1, 0.3, 1.0]},
    ]
    return GridSearchCV(pipe, grade, scoring="f1_macro",
                        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED), n_jobs=-1)


# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------
def avaliar(modelo, X: pd.Series, y: pd.Series, ids: pd.Series) -> dict:
    """CV estratificada repetida. Devolve métricas por fold e as previsões por notícia."""
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    f1s, accs, por_repeticao = [], [], defaultdict(list)
    y_true_all, y_pred_all = [], []
    previsoes_por_id: dict[int, list[str]] = defaultdict(list)
    escolhas = Counter()
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        m = clone(modelo).fit(X.iloc[tr], y.iloc[tr])
        if isinstance(m, GridSearchCV):
            p = m.best_params_
            escolhas[f"{type(p['clf']).__name__}, ngram={p['tfidf__ngram_range']}"] += 1
        pred = m.predict(X.iloc[te])
        f1s.append(f1_score(y.iloc[te], pred, average="macro", zero_division=0))
        accs.append(accuracy_score(y.iloc[te], pred))
        por_repeticao[i // N_SPLITS].append(f1s[-1])
        y_true_all += y.iloc[te].tolist()
        y_pred_all += list(pred)
        for id_, pr in zip(ids.iloc[te], pred):
            previsoes_por_id[int(id_)].append(pr)
    medias_rep = [np.mean(v) for v in por_repeticao.values()]
    return {
        "f1_macro_media": float(np.mean(f1s)), "f1_macro_dp_folds": float(np.std(f1s)),
        "f1_macro_dp_repeticoes": float(np.std(medias_rep)),
        "acuracia_media": float(np.mean(accs)), "acuracia_dp_folds": float(np.std(accs)),
        "f1_macro_min_fold": float(np.min(f1s)), "f1_macro_max_fold": float(np.max(f1s)),
        "_y_true": y_true_all, "_y_pred": y_pred_all, "_prev_por_id": previsoes_por_id,
        "_escolhas": escolhas,
    }


def analise_erros(df_rot: pd.DataFrame, prev_por_id: dict[int, list[str]]) -> pd.DataFrame:
    linhas = []
    for r in df_rot.itertuples():
        prevs = prev_por_id[int(r.id)]
        erradas = [p for p in prevs if p != r.categoria]
        if erradas:
            mais_comum, _ = Counter(erradas).most_common(1)[0]
            linhas.append({"id": r.id, "titulo": r.titulo, "categoria_real": r.categoria,
                           "confundida_com": mais_comum,
                           "taxa_erro": len(erradas) / len(prevs)})
    return pd.DataFrame(linhas).sort_values("taxa_erro", ascending=False).reset_index(drop=True)


def termos_mais_fortes(pipe: Pipeline, n: int = 8) -> dict[str, list[str]]:
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    nomes = np.array(vec.get_feature_names_out())
    pesos = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    return {c: nomes[np.argsort(-pesos[i])[:n]].tolist() for i, c in enumerate(clf.classes_)}


def confianca(pipe: Pipeline, X: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Score de confiança em [0,1] e margem entre a 1ª e a 2ª classe.

    Para SVM usamos softmax das distâncias ao hiperplano (escala relativa,
    não é probabilidade calibrada — com 48 exemplos não há dados para calibrar).
    """
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        prob = pipe.predict_proba(X)
    else:
        d = pipe.decision_function(X)
        e = np.exp(d - d.max(axis=1, keepdims=True))
        prob = e / e.sum(axis=1, keepdims=True)
    ordenado = np.sort(prob, axis=1)
    return ordenado[:, -1], ordenado[:, -1] - ordenado[:, -2]


# ---------------------------------------------------------------------------
# Bônus: embeddings da Etapa 2 como representação
# ---------------------------------------------------------------------------
def avaliar_embeddings(df_rot: pd.DataFrame) -> dict | None:
    try:
        from embeddings import carregar_embeddings
        emb, ids_emb, nome = carregar_embeddings()
    except (FileNotFoundError, OSError):
        return None
    pos = {i: k for k, i in enumerate(ids_emb)}
    Xe = emb[[pos[int(i)] for i in df_rot["id"]]]
    y = df_rot["categoria"].to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    f1s, accs = [], []
    for tr, te in rskf.split(Xe, y):
        m = LogisticRegression(C=10, max_iter=5000).fit(Xe[tr], y[tr])
        p = m.predict(Xe[te])
        f1s.append(f1_score(y[te], p, average="macro", zero_division=0))
        accs.append(accuracy_score(y[te], p))
    return {"modelo_embeddings": nome, "f1_macro_media": float(np.mean(f1s)),
            "f1_macro_dp_folds": float(np.std(f1s)), "acuracia_media": float(np.mean(accs)),
            "_Xe_todos": emb, "_ids": ids_emb}


# ---------------------------------------------------------------------------
def main() -> None:
    df = carregar_limpos(apenas_validos=True)
    rot = df[df["categoria"].notna()].reset_index(drop=True)
    sem = df[df["categoria"].isna()].reset_index(drop=True)
    X, y, ids = rot["texto_completo"], rot["categoria"], rot["id"]
    classes = sorted(y.unique())

    print("=" * 70)
    print("ETAPA 4 — CLASSIFICAÇÃO DE TEMAS")
    print("=" * 70)
    print(f"Rotuladas (treino/avaliação): {len(rot)} | sem categoria (a prever): {len(sem)}")
    print(f"Distribuição: {dict(y.value_counts())}")
    print(f"Validação: StratifiedKFold {N_SPLITS} folds x {N_REPEATS} repetições "
          f"({N_SPLITS * N_REPEATS} avaliações)\n")

    # 1) Comparação de candidatos
    resultados = {}
    for nome, pipe in candidatos().items():
        r = avaliar(pipe, X, y, ids)
        resultados[nome] = r
        print(f"{nome:42s} F1-macro {r['f1_macro_media']:.3f} ± {r['f1_macro_dp_folds']:.3f} | "
              f"acurácia {r['acuracia_media']:.3f}")

    # 2) Validação aninhada da busca em grade (estimativa não-enviesada do procedimento)
    print("\nValidação aninhada (busca em grade dentro de cada fold externo)...")
    aninhada = avaliar(busca_em_grade(), X, y, ids)
    print(f"{'Procedimento completo (CV aninhada)':42s} F1-macro {aninhada['f1_macro_media']:.3f} "
          f"± {aninhada['f1_macro_dp_folds']:.3f} | acurácia {aninhada['acuracia_media']:.3f}")
    print("Modelos escolhidos pelos folds internos:", dict(aninhada["_escolhas"].most_common()))

    # 3) Bônus: embeddings
    res_emb = avaliar_embeddings(rot)
    if res_emb:
        print(f"{'[bônus] Embeddings (Etapa 2) + Regressão Logística':42s} F1-macro "
              f"{res_emb['f1_macro_media']:.3f} ± {res_emb['f1_macro_dp_folds']:.3f} | "
              f"acurácia {res_emb['acuracia_media']:.3f}")
    else:
        print("[bônus] Embeddings não encontrados — rode src/embeddings.py para incluir essa comparação.")

    # 4) Modelo final: mesma busca em grade, agora em todas as 48 notícias
    gs = busca_em_grade().fit(X, y)
    final = gs.best_estimator_
    p = gs.best_params_
    desc_final = (f"{type(p['clf']).__name__} ("
                  + ", ".join(f"{k.split('__')[1]}={v}" for k, v in p.items() if k.startswith("clf__"))
                  + f"), TF-IDF ngram={p['tfidf__ngram_range']}")
    print(f"\nModelo final (grade em todo o conjunto rotulado): {desc_final}")

    # Erros (da CV aninhada, que é a avaliação honesta do modelo que vamos usar)
    cm = confusion_matrix(aninhada["_y_true"], aninhada["_y_pred"], labels=classes)
    rel = classification_report(aninhada["_y_true"], aninhada["_y_pred"], labels=classes,
                                output_dict=True, zero_division=0)
    erros = analise_erros(rot, aninhada["_prev_por_id"])
    print("\nNotícias mais confundidas (fração das vezes em que erraram nos folds de teste):")
    for r in erros.head(8).itertuples():
        print(f"  id {r.id:>2} {r.taxa_erro:>5.0%}  {r.categoria_real} -> {r.confundida_com}: {r.titulo}")

    # 5) Previsões para as notícias sem categoria
    conf, margem = confianca(final, sem["texto_completo"])
    prev = pd.DataFrame({"id": sem["id"].astype(int), "categoria_prevista": final.predict(sem["texto_completo"]),
                         "confianca": conf.round(3), "margem_2a_classe": margem.round(3),
                         "titulo": sem["titulo"]})
    if res_emb:  # concordância com um modelo de representação totalmente diferente
        pos = {i: k for k, i in enumerate(res_emb["_ids"])}
        Xe_rot = res_emb["_Xe_todos"][[pos[int(i)] for i in rot["id"]]]
        Xe_sem = res_emb["_Xe_todos"][[pos[int(i)] for i in sem["id"]]]
        m_emb = LogisticRegression(C=10, max_iter=5000).fit(Xe_rot, y)
        prev["previsao_embeddings"] = m_emb.predict(Xe_sem)
        prev["modelos_concordam"] = prev["previsao_embeddings"] == prev["categoria_prevista"]

    # id 47 ("Dólar.") também está sem categoria, mas foi excluído na limpeza:
    todos = carregar_limpos(apenas_validos=False)
    excluidos = todos[todos["categoria"].isna() & ~todos["usar"]]
    for r in excluidos.itertuples():
        prev = pd.concat([prev, pd.DataFrame([{"id": int(r.id), "categoria_prevista": "",
                                               "titulo": r.titulo,
                                               "observacao": f"não classificada: {r.motivo_exclusao}"}])],
                         ignore_index=True)
    prev = prev.sort_values("id").reset_index(drop=True)
    DIR_RES.mkdir(exist_ok=True)
    prev.to_csv(DIR_RES / "previsoes.csv", index=False, encoding="utf-8")
    prev.to_csv(RAIZ / "previsoes.csv", index=False, encoding="utf-8")  # cópia na raiz (entregável)

    print("\nPrevisões para as notícias sem categoria:")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(prev.drop(columns=["titulo"]).to_string(index=False))

    # 6) Persistência de métricas e relatório
    limpar = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}  # noqa: E731
    metricas = {
        "validacao": f"RepeatedStratifiedKFold(n_splits={N_SPLITS}, n_repeats={N_REPEATS}, random_state={SEED})",
        "n_rotuladas": len(rot), "n_classes": len(classes),
        "candidatos": {k: limpar(v) for k, v in resultados.items()},
        "cv_aninhada": {**limpar(aninhada), "escolhas_internas": dict(aninhada["_escolhas"])},
        "bonus_embeddings": limpar(res_emb) if res_emb else None,
        "modelo_final": desc_final,
        "termos_por_classe": termos_mais_fortes(final),
        "relatorio_por_classe_cv_aninhada": rel,
        "matriz_confusao_cv_aninhada": {"classes": classes, "matriz": cm.tolist()},
    }
    (DIR_RES / "metricas_classificacao.json").write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    _relatorio_md(resultados, aninhada, res_emb, desc_final, classes, cm, rel, erros,
                  termos_mais_fortes(final), prev)
    print(f"\nArquivos salvos: previsoes.csv, resultados/previsoes.csv, "
          f"resultados/metricas_classificacao.json, resultados/classificacao.md")


def _relatorio_md(resultados, aninhada, res_emb, desc_final, classes, cm, rel, erros, termos, prev):
    abrev = {c: c.split()[0][:10] for c in classes}
    md = ["# Resultados da classificação\n",
          f"Validação: StratifiedKFold {N_SPLITS} folds × {N_REPEATS} repetições "
          f"({N_SPLITS * N_REPEATS} avaliações; cada teste = 12 notícias, 2 por classe).\n",
          "## Comparação de modelos\n",
          "| Modelo | F1-macro (média ± dp) | Acurácia |", "|---|---|---|"]
    for nome, r in resultados.items():
        md.append(f"| {nome} | {r['f1_macro_media']:.3f} ± {r['f1_macro_dp_folds']:.3f} | {r['acuracia_media']:.3f} |")
    md.append(f"| **Busca em grade, CV aninhada (estimativa final)** | **{aninhada['f1_macro_media']:.3f} ± "
              f"{aninhada['f1_macro_dp_folds']:.3f}** | **{aninhada['acuracia_media']:.3f}** |")
    if res_emb:
        md.append(f"| [bônus] Embeddings (Etapa 2) + Regressão Logística | {res_emb['f1_macro_media']:.3f} ± "
                  f"{res_emb['f1_macro_dp_folds']:.3f} | {res_emb['acuracia_media']:.3f} |")
    md += ["", f"Modelo final: **{desc_final}**\n",
           "Escolhas da busca em grade nos folds externos: "
           + ", ".join(f"{k}: {v}" for k, v in aninhada["_escolhas"].most_common()) + "\n",
           "## Desempenho por classe (CV aninhada, previsões agregadas)\n",
           "| Classe | Precisão | Recall | F1 |", "|---|---|---|---|"]
    for c in classes:
        md.append(f"| {c} | {rel[c]['precision']:.2f} | {rel[c]['recall']:.2f} | {rel[c]['f1-score']:.2f} |")
    md += ["", "## Matriz de confusão (linhas = real, colunas = previsto; soma das 20 repetições)\n",
           "| real \\ previsto | " + " | ".join(abrev[c] for c in classes) + " |",
           "|---" * (len(classes) + 1) + "|"]
    for i, c in enumerate(classes):
        md.append(f"| {c} | " + " | ".join(str(v) for v in cm[i]) + " |")
    md += ["", "## Notícias mais confundidas\n", "| id | % erro | Real | Confundida com | Título |",
           "|---|---|---|---|---|"]
    for r in erros.head(12).itertuples():
        md.append(f"| {r.id} | {r.taxa_erro:.0%} | {r.categoria_real} | {r.confundida_com} | {r.titulo} |")
    md += ["", "## Termos de maior peso por classe (modelo final)\n"]
    for c, ts in termos.items():
        md.append(f"- **{c}**: {', '.join(ts)}")
    md += ["", "## Previsões\n", prev.fillna("").to_markdown(index=False) if _tem_tabulate()
           else prev.fillna("").to_string(index=False)]
    (DIR_RES / "classificacao.md").write_text("\n".join(md), encoding="utf-8")


def _tem_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
