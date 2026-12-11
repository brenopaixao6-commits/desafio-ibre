"""Etapa 3 — Motor de busca semântico.

Uso:
    python src/busca.py                      # roda as queries de validação e salva o relatório
    python src/busca.py "minha consulta"     # busca livre (top-3)
    python src/busca.py "consulta" -k 5

O score é a similaridade de cosseno entre o embedding da consulta e o de cada
notícia (como os vetores são normalizados, é o produto escalar).
Para comparação, o relatório também traz um baseline lexical (TF-IDF + cosseno).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from embeddings import carregar_embeddings, gerar_embeddings
from limpeza import RAIZ, carregar_limpos
from stopwords_pt import STOPWORDS_PT

QUERIES_VALIDACAO = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
]
# Query própria: sem nenhuma palavra em comum com as notícias que deveriam aparecer
# ("rendimento médio real", "reajustes acima da inflação") — testa se a busca é de
# fato semântica e não apenas casamento de palavras.
QUERY_PROPRIA = "poder de compra do salário do brasileiro"

ARQ_RELATORIO = RAIZ / "resultados" / "busca_semantica.md"
ARQ_RELATORIO_JSON = RAIZ / "resultados" / "busca_semantica.json"


class MotorBusca:
    def __init__(self) -> None:
        self.df = carregar_limpos(apenas_validos=True).set_index("id", drop=False)
        self.emb, ids, self.modelo = carregar_embeddings()
        if ids != self.df["id"].astype(int).tolist():
            raise RuntimeError("Embeddings desatualizados: rode `python src/embeddings.py` de novo.")

    def buscar(self, consulta: str, k: int = 3) -> pd.DataFrame:
        q = gerar_embeddings([consulta], self.modelo, tipo="query")[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        res = self.df.iloc[top][["id", "titulo", "categoria"]].copy()
        res.insert(0, "posicao", range(1, len(top) + 1))
        res["score"] = scores[top].round(4)
        return res.reset_index(drop=True)


class BuscaLexical:
    """Baseline: TF-IDF + cosseno. Só acha o que compartilha palavras com a consulta."""

    def __init__(self) -> None:
        self.df = carregar_limpos(apenas_validos=True)
        self.vec = TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                   stop_words=sorted(STOPWORDS_PT), sublinear_tf=True,
                                   token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
        self.X = self.vec.fit_transform(self.df["texto_completo"])

    def buscar(self, consulta: str, k: int = 3) -> pd.DataFrame:
        scores = linear_kernel(self.vec.transform([consulta]), self.X).ravel()
        top = np.argsort(-scores)[:k]
        res = self.df.iloc[top][["id", "titulo", "categoria"]].copy()
        res.insert(0, "posicao", range(1, len(top) + 1))
        res["score"] = scores[top].round(4)
        return res.reset_index(drop=True)


def _imprimir(consulta: str, res: pd.DataFrame) -> None:
    print(f'\nConsulta: "{consulta}"')
    for r in res.itertuples():
        print(f"  {r.posicao}. [{r.score:.4f}] (id {r.id}, {r.categoria if pd.notna(r.categoria) else 'sem categoria'}) {r.titulo}")


def _tabela_md(res: pd.DataFrame) -> str:
    linhas = ["| # | Score | id | Categoria | Título |", "|---|---|---|---|---|"]
    for r in res.itertuples():
        linhas.append(f"| {r.posicao} | {r.score:.4f} | {r.id} | {r.categoria if pd.notna(r.categoria) else '—'} | {r.titulo} |")
    return "\n".join(linhas)


def rodar_validacao() -> None:
    motor, lexical = MotorBusca(), BuscaLexical()
    consultas = QUERIES_VALIDACAO + [QUERY_PROPRIA]
    print("=" * 70)
    print(f"ETAPA 3 — BUSCA SEMÂNTICA (modelo: {motor.modelo})")
    print("=" * 70)
    md = [f"# Resultados da busca semântica\n\nModelo: `{motor.modelo}` — corpus: {len(motor.df)} notícias.\n"]
    saida_json = []
    for c in consultas:
        sem, lex = motor.buscar(c), lexical.buscar(c)
        _imprimir(c, sem)
        rotulo = " (query própria)" if c == QUERY_PROPRIA else ""
        md += [f'## "{c}"{rotulo}\n', "**Semântica (embeddings):**\n", _tabela_md(sem),
               "\n**Baseline lexical (TF-IDF):**\n", _tabela_md(lex), ""]
        saida_json.append({"consulta": c,
                           "semantica": sem.to_dict(orient="records"),
                           "lexical_tfidf": lex.to_dict(orient="records")})
    ARQ_RELATORIO.parent.mkdir(exist_ok=True)
    ARQ_RELATORIO.write_text("\n".join(md), encoding="utf-8")
    ARQ_RELATORIO_JSON.write_text(json.dumps(saida_json, ensure_ascii=False, indent=2, default=str),
                                  encoding="utf-8")
    print(f"\nRelatório salvo em {ARQ_RELATORIO.relative_to(RAIZ)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("consulta", nargs="?", help="texto livre; sem argumento roda a validação")
    ap.add_argument("-k", type=int, default=3)
    args = ap.parse_args()
    if args.consulta:
        _imprimir(args.consulta, MotorBusca().buscar(args.consulta, args.k))
    else:
        rodar_validacao()


if __name__ == "__main__":
    sys.exit(main())
