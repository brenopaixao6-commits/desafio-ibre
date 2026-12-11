"""Etapa 2 — Geração de embeddings com sentence-transformers.

Modelo padrão: intfloat/multilingual-e5-base (ver justificativa no README).
Saída: embeddings/embeddings.npy (matriz N x 768, vetores normalizados)
       embeddings/ids.json      (ids na mesma ordem das linhas da matriz)
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from limpeza import RAIZ, carregar_limpos

MODELO_PADRAO = "intfloat/multilingual-e5-base"
DIR_EMB = RAIZ / "embeddings"


def prefixos(nome_modelo: str) -> tuple[str, str]:
    """Os modelos E5 foram treinados com prefixos que distinguem consulta de documento."""
    if "e5" in nome_modelo.lower():
        return "query: ", "passage: "
    return "", ""


@lru_cache(maxsize=2)
def carregar_modelo(nome_modelo: str = MODELO_PADRAO):
    from sentence_transformers import SentenceTransformer  # import tardio: é pesado
    return SentenceTransformer(nome_modelo, device="cpu")


def gerar_embeddings(textos: list[str], nome_modelo: str = MODELO_PADRAO,
                     tipo: str = "passage") -> np.ndarray:
    modelo = carregar_modelo(nome_modelo)
    p_query, p_passage = prefixos(nome_modelo)
    prefixo = p_query if tipo == "query" else p_passage
    return modelo.encode([prefixo + t for t in textos], batch_size=16,
                         normalize_embeddings=True, show_progress_bar=False,
                         convert_to_numpy=True)


def salvar(nome_modelo: str = MODELO_PADRAO) -> tuple[np.ndarray, list[int]]:
    df = carregar_limpos(apenas_validos=True)
    emb = gerar_embeddings(df["texto_completo"].tolist(), nome_modelo, tipo="passage")
    DIR_EMB.mkdir(exist_ok=True)
    np.save(DIR_EMB / "embeddings.npy", emb)
    meta = {"modelo": nome_modelo, "ids": df["id"].astype(int).tolist()}
    (DIR_EMB / "ids.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return emb, meta["ids"]


def carregar_embeddings() -> tuple[np.ndarray, list[int], str]:
    meta = json.loads((DIR_EMB / "ids.json").read_text(encoding="utf-8"))
    return np.load(DIR_EMB / "embeddings.npy"), meta["ids"], meta["modelo"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modelo", default=MODELO_PADRAO)
    args = ap.parse_args()
    emb, ids = salvar(args.modelo)
    print("=" * 70)
    print("ETAPA 2 — EMBEDDINGS")
    print("=" * 70)
    print(f"Modelo: {args.modelo}")
    print(f"Matriz: {emb.shape[0]} notícias x {emb.shape[1]} dimensões (normalizadas, norma L2 = 1)")
    print(f"Salvo em: {(DIR_EMB / 'embeddings.npy').relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
