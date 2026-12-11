"""Etapa 1 — Limpeza e tratamento dos textos brutos.

Entrada : dados/noticias_brutas.json
Saída   : dados/noticias_limpas.json e dados/noticias_limpas.csv

Todas as 63 notícias são mantidas no arquivo de saída, com colunas de
controle (`duplicata_de`, `motivo_exclusao`, `usar`) para que as etapas
seguintes filtrem o que deve ou não entrar na busca e no classificador.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, Comment

RAIZ = Path(__file__).resolve().parents[1]
ARQ_BRUTO = RAIZ / "dados" / "noticias_brutas.json"
ARQ_LIMPO_JSON = RAIZ / "dados" / "noticias_limpas.json"
ARQ_LIMPO_CSV = RAIZ / "dados" / "noticias_limpas.csv"

MESES = {
    "janeiro": 1, "fevereiro": 2, "março": 3, "abril": 4, "maio": 5, "junho": 6,
    "julho": 7, "agosto": 8, "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12,
}

# ---------------------------------------------------------------------------
# Padrões de "ruído editorial" encontrados na inspeção manual dos 63 textos
# ---------------------------------------------------------------------------

# Cabeçalhos de data/autoria no início do texto (sete formatos diferentes).
_DATA = r"(?:\d{2}/\d{2}/\d{4}|\d{4}-\d{2}-\d{2})"
PADROES_CABECALHO = [
    rf"^Por Redação \| \d{{1,2}} de [a-zç]+ de \d{{4}}",              # Por Redação | 1 de novembro de 2024
    rf"^Atualizado em {_DATA} \d{{2}}:\d{{2}}(?::\d{{2}})?",           # Atualizado em 2024-09-27 16:50:00
    rf"^Publicado em: {_DATA} às \d{{1,2}}h\d{{2}}",                  # Publicado em: 14/11/2024 às 16h40
    rf"^{_DATA} [–-] Nota à Imprensa",                                # 30/10/2024 – Nota à Imprensa
    rf"^{_DATA} - \d{{1,2}}h\d{{2}} \| Economia",                     # 12/11/2024 - 19h30 | Economia
    rf"^\[{_DATA} \d{{2}}:\d{{2}}\]",                                 # [20/03/2024 14:40]
    rf"^{_DATA}$",                                                    # 31/10/2024
]
RE_CABECALHO = re.compile("|".join(f"(?:{p})" for p in PADROES_CABECALHO))

# Parágrafos inteiros que não são conteúdo jornalístico.
PADROES_PARAGRAFO_RUIDO = [
    r"^Leia também:",          # link para outra matéria (traz o título de OUTRA notícia!)
    r"^Fonte:",                # assinatura da fonte (já existe no campo `fonte`)
    r"^Publicidade$",
    r"^Compartilhe:",
    r"^Receba as notícias",
    r"^Todos os direitos reservados",
]
RE_PARAGRAFO_RUIDO = re.compile("|".join(f"(?:{p})" for p in PADROES_PARAGRAFO_RUIDO))

MIN_PALAVRAS = 15  # textos abaixo disso não têm conteúdo suficiente (ex.: id 47, "Dólar.")
LIMIAR_DUPLICATA = 0.90  # similaridade de sequência entre textos limpos


def _normalizar_espacos(texto: str) -> str:
    texto = unicodedata.normalize("NFC", texto)
    texto = texto.replace(" ", " ")  # &nbsp;
    texto = re.sub(r"[ \t\r\f\v]+", " ", texto)
    return texto.strip()


def extrair_data_do_texto(bruto: str) -> str | None:
    """Data que aparece no cabeçalho do texto (usada só para checar o campo `data`)."""
    texto = html.unescape(bruto)
    if m := re.search(r"(\d{2})/(\d{2})/(\d{4})", texto):
        d, mth, y = m.groups()
        return f"{y}-{mth}-{d}"
    if m := re.search(r"(\d{4}-\d{2}-\d{2})", texto):
        return m.group(1)
    if m := re.search(r"(\d{1,2}) de ([a-zç]+) de (\d{4})", texto):
        d, mes, y = m.groups()
        if mes in MESES:
            return datetime(int(y), MESES[mes], int(d)).strftime("%Y-%m-%d")
    return None


def limpar_texto(bruto: str) -> str:
    """Converte o HTML bruto em texto corrido limpo (parágrafos separados por '\\n')."""
    sopa = BeautifulSoup(bruto, "html.parser")

    # 1) Remove blocos que nunca são conteúdo.
    for tag in sopa.find_all(["script", "style"]):
        tag.decompose()
    for comentario in sopa.find_all(string=lambda s: isinstance(s, Comment)):
        comentario.extract()  # <!-- espaço de publicidade -->
    for tag in sopa.find_all("div", class_="rodape"):
        tag.decompose()
    for tag in sopa.find_all(class_="data-publicacao"):
        tag.decompose()

    # 2) Quebras de bloco viram quebra de linha; tags inline (strong, em, a) somem
    #    mantendo o texto ("segundo o <strong>IBGE</strong>" -> "segundo o IBGE").
    for br in sopa.find_all("br"):
        br.replace_with("\n")
    for bloco in sopa.find_all(["p", "div"]):
        bloco.insert_after("\n")
    texto = sopa.get_text()  # também decodifica entidades (&ccedil;, &nbsp;, &ndash;...)
    texto = html.unescape(texto)  # segurança extra contra entidades duplamente escapadas

    # 3) Trabalha parágrafo a parágrafo.
    paragrafos = []
    for linha in texto.split("\n"):
        linha = _normalizar_espacos(linha)
        if not linha:
            continue
        linha = _normalizar_espacos(RE_CABECALHO.sub("", linha))  # cabeçalho de data/autoria
        if not linha or RE_PARAGRAFO_RUIDO.search(linha):
            continue
        paragrafos.append(linha)
    return "\n".join(paragrafos)


def _similaridade(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def processar() -> pd.DataFrame:
    brutos = json.loads(ARQ_BRUTO.read_text(encoding="utf-8"))
    df = pd.DataFrame(brutos)

    df["titulo"] = df["titulo"].map(lambda t: _normalizar_espacos(html.unescape(t)))
    df["texto_limpo"] = df["texto"].map(limpar_texto)
    df["n_palavras"] = df["texto_limpo"].str.split().str.len()

    # Fonte: separa a marcação "Replicado de X" (indício de republicação).
    df["replicado"] = df["fonte"].str.startswith("Replicado de ")
    df["fonte_original"] = df["fonte"].str.replace(r"^Replicado de ", "", regex=True)

    # Checagem de consistência: data do cabeçalho do texto x campo `data`.
    df["data_no_texto"] = df["texto"].map(extrair_data_do_texto)
    df["data_confere"] = df["data_no_texto"].isna() | (df["data_no_texto"] == df["data"])

    # Duplicatas: mesmo título e texto quase idêntico. Mantém a versão original
    # (não replicada); entre duas originais, mantém o menor id.
    df["duplicata_de"] = pd.NA
    ordem = df.sort_values(["replicado", "id"])  # originais primeiro
    vistos: list[int] = []
    for idx, row in ordem.iterrows():
        for idx_ref in vistos:
            ref = df.loc[idx_ref]
            if (row["titulo"].lower() == ref["titulo"].lower()
                    or _similaridade(row["texto_limpo"], ref["texto_limpo"]) >= LIMIAR_DUPLICATA):
                df.at[idx, "duplicata_de"] = int(ref["id"])
                break
        else:
            vistos.append(idx)

    df["motivo_exclusao"] = ""
    df.loc[df["duplicata_de"].notna(), "motivo_exclusao"] = "duplicata"
    df.loc[df["n_palavras"] < MIN_PALAVRAS, "motivo_exclusao"] = "texto_insuficiente"
    df["usar"] = df["motivo_exclusao"] == ""

    # Texto usado pelos modelos: título + corpo (o título é a frase mais informativa).
    df["texto_completo"] = df["titulo"] + ".\n" + df["texto_limpo"]

    colunas = ["id", "titulo", "texto_limpo", "texto_completo", "categoria", "data", "fonte",
               "fonte_original", "replicado", "n_palavras", "data_no_texto", "data_confere",
               "duplicata_de", "motivo_exclusao", "usar"]
    df = df[colunas]

    registros = df.astype(object).where(df.notna(), None).to_dict(orient="records")
    ARQ_LIMPO_JSON.write_text(json.dumps(registros, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(ARQ_LIMPO_CSV, index=False, encoding="utf-8")
    return df


def carregar_limpos(apenas_validos: bool = True) -> pd.DataFrame:
    """Lê o arquivo limpo (gerado por `processar`). Usado pelas etapas 2-4."""
    df = pd.DataFrame(json.loads(ARQ_LIMPO_JSON.read_text(encoding="utf-8")))
    return df[df["usar"]].reset_index(drop=True) if apenas_validos else df


def main() -> None:
    df = processar()
    print("=" * 70)
    print("ETAPA 1 — LIMPEZA")
    print("=" * 70)
    print(f"Notícias brutas: {len(df)}")
    print(f"Duplicatas removidas: {df['duplicata_de'].notna().sum()} -> "
          + ", ".join(f"id {r.id} (= id {int(r.duplicata_de)})"
                      for r in df[df['duplicata_de'].notna()].itertuples()))
    curtos = df[df["motivo_exclusao"] == "texto_insuficiente"]
    print(f"Textos insuficientes: {len(curtos)} -> "
          + ", ".join(f"id {r.id} ({r.texto_limpo!r})" for r in curtos.itertuples()))
    print(f"Datas divergentes entre texto e campo `data`: {(~df['data_confere']).sum()}")
    validos = df[df["usar"]]
    print(f"Notícias válidas: {len(validos)} "
          f"(com categoria: {validos['categoria'].notna().sum()}, "
          f"sem categoria: {validos['categoria'].isna().sum()})")
    print(f"Palavras por texto limpo: mediana {validos['n_palavras'].median():.0f}, "
          f"mín {validos['n_palavras'].min()}, máx {validos['n_palavras'].max()}")
    print(f"Arquivos salvos: {ARQ_LIMPO_JSON.relative_to(RAIZ)}, {ARQ_LIMPO_CSV.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
