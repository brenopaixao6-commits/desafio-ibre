"""Stopwords do português (lista embutida para não depender de downloads do NLTK).

Base: lista do NLTK/Snowball para português, sem acentos (o TF-IDF usa
strip_accents="unicode", então comparamos já na forma sem acento).
Inclui também alguns termos de "linguagem de agência" que aparecem em quase
todas as notícias e não ajudam a distinguir temas (ex.: "segundo", "informou").
"""
import unicodedata


def _sem_acento(p: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", p) if unicodedata.category(c) != "Mn")


_BASE = """
a à ao aos aquela aquelas aquele aqueles aquilo as às até com como da das de dela delas dele deles
depois do dos e é ela elas ele eles em entre era eram éramos essa essas esse esses esta está estamos
estão estar estas estava estavam estávamos este esteja estejam estejamos estes esteve estive estivemos
estiver estivera estiveram estivéramos estiverem estivermos estivesse estivessem estivéssemos estou eu
foi fomos for fora foram fôramos forem formos fosse fossem fôssemos fui há haja hajam hajamos hão
havemos haver hei houve houvemos houver houvera houverá houveram houvéramos houverão houverei houverem
houveremos houveria houveriam houveríamos houvermos houvesse houvessem houvéssemos isso isto já lhe lhes
mais mas me mesmo meu meus minha minhas muito na não nas nem no nos nós nossa nossas nosso nossos num
numa o os ou para pela pelas pelo pelos por qual quando que quem são se seja sejam sejamos sem ser será
serão serei seremos seria seriam seríamos seu seus só somos sou sua suas também te tem tém temos tenha
tenham tenhamos tenho terá terão terei teremos teria teriam teríamos teu teus teve tinha tinham tínhamos
tive tivemos tiver tivera tiveram tivéramos tiverem tivermos tivesse tivessem tivéssemos tu tua tuas um
uma você vocês vos
"""
_JORNALISTICAS = """
segundo informou afirmou disse diz aponta apontam mostra mostram acordo cerca ainda após sobre
anterior mesmo período ano anos mês meses
"""

STOPWORDS_PT = frozenset(_sem_acento(p) for p in (_BASE + _JORNALISTICAS).split())
