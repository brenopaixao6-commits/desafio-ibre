"""Roda o pipeline completo: limpeza -> embeddings -> busca -> classificação.

    python main.py
    python main.py --modelo sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import busca  # noqa: E402
import classificacao  # noqa: E402
import embeddings  # noqa: E402
import limpeza  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default=embeddings.MODELO_PADRAO, help="modelo do sentence-transformers")
    args = ap.parse_args()

    t0 = time.time()
    limpeza.main()
    print()
    sys.argv = [sys.argv[0], "--modelo", args.modelo]
    embeddings.main()
    print()
    busca.rodar_validacao()
    print()
    classificacao.main()
    print(f"\nPipeline concluído em {time.time() - t0:.0f}s.")


if __name__ == "__main__":
    main()
