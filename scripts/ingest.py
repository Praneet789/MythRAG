import os
import sys
import argparse

# Ensure project root is on sys.path when running directly
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.core.retriever import build_index


def main():
    parser = argparse.ArgumentParser(description="Build local index for MythRAG")
    parser.add_argument("--corpus", default=os.path.join("data", "corpus", "myths.jsonl"))
    parser.add_argument("--out", default=os.path.join("data", "index"))
    parser.add_argument("--dim", type=int, default=768)
    args = parser.parse_args()

    corpus_path = args.corpus
    index_dir = args.out

    print(f"Building index from {corpus_path} -> {index_dir}")
    build_index(corpus_path, index_dir, dim=args.dim)
    print("Done.")


if __name__ == "__main__":
    main()
