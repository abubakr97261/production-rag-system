"""CLI: python ingest.py data/sample  [--reset]"""
import argparse
import logging
import sys

sys.path.insert(0, "src")
from rag.pipeline import RAGPipeline  # noqa: E402

logging.basicConfig(level=logging.INFO)
ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--reset", action="store_true")
a = ap.parse_args()
rag = RAGPipeline()
if a.reset:
    rag.reset()
print(f"Added {rag.ingest(a.path)} chunks. Total indexed: {rag.store.count()}")
