# Retrieval-Augmented Generation (RAG) Overview

Retrieval-Augmented Generation combines an information retrieval system with a large language model.
Instead of relying only on knowledge stored in model weights, the system first retrieves relevant
passages from an external knowledge base and then asks the model to answer using those passages.

## Why RAG
RAG reduces hallucinations, lets models use private or up-to-date data without retraining, and
makes answers auditable because every claim can be traced to a cited source.

## Chunking
Documents are split into chunks before indexing. Typical chunk sizes are 300 to 800 tokens with an
overlap of 10 to 20 percent. Chunks that are too large dilute relevance; chunks that are too small lose context.

## Hybrid search
Dense retrieval uses embeddings to match meaning. Sparse retrieval such as BM25 matches exact keywords,
product codes and names. Hybrid search runs both and merges results, commonly with Reciprocal Rank Fusion (RRF)
using a constant k of 60.

## Re-ranking
A cross-encoder re-ranker reads the query and each candidate passage together and produces a precise
relevance score. It is slower than a bi-encoder, so it is applied only to the top 20 to 50 candidates.
