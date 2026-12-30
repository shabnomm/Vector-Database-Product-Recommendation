# Vector Database Product Recommendation

A Streamlit app that searches and recommends electronics products with FAISS, and measures what approximate search costs in quality and saves in time.

## What it does

- **Free-text search:** combines vector similarity with TF-IDF. A slider sets the weight of each.
- **Similar products:** starts from a product ID and returns its nearest neighbours.
- **Compare and ANN:** compares products side by side, and explores the exact and approximate (IVF) indexes on reviews.

The data has 66 products and 1,578 reviews. Embeddings come from `all-MiniLM-L6-v2` and are already built, so the app starts from the files in `streamlit_artifacts/`.

## Approximate search results

Measured over 400 queries on the review index:

| nprobe | Precision@K | MRR | Average query time |
| --: | --: | --: | --: |
| 1 | 0.639 | 0.745 | 0.038 ms |
| 2 | 0.650 | 0.758 | 0.038 ms |
| 5 | 0.657 | 0.767 | 0.050 ms |
| 10 | 0.658 | 0.766 | 0.071 ms |
| 20 | 0.658 | 0.765 | 0.110 ms |

Quality levels off at about `nprobe = 5`. Searching more clusters after that adds time with almost no gain.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the embedding model.

## Limits

- The catalogue is small, so these timings do not show how the index behaves at scale.
- The code that built the embeddings and ran the ANN test is not in this repository.
