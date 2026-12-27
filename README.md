# Week 03 – Semantic Document Search Engine

## Overview
This project searches eight fictional workshop descriptions. Each record includes an ID, title, category, date, and description. The runnable program uses a local lexical vector baseline (term-frequency `Counter` vectors) ranked with cosine similarity. It uses only the Python standard library.

**Note:** This implementation is a lexical baseline, not a trained semantic embedding model. OpenAI and Gemini integration is described in pseudocode below.

## Files
- `main.py` – indexing, lexical search, cosine similarity, paraphrase demonstration, and 2D vector comparison.
- `workshops.csv` – eight fictional workshop records.
- `evaluation.csv` – actual top results and display decisions captured after running the tests.
- `sample_output.txt` – console output from the executed program.

## Run
Requires Python 3.9+; no extra packages are needed.

```bash
python main.py
```

## Key observations
1. Cosine similarity compares vector direction. The implementation handles zero vectors explicitly and returns `0.0` instead of dividing by zero.
2. Lexical search may fail on paraphrases. “How can I stop internet fraud?” is semantically related to cybersecurity/phishing, but different words can produce little token overlap. A trained embedding model can capture related meanings.
3. With reference vector A=(1,0), B=(1,1) has cosine similarity 0.707 and Euclidean distance 1.000. C=(0,1) has cosine similarity 0.000 and Euclidean distance 1.414. B is closer by both measures.

## 2D vector sketch
Reference/query point A=(1,0); B=(1,1); C=(0,1). B is closest to A by cosine similarity and Euclidean distance.

```text
y
1.0   C(0,1)       B(1,1)
      |
0.0   A(1,0) ---------------- x
      0             1
```

## Cosine calculations
For u=(1,0), v=(1,1): dot product = 1; magnitudes = 1 and sqrt(2); cosine = 1/sqrt(2) = **0.7071**.

For u=(1,0), w=(0,1): dot product = 0; cosine = **0.0000**.

## Lexical versus semantic matching
Example paraphrases:
- Workshop description: “Explore password safety, phishing prevention, network threats...”
- Query: “How can I stop internet fraud?”

Expected semantic match: **W06 – Cybersecurity Essentials**. The lexical baseline may not rank it highly because “fraud” and “phishing” are different tokens. See the actual lexical result in `sample_output.txt`.

## OpenAI and Gemini embedding pseudocode
Store the provider, model name/version, and dimensions in index metadata. Embed documents and queries using the same selected model.

```python
# INDEXING - provider-neutral pseudocode
provider = "openai"  # alternatively "gemini"
model = "selected-embedding-model"
index_metadata = {
    "provider": provider,
    "embedding_model": model,
    "embedding_dimensions": EXPECTED_DIMENSIONS
}

for doc in documents:
    content = doc["title"] + " " + doc["category"] + " " + doc["description"]
    vector = embedding_client(provider, model).embed(content)
    vector_index.upsert(
        id=doc["id"],
        vector=vector,
        metadata={
            "title": doc["title"],
            "category": doc["category"],
            "date": doc["date"],
            "embedding_model": model
        }
    )

# QUERYING
assert query_index.metadata["embedding_model"] == index_metadata["embedding_model"]
query_vector = embedding_client(provider, model).embed(user_query)
results = vector_index.search(
    vector=query_vector,
    top_k=3,
    filter={"embedding_model": model}
)
```

Do not compare vectors from incompatible embedding models or vector spaces.

## Metadata versus searchable vector content

| Field | Metadata? | Searchable text? | Reason |
|---|---|---|---|
| ID | Yes | No | Stable identifier for updates |
| Title | Yes | Yes | Display and matching |
| Category | Yes | Usually yes | Filtering and topic matching |
| Date | Yes | Usually no | Date/range filtering |
| Description | Optional | Yes | Main searchable content |
| Embedding model/version | Yes | No | Ensures compatible query/index vectors |

## Search display rule
The demo uses an illustrative threshold of **0.10**: display the top result if its score is at least 0.10; otherwise hide it. This is not a universal relevance threshold and should be tuned using labelled data. Top-k returns candidates, not guaranteed correct answers.

## Evaluation
See `evaluation.csv` for actual results from executing the included program. No pass status is prefilled; inspect the actual top result and display decision.
