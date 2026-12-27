import csv, math, re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
DATA_FILE = ROOT / "workshops.csv"
INDEX_METADATA = {
    "embedding_model": "lexical-counter-v1",
    "embedding_provider": "local-demo",
    "note": "Lexical baseline only; not a trained semantic encoder."
}

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def vectorize(text):
    return Counter(tokenize(text))

def cosine_similarity(a, b):
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

def load_documents():
    with DATA_FILE.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def search(query, documents, top_k=3):
    qv = vectorize(query)
    ranked = []
    for doc in documents:
        content = " ".join([doc["title"], doc["category"], doc["description"]])
        ranked.append((cosine_similarity(qv, vectorize(content)), doc))
    return sorted(ranked, key=lambda x: x[0], reverse=True)[:top_k]

def main():
    docs = load_documents()
    print("SEMANTIC DOCUMENT SEARCH ENGINE - lexical baseline")
    print("Index metadata:", INDEX_METADATA)
    print(f"Loaded {len(docs)} fictional workshop records.\\n")
    queries = [
        ("Python data cleaning", "relevant"),
        ("prevent online scams and password attacks", "relevant"),
        ("make app screen prototypes", "relevant"),
        ("medieval pottery on Mars", "unrelated")
    ]
    for query, label in queries:
        score, doc = search(query, docs, top_k=1)[0]
        decision = "DISPLAY" if score >= 0.10 else "HIDE"
        print(f'Query: "{query}" ({label})')
        print(f'{decision} | score={score:.3f} | {doc["id"]} | {doc["title"]}\\n')

    query = "How can I stop internet fraud?"
    score, doc = search(query, docs, top_k=1)[0]
    print("Paraphrase check")
    print(f'Query: "{query}"')
    print(f'Lexical top result: {doc["id"]} ({doc["title"]}), score={score:.3f}')
    print("Expected semantic match: W06 (Cybersecurity Essentials)")
    print("Lexical matching may miss related meanings when words differ, e.g. fraud vs phishing.\\n")

    q = (1, 0)
    points = {"A": (1, 0), "B": (1, 1), "C": (0, 1)}
    print("2D vectors relative to query A=(1,0)")
    for name, p in points.items():
        dot = q[0]*p[0] + q[1]*p[1]
        denom = math.hypot(*q) * math.hypot(*p)
        cosine = dot/denom if denom else 0
        distance = math.dist(q, p)
        print(f"{name}={p}: cosine={cosine:.3f}, Euclidean distance={distance:.3f}")
    print("\\nCosine requested calculations:")
    for p in [(1,1), (0,1)]:
        dot = q[0]*p[0] + q[1]*p[1]
        cosine = dot/(math.hypot(*q)*math.hypot(*p))
        print(f"(1,0) vs {p}: {cosine:.4f}")

if __name__ == "__main__":
    main()
