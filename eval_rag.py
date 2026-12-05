import json
import math
import os
import re
import statistics
import time
from collections import Counter, defaultdict

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

from flashrank import Ranker, RerankRequest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")
EVAL_FILE = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
RESULTS_FILE = os.path.join(os.path.dirname(__file__), "eval_results.json")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric + hyphen/underscore-aware tokenizer for BM25."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())
    tokens = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok or "_" in tok:
            tokens.extend(re.split(r"[-_]", tok))
    return tokens


class SimpleBM25:
    """Pure-Python Okapi BM25 retriever over LangChain Document chunks."""

    def __init__(self, docs, k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.corpus_tokens = [tokenize(d.page_content) for d in docs]
        self.doc_lens = [len(t) for t in self.corpus_tokens]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.tf = [Counter(t) for t in self.corpus_tokens]
        df = Counter()
        for t in self.corpus_tokens:
            df.update(set(t))
        n_docs = len(docs)
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def retrieve(self, query: str, k: int = 4):
        q_tokens = tokenize(query)
        scores = []
        for idx, doc in enumerate(self.docs):
            score = 0.0
            dl = self.doc_lens[idx]
            tf_doc = self.tf[idx]
            for term in q_tokens:
                if term not in tf_doc:
                    continue
                f = tf_doc[term]
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9)))
                score += idf * (f * (self.k1 + 1.0)) / denom
            scores.append((score, idx))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [self.docs[idx] for _, idx in scores[:k]]


def load_corpus():
    docs = []
    for fname in sorted(os.listdir(DOCS_DIR)):
        if fname.endswith(".txt"):
            path = os.path.join(DOCS_DIR, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            docs.append(Document(page_content=text, metadata={"source_doc": fname}))
    return docs


def rrf_fuse(vector_docs, bm25_docs, k: int = 4, rrf_k: int = 60):
    """Reciprocal Rank Fusion over chunk contents."""
    scores = defaultdict(float)
    doc_map = {}
    for rank, doc in enumerate(vector_docs, start=1):
        key = (doc.metadata["source_doc"], doc.page_content)
        scores[key] += 1.0 / (rrf_k + rank)
        doc_map[key] = doc
    for rank, doc in enumerate(bm25_docs, start=1):
        key = (doc.metadata["source_doc"], doc.page_content)
        scores[key] += 1.0 / (rrf_k + rank)
        doc_map[key] = doc
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_map[key] for key, _ in ranked[:k]]


def hybrid_rerank(vector_docs, bm25_docs, ranker: Ranker, query: str, k: int = 4):
    """Fuse Vector + BM25 candidates and re-rank with a local ONNX cross-encoder."""
    candidates = rrf_fuse(vector_docs, bm25_docs, k=12)
    passages = [
        {"id": i, "text": doc.page_content, "meta": doc.metadata}
        for i, doc in enumerate(candidates)
    ]
    reranked = ranker.rerank(RerankRequest(query=query, passages=passages))
    return [
        Document(page_content=item["text"], metadata=item["meta"])
        for item in reranked[:k]
    ]


def evaluate_retriever(name: str, retrieve_fn, dataset: list[dict], top_k: int = 4):
    doc_hit1 = 0
    doc_hit4 = 0
    doc_rr_sum = 0.0

    fact_hit1 = 0
    fact_hit4 = 0
    fact_rr_sum = 0.0

    latencies_ms = []
    failures = []

    for item in dataset:
        q = item["question"]
        expected_doc = item["expected_doc"]
        expected_fact = item["expected_fact"].lower()

        t0 = time.perf_counter()
        results = retrieve_fn(q)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        top_chunks = results[:top_k]
        retrieved_docs = [d.metadata["source_doc"] for d in top_chunks]

        # Document-level rank
        seen_docs = []
        for doc_name in retrieved_docs:
            if doc_name not in seen_docs:
                seen_docs.append(doc_name)
        doc_rank = seen_docs.index(expected_doc) + 1 if expected_doc in seen_docs else None
        if doc_rank == 1:
            doc_hit1 += 1
        if doc_rank is not None:
            doc_hit4 += 1
            doc_rr_sum += 1.0 / doc_rank

        # Passage/fact-level rank (right doc AND contains the exact answer fact)
        fact_rank = None
        for idx, chunk in enumerate(top_chunks, start=1):
            if (
                chunk.metadata["source_doc"] == expected_doc
                and expected_fact in chunk.page_content.lower()
            ):
                fact_rank = idx
                break
        if fact_rank == 1:
            fact_hit1 += 1
        if fact_rank is not None:
            fact_hit4 += 1
            fact_rr_sum += 1.0 / fact_rank

        if doc_rank != 1 or fact_rank != 1:
            failures.append({
                "id": item["id"],
                "category": item["category"],
                "question": q,
                "expected_doc": expected_doc,
                "expected_fact": item["expected_fact"],
                "retrieved_top4_docs": retrieved_docs,
                "doc_rank": doc_rank,
                "fact_rank": fact_rank,
            })

    n = len(dataset)
    sorted_lat = sorted(latencies_ms)
    p95_idx = min(int(0.95 * n), n - 1)
    return {
        "config": name,
        "n_questions": n,
        "doc_hit_at_1": round(doc_hit1 / n * 100, 1),
        "doc_hit_at_4": round(doc_hit4 / n * 100, 1),
        "doc_mrr": round(doc_rr_sum / n, 3),
        "fact_hit_at_1": round(fact_hit1 / n * 100, 1),
        "fact_hit_at_4": round(fact_hit4 / n * 100, 1),
        "fact_mrr": round(fact_rr_sum / n, 3),
        "avg_latency_ms": round(statistics.mean(latencies_ms), 1),
        "p50_latency_ms": round(statistics.median(latencies_ms), 1),
        "p95_latency_ms": round(sorted_lat[p95_idx], 1),
        "failures_count": len(failures),
        "failures": failures,
    }


def measure_e2e_llm_latency(llm, retrieve_fn, sample_questions: list[str]):
    latencies_ms = []
    for q in sample_questions:
        t0 = time.perf_counter()
        docs = retrieve_fn(q)
        context = "\n\n".join(d.page_content for d in docs)
        prompt = f"Answer concisely using only the context below.\n\nContext:\n{context}\n\nQuestion: {q}"
        _ = llm.invoke(prompt)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "sample_size": len(sample_questions),
        "avg_e2e_ms": round(statistics.mean(latencies_ms), 1),
        "p50_e2e_ms": round(statistics.median(latencies_ms), 1),
    }


def main():
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    raw_docs = load_corpus()
    print(f"Loaded {len(raw_docs)} documents and {len(dataset)} evaluation questions.\n")

    embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")
    llm = ChatOllama(model="llama3.2", temperature=0, base_url="http://localhost:11434")
    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    chunk_configs = [
        (200, 30),
        (500, 50),
        (1000, 100),
    ]

    all_results = []
    best_hybrid_fn = None

    for chunk_size, chunk_overlap in chunk_configs:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        split_docs = splitter.split_documents(raw_docs)
        print(f"=== Chunk Size: {chunk_size} (overlap={chunk_overlap}) -> {len(split_docs)} chunks ===")

        t_idx0 = time.perf_counter()
        vectorstore = Chroma.from_documents(
            documents=split_docs,
            embedding=embeddings,
            collection_name=f"eval_v2_c{chunk_size}",
        )
        idx_ms = (time.perf_counter() - t_idx0) * 1000.0

        vec_retriever_4 = vectorstore.as_retriever(search_kwargs={"k": 4})
        vec_retriever_10 = vectorstore.as_retriever(search_kwargs={"k": 10})
        bm25 = SimpleBM25(split_docs)

        res_vec = evaluate_retriever(
            f"Vector (chunk={chunk_size})",
            lambda q, r=vec_retriever_4: r.invoke(q),
            dataset,
        )
        res_bm25 = evaluate_retriever(
            f"BM25 (chunk={chunk_size})",
            lambda q, b=bm25: b.retrieve(q, k=4),
            dataset,
        )
        hybrid_fn = lambda q, r=vec_retriever_10, b=bm25: rrf_fuse(r.invoke(q), b.retrieve(q, k=10), k=4)
        res_hybrid = evaluate_retriever(
            f"Hybrid Vector+BM25 RRF (chunk={chunk_size})",
            hybrid_fn,
            dataset,
        )
        rerank_fn = lambda q, r=vec_retriever_10, b=bm25: hybrid_rerank(r.invoke(q), b.retrieve(q, k=10), ranker, q, k=4)
        res_rerank = evaluate_retriever(
            f"Hybrid + FlashRank Rerank (chunk={chunk_size})",
            rerank_fn,
            dataset,
        )

        if chunk_size == 500:
            best_hybrid_fn = rerank_fn

        for r in (res_vec, res_bm25, res_hybrid, res_rerank):
            r["chunk_size"] = chunk_size
            r["num_chunks"] = len(split_docs)
            r["index_time_ms"] = round(idx_ms, 1)
            all_results.append(r)
            print(
                f"  {r['config']:38s} | Doc Hit@1: {r['doc_hit_at_1']:5.1f}% MRR: {r['doc_mrr']:.3f} | "
                f"Fact Hit@1: {r['fact_hit_at_1']:5.1f}% MRR: {r['fact_mrr']:.3f} | "
                f"Lat: {r['avg_latency_ms']:5.1f} ms"
            )
        print()

    sample_qs = [item["question"] for item in dataset[:5]]
    e2e_stats = measure_e2e_llm_latency(llm, best_hybrid_fn, sample_qs)
    print(f"End-to-End RAG + llama3.2 Generation Latency (n={e2e_stats['sample_size']}): "
          f"avg={e2e_stats['avg_e2e_ms']} ms, p50={e2e_stats['p50_e2e_ms']} ms")

    output_payload = {
        "e2e_llm_latency": e2e_stats,
        "results": all_results,
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    print(f"Saved detailed results to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
