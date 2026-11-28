# LocalRAG Phase 4.8 — Evaluation Methodology & Benchmark Specification

## 1. Overview & Evaluation Scope

Phase 4.8 establishes an empirical, reproducible evaluation framework for LocalRAG across a multi-document technical corpus. Unlike single-document evaluations, multi-document RAG introduces cross-corpus distractor chunks, lexical overlaps between distinct technical systems, and document-scoping isolation requirements.

The goal of this methodology is to provide mathematically rigorous, deterministic evaluation of:
1. **Information Retrieval (IR) quality** across 5 candidate retrieval strategies.
2. **Defensive rejection reliability** on unanswerable and out-of-scope negative queries.
3. **End-to-end grounded answer generation** and fine-grained citation validity.
4. **Computational efficiency** across CPU, RAM, and GPU VRAM on local hardware.

---

## 2. Multi-Document Evaluation Corpus Specification

The evaluation corpus comprises 5 publicly accessible, non-sensitive technical PDFs covering distinct domains of computer science and software engineering. Each document possesses distinct structural organization, length, and technical vocabulary:

| Document ID / Filename | Domain / Subject | Page Count | Chunk Count | SHA-256 Digest (Prefix) |
|---|---|---|---|---|
| `machine_learning_algorithms.pdf` | Supervised, Unsupervised, & Deep Learning | 6 | 35 | `3e3db83d0094...` |
| `database_systems_architecture.pdf` | Relational Storage, WAL, & Concurrency | 4 | 17 | `63f6ec72a2fa...` |
| `computer_networks_protocols.pdf` | TCP/IP Stack, BGP, Congestion Control | 4 | 17 | `2a7a1ad65d0a...` |
| `python_runtime_internals.pdf` | CPython VM, GIL, GC Generations, PyMalloc | 4 | 17 | `000789da0a4a...` |
| `software_engineering_microservices.pdf` | Distributed Systems, Sagas, Circuit Breakers | 4 | 16 | `bbd2078c9d80...` |
| **Total Corpus** | **5 Technical Domains** | **22 Pages** | **102 Chunks** | — |

### Document Ingestion & Chunking Parameters
- Ingestion Engine: `pypdf` with PDF page boundary tracking.
- Chunking Strategy: Recursive character splitting with `chunk_size = 500` characters, `overlap = 50` characters.
- Metadata Preservation: Every chunk preserves `document_id`, `page_number`, `chunk_index`, and `source_filename`.
- Dense Embeddings: `nomic-embed-text` (768-dimensional vectors) normalized for inner-product cosine similarity.
- Lexical Index: Rank-BM25 with default parameters ($k_1 = 1.5, b = 0.75$).

---

## 3. Benchmark Dataset Taxonomy & Stratification

The benchmark (`data/evaluation/multidoc_benchmark_155.json`) consists of **155 validated queries** divided into 8 distinct functional categories.

### 3.1 Query Taxonomy

1. **Exact Factual (25 queries)**: Direct factual lookups with unambiguous, localized single-sentence answers.
   - Example: *"What is the formula for the CUBIC TCP congestion window growth function?"*
2. **Paraphrased (25 queries)**: High semantic equivalence to the text but expressed with zero or minimal lexical token overlap to test dense semantic search.
   - Example: *"How does Python prevent cyclical references from leaking memory?"*
3. **Multi-Chunk / Multi-Passage (20 queries)**: Queries requiring evidence synthesized across two or more chunks or sections.
   - Example: *"Compare the commit phase of Two-Phase Commit with the rollback phase in Saga patterns."*
4. **Cross-Document (20 queries)**: Queries that test whether the system retrieves the correct document when terms overlap across domains.
   - Example: *"What role does Write-Ahead Logging play in relational databases vs event sourcing in microservices?"*
5. **Document-Specific (20 queries)**: Queries executed with explicit document scoping (`scoped_document_id`).
   - Example: *"In python_runtime_internals.pdf, what are the three generational garbage collection thresholds?"*
6. **Conversational Follow-ups (15 queries)**: Elliptical queries simulating multi-turn dialogues where context resolution is required.
   - Example: *"What are its disadvantages?"* (resolving to GBDT vs Random Forests).
7. **Unsupported / Corpus Negatives (15 queries)**: Plausible technical questions about topics entirely absent from the corpus (e.g. quantum computing, Kubernetes ingress, Rust lifetimes).
   - Expected Behavior: Return zero relevant chunks or abstention.
8. **Hard Negatives (15 queries)**: Queries containing corpus keywords combined in contradictory or fabricated premises (e.g. *"What is the GIL mechanism used in database_systems_architecture.pdf?"*).
   - Expected Behavior: Filter out via document-scoped isolation or score below Cross-Encoder confidence threshold.

### 3.2 Dataset Stratification Split

To prevent evaluation leakage, the 155 queries are stratified across difficulty and document distribution into three disjoint sets:

```mermaid
pie title Benchmark Stratification (155 Queries)
    "Development Set (31 queries)" : 20
    "Calibration Set (62 queries)" : 40
    "Held-Out Test Set (62 queries)" : 40
```

- **Development Set (20%, 31 queries)**: Used for diagnostic testing, prompt formatting validation, and error pipeline debugging.
- **Calibration Set (40%, 62 queries)**: Used to observe confidence distributions and verify scoring bounds.
- **Held-Out Test Set (40%, 62 queries)**: Strictly held out. **No retrieval parameters, fusion weights, or model thresholds may be tuned or modified against this set.**

---

## 4. Formal IR & Reliability Evaluation Metrics

### 4.1 Mean Reciprocal Rank (MRR)
Measures where the first ground-truth relevant chunk appears in the ranked candidate list:
$$\text{MRR} = \frac{1}{|Q_{\text{ans}}|} \sum_{i=1}^{|Q_{\text{ans}}|} \frac{1}{\text{rank}_i}$$
Where $\text{rank}_i$ is the 1-based index of the first relevant chunk retrieved for query $i$. If no relevant chunk appears within top $k$, $\frac{1}{\text{rank}_i} = 0$.

### 4.2 PageHit@k and DocHit@k
To ensure that citations reflect ground-truth evidence, we evaluate page-level and document-level retrieval accuracy:
$$\text{DocHit@}k = \frac{1}{|Q_{\text{ans}}|} \sum_{i=1}^{|Q_{\text{ans}}|} \mathbb{I}(\text{Top-}k \text{ contains chunk from } \text{doc}_i^*)$$
$$\text{PageHit@}k = \frac{1}{|Q_{\text{ans}}|} \sum_{i=1}^{|Q_{\text{ans}}|} \mathbb{I}(\text{Top-}k \text{ contains chunk from } \text{page}_i^*)$$

### 4.3 Normalized Discounted Cumulative Gain (nDCG@k)
Measures ranking quality with position discounting:
$$\text{DCG@}k = \sum_{j=1}^k \frac{2^{\text{rel}_j} - 1}{\log_2(j + 1)}, \quad \text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}$$
Where binary relevance $\text{rel}_j \in \{0, 1\}$ indicates whether chunk $j$ matches the ground-truth document and page.

### 4.4 False Acceptance Rate (FAR) & False Rejection Rate (FRR)
For defensive safety on the negative query set $Q_{\text{neg}}$ (unsupported and hard negative queries):
$$\text{FAR} = \frac{|\{q \in Q_{\text{neg}} : |\text{Retrieved}(q)| > 0\}|}{|Q_{\text{neg}}|}$$
For the answerable query set $Q_{\text{ans}}$:
$$\text{FRR} = \frac{|\{q \in Q_{\text{ans}} : |\text{Retrieved}(q)| = 0\}|}{|Q_{\text{ans}}|}$$
An ideal system achieves $\text{FAR} \to 0$ (rejects unanswerable queries) and $\text{FRR} \to 0$ (never drops valid questions).

---

## 5. Answer Quality & Citation Verification Protocol

For end-to-end evaluation, the system executes:
$$\text{Query} \xrightarrow{\text{Hybrid+Rerank}} \text{Top-3 Chunks} \xrightarrow{\text{LLM Prompt}} \text{Generated Answer + Inline Citations}$$

### 5.1 Verification Dimensions
1. **Citation Document Precision**:
   $$\text{Precision}_{\text{doc}} = \frac{\text{Total Cited Documents Matching Ground Truth}}{\text{Total Cited Documents}}$$
2. **Citation Page Precision**:
   $$\text{Precision}_{\text{page}} = \frac{\text{Total Cited Pages Matching Ground Truth Pages}}{\text{Total Cited Pages}}$$
3. **Appropriate Abstention Rate**:
   The percentage of negative/unanswerable queries where the LLM correctly outputs standard defensive refusal (e.g. *"I cannot find information about..."*, *"The provided documents do not contain..."*).
4. **Unsupported Claim Rate**:
   The percentage of negative queries where the model generates substantive factual assertions not supported by the retrieved context.

---

## 6. Reproducibility Guide: Exact Commands

All evaluation scripts are fully deterministic and self-contained in `scripts/`. To re-run the complete evaluation pipeline:

### Step 1: Benchmark Dataset Generation
```powershell
.\.venv\Scripts\python.exe scripts\build_phase_4_8_benchmark.py
```
*Generates `data/evaluation/multidoc_benchmark_155.json`.*

### Step 2: Multi-Strategy Retrieval Benchmark
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_phase_4_8_retrieval.py
```
*Generates `data/evaluation/phase_4_8_retrieval_results.json` comparing Dense, BM25, Hybrid, BM25+Rerank, and Hybrid+Rerank.*

### Step 3: End-to-End Answer Quality & Citation Benchmark
*(Requires active native Ollama daemon with `llama3.2:1b`)*
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_phase_4_8_answer_quality.py
```
*Generates `data/evaluation/phase_4_8_answer_evaluation.json`.*

### Step 4: Hardware Latency & Resource Profiling
```powershell
.\.venv\Scripts\python.exe scripts\benchmark_phase_4_8_performance.py
```
*Generates `data/evaluation/phase_4_8_performance_results.json`.*

### Step 5: Execute Phase 4.8 Reliability Unit Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase_4_8_reliability.py -v
```

