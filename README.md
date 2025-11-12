# loan-assistant
this is the Loan Assistant which may guide you through your query and questions and could be easily integrated with your workspace. I have uploaded the 2 ways to execute this software either with the Google Colab(just the source code file ) or with VS Code 
Requirements
Python 3.10+ (3.8+ usually works but 3.10+ is recommended)
~8GB RAM (embedding large docs can be memory heavy)
Optional GPU for faster embedding (if using GPU-enabled sentence-transformers)
Run the notebook or script
In Colab: paste the notebook cells and run them in order.
Locally: split into cells or run as a Python script. The notebook is written step-by-step:
imports & constants
extract_text_from_url() helper
scraping + saving kb/raw.json
chunking into kb/chunks.json
embedding with sentence-transformers, saving embeddings and FAISS index
retrieval (retrieve()), optional OpenAI RAG
example queries / tests
IF YOU USE THE FILES TO EXECUTE ON YOUR VS CODE
REQUIREMENTS-requirements: 
pip3 install requests beautifulsoup4 tqdm sentence-transformers faiss-cpu openai tiktoken streamlit numpy python-dotenv

Optional) Add OpenAI API key for LLM RAG:
OPENAI_API_KEY = "sk-..."


Run as a web service (optional)
If you want a backend to serve the React dashboard:
Create a small FastAPI app that wraps the functions (scrape, chunk, embed, index, query, rag).
Expose endpoints: /api/scrape, /api/chunk, /api/embed, /api/index, /api/query, /api/rag.
The React dashboard (provided separately) calls these endpoints.


Architectural decisions
Libraries — what & why
requests + beautifulsoup4
Chosen for straightforward, dependency light HTML fetching and parsing. They’re reliable for server-rendered pages and easy to customize for element cleanup.
tqdm
Simple progress bars for long operations (scraping/embedding) so you can see progress in notebooks.
sentence transformers
Provides easy access to well performing, fast embedding models compatible with vector retrieval.
faiss-cpu
Fast similarity search library that scales to many vectors. IndexFlatIP + L2-normalization gives efficient cosine similarity.
openai + tiktoken (optional)
For generating answers from retrieved context. tiktoken can be used for token counting / prompt sizing.
numpy
Numerical operations and saving/loading embeddings.
These libraries strike a balance between simplicity, reliability, and performance for a small-to-medium sized RAG system.


Data Strategy — chunking
Chunk size: 400 characters (adjustable) with ~80-character overlap.
Why:
Keeps chunks small enough so embeddings represent a focused idea, making retrieval precise.
Overlap preserves sentence continuity and avoids cutting important sentences across chunks.
The implementation uses a sentence-splitting heuristic ((?<=[.?!])\s+) to prefer cutting at sentence boundaries; if a sentence is longer than the chunk size it is split further.
Tradeoffs:
Smaller chunks = more vectors = finer retrieval granularity, but larger index/more compute.
Larger chunks = fewer vectors but retrieval might return overly long, noisy segments.
Practical note: tune chunk size for your domain. For legal or regulatory text you might use larger chunks; for FAQs short chunks are better.


Model selection
Embedding model: sentence-transformers/all-MiniLM-L6-v2
Rationale: very fast, small memory footprint, good semantic quality for retrieval tasks. Ideal for quick iterations and demos.
Upgrade path: all-mpnet-base-v2 or larger models if you need higher semantic accuracy and have more compute.
LLM for synthesis: The notebook references OpenAI models (e.g., gpt-4o-mini in the snippet).
Rationale: LLMs are used only to synthesize and rephrase answers constrained to retrieved context — they improve readability and remain grounded in the KB if you follow a strict prompt instructing the model not to hallucinate.
Caveat: LLM costs and hallucination risk: always show sources and keep a conservative prompt.


AI tools used
Embedding generation: sentence-transformers models (local/offline).
Vector DB / Search: FAISS (local CPU index in this project).
LLM synthesis (optional): OpenAI ChatCompletion. Used only after retrieval to produce concise answers.
Tokenization/limits: tiktoken (helpful when packing retrieved context into prompts without hitting token limits).


Endpoints & example usage (if you build a small backend)
Recommended endpoints if you wrap the notebook in a FastAPI/Flask service:
POST /api/scrape
Body: { "urls": ["https://..."] } → returns documents: [{url, text}]
POST /api/chunk
Body: { "text": "...", "chunk_size": 400, "overlap": 80 } → returns chunks: [ "...", ... ]
POST /api/embed
Body: { "chunks": [...] , "model": "all-MiniLM-L6-v2" } → returns embeddings path / vector count
POST /api/index
Body: { "embeddings_path": "..." } → builds FAISS index and returns success
POST /api/query
Body: { "query": "How much is the home loan interest?", "top_k": 4 } → returns top chunks and similarity scores
POST /api/rag
Body: { "query": "...", "top_k": 4, "use_openai": true } → returns a synthesized answer + sources
Example- this example code is in python-
res = retrieve("What is the interest rate for a Bank of Maharashtra home loan?", top_k=4)
for r in res:
    print(r["score"], r["source"], r["text"][:240])



Challenges faced & how they were solved
Messy HTML / Noise (headers, footers, navs):
Solution: aggressive cleanup with BeautifulSoup (decompose() for script, style, nav, footer, header) before extracting text. This reduces boilerplate content entering the KB.
Pages with little semantic content or JS-driven content:
Solution: fallback to whole page text extraction. For JS-heavy sites, you’d need a headless browser (Selenium/Playwright). For this project we kept to server-rendered pages.
Chunk boundary issues (cut sentences):
Solution: chunk by sentence boundaries and add overlap so queries do not lose key context when a concept crosses chunk boundaries.
Memory & performance when embedding many chunks:
Solution: use all-MiniLM-L6-v2 for speed and faiss-cpu for local, fast retrieval. For large-scale use, move to approximate indices (IVF, HNSW) or hosted vector DBs.



Potential improvements (what to do next)
If you want to take this beyond a demo:
Robust scraping
Use Playwright/Selenium for JS-driven pages; build per-site parsing rules for accuracy.
Better indexing
Replace IndexFlatIP with IVF/HNSW for scaling to millions of vectors.
Metadata & provenance
Store richer metadata (title, last-updated date, snippet offsets) so answers can link to precise passages.
Hybrid retrieval
Combine BM25 (e.g., Whoosh or Elastic) and dense retrieval to capture lexical matches and semantics.
Answer verification
Add a verification step after LLM generation to cross-check facts against sources; show confidence or citation spans.
Productionization
Dockerize backend, add auth, caching, rate limits, and monitoring.
User interface
Polished React UI with source highlighting and copyable citations (dashboard skeleton is provided).
Model improvements
Use a larger embedding model or fine-tune embeddings on your domain for better relevance.



Troubleshooting & tips
If embeddings step crashes / runs out of memory: reduce batch sizes / chunk count or use a smaller model.
If retrieval returns irrelevant chunks: tune chunk_size / overlap and increase top_k to inspect more context; try a stronger embedding model (mpnet).
If OpenAI returns hallucinations: ensure the prompt explicitly instructs the model to answer only using provided context and to say “I don’t know” when the context does not support an answer.
FAISS index mismatch or bad search results: confirm L2-normalization was applied to both query and corpus embeddings before using IndexFlatIP for cosine similarity.
