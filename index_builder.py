import os
import re
import json
import time
import requests
from bs4 import BeautifulSoup
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


HEADERS = {"User-Agent": "LoanAssistantBot/1.0 (+https://example.com)"}
LOAN_URLS = [
    "https://bankofmaharashtra.bank.in/personal-banking/loans/home-loan",
    "https://bankofmaharashtra.bank.in/personal-banking/loans/personal-loan",
    "https://bankofmaharashtra.bank.in/topup-home-loan",
    "https://bankofmaharashtra.bank.in/maha-super-flexi-housing-loan-scheme",
    "https://bankofmaharashtra.bank.in/personal-banking/loans/vehicle-loan",
    "https://bankofmaharashtra.bank.in/personal-banking/loans/education-loan"
]
KB_DIR = "kb"
RAW_JSON_PATH = os.path.join(KB_DIR, "raw.json")
CHUNKS_JSON_PATH = os.path.join(KB_DIR, "chunks.json")
FAISS_INDEX_PATH = os.path.join(KB_DIR, "faiss_index.bin")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64



def extract_text_from_url(url: str) -> str:
    """
    Your robust scraping function.
    Fetches a URL and extracts the cleanest possible text content.
    """
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            logging.warning(f"Failed to fetch {url} with status {r.status_code}")
            return ""
        
        soup = BeautifulSoup(r.text, "html.parser")
        
       
        for tag in soup(["script", "style", "nav", "footer", "noscript", "form", "svg", "header"]):
            tag.decompose()

        
        best_text = ""
        candidates = soup.find_all(["main", "article", "div"])
        if not candidates:
            candidates = [soup.body] 

        for c in candidates:
            text = c.get_text(separator=" ", strip=True)
            if len(text) > len(best_text):
                best_text = text

      
        best_text = re.sub(r"\s+", " ", best_text).strip()
        
        if len(best_text) < 200: 
             logging.warning(f"Extracted very little text from {url}. May be a non-content page.")

        return best_text
    
    except Exception as e:
        logging.error(f"Error scraping {url}: {e}")
        return ""

def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    A simpler, more robust chunking strategy.
    Splits text by sentences, then groups them into chunks.
    """
    
    sentences = re.split(r'(?<=[\.\?\!])\s+', text)
    
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        
        if len(current_chunk) + len(sentence) + 1 <= chunk_size:
            current_chunk += (sentence + " ")
        else:
            
            if current_chunk:
                chunks.append(current_chunk.strip())
            
           
            if len(sentence) > chunk_size:
               
                for i in range(0, len(sentence), chunk_size - chunk_overlap):
                    chunks.append(sentence[i:i + chunk_size])
                current_chunk = "" 
            else:
               
                current_chunk = sentence + " "
                
   
    if current_chunk:
        chunks.append(current_chunk.strip())

   
    
    return chunks

def build_index():
    """
    Main function to run the entire data pipeline.
    """
    os.makedirs(KB_DIR, exist_ok=True)

    
    logging.info("Starting data scraping...")
    kb_entries = []
    for url in tqdm(LOAN_URLS, desc="Scraping loan pages"):
        txt = extract_text_from_url(url)
        if len(txt) < 100: 
            logging.warning(f"Skipping {url}, not enough content.")
            continue
        kb_entries.append({"url": url, "text": txt})
    
    logging.info(f"Collected {len(kb_entries)} valid loan documents.")
    with open(RAW_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(kb_entries, f, indent=2, ensure_ascii=False)

    
    logging.info("Starting text chunking...")
    chunks = []
    for doc in tqdm(kb_entries, desc="Chunking documents"):
        parts = chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)
        for i, part in enumerate(parts):
            chunks.append({
                "source_url": doc["url"],
                "chunk_id": f"{os.path.basename(doc['url'])}-{i}",
                "text": part
            })
            
    logging.info(f"Total chunks created: {len(chunks)}")
    if not chunks:
        logging.error("No chunks were created. Exiting. Check scraper and chunker.")
        return

    with open(CHUNKS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    
    logging.info(f"Loading embedding model: {EMBEDDING_MODEL}...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [c["text"] for c in chunks]
    
    logging.info("Encoding text chunks to vectors...")
    embeddings = embed_model.encode(
        texts, 
        convert_to_numpy=True, 
        show_progress_bar=True
    ).astype("float32")
    
    
    faiss.normalize_L2(embeddings)
    
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension) 
    index.add(embeddings)
    
    logging.info(f"FAISS index created with {index.ntotal} vectors of dimension {dimension}.")
    
    faiss.write_index(index, FAISS_INDEX_PATH)
    
    logging.info(f"Index saved to {FAISS_INDEX_PATH}")
    logging.info("--- Build process complete. ---")

if __name__ == "__main__":
    build_index()