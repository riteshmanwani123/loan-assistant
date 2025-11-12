import os
import json
import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv  


st.set_page_config(page_title="BoM Loan Assistant", layout="wide")


load_dotenv()


KB_DIR = "kb"
FAISS_INDEX_PATH = os.path.join(KB_DIR, "faiss_index.bin")
CHUNKS_JSON_PATH = os.path.join(KB_DIR, "chunks.json")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


api_key = os.environ.get("OPENAI_API_KEY")


if not api_key:
    
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass  

if not api_key:
    st.error(
        "OPENAI_API_KEY not found. Please create a .env file or set it in Streamlit secrets.",
        icon="🚨",
    )
    st.stop()


try:
    client = OpenAI(api_key=api_key)
    st.session_state.openai_client = client
except Exception as e:
    st.error(f"Failed to initialize OpenAI client: {e}", icon="🔥")
    st.stop()




@st.cache_resource
def load_faiss_index(path: str):
    """Loads the pre-built FAISS index from disk."""
    try:
        return faiss.read_index(path)
    except Exception as e:
        st.error(f"Failed to load FAISS index at {path}: {e}", icon="🚨")
        st.stop()

@st.cache_resource
def load_embedding_model(model_name: str):
    """Loads the sentence transformer model from cache."""
    return SentenceTransformer(model_name)

@st.cache_data
def load_chunk_metadata(path: str) -> list[dict]:
    """Loads the chunk metadata (source, text, etc.)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Failed to load chunk metadata at {path}: {e}", icon="🚨")
        st.stop()

index = load_faiss_index(FAISS_INDEX_PATH)
embed_model = load_embedding_model(EMBEDDING_MODEL)
chunks_metadata = load_chunk_metadata(CHUNKS_JSON_PATH)



def retrieve(query: str, top_k: int = 4) -> list[dict]:
    """
    Retrieves the top_k most relevant text chunks for a query.
    """
    q_emb = embed_model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)
    
    D, I = index.search(q_emb, top_k)
    
    results = []
    for idx, score in zip(I[0], D[0]):
        if idx < 0: continue
        meta = chunks_metadata[idx]
        results.append({
            "score": float(score),
            "text": meta["text"],
            "source": meta["source_url"]
        })
    return results

def generate_answer(question: str, contexts: list[dict], model: str = "gpt-4o-mini"):
    """
    Generates an answer using the LLM based on the provided contexts.
    """
    ctx = "\n\n".join([f"Source: {c['source']}\n{c['text']}" for c in contexts])
    
    prompt = (
        f"You are a helpful assistant for the Bank of Maharashtra. \n"
        f"Answer the user's question based *only* on the provided context. \n"
        f"Do not use any external knowledge. \n"
        f"If the answer is not found in the context, say 'I am sorry, I don't have that information based on the provided documents.'\n\n"
        f"--- CONTEXT ---\n{ctx}\n\n"
        f"--- QUESTION ---\n{question}\n\n"
        f"--- ANSWER ---"
    )
    
    try:
        response = st.session_state.openai_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=500
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        st.error(f"Error calling OpenAI API: {e}", icon="🔥")
        return None



st.title("🏦 Bank of Maharashtra Loan Product Assistant")
st.markdown("This assistant is a proof-of-concept RAG system. It can only answer questions about the loan products found on the bank's website.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("What is your question about BoM loans?"):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            contexts = retrieve(prompt, top_k=3)
            
            if not contexts:
                response = "I am sorry, I couldn't find any relevant information in my documents to answer your question."
            else:
                response = generate_answer(prompt, contexts)
                if response:
                    sources = {c['source'] for c in contexts}
                    response += "\n\n---\n*Sources:* \n" + "\n".join(f"- {s}" for s in sources)
                else:
                    response = "An error occurred while generating the answer."
            
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})