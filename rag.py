"""Chat with a PDF. Usage:  python rag.py         (ask questions)
                          python rag.py eval    (run the tests)
"""
import hashlib
import os
import re
import sys
import time

import chromadb
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq
from pypdf import PdfReader

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH", "2506.18027v3.pdf")
EMBED_MODEL = "gemini-embedding-001"
GEMINI_MODEL = "gemini-flash-lite-latest"
GROQ_MODEL = "openai/gpt-oss-120b"
RAPID_MODEL = "google/gemma-4-31b-it:free"

if not os.getenv("GEMINI_API_KEY"):
    sys.exit("GEMINI_API_KEY is missing. Add it to the .env file.")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def chunk_text(text, chunk_size=1000, overlap=200):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start, end)
            if cut > start:
                end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else end
    return chunks


def embed_texts(texts, batch_size=20):
    vectors = []
    for i in range(0, len(texts), batch_size):
        res = client.models.embed_content(model=EMBED_MODEL, contents=texts[i:i + batch_size])
        vectors.extend(list(e.values) for e in res.embeddings)
        time.sleep(1)
    return vectors


def build_index(pdf_path):
    """Embed the PDF once. Later runs reuse the saved vectors in ./chroma_db."""
    if not os.path.exists(pdf_path):
        sys.exit(f"PDF not found: {pdf_path}. Copy it into this folder or set PDF_PATH in .env.")
    chunks, metas = [], []
    for page_no, page in enumerate(PdfReader(pdf_path).pages, start=1):
        for c in chunk_text(page.extract_text() or ""):
            if c:
                chunks.append(c)
                metas.append({"page": page_no})
    if not chunks:
        sys.exit("No text found in this PDF (it may be a scanned image).")

    with open(pdf_path, "rb") as f:
        name = "pdf_" + hashlib.md5(f.read()).hexdigest()[:12]
    collection = chromadb.PersistentClient(path="chroma_db").get_or_create_collection(
        name, metadata={"hnsw:space": "cosine"})
    if collection.count() != len(chunks):
        print(f"Embedding {len(chunks)} chunks...")
        collection.upsert(ids=[str(i) for i in range(len(chunks))], documents=chunks,
                          metadatas=metas, embeddings=embed_texts(chunks))
    else:
        print(f"Using {len(chunks)} saved chunks.")
    return collection


def ask_rapid(prompt):
    r = requests.post(
        "https://rapidrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['RAPID_ROUTER']}"},
        json={"model": RAPID_MODEL, "temperature": 0.2,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def ask_gemini(prompt):
    return client.models.generate_content(
        model=GEMINI_MODEL, contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2)).text


def ask_groq(prompt):
    r = Groq(api_key=os.environ["GROQ_API_KEY"]).chat.completions.create(
        model=GROQ_MODEL, temperature=0.2,
        messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content


def llm(prompt):
    """Try Rapid Router first, then Gemini, then Groq."""
    for name, call in [("Rapid Router", ask_rapid), ("Gemini", ask_gemini), ("Groq", ask_groq)]:
        try:
            text = call(prompt)
            if text:
                return text, name
        except Exception as e:
            print(f"  {name} failed: {str(e)[:100]}")
    raise RuntimeError("All providers failed. Check your keys and limits.")


def ask(collection, question, top_k=4):
    res = collection.query(query_embeddings=embed_texts([question]), n_results=top_k)
    context = "\n\n---\n\n".join(res["documents"][0])
    prompt = f"""Use the context below to answer the question.
If the context contains the answer, even partly, give it.
Only if it has no relevant information, reply exactly: "I don't know based on the document."

Context:
{context}

Question: {question}"""
    text, provider = llm(prompt)
    pages = sorted({m["page"] for m in res["metadatas"][0]})
    return text, pages, provider


TESTS = [
    ("What format are the PDFs converted to during preprocessing?", ["markdown"]),
    ("What page elements are removed during preprocessing?", ["header", "headers", "footer", "footers"]),
    ("What is done to images so they can be used for retrieval?", ["caption", "captions", "captioning"]),
    ("What are the language models fine-tuned to be?", ["rag-aware"]),
    ("How much money in US dollars did it cost to train the models?", None),  # should refuse
]


def run_eval(collection):
    passed = 0
    for question, keywords in TESTS:
        text, _, provider = ask(collection, question)
        out = text.lower()
        refused = "i don't know" in out.replace("\u2019", "'")
        if keywords is None:
            ok = refused
        else:
            ok = not refused and any(re.search(rf"\b{re.escape(k)}\b", out) for k in keywords)
        passed += ok
        print("PASS" if ok else "FAIL", "|", provider, "|", question)
        if not ok:
            print("      model said:", text[:200])
        time.sleep(2)
    print(f"Score: {passed}/{len(TESTS)}")


def main():
    collection = build_index(PDF_PATH)
    if sys.argv[1:] == ["eval"]:
        run_eval(collection)
        return
    while True:
        question = input("\nQuestion (or 'exit'): ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if question:
            text, pages, provider = ask(collection, question)
            print(f"\n{text}\n(Pages: {pages} | Answered by: {provider})")


if __name__ == "__main__":
    main()
