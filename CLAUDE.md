# PDF question-answering (RAG) practice project

## Goal
Move my Colab "chat with a PDF" app to VS Code on Windows. `rag.py` in this folder is the working code.
I know Java, JavaScript and C++, and I am learning Python. Explain Python briefly as we go.

## Setup (do these with me, one step at a time)
1. Check `python --version`. If Python is missing, tell me how to install it.
2. Create and activate a virtual environment (PowerShell):
   `python -m venv .venv` then `.venv\Scripts\Activate.ps1`
3. Install: `pip install google-genai groq pypdf chromadb requests python-dotenv`
4. Create `.gitignore` with these lines: `.env`, `.venv/`, `chroma_db/`
5. Create `.env` with these lines. I will type the key values myself:
   ```
   GEMINI_API_KEY=
   GROQ_API_KEY=
   RAPID_ROUTER=
   PDF_PATH=2506.18027v3.pdf
   ```
6. Check the PDF is in this folder, then run `python rag.py eval` and `python rag.py`.

## Rules
- Never print, log or commit the values in `.env`, and do not open that file.
- Provider order: Rapid Router (free model), then Gemini, then Groq. Embeddings use Gemini.
- Do not switch to a paid model without asking me.
- Change one thing at a time and re-run `python rag.py eval`.

## Next steps after it runs
1. Gradio web screen (`pip install gradio`).
2. Push to GitHub with a short README.
3. Hybrid (keyword + meaning) search and reranking.
4. AI agents with tool calling.
