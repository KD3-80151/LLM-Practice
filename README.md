# LLM-Practice

My practice work on LLMs and retrieval-augmented generation (RAG).

## Chat with a PDF
Ask questions about a PDF from the terminal or a web page.

- `rag.py`: splits the PDF into chunks, stores Gemini embeddings in Chroma, and answers from the closest chunks. It tries Rapid Router first, then Gemini, then Groq.
- `app.py`: Gradio web screen with chat memory. A follow-up is rewritten into a complete question before the search.

### Run it (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install google-genai groq pypdf chromadb requests python-dotenv gradio
```

Create a `.env` file:
```
GEMINI_API_KEY=
GROQ_API_KEY=
RAPID_ROUTER=
PDF_PATH=2506.18027v3.pdf
```

Download [the paper](https://arxiv.org/abs/2506.18027) into this folder (or point `PDF_PATH` at your own PDF), then:
```powershell
python rag.py eval   # 5 keyword-based tests
python rag.py        # ask in the terminal
python app.py        # web screen at http://127.0.0.1:7860
```

## Notebooks
`LlmPractice.ipynb` and `Copy_of_LLMPractice.ipynb` are the earlier Colab experiments.

## Voice input (TinyASR)
`voice_app.py` records a question, turns it into text with [TinyASR](https://github.com/dkaraush/tinyasr) and asks the PDF. `asr.py` calls the library through `ctypes`.

TinyASR is not included in this repo. To set it up you need [Rust](https://rustup.rs) (on Windows without Visual Studio, pick the `x86_64-pc-windows-gnu` toolchain):
```powershell
git clone https://github.com/dkaraush/tinyasr
cd tinyasr
cargo rustc --release --features c-api --lib --crate-type cdylib
cd ..
python -c "import gzip, os; os.makedirs('asr_models', exist_ok=True); [open('asr_models/'+m, 'wb').write(gzip.open('tinyasr/models/'+m+'.gz').read()) for m in ('en-es-it-pt.tzf', 'hi-mr-ur.tzf', 'silero_vad.onnx')]"
python voice_app.py
```
