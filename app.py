"""Web screen for rag.py. Usage:  python app.py"""
import gradio as gr

from rag import PDF_PATH, ask, build_index

collection = build_index(PDF_PATH)  # runs once, when the app starts


def reply(message, history):
    """Gradio calls this for every question. Each question is answered on its own."""
    if not message.strip():
        return "Please type a question."
    text, pages, provider = ask(collection, message)
    return f"{text}\n\n*Pages searched: {pages} | Answered by: {provider}*"


demo = gr.ChatInterface(fn=reply, title="Chat with a PDF", description=f"Ask about {PDF_PATH}")

if __name__ == "__main__":
    demo.launch(inbrowser=True)  # local only: http://127.0.0.1:7860
