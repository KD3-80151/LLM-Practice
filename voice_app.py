"""Ask the PDF by voice. Usage:  python voice_app.py"""
import os

import gradio as gr

from asr import LIBRARY, MODELS, transcribe
from rag import PDF_PATH, ask, build_index


def reply(recording, lang):
    if recording is None:
        return "", "Record a question first."
    question = transcribe(*recording, lang)  # recording is (sample rate, numbers)
    if not question:
        return "", "I did not hear any words."
    text, pages, provider = ask(collection, question)
    return question, f"{text}\n\n(Pages: {pages} | Answered by: {provider})"


if __name__ == "__main__":
    if not os.path.exists(LIBRARY):
        raise SystemExit(f"TinyASR is not built yet: {LIBRARY} is missing.")
    collection = build_index(PDF_PATH)
    gr.Interface(
        fn=reply,
        inputs=[gr.Audio(sources=["microphone"], type="numpy"), gr.Radio(list(MODELS), value="en", label="Language")],
        outputs=[gr.Textbox(label="What I heard"), gr.Textbox(label="Answer")],
        title="Ask a PDF by voice", description=f"Ask about {PDF_PATH}",
    ).launch(inbrowser=True)
