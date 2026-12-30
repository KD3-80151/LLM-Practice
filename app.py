"""Web screen for rag.py. Usage:  python app.py"""
import gradio as gr

from rag import PDF_PATH, ask, build_index, llm

collection = build_index(PDF_PATH)  # runs once, when the app starts


def plain_text(content):
    """Gradio stores a message as a string or as a list of {"type": "text", ...} parts."""
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content if isinstance(part, dict))


def standalone_question(message, history):
    """Rewrite a follow-up ("tell me more about it") into a question that makes sense alone."""
    if not history:
        return message
    chat = "\n".join(
        f"{m['role']}: {plain_text(m['content']).split('*Searched for:')[0].strip()}"
        for m in history[-6:])  # the last 3 questions and answers
    prompt = f"""Rewrite the last question so it can be understood without the chat.
Replace words like "it" or "they" with what they refer to.
If it is already complete, repeat it unchanged. Reply with the question only.

Chat:
{chat}

Last question: {message}"""
    rewritten, _ = llm(prompt)
    return rewritten.strip()


def reply(message, history):
    """Gradio calls this for every question, with the earlier messages in history."""
    if not message.strip():
        return "Please type a question."
    question = standalone_question(message, history)
    text, pages, provider = ask(collection, question)
    return f"{text}\n\n*Searched for: {question} | Pages: {pages} | Answered by: {provider}*"


demo = gr.ChatInterface(fn=reply, title="Chat with a PDF", description=f"Ask about {PDF_PATH}")

if __name__ == "__main__":
    demo.launch(inbrowser=True)  # local only: http://127.0.0.1:7860
