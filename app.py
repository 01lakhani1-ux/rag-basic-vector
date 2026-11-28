"""
Browser interface for the Basic Vector RAG (Gradio).

Run:
  python app.py
Then open the link printed in the terminal (in Colab a public *.gradio.live link is created).
"""

import os

os.environ.setdefault("GROQ_MODEL", "openai/gpt-oss-120b")

import gradio as gr
from sentence_transformers import SentenceTransformer

import rag_basic as rb

# ------------------------------------------------------------ build / load the index once
embedder = SentenceTransformer(rb.EMBED_MODEL)
if os.path.exists(os.path.join(rb.INDEX_DIR, "faiss.index")):
    index, chunks = rb.load_index()
else:
    chunks = rb.chunk_documents(rb.load_documents())
    index = rb.build_index(chunks, embedder)
    rb.save_index(index, chunks)


def ask(question, top_k):
    question = (question or "").strip()
    if not question:
        return "Please type a question.", ""

    contexts = rb.retrieve(question, index, chunks, embedder, int(top_k))
    answer = rb.generate(question, contexts)

    steps = (
        "### Pipeline steps\n"
        f"1. **Loaded** {len({c['source'] for c in chunks})} documents from `data/`\n"
        f"2. **Chunked** into {len(chunks)} chunks ({rb.CHUNK_SIZE} words, {rb.CHUNK_OVERLAP} overlap)\n"
        f"3. **Embedded** with `{rb.EMBED_MODEL}`\n"
        f"4. **Indexed** in FAISS ({index.ntotal} vectors)\n"
        f"5. **Retrieved** top-{int(top_k)} chunks by cosine similarity\n"
        f"6. **Generated** the answer with `{rb.LLM_MODEL}`\n\n"
        "### Retrieved chunks\n"
        "| Rank | Chunk | Similarity |\n|---|---|---|\n"
        + "\n".join(f"| {i + 1} | `{c['id']}` | {c['score']:.3f} |" for i, c in enumerate(contexts))
        + "\n\n"
        + "\n\n".join(f"**{c['id']}**\n> {c['text']}" for c in contexts)
    )
    return answer, steps


with gr.Blocks(title="Basic Vector RAG") as demo:
    gr.Markdown(
        "# Basic Vector RAG – Cybersecurity Knowledge Assistant\n"
        "Ask a question about phishing, malware, ransomware, DDoS, SQL injection, "
        "brute force attacks or incident response. The answer is generated **only** from the document collection."
    )
    with gr.Row():
        question = gr.Textbox(label="Your question", placeholder="e.g. How can an organisation protect itself against ransomware?", scale=4)
        top_k = gr.Slider(1, 6, value=3, step=1, label="Chunks to retrieve (top-k)", scale=1)
    button = gr.Button("Ask", variant="primary")
    answer = gr.Markdown(label="Answer")
    with gr.Accordion("How the answer was found (retrieval details)", open=False):
        details = gr.Markdown()

    gr.Examples(
        examples=[
            ["How can an organisation protect itself against ransomware?"],
            ["What are the warning signs of a phishing email?"],
            ["How do you prevent SQL injection?"],
            ["What are the phases of incident response?"],
        ],
        inputs=question,
    )

    button.click(ask, inputs=[question, top_k], outputs=[answer, details])
    question.submit(ask, inputs=[question, top_k], outputs=[answer, details])


if __name__ == "__main__":
    demo.launch(share=True)
