import os

import gradio as gr
from rag_pipeline import RAGAgent, RAGPipeline

class RAGApp:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.agent = RAGAgent(pipeline)

    def _on_upload(self, pdf_path):
        if pdf_path is None:
            return "Please choose a PDF file."
        n_chunks = self.pipeline.ingest(pdf_path)
        return f"Indexed {n_chunks} chunks, ready for questions."

    def _on_ask(self, question):
        if not self.pipeline.is_ready:
            return "Please upload and index a PDF first.", "", ""
        if not question.strip():
            return "Please type a question.", "", ""
        answer, retrieved, trace = self.agent.answer(question)

        trace_lines = [
            f"Needed retrieval: {'no (answered directly)' if trace['used_direct'] else 'yes'}",
            f"Retrieval attempts: {trace['retrieval_attempts']}",
        ]
        if trace["rewrites"]:
            trace_lines.append("Rewritten queries: " + " -> ".join(trace["rewrites"]))
        if trace.get("exhausted_retries"):
            trace_lines.append("Note: no attempt passed grading — answered from best-effort context.")
        agent_trace = "\n".join(trace_lines)

        sources = "\n\n".join(
            f"[score {r['score']:.2f}] {r['text'][:300]}..." for r in retrieved
        )
        return answer, agent_trace, sources

    def build(self):
        with gr.Blocks(title="PDF Q&A (RAG)") as demo:
            gr.Markdown("# PDF Q&A with hybrid retrieval + reranking")

            with gr.Row():
                pdf = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
                status = gr.Textbox(label="Status", interactive=False)

            question = gr.Textbox(label="Question", placeholder="Ask about the document...")
            ask_btn = gr.Button("Ask", variant="primary")
            answer = gr.Textbox(label="Answer", lines=6)
            trace_box = gr.Textbox(label="Agent trace", lines=3)
            sources = gr.Textbox(label="Retrieved context", lines=8)

            # wire events to methods
            pdf.upload(self._on_upload, inputs=pdf, outputs=status)
            outputs = [answer, trace_box, sources]
            ask_btn.click(self._on_ask, inputs=question, outputs=outputs)
            question.submit(self._on_ask, inputs=question, outputs=outputs)

        return demo
    
if __name__ == "__main__":
    app = RAGApp(RAGPipeline())
    app.build().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )