import gradio as gr
from rag_pipeline import RAGPipeline

class RAGApp:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        
    def _on_upload(self, pdf_path):
        if pdf_path is None:
            return "Please choose a PDF file."
        n_chunks = self.pipeline.ingest(pdf_path)
        return f"Indexed {n_chunks} chunks, ready for questions."
    
    def _on_ask(self, question):
        if not self.pipeline.is_ready:
            return "Please upload and index a PDF first.", ""
        if not question.strip():
            return "Please type a question.", ""
        answer, retrieved = self.pipeline.answer(question)
        sources = "\n\n".join(
            f"[score {r['score']:.2f}] {r['text'][:300]}..." for r in retrieved
        )
        return answer, sources
    
    def build(self):
        with gr.Blocks(title="PDF Q&A (RAG)") as demo:
            gr.Markdown("# PDF Q&A with hybrid retrieval + reranking")
            
            with gr.Row():
                pdf = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
                status = gr.Textbox(label="Status", interactive=False)
                
            question = gr.Textbox(label="Question", placeholder="Ask about the document...")
            ask_btn = gr.Button("Ask", variant="primary")
            answer = gr.Textbox(label="Answer", lines=6)
            sources = gr.Textbox(label="Retrieved context", lines=8)
            
            # wire events to methods
            pdf.upload(self._on_upload, inputs=pdf, outputs=status)
            ask_btn.click(self._on_ask, inputs=question, outputs=[answer, sources])
            question.submit(self._on_ask, inputs=question, outputs=[answer, sources])
        
        return demo
    
if __name__ == "__main__":
    app = RAGApp(RAGPipeline())
    app.build().launch()