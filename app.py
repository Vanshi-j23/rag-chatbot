import gradio as gr
from rag import RAGPipeline
import os

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

pipeline = RAGPipeline(groq_api_key=GROQ_API_KEY)

def chat(message, history):
    answer, sources = pipeline.generate_answer(message)
    source_text = ", ".join(sources)
    full_response = f"{answer}\n\n📄 *Sources: {source_text}*"
    return full_response

demo = gr.ChatInterface(
    fn=chat,
    title="Personal Knowledge Assistant",
    description="Ask me questions about my resume and technical background — answers are grounded in the actual documents.",
    examples=[
        "What internship is Vanshika currently doing?",
        "What monitoring tools does she work with?",
        "What is her LeetCode problem count?"
    ]
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)