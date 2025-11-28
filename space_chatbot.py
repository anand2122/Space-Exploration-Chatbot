import os
from typing import List, Optional

import gradio as gr

# ---------------------------
# Environment Config
# ---------------------------
os.environ.setdefault("LANGSMITH_TRACING", "true")  # Enables LangSmith tracing for RAG

# ---------------------------
# LangChain Imports
# ---------------------------
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores.faiss import FAISS
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# ---------------------------
# User Config
# ---------------------------
PDF_PATH = "space_exploration.pdf"
CHUNK_SIZE = 120
CHUNK_OVERLAP = 15

VECTOR_STORE = "faiss"       # Choose between "faiss" or "chroma"
FAISS_DIR = "faiss_index"
CHROMA_DIR = "./chroma_db"
CHROMA_COLLECTION_NAME = "space_missions"

EMBEDDING_MODEL = "nomic-embed-text:latest"
OLLAMA_CHAT_MODEL = "gemma2:2b" 
TOP_K = 3

# ---------------------------
# Load and Split PDF
# ---------------------------
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)
chunks = splitter.split_documents(docs)

# Extract plain text from chunks for embeddings
texts = [doc.page_content if hasattr(doc, "page_content") else str(doc) for doc in chunks]

# ---------------------------
# Embeddings Setup
# ---------------------------
emb = OllamaEmbeddings(model=EMBEDDING_MODEL)

# ---------------------------
# Vector Store Initialization
# ---------------------------
if VECTOR_STORE == "faiss":
    if os.path.exists(FAISS_DIR):
        db = FAISS.load_local(
            folder_path=FAISS_DIR,
            embeddings=emb,
            allow_dangerous_deserialization=True
        )
    else:
        db = FAISS.from_texts(texts, emb)
        db.save_local(FAISS_DIR)

elif VECTOR_STORE == "chroma":
    db = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=emb
    )
    db.add_documents(chunks)
    db.persist()

retriever = db.as_retriever(search_kwargs={"k": TOP_K})

# ---------------------------
# LLM Setup
# ---------------------------
llm = ChatOllama(model=OLLAMA_CHAT_MODEL)

# ---------------------------
# Prompt Template
# ---------------------------
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are SpaceBot, an expert in space exploration.

Use ONLY the following context to answer.
If the answer is not in the context, reply:
"I don't know based on the document."

Context:
{context}

Question:
{question}

Answer:
"""
)

# ---------------------------
# RAG Chain
# ---------------------------
rag_chain = (
    RunnableParallel(
        context=retriever,
        question=RunnablePassthrough()
    )
    | prompt
    | llm
)

# ---------------------------
# Chat History
# ---------------------------
chat_history = InMemoryChatMessageHistory()

# ---------------------------
# Gradio Answer Function
# ---------------------------
def answer_fn(user_input: str, history: Optional[List[dict]] = None):
    if history is None:
        history = []

    user_input = user_input.strip()
    if not user_input:
        history.append({"role": "assistant", "content": "Please enter a question before submitting."})
        return history, ""

    # Run the RAG chain
    result = rag_chain.invoke(user_input)

    # Extract answer safely
    if hasattr(result, "content"):
        answer = result.content
    elif isinstance(result, dict):
        answer = result.get("content") or result.get("answer") or str(result)
    else:
        answer = str(result)

    # Update chat history
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": answer})

    return history, ""

# ---------------------------
# Gradio UI
# ---------------------------
with gr.Blocks() as demo:
    gr.Markdown("## 🚀 SpaceBot")
    gr.Markdown("Hello, I am SpaceBot, your guide to space exploration. Ask me about missions or astronomy!")

    chatbot = gr.Chatbot()
    txt = gr.Textbox(placeholder="Ask something about space...", lines=1, interactive=True)
    submit = gr.Button("Submit")
    clear = gr.Button("Clear Chat")

    # Submit question
    txt.submit(answer_fn, [txt, chatbot], [chatbot, txt])
    submit.click(answer_fn, [txt, chatbot], [chatbot, txt])

    # Clear chat
    clear.click(lambda: ([], ""), None, [chatbot, txt])

if __name__ == "__main__":
    demo.launch()
