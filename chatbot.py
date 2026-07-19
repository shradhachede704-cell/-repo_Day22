from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)

# Load API key
load_dotenv()

# Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

docs = splitter.split_documents(documents)

# Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001"
)

# Create FAISS database
db = FAISS.from_documents(docs, embeddings)

retriever = db.as_retriever(search_kwargs={"k":3})

# Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

# Conversation history
chat_history = []

print("\n===== RAG Chatbot with Memory =====")
print("Type 'exit' to quit.\n")

while True:

    question = input("You: ")

    if question.lower() == "exit":
        break

    # Retrieve relevant chunks
    retrieved_docs = retriever.get_relevant_documents(question)

    context = "\n\n".join(
        [doc.page_content for doc in retrieved_docs]
    )

    history = ""

    for q, a in chat_history:
        history += f"User: {q}\nAssistant: {a}\n"

    prompt = f"""
You are a helpful AI assistant.

Previous Conversation:
{history}

Document Context:
{context}

Current Question:
{question}

Answer only using the document context and previous conversation.
"""

    response = llm.invoke(prompt)

    answer = response.content

    print("\nBot:", answer)
    print("-"*60)

    chat_history.append((question, answer))
