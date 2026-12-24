
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Answer the question using only the following context.
If the answer is not available in the context,
say that you don't know.

Context:
{context}

Question:
{question}

Answer:
""")

chain = prompt | llm

response = chain.invoke({
    "context": "RAG combines information retrieval with language generation.",
    "question": "What is RAG?"
})

print(response.content)
