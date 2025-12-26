from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate

CHROMA_DIR = "chroma_db"

PROMPT_TEMPLATE = """
You are a helpful AI assistant.

Answer the question ONLY using the context below.
Do NOT use outside knowledge.
If the answer is not present, say exactly:
"The information is not available in the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

def main():
    # Load embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load persistent vector DB
    vectordb = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    llm = Ollama(
        model="mistral",
        temperature=0
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    print("\n🤖 RAG System Ready. Type 'exit' to quit.\n")

    while True:
        question = input("❓ Question: ")
        if question.lower() == "exit":
            break

        # Retrieve documents
        docs = retriever.invoke(question)


        if not docs:
            print("\n📌 Answer:\nThe information is not available in the provided documents.\n")
            continue

        context = "\n\n".join(doc.page_content for doc in docs)

        formatted_prompt = prompt.format(
            context=context,
            question=question
        )

        answer = llm.invoke(formatted_prompt)

        print("\n📌 Answer:\n", answer, "\n")


if __name__ == "__main__":
    main()
