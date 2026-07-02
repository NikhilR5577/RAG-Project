from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = HuggingFaceEmbeddings(
    model_name = "BAAI/bge-small-en-v1.5"
)

vectorstore = Chroma(
    persist_directory= "chroma-db",
    embedding_function= embedding_model
)

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs ={
        "k":4,
        "fetch_k":10,
        "lamda_mult":0.5
    }
)

llm = ChatMistralAI(model = "mistral-small-2506")

# prompt template
prompt = ChatPromptTemplate.from_messages([
    ('system',
     """
You are an intelligent question-answering assistant.

Your task is to answer the user's question using ONLY the provided context.

Rules:
1. Use only the information present in the context.
2. Do not make up facts or hallucinate.
3. If the answer is not present in the context, say:
   "I could not find the answer in the provided documents."
4. Be concise and accurate.
5. Explain clearly when appropriate.
""" 
    ),
    ('human',
    """
Context:
{context}

Question:
{question}

Answer:
"""
    )
])

print("RAG system created.")
print("Press 0 to Exit.")

# creating loop for long multiple query in a single chat

while True:
    query = input("You : ")
    if query == '0':
        break
    
    docs = retriever.invoke(query)
    
    context ="\n\n".join(
        [doc.page_content for doc in docs]
    )
    # to join the page content of differnt outputs
    
    final_prompt = prompt.invoke({
        "context" :context,
        "question" : query
    })
    
    response = llm.invoke(final_prompt)
    
    print(f"\n AI : {response.content}")