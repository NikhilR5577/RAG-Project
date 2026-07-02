from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

data = PyPDFLoader("documents loader/deep.pdf")

docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100
)

chunks = splitter.split_documents(docs)

question = input("Ask a question : ")

tempelete = ChatPromptTemplate.from_messages([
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

# mistral small 3.2
model = ChatMistralAI(model = "mistral-small-2506")

prompt = tempelete.format_messages(
    context = docs.page_content,
    question=question    
)

result = model.invoke(prompt)

print(result.content)