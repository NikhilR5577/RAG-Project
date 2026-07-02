from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs = [
    Document(page_content="Python is widely used in Artificial Intelligence.",metadata={"source":"AI_book"}),
    Document(page_content="Pandas is used for data analysis in Python.",metadata={"source":"DataScience_book"}),
    Document(page_content="Neural network are used in deep learing.",metadata={"source":"DL_book"}),
]

# embedding_model = OpenAIEmbeddings()

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

# for vectordatabase we are using Chroma !!
# vectordatabase is in chroma from documents here persitant_directory = "chroma-db"

vectorstore = Chroma.from_documents(
    documents = docs,
    embedding = embedding_model,
    persist_directory ="chroma-db"
)
# Here similarity_search already exhist in vectorstore 

result = vectorstore.similarity_search("What is used for Data Analysis ?",k=2)

for r in result:
    print(r.page_content)
    print(r.metadata)
    
    
# function used below is have multiple search techinique
    
retriver = vectorstore.as_retriever()

docs =  retriver.invoke("Explain Deep Learing ?")

for d in docs:
    print(d.page_content)