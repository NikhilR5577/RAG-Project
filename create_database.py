#laod documents -> pyPDFLoader
#split into chunks -> recursivecharactertextsplitter
#create the embeddings -> Huggingfaceembeddings
#store into chroma -> Chroma DB

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

# Embedding model 
embedding_model = HuggingFaceEmbeddings(
    model_name = "BAAI/bge-small-en-v1.5"
)

# loading the documents
loader = PyPDFLoader("documents loader/deep.pdf")
docs = loader.load()

# splitter function
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

# creating chunks
chunks = splitter.split_documents(docs)

# puting chunks in the vector store 
vectorstore = Chroma.from_documents(
    documents = chunks,
    embedding = embedding_model,
    persist_directory="chroma-db"
)