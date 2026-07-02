from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import TokenTextSplitter

splitter = TokenTextSplitter(
    chunk_size = 100,
    chunk_overlap = 10
)

data = PyPDFLoader("documents loader/thesis pdf.pdf")

docs = data.load()

chunks = splitter.split_documents(docs)

print(len(chunks))

print(chunks[0])