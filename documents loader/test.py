from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import CharacterTextSplitter

# splitter function

splitter = CharacterTextSplitter(
    seperator = "",
    chunk_size = 1000,
    chunk_overlap = 200
)

data = TextLoader("documents loader/notes.txt")

docs = data.load()

chunks = splitter.split_documents(docs)

# document = [(metadata , pagecontent)]
# docs[0]-> we will be able to see the 
# len(docs) = 1 and len(docints[0].page_content = some number)

print(len(chunks))

for i in chunks:
    print(i.page_content)
    print()
    print()
    print()


# print(docs[0].page_content, docs[0].metadata, len(docs), len(docs[0].page_content))