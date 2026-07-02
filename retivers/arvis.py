from langchain_community.retrievers import ArxivRetriever

# creata the retiver

retriever = ArxivRetriever(
    load_max_docs= 4,
    load_all_available_meta= True
)
# meta data mtlb kon author hai, kha bna hai !

# query arvix 
docs = retriever.invoke("Large Language Models")

# printing result 
for i, doc in enumerate(docs):
    print(f"\nResult {i+1}")
    print("Tittle :",doc.metadata.get("Tittle"))
    print("Authors :", doc.metadata.get("Authors"))
    print("Summary :", doc.page_content) # [:500] -> to print first 500 characters