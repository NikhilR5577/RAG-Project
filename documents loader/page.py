from langchain_community.document_loaders import WebBaseLoader

url = "https://www.apple.com/in/macbook-neo/?afid=p240%7Cgo~cmp-11182149775~adg-198153986049~ad-805250425609_kwd-330492267497~dev-c~ext-~prd-~mca-~nt-search&cid=aos-in-kwgo-txt-mac-mac--"

data = WebBaseLoader(url)

docs = data.load()

print(len(docs))
# number of document

print(len(docs[0].page_content))
# number of characters

print(docs[0].page_content[:1000])
# preview till 1000 words

# code to get only words 
text = docs[0].page_content 
clean_text = " ".join(text.split())
print(clean_text[:1000])