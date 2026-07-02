import arxiv

search = arxiv.Search(
    query="Large Language Models",
    max_results=4
)

client = arxiv.Client()

for result in client.results(search):
    print("Title:", result.title)
    print("Author:", result.Author)
    print("Summary:", result.summary[:300])
    print()