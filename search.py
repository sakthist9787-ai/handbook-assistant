import re
from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_community.retrievers import BM25Retriever

text = Path("data/handbook.md").read_text(encoding="utf-8")
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")]
)
chunks = splitter.split_text(text)

def words(s):
    return re.findall(r"\w+", s.lower())

retriever = BM25Retriever.from_documents(chunks, preprocess_func=words)
retriever.k = 1

question = input("Ask a question: ")
best = retriever.invoke(question)[0]
print("Section:", best.metadata["section"])
print(best.page_content)
