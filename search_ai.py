from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter
from sentence_transformers import SentenceTransformer, util

text = Path("data/handbook.md").read_text(encoding="utf-8")
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")]
)
chunks = splitter.split_text(text)

model = SentenceTransformer("all-MiniLM-L6-v2")
texts = [c.metadata["section"] + ": " + c.page_content for c in chunks]
chunk_vectors = model.encode(texts)

question = input("Ask a question: ")
scores = util.cos_sim(model.encode(question), chunk_vectors)[0]
best = chunks[int(scores.argmax())]
print("Section:", best.metadata["section"])
print(best.page_content)
