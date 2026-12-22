from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter
from sentence_transformers import SentenceTransformer, util

text = Path("data/handbook.md").read_text(encoding="utf-8")
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")]
)
chunks = splitter.split_text(text)

finder = SentenceTransformer("all-MiniLM-L6-v2")
vectors = finder.encode([c.metadata["section"] + ": " + c.page_content for c in chunks])

question = input("Ask a question: ")
scores = util.cos_sim(finder.encode(question), vectors)[0]

if scores.max() < 0.35:
    print("Answer: I don't know. That is not in the handbook.")
else:
    best = chunks[int(scores.argmax())]
    print("Answer: The handbook says:", best.page_content)
    print("Source:", best.metadata["section"])
