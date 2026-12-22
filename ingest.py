from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter

text = Path("data/handbook.md").read_text(encoding="utf-8")

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")]
)
chunks = splitter.split_text(text)

print(f"Total chunks: {len(chunks)}")
for chunk in chunks:
    print("---")
    print(chunk.metadata.get("section"))
    print(chunk.page_content)
