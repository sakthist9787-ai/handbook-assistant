from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline

text = Path("data/handbook.md").read_text(encoding="utf-8")
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")]
)
chunks = splitter.split_text(text)

finder = SentenceTransformer("all-MiniLM-L6-v2")
vectors = finder.encode([c.metadata["section"] + ": " + c.page_content for c in chunks])
writer = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")

question = input("Ask a question: ")
scores = util.cos_sim(finder.encode(question), vectors)[0]
best = chunks[int(scores.argmax())]

print('Score:', round(float(scores.max()), 2))
if scores.max() < 0.35:
    print("Answer: I don't know. That is not in the handbook.")
    raise SystemExit

messages = [
    {"role": "system", "content": "You are a friendly school assistant. Repeat the rule from this policy in one short sentence. Add nothing else. Policy: " + best.page_content},
    {"role": "user", "content": question},
]
result = writer(messages, max_new_tokens=60, do_sample=False)
print("Answer:", result[0]["generated_text"][-1]["content"])
print("Source:", best.metadata["section"])

