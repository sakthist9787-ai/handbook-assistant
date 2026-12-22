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

tests = [
    ("I have a fever, what should I do?", "Sick Leave"),
    ("What time do I sign in?", "Arrival and Sign-in"),
    ("Who can pick up a child?", "Student Pickup"),
    ("How many adults watch recess?", "Playground Duty"),
    ("Can I bring my dog to school?", "I don't know"),
    ("What is for lunch today?", "I don't know"),
]

passed = 0
for question, expected in tests:
    scores = util.cos_sim(finder.encode(question), vectors)[0]
    score = float(scores.max())
    got = chunks[int(scores.argmax())].metadata["section"] if score >= 0.35 else "I don't know"
    result = "PASS" if got == expected else "FAIL"
    passed += got == expected
    print(f"{result} | {score:.2f} | {question} -> {got}")

print(f"Passed {passed} of {len(tests)}")
