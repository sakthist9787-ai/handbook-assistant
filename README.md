# School Staff Handbook Assistant

A small search assistant that answers staff questions from a handbook. All policies are invented.

## How it works
1. Splits the handbook by section
2. Turns each section into embeddings (all-MiniLM-L6-v2)
3. Finds the section closest in meaning to the question
4. Shows the exact policy and its source, or says "I don't know"

## What I learned
- Keyword search picked the wrong policy for "I have a fever"; embeddings found Sick Leave.
- A small model (Qwen2.5-0.5B) added details and a rule that were not in the handbook, so the final version shows exact text.
- I added a score threshold of 0.35 for questions the handbook does not cover.

## Results
6 of 6 test questions passed.

## Limits
Only 4 policies and 6 tests. The threshold was tuned on some of those questions and needs testing with new ones.

## Run it
    python -m pip install -r requirements.txt
    python final_answer.py
