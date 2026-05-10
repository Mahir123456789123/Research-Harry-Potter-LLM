import re
import os

book_files = [
    "Book1.txt",
    "Book2.txt",
    "Book3.txt",
    "Book4.txt",
    "Book5.txt",
    "Book6.txt",
    "Book7.txt",
]

combined_text = ""

for filename in book_files:
    with open(filename, "r", encoding="utf-8") as f:
        text = f.read()

    # Remove "Page | <number> <book title line>" pattern
    text = re.sub(r'Page \| \d+.*?\n', '', text)

    # Remove the lone "/" at the very start (page marker artifact)
    text = re.sub(r'^/ \n', '', text)

    # Collapse 3+ consecutive newlines into 2 (clean up extra whitespace left behind)
    text = re.sub(r'\n{3,}', '\n\n', text)

    combined_text += text.strip() + "\n\n"

output_file = "harry_potter.txt"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(combined_text)

print(f"Done! Combined file saved as '{output_file}'")
print(f"Total characters: {len(combined_text):,}")
print(f"Total words (approx): {len(combined_text.split()):,}")