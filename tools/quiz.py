"""Does foraging change the answers? 60 short questions with answers a program can check.

    python tools/quiz.py <packed model> --slots 40 --prices 0 0.2 0.4 --json results/quiz.json

Sixty questions are few: a difference of two or three answers means nothing.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

QUESTIONS = [
    # facts
    ("What is the capital of Australia?", "canberra"), ("What is the capital of Canada?", "ottawa"), ("What is the chemical symbol for gold?", r"\bau\b"),
    ("Which planet is the largest in our solar system?", "jupiter"), ("Who wrote the play Romeo and Juliet?", "shakespeare"), ("In which year did the first humans land on the Moon?", "1969"),
    ("What is the longest river in South America?", "amazon"), ("Which gas do plants take in for photosynthesis?", r"carbon dioxide|co2|co₂"), ("How many bones does an adult human have?", "206"),
    ("What is the currency of Japan?", "yen"), ("Which element has the atomic number 1?", "hydrogen"), ("Who painted the Mona Lisa?", "leonardo|vinci"),
    ("What is the freezing point of water in degrees Fahrenheit?", "32"), ("Which ocean lies between Europe and North America?", "atlantic"), ("What is the square root of 144?", r"\b12\b"),
    ("Which animal is the largest on Earth?", "blue whale"), ("What language is spoken in Brazil?", "portuguese"), ("In which country is the city of Marrakesh?", "morocco"),
    ("Who developed the theory of general relativity?", "einstein"), ("What do you call a baby kangaroo?", "joey"),
    # arithmetic
    ("What is 17 times 6?", r"\b102\b"), ("What is 144 divided by 9?", r"\b16\b"), ("What is 389 plus 476?", r"\b865\b"), ("What is 1000 minus 377?", r"\b623\b"), ("What is 15 percent of 80?", r"\b12\b"),
    ("What is 2 to the power of 9?", r"\b512\b"), ("What is 7 factorial?", r"5,?040"), ("What is 23 times 11?", r"\b253\b"), ("What is the sum of the numbers from 1 to 20?", r"\b210\b"),
    ("What is three quarters of 200?", r"\b150\b"), ("How many minutes are there in 3.5 hours?", r"\b210\b"), ("What is the next prime number after 31?", r"\b37\b"),
    # small problems
    ("Tom has 5 boxes with 12 pencils each. He gives away 17 pencils. How many pencils are left?", r"\b43\b"), ("A train travels 180 km in 2 hours. How far does it travel in 5 hours at the same speed?", r"\b450\b"),
    ("A shirt costs 40 dollars and is reduced by 25 percent. What is the new price?", r"\b30\b"), ("Anna is 4 years older than Ben. Together they are 28. How old is Ben?", r"\b12\b"),
    ("A rectangle is 8 cm long and 5 cm wide. What is its area?", r"\b40\b"), ("If today is Wednesday, which day will it be in 10 days?", "saturday"),
    ("Lisa reads 15 pages a day. How many days does she need for a book with 240 pages?", r"\b16\b"), ("A bottle holds 750 ml. How many full 200 ml glasses can you pour from it?", r"\b3\b"),
    ("What comes next: 2, 6, 18, 54?", r"\b162\b"), ("I have 3 apples, eat one and buy 6 more. How many do I have?", r"\b8\b"),
    # German
    ("Was ist die Hauptstadt von Italien?", r"\brom\b"), ("Wie heißt der höchste Berg der Welt?", "everest"), ("Wie viele Tage hat ein Schaltjahr?", "366"), ("Was ist das Gegenteil von \"groß\"?", "klein"),
    ("Übersetze ins Englische: Der Hund schläft.", r"dog (is )?sleep"), ("Wie viele Beine hat eine Spinne?", r"\b8\b|acht"), ("Welche Farbe entsteht aus Blau und Gelb?", "grün"), ("Was ist 12 mal 12?", r"\b144\b"),
    # words, code
    ("Spell the word \"cat\" backwards.", r"\btac\b"), ("What is the plural of \"mouse\" (the animal)?", r"\bmice\b"), ("What is the past tense of \"to go\"?", r"\bwent\b"), ("Which word does not belong: apple, banana, carrot, cherry?", "carrot"),
    ("In Python, what does len([4, 5, 6]) return?", r"\b3\b"), ("In Python, what does 'ab' * 3 give?", "ababab"), ("Which HTML tag makes the largest heading?", "h1"), ("What does CPU stand for?", "central processing unit"),
    ("Convert the binary number 1010 to decimal.", r"\b10\b"), ("How many bits are in one byte?", r"\b8\b|eight"),
]

if __name__ == "__main__":
    from quantenram.cli import question_to_ids
    from quantenram.run import Pantry, write

    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("--slots", type=int, default=40)
    a.add_argument("--prices", type=float, nargs="+", default=[0, 0.2, 0.4])
    a.add_argument("--limit", type=int, default=160)
    a.add_argument("--json", type=Path)
    a = a.parse_args()
    rows = []
    for price in a.prices:
        p, right, answers = Pantry(a.folder, a.slots, price, length=400), 0, []
        needs = reads = 0
        for q, good in QUESTIONS:
            hint = "\nAntworte in einem kurzen Satz." if re.search(r"^(Was|Wie|Welche|Übersetze)", q) else "\nAnswer in one short sentence."
            tok, ids, ends = question_to_ids(a.folder, q + hint)
            text = tok.decode(write(p, ids, a.limit, ends))
            ok = bool(re.search(good, text.lower()))
            right += ok
            needs, reads = needs + p.needs, reads + p.reads
            answers.append(dict(question=q, answer=text.strip(), right=ok))
        rows.append(dict(price=price, slots=p.slots, right=right, questions=len(QUESTIONS), miss=reads / needs, answers=answers))
        print(f"price {price:<4} {right} of {len(QUESTIONS)} right, {100 * reads / needs:.1f}% of the experts read from the SSD", flush=True)
        for x in answers:
            if not x["right"]:
                print("   wrong:", x["question"], "->", x["answer"][:90].replace("\n", " "))
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
