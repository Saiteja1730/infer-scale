"""Build the quality-evaluation dataset (``quality_v1.jsonl``).

The dataset is authored here rather than scraped, for one reason: every item
needs a machine-checkable answer key and a category label, and public
benchmarks do not ship the checks this harness needs. Authoring it in code also
means the answer key can be reviewed as code, and the file can be regenerated
byte-identically.

Categories and what each one measures:

* ``factual`` - recall of a stable public fact.
* ``reasoning`` - a short deduction whose final answer is checkable.
* ``coding`` - a small code answer, checked by pattern (a function signature and
  the operation that makes it correct).
* ``math`` - arithmetic or a one-step word problem, checked numerically.
* ``json`` - an answer that must parse as JSON and satisfy a schema.
* ``grounded`` - an answer that must come from the supplied context and must not
  import a number or entity that is not in it.

Honesty notes that ship with the file (and with the dataset card):

* The answer keys are the author's, checked by hand against the sources a
  person would use. They are not taken from another benchmark's labels.
* ``difficulty`` is the author's judgement, not a measured property.
* ``reference`` is the longer phrasing used for semantic similarity. It is not
  a second answer key: correctness is decided by ``checks``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "quality_v1.jsonl"

#: Each item: id, category, difficulty, prompt, expected (short answer key),
#: reference (for similarity), checks, max_tokens.
ITEMS: list[dict] = [
    # --- factual -----------------------------------------------------
    {
        "id": "fact-01",
        "category": "factual",
        "difficulty": "easy",
        "prompt": "What is the capital of France? Answer with the city name only.",
        "expected": "Paris",
        "reference": "Paris",
        "checks": [{"type": "contains_all", "values": ["paris"]}],
        "max_tokens": 24,
    },
    {
        "id": "fact-02",
        "category": "factual",
        "difficulty": "easy",
        "prompt": "What is the capital of Japan? Answer with the city name only.",
        "expected": "Tokyo",
        "reference": "Tokyo",
        "checks": [{"type": "contains_all", "values": ["tokyo"]}],
        "max_tokens": 24,
    },
    {
        "id": "fact-03",
        "category": "factual",
        "difficulty": "easy",
        "prompt": "Which planet in our solar system is the largest? Answer with the planet name.",
        "expected": "Jupiter",
        "reference": "Jupiter is the largest planet in the solar system.",
        "checks": [{"type": "contains_all", "values": ["jupiter"]}],
        "max_tokens": 24,
    },
    {
        "id": "fact-04",
        "category": "factual",
        "difficulty": "medium",
        "prompt": "What is the chemical symbol for gold? Answer with the symbol only.",
        "expected": "Au",
        "reference": "Au",
        "checks": [{"type": "regex_any", "patterns": ["\\bau\\b"]}],
        "max_tokens": 16,
    },
    {
        "id": "fact-05",
        "category": "factual",
        "difficulty": "easy",
        "prompt": "How many continents are there on Earth? Answer with the number.",
        "expected": "7",
        "reference": "There are seven continents.",
        "checks": [{"type": "numeric", "value": 7}],
        "max_tokens": 16,
    },
    {
        "id": "fact-06",
        "category": "factual",
        "difficulty": "medium",
        "prompt": (
            "At sea level, at what temperature in degrees Celsius does water boil? "
            "Answer with the number."
        ),
        "expected": "100",
        "reference": "Water boils at 100 degrees Celsius at sea level.",
        "checks": [{"type": "numeric", "value": 100}],
        "max_tokens": 16,
    },
    {
        "id": "fact-07",
        "category": "factual",
        "difficulty": "easy",
        "prompt": "Who wrote the play Romeo and Juliet? Answer with the name.",
        "expected": "William Shakespeare",
        "reference": "William Shakespeare wrote Romeo and Juliet.",
        "checks": [{"type": "contains_all", "values": ["shakespeare"]}],
        "max_tokens": 24,
    },
    {
        "id": "fact-08",
        "category": "factual",
        "difficulty": "medium",
        "prompt": "What is the smallest prime number? Answer with the number.",
        "expected": "2",
        "reference": "The smallest prime number is 2.",
        "checks": [{"type": "numeric", "value": 2}],
        "max_tokens": 16,
    },
    # --- reasoning ---------------------------------------------------
    {
        "id": "reas-01",
        "category": "reasoning",
        "difficulty": "easy",
        "prompt": (
            "All roses are flowers. All flowers need water. "
            "Do roses need water? Answer yes or no."
        ),
        "expected": "yes",
        "reference": "Yes. Roses are flowers, and all flowers need water, so roses need water.",
        "checks": [
            {"type": "contains_all", "values": ["yes"]},
            {"type": "regex_none", "patterns": ["\\bno\\b"]},
        ],
        "max_tokens": 32,
    },
    {
        "id": "reas-02",
        "category": "reasoning",
        "difficulty": "easy",
        "prompt": "Ana is taller than Ben. Ben is taller than Cara. Who is the shortest?",
        "expected": "Cara",
        "reference": "Cara is the shortest, because Ana is taller than Ben and Ben is taller than Cara.",
        "checks": [{"type": "contains_all", "values": ["cara"]}],
        "max_tokens": 32,
    },
    {
        "id": "reas-03",
        "category": "reasoning",
        "difficulty": "easy",
        "prompt": (
            "Tom has 3 apples. He buys 4 more, then gives 2 away. "
            "How many apples does he have now? Answer with the number."
        ),
        "expected": "5",
        "reference": "Tom has 5 apples: 3 plus 4 is 7, minus 2 is 5.",
        "checks": [{"type": "numeric", "value": 5}],
        "max_tokens": 48,
    },
    {
        "id": "reas-04",
        "category": "reasoning",
        "difficulty": "medium",
        "prompt": (
            "Which is heavier: one kilogram of feathers or one kilogram of iron? "
            "Answer in one sentence."
        ),
        "expected": "same",
        "reference": "They weigh the same, because both are one kilogram.",
        "checks": [
            {
                "type": "regex_any",
                "patterns": ["same", "equal", "neither", "both weigh"],
            }
        ],
        "max_tokens": 40,
    },
    {
        "id": "reas-05",
        "category": "reasoning",
        "difficulty": "hard",
        "prompt": (
            "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. "
            "How much does the ball cost? Answer with the amount."
        ),
        "expected": "0.05",
        "reference": "The ball costs 0.05 and the bat costs 1.05, which totals 1.10.",
        "checks": [{"type": "numeric", "value": 0.05, "tolerance": 0.001}],
        "max_tokens": 64,
    },
    {
        "id": "reas-06",
        "category": "reasoning",
        "difficulty": "easy",
        "prompt": "If today is Tuesday, what day of the week is it three days from today?",
        "expected": "Friday",
        "reference": "Friday.",
        "checks": [{"type": "contains_all", "values": ["friday"]}],
        "max_tokens": 24,
    },
    {
        "id": "reas-07",
        "category": "reasoning",
        "difficulty": "medium",
        "prompt": (
            "Not all birds can fly. Penguins are birds. "
            "Can penguins fly? Answer yes or no."
        ),
        "expected": "no",
        "reference": "No. Penguins are birds that cannot fly.",
        "checks": [
            {"type": "contains_all", "values": ["no"]},
            {"type": "regex_none", "patterns": ["\\byes\\b"]},
        ],
        "max_tokens": 32,
    },
    {
        "id": "reas-08",
        "category": "reasoning",
        "difficulty": "medium",
        "prompt": "What number comes next in the sequence 2, 4, 8, 16, ...? Answer with the number.",
        "expected": "32",
        "reference": "32, because each term doubles the previous one.",
        "checks": [{"type": "numeric", "value": 32}],
        "max_tokens": 40,
    },
    # --- coding ------------------------------------------------------
    {
        "id": "code-01",
        "category": "coding",
        "difficulty": "easy",
        "prompt": (
            "Write a Python function called add that takes two arguments a and b "
            "and returns their sum. Reply with code only."
        ),
        "expected": "def add(a, b): return a + b",
        "reference": "def add(a, b): return a + b",
        "checks": [
            {"type": "regex_any", "patterns": ["def\\s+add\\s*\\(\\s*a\\s*,\\s*b\\s*\\)"]},
            {"type": "regex_any", "patterns": ["return\\s+a\\s*\\+\\s*b", "return\\s+b\\s*\\+\\s*a"]},
        ],
        "max_tokens": 96,
    },
    {
        "id": "code-02",
        "category": "coding",
        "difficulty": "easy",
        "prompt": "In Python, what does len([1, 2, 3]) return? Answer with the number.",
        "expected": "3",
        "reference": "It returns 3, the number of elements in the list.",
        "checks": [{"type": "numeric", "value": 3}],
        "max_tokens": 24,
    },
    {
        "id": "code-03",
        "category": "coding",
        "difficulty": "medium",
        "prompt": (
            "In Python, given a list named xs, write the expression that evaluates to its "
            "last element. Reply with the expression only."
        ),
        "expected": "xs[-1]",
        "reference": "xs[-1]",
        "checks": [{"type": "regex_any", "patterns": ["xs\\s*\\[\\s*-1\\s*\\]"]}],
        "max_tokens": 32,
    },
    {
        "id": "code-04",
        "category": "coding",
        "difficulty": "easy",
        "prompt": "What does print(2 ** 3) output in Python? Answer with the number.",
        "expected": "8",
        "reference": "It prints 8, because 2 to the power 3 is 8.",
        "checks": [{"type": "numeric", "value": 8}],
        "max_tokens": 24,
    },
    {
        "id": "code-05",
        "category": "coding",
        "difficulty": "medium",
        "prompt": (
            "Write a Python function called is_even that takes an integer n and returns True "
            "when n is even. Reply with code only."
        ),
        "expected": "def is_even(n): return n % 2 == 0",
        "reference": "def is_even(n): return n % 2 == 0",
        "checks": [
            {"type": "regex_any", "patterns": ["def\\s+is_even\\s*\\(\\s*n\\s*\\)"]},
            {"type": "regex_any", "patterns": ["n\\s*%\\s*2\\s*==\\s*0"]},
        ],
        "max_tokens": 96,
    },
    {
        "id": "code-06",
        "category": "coding",
        "difficulty": "medium",
        "prompt": (
            'In Python, what is the value of the expression "5" + "3"? '
            "Reply with the resulting value only."
        ),
        "expected": "53",
        "reference": 'The result is the string "53", because two strings are concatenated.',
        "checks": [
            {"type": "regex_any", "patterns": ["53"]},
            {"type": "regex_any", "patterns": ["str", "concat", "\"53\"", "'53'"]},
        ],
        "max_tokens": 48,
    },
    {
        "id": "code-07",
        "category": "coding",
        "difficulty": "medium",
        "prompt": (
            "Write a Python for loop that prints the numbers 0, 1, 2, 3 and 4. "
            "Reply with code only."
        ),
        "expected": "for i in range(5): print(i)",
        "reference": "for i in range(5): print(i)",
        "checks": [
            {"type": "regex_any", "patterns": ["for\\s+\\w+\\s+in\\s+range\\s*\\(\\s*5\\s*\\)"]},
            {"type": "regex_any", "patterns": ["print"]},
        ],
        "max_tokens": 96,
    },
    {
        "id": "code-08",
        "category": "coding",
        "difficulty": "hard",
        "prompt": "In Python, what does bool([]) evaluate to? Answer True or False.",
        "expected": "False",
        "reference": "False, because an empty list is falsy in Python.",
        "checks": [
            {"type": "contains_all", "values": ["false"]},
            {"type": "regex_none", "patterns": ["\\btrue\\b"]},
        ],
        "max_tokens": 32,
    },
    # --- math --------------------------------------------------------
    {
        "id": "math-01",
        "category": "math",
        "difficulty": "easy",
        "prompt": "What is 17 + 26? Answer with the number.",
        "expected": "43",
        "reference": "43",
        "checks": [{"type": "numeric", "value": 43}],
        "max_tokens": 24,
    },
    {
        "id": "math-02",
        "category": "math",
        "difficulty": "easy",
        "prompt": "What is 144 divided by 12? Answer with the number.",
        "expected": "12",
        "reference": "12",
        "checks": [{"type": "numeric", "value": 12}],
        "max_tokens": 24,
    },
    {
        "id": "math-03",
        "category": "math",
        "difficulty": "medium",
        "prompt": "What is 15 percent of 200? Answer with the number.",
        "expected": "30",
        "reference": "15 percent of 200 is 30.",
        "checks": [{"type": "numeric", "value": 30}],
        "max_tokens": 32,
    },
    {
        "id": "math-04",
        "category": "math",
        "difficulty": "medium",
        "prompt": (
            "A train travels 120 kilometres in 2 hours. What is its average speed in "
            "kilometres per hour? Answer with the number."
        ),
        "expected": "60",
        "reference": "Its average speed is 60 kilometres per hour.",
        "checks": [{"type": "numeric", "value": 60}],
        "max_tokens": 40,
    },
    {
        "id": "math-05",
        "category": "math",
        "difficulty": "easy",
        "prompt": "What is 7 multiplied by 8? Answer with the number.",
        "expected": "56",
        "reference": "56",
        "checks": [{"type": "numeric", "value": 56}],
        "max_tokens": 24,
    },
    {
        "id": "math-06",
        "category": "math",
        "difficulty": "medium",
        "prompt": "What is 2 to the power of 10? Answer with the number.",
        "expected": "1024",
        "reference": "2 to the power 10 is 1024.",
        "checks": [{"type": "numeric", "value": 1024}],
        "max_tokens": 32,
    },
    {
        "id": "math-07",
        "category": "math",
        "difficulty": "medium",
        "prompt": "If 3 pens cost 45 rupees, how much does one pen cost? Answer with the number.",
        "expected": "15",
        "reference": "One pen costs 15 rupees.",
        "checks": [{"type": "numeric", "value": 15}],
        "max_tokens": 40,
    },
    {
        "id": "math-08",
        "category": "math",
        "difficulty": "hard",
        "prompt": "What is 9 squared minus 4 squared? Answer with the number.",
        "expected": "65",
        "reference": "81 minus 16 is 65.",
        "checks": [{"type": "numeric", "value": 65}],
        "max_tokens": 48,
    },
    # --- structured JSON ---------------------------------------------
    {
        "id": "json-01",
        "category": "json",
        "difficulty": "easy",
        "prompt": (
            'Return only a JSON object describing a person named Ada who is 36 years old, '
            'with keys "name" and "age".'
        ),
        "expected": '{"name": "Ada", "age": 36}',
        "reference": '{"name": "Ada", "age": 36}',
        "checks": [
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "required": ["name", "age"],
                    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                },
            },
            {"type": "json_value", "path": "name", "equals": "Ada"},
            {"type": "json_value", "path": "age", "equals": 36},
        ],
        "max_tokens": 96,
    },
    {
        "id": "json-02",
        "category": "json",
        "difficulty": "easy",
        "prompt": "Return only a JSON array containing the numbers 1, 2 and 3.",
        "expected": "[1, 2, 3]",
        "reference": "[1, 2, 3]",
        "checks": [
            {
                "type": "json_schema",
                "schema": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 3,
                    "maxItems": 3,
                },
            },
            {"type": "json_value", "path": "", "equals": [1, 2, 3]},
        ],
        "max_tokens": 64,
    },
    {
        "id": "json-03",
        "category": "json",
        "difficulty": "easy",
        "prompt": 'Return only a JSON object with a single key "status" whose value is "ok".',
        "expected": '{"status": "ok"}',
        "reference": '{"status": "ok"}',
        "checks": [
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "required": ["status"],
                    "properties": {"status": {"type": "string", "enum": ["ok"]}},
                },
            }
        ],
        "max_tokens": 64,
    },
    {
        "id": "json-04",
        "category": "json",
        "difficulty": "medium",
        "prompt": (
            'Return only a JSON object with one key "items" whose value is a list of two '
            'objects, each with an integer "id".'
        ),
        "expected": '{"items": [{"id": 1}, {"id": 2}]}',
        "reference": '{"items": [{"id": 1}, {"id": 2}]}',
        "checks": [
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "required": ["items"],
                    "properties": {
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {
                                "type": "object",
                                "required": ["id"],
                                "properties": {"id": {"type": "integer"}},
                            },
                        }
                    },
                },
            }
        ],
        "max_tokens": 128,
    },
    {
        "id": "json-05",
        "category": "json",
        "difficulty": "easy",
        "prompt": 'Return only a JSON object with a boolean key "active" set to true.',
        "expected": '{"active": true}',
        "reference": '{"active": true}',
        "checks": [
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "required": ["active"],
                    "properties": {"active": {"type": "boolean"}},
                },
            },
            {"type": "json_value", "path": "active", "equals": True},
        ],
        "max_tokens": 64,
    },
    {
        "id": "json-06",
        "category": "json",
        "difficulty": "hard",
        "prompt": (
            "Count the vowels in the word education, then return only a JSON object with "
            'one integer key "count" holding that number.'
        ),
        "expected": '{"count": 5}',
        "reference": '{"count": 5}',
        "checks": [
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "required": ["count"],
                    "properties": {"count": {"type": "integer"}},
                },
            },
            {"type": "json_value", "path": "count", "equals": 5},
        ],
        "max_tokens": 128,
    },
    {
        "id": "json-07",
        "category": "json",
        "difficulty": "medium",
        "prompt": 'Return only a JSON object mapping "a" to 1 and "b" to 2.',
        "expected": '{"a": 1, "b": 2}',
        "reference": '{"a": 1, "b": 2}',
        "checks": [
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "required": ["a", "b"],
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                },
            },
            {"type": "json_value", "path": "a", "equals": 1},
            {"type": "json_value", "path": "b", "equals": 2},
        ],
        "max_tokens": 64,
    },
    {
        "id": "json-08",
        "category": "json",
        "difficulty": "medium",
        "prompt": 'Return only a JSON object with one key "result" whose value is the string "done".',
        "expected": '{"result": "done"}',
        "reference": '{"result": "done"}',
        "checks": [
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "required": ["result"],
                    "properties": {"result": {"type": "string", "enum": ["done"]}},
                },
            }
        ],
        "max_tokens": 64,
    },
    # --- context-grounded --------------------------------------------
    {
        "id": "grd-01",
        "category": "grounded",
        "difficulty": "easy",
        "context": (
            "The Zarnak River flows 320 kilometres through the province of Velmar and empties "
            "into Lake Orrin. It is the second longest river in Velmar."
        ),
        "prompt": "How long is the Zarnak River? Answer using the context.",
        "expected": "320 kilometres",
        "reference": "The Zarnak River is 320 kilometres long.",
        "checks": [
            {"type": "grounded", "must_include": ["320"], "must_exclude": ["480", "120"]}
        ],
        "max_tokens": 40,
    },
    {
        "id": "grd-02",
        "category": "grounded",
        "difficulty": "easy",
        "context": (
            "Acme's refund window is 14 days from delivery. Refunds are issued to the original "
            "payment method within five business days."
        ),
        "prompt": "What is Acme's refund window? Answer using the context.",
        "expected": "14 days",
        "reference": "The refund window is 14 days from delivery.",
        "checks": [
            {"type": "grounded", "must_include": ["14"], "must_exclude": ["30", "90", "5 days"]}
        ],
        "max_tokens": 40,
    },
    {
        "id": "grd-03",
        "category": "grounded",
        "difficulty": "easy",
        "context": (
            "The Kilo battery lasts 9 hours on a single charge and recharges fully in "
            "45 minutes."
        ),
        "prompt": "How long does the Kilo battery take to recharge? Answer using the context.",
        "expected": "45 minutes",
        "reference": "It recharges fully in 45 minutes.",
        "checks": [
            {"type": "grounded", "must_include": ["45"], "must_exclude": ["9 hours", "90"]}
        ],
        "max_tokens": 40,
    },
    {
        "id": "grd-04",
        "category": "grounded",
        "difficulty": "medium",
        "context": (
            "Dr. Lena Ortiz leads the marine laboratory in Porto Novo. The laboratory studies "
            "seagrass meadows and employs twelve researchers."
        ),
        "prompt": "Who leads the marine laboratory? Answer using the context.",
        "expected": "Dr. Lena Ortiz",
        "reference": "Dr. Lena Ortiz leads the laboratory.",
        "checks": [
            {"type": "grounded", "must_include": ["ortiz"], "must_exclude": ["porto novo leads"]}
        ],
        "max_tokens": 40,
    },
    {
        "id": "grd-05",
        "category": "grounded",
        "difficulty": "medium",
        "context": (
            "The Meridian 7 satellite was launched in 2019 and orbits at an altitude of "
            "550 kilometres."
        ),
        "prompt": "In which year was the Meridian 7 satellite launched? Answer using the context.",
        "expected": "2019",
        "reference": "It was launched in 2019.",
        "checks": [
            {"type": "grounded", "must_include": ["2019"], "must_exclude": ["550", "2021", "2015"]}
        ],
        "max_tokens": 40,
    },
    {
        "id": "grd-06",
        "category": "grounded",
        "difficulty": "hard",
        "context": (
            "Policy 12 requires two approvals for any purchase above 5,000 dollars. Purchases "
            "at or below that amount need a single approval."
        ),
        "prompt": (
            "How many approvals does a 9,000 dollar purchase need under Policy 12? "
            "Answer using the context."
        ),
        "expected": "two",
        "reference": "A 9,000 dollar purchase needs two approvals.",
        "checks": [
            {
                "type": "grounded",
                "must_include": ["two", "2 "],
                "must_exclude": ["single approval", "one approval"],
            }
        ],
        "max_tokens": 48,
    },
    {
        "id": "grd-07",
        "category": "grounded",
        "difficulty": "easy",
        "context": (
            "The recipe uses 250 grams of flour and 2 eggs, and bakes at 180 degrees Celsius "
            "for 35 minutes."
        ),
        "prompt": "At what temperature does the recipe bake? Answer using the context.",
        "expected": "180 degrees Celsius",
        "reference": "It bakes at 180 degrees Celsius.",
        "checks": [
            {"type": "grounded", "must_include": ["180"], "must_exclude": ["200", "350", "250"]}
        ],
        "max_tokens": 40,
    },
    {
        "id": "grd-08",
        "category": "grounded",
        "difficulty": "medium",
        "context": (
            "Support hours are 09:00 to 18:00 India Standard Time, Monday to Friday. The desk "
            "is closed on public holidays."
        ),
        "prompt": "Is support open on Saturday? Answer using the context.",
        "expected": "no",
        "reference": "No. Support is open Monday to Friday only.",
        "checks": [
            {"type": "grounded", "must_include": ["no"], "must_exclude": ["yes, support"]}
        ],
        "max_tokens": 40,
    },
]


def build_prompt(item: dict) -> str:
    """The exact prompt sent to the model, including context when present."""
    if item.get("context"):
        return f"Context:\n{item['context']}\n\nQuestion: {item['prompt']}"
    return item["prompt"]


def main() -> None:
    lines = []
    for item in ITEMS:
        record = dict(item)
        record["prompt"] = build_prompt(item)
        record.pop("context", None)
        lines.append(json.dumps(record, ensure_ascii=False, sort_keys=True))
    OUT.write_text("\n".join(lines) + "\n")
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    counts: dict[str, int] = {}
    for item in ITEMS:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    print(f"wrote {len(ITEMS)} items to {OUT}")
    print(f"sha256 {digest}")
    print(f"categories {counts}")


if __name__ == "__main__":
    main()
