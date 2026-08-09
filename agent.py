"""
Single Agent Pipeline
======================
A single-agent smart assistant that:
  - Understands user queries
  - Routes tasks based on intent (conditional routing)
  - Uses tools when required (calculator, keyword extractor, word counter)
  - Returns structured JSON output
  - Has basic error handling + logging
"""

import re
import json
import ast
import operator
import logging

# ----------------------------------------------------------------------
# Logging setup (bonus: add logging)
# ----------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("agent.log", mode="a"),
    ],
)
logger = logging.getLogger("agent")


# ----------------------------------------------------------------------
# 🛠️ TOOL 1: Calculator
# ----------------------------------------------------------------------
# Safe arithmetic evaluator: instead of raw eval() (which can execute
# arbitrary Python), we parse the expression into an AST and only allow
# numbers and basic math operators.
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant):  # numbers
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    try:
        expression = expression.strip()
        if not expression:
            return "Error in calculation"
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree)
        return str(result)
    except Exception:
        return "Error in calculation"


# ----------------------------------------------------------------------
# 🛠️ TOOL 2: Keyword Extractor
# ----------------------------------------------------------------------
_STOPWORDS = {"extract", "keywords", "keyword", "from", "the", "this", "that", "with"}


def extract_keywords(text: str) -> list:
    """Extract keywords from text (words longer than 4 chars, deduped)."""
    try:
        words = re.findall(r"[A-Za-z']+", text)
        keywords = list({
            w.lower() for w in words
            if len(w) > 4 and w.lower() not in _STOPWORDS
        })
        return keywords[:5]
    except Exception:
        return []


# ----------------------------------------------------------------------
# 🛠️ TOOL 3 (bonus): Word Counter
# ----------------------------------------------------------------------
def word_count(text: str) -> int:
    """Count the number of words in a piece of text."""
    try:
        return len(text.split())
    except Exception:
        return 0


# ----------------------------------------------------------------------
# Helpers to pull the relevant payload out of a raw query
# ----------------------------------------------------------------------
def _extract_math_expression(query: str) -> str:
    """Pull the numeric expression out of a free-form calculate query."""
    match = re.search(r"[\d\.\(\)\s\+\-\*\/%]+", query)
    return match.group(0).strip() if match else ""


def _extract_keyword_text(query: str) -> str:
    """Pull the text to analyze out of a free-form 'extract keywords' query."""
    lower = query.lower()
    if " from " in lower:
        idx = lower.index(" from ")
        return query[idx + len(" from "):].strip()
    # Fall back to stripping the trigger words themselves
    cleaned = re.sub(r"(?i)\b(extract|keywords?|from)\b", "", query)
    return cleaned.strip()


# ----------------------------------------------------------------------
# 🤖 AGENT FUNCTION
# ----------------------------------------------------------------------
def agent(query: str) -> dict:
    """
    Understand a user query, route it to the right tool based on intent,
    and return a structured JSON-serializable result.
    """
    if not isinstance(query, str) or not query.strip():
        logger.warning("Empty or invalid query received")
        return {"type": "error", "result": "Query must be a non-empty string"}

    query_lower = query.lower()
    logger.info(f"Received query: {query!r}")

    try:
        if "calculate" in query_lower:
            expression = _extract_math_expression(query)
            logger.info(f"Routed to calculator | expression={expression!r}")
            result = calculator(expression)
            result_type = "calculation" if not result.startswith("Error") else "error"
            return {"type": result_type, "result": result}

        elif "keyword" in query_lower:
            text = _extract_keyword_text(query)
            logger.info(f"Routed to keyword extractor | text={text!r}")
            keywords = extract_keywords(text)
            return {"type": "keywords", "result": keywords}

        elif "word count" in query_lower or "count words" in query_lower:
            text = re.sub(r"(?i)\b(word count|count words|of|in|the)\b", "", query).strip()
            logger.info(f"Routed to word counter | text={text!r}")
            return {"type": "word_count", "result": word_count(text)}

        else:
            logger.info("Routed to general response")
            return {
                "type": "general",
                "result": (
                    "I can help with calculations (say 'calculate ...'), "
                    "keyword extraction (say 'extract keywords from ...'), "
                    "or word counts (say 'word count of ...'). "
                    "For anything else, I don't have a specific tool yet."
                ),
            }

    except Exception as e:
        logger.error(f"Unhandled error while processing query: {e}")
        return {"type": "error", "result": f"Something went wrong: {e}"}


# ----------------------------------------------------------------------
# 🧪 Test Cases
# ----------------------------------------------------------------------
if __name__ == "__main__":
    queries = [
        "Calculate 20 + 5",
        "Extract keywords from Artificial Intelligence is transforming industries",
        "What is machine learning?",
    ]

    for q in queries:
        print("Query:", q)
        print("Response:", json.dumps(agent(q)))
        print("-" * 50)

    # ------------------------------------------------------------------
    # 🎯 Interactive Mode (run `python agent.py` locally to try it live)
    # ------------------------------------------------------------------
    try:
        while True:
            user_input = input("Enter query (type 'exit' to stop): ")
            if user_input.lower() == "exit":
                break
            print("Response:", json.dumps(agent(user_input)))
    except (EOFError, KeyboardInterrupt):
        pass
