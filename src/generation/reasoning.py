"""Evidence-bound operations for structured facts. Ambiguous requests go to Qwen."""
from decimal import Decimal
import re

from src.generation.arithmetic import calculate, fmt
from src.retrieval.hybrid import terms

NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
MONEY = r"MAD|USD|EUR|CAD|GBP|CHF|JPY|INR|AUD|CNY"
FRENCH = re.compile(r"\b(quel|quelle|combien|projet|montant|résume|coût|approuvé)\b", re.I)
SUMMARY = re.compile(r"summari|résum|bullet points|overview of", re.I)
COMPARE = re.compile(r"compare|comparison|difference|versus|\bvs\b", re.I)
PERCENT = re.compile(r"percent|share|fraction|pourcentage|proportion|%", re.I)


def number(text):
    return Decimal(text.replace(",", ""))


def funds(text):
    # Structured rows and pre-upgrade flattened category/cost grids.
    for row in re.finditer(r"\| [^|:]+: ([^|]+?) \| [^|:]+?\((" + MONEY + r")\): ("+NUM+r")", text):
        yield row[1], number(row[3]), row[2]
    grid = re.search(r"(?:cost|amount|price)\s*\((" + MONEY + r")\)\s+(.*)", text, re.I)
    if grid:
        for item in re.finditer(r"([A-Za-z][A-Za-z &-]{0,60}?)\s+("+NUM+r")", grid[2]):
            yield item[1], number(item[2]), grid[1]
            if item[1].strip().lower() == "total":
                break
    for match in re.finditer(r"([^.;|]{1,90}?)\s+("+NUM+r")\s+("+MONEY+r")\b", text):
        yield match[1], number(match[2]), match[3]


def direct(question, hits):
    q = question.casefold()
    words = terms(q)
    french = bool(FRENCH.search(q))
    if SUMMARY.search(q) or re.search(r"^(why|explain|describe|justify|pourquoi)\b",q):
        return None
    if re.search(r"\b(total|overall|entire|global)\b",q) and "budget" in q and not PERCENT.search(q):
        words -= {"total","overall","entire","global"}
    if re.search(r"\b(cost|budget)\b",q) and re.search(r"\b(when|who|why|how many)\b",q):
        return None
    if re.search(r"budget|cost|allocated|funding|expenditure|spen[dt]|coût", q):
        totals, items = {}, {}
        for i, hit in hits.items():
            doc = hit["document_id"]
            for label, amount, unit in funds(hit["text"]):
                key = terms(label)
                entry = (amount, unit, i)
                if key == {"total"} or re.fullmatch(r"(?:.*? )?(?:approved |overall )?budget(?: is| of)?",label.strip(),re.I):
                    totals.setdefault(doc, entry)
                elif (key & words) - {"cost","amount","approved","allocated","price"}:
                    items.setdefault(doc, entry)
        if COMPARE.search(q) and len(totals) == 2:
            (a, u, i), (b, v, j) = totals.values()
            if u != v:
                return None
            delta = fmt(calculate("compare", a, b, u, v))
            rows = []
            for x,n in ((a,i),(b,j)):
                name = hits[n]["source"]
                candidates = [m[1] for h in hits.values() if h["document_id"] == hits[n]["document_id"]
                              for m in re.finditer(r"\b([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+){1,5}) (?:Pilot|Project)\b", h["text"])]
                label = max(candidates, key=lambda v:len(terms(v) & words),default=name)
                rows.append(f"{label} — {fmt(x)} {u} [{n}]")
            return "\n\n".join(rows + [f"Difference = {fmt(max(a,b))} − {fmt(min(a,b))} = {delta} {u} [{i}] [{j}]"])
        if COMPARE.search(q):
            return None
        if PERCENT.search(q):
            for d, (a, u, i) in items.items():
                if d in totals:
                    b, v, j = totals[d]
                    if b and u == v:
                        pct = fmt(calculate("share", a, b, u, v))
                        return f"{pct}% — {fmt(a)} {u} ÷ {fmt(b)} {v} × 100 [{i}] [{j}]"
            return None
        if items or (totals and "budget" in q and not re.search(r"\b(for|allocated to)\b", q)):
            choices = items or totals
            if len({(v[0],v[1]) for v in choices.values()}) > 1:
                return None
            a, unit, i = next(iter(choices.values()))
            return ("Le montant est de " if french else "") + f"{fmt(a)} {unit} [{i}]"

    # Explicit measurement questions require both the requested unit and a subject.
    measurement = re.search(r"how many (\w+)", q)
    if measurement:
        unit = measurement[1]
        subjects = words - terms(unit) - {"many","much","total","fit","contain","held","hold"}
        matches = {}
        for i, hit in hits.items():
            for sentence in re.split(r"(?<=[.!?])\s+", hit["text"]):
                values = re.findall(r"\b("+NUM+r")\s+"+re.escape(unit)+r"\b",sentence,re.I)
                if len(values)==1 and subjects & terms(sentence) and not re.search(
                        r"expected|forecast|target|up to|at least|planned|not ",sentence,re.I):
                    matches[values[0]] = i
        if len(matches)==1:
            value, ref = next(iter(matches.items()))
            return f"{value} {unit} [{ref}]"
    for i, h in hits.items():
        text = h["text"]
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if re.search(r"\bhow many|number of|count of", q):
            pairs = re.search(r"\b(\d+) ([a-z-]+) ([a-z-]+s) and (\d+) ([a-z-]+) \3\b", text, re.I)
            if pairs and terms(pairs[3]) & words and not terms(pairs[2]+" "+pairs[5]) & words:
                total = calculate("add", pairs[1], pairs[4])
                return f"{fmt(total)} {pairs[3]} — {pairs[1]} {pairs[2]} + {pairs[4]} {pairs[5]} [{i}]"
        if re.search(r"reduc|decreas|chang|improv|increase|faster|shorter", q):
            for sentence in sentences:
                pair = re.search(r"from ("+NUM+r") (\w+) to ("+NUM+r") \2", sentence, re.I)
                shared = words & terms(sentence) - {"target","expected","from","change","reduce"}
                if pair and shared and number(pair[1]):
                    a, b = number(pair[1]), number(pair[3])
                    change = calculate("change", a, b, pair[2], pair[2])
                    prefix = "Target" if re.search("target|plan|expect",sentence,re.I) else "Change"
                    return (f"{prefix} — {fmt(abs(change))}% {'reduction' if change < 0 else 'increase'} "
                            f"from {pair[1]} {pair[2]} to {pair[3]} {pair[2]} "
                            f"(|{pair[3]} − {pair[1]}| ÷ {pair[1]} × 100) [{i}]")
        role_match = re.search(r"\b(manag|direct|coordinat|lead)(?:er|or|s|es|ing|ed)?\b",q)
        if role_match and re.search(r"who|name|person",q):
            role = role_match[1] + ("or" if role_match[1] in ("coordinat","direct") else "er")
            name = re.search(r"(?i:\b"+role+r"(?:\s+is|:))\s+([A-Z][\w-]+(?: [A-Z][\w-]+){1,3})",text)
            if name:
                return f"{name[1]} [{i}]"
        if re.search(r"how often|frequency|interval",q):
            for sentence in sentences:
                interval = re.search(r"\bevery (?:[a-z-]+|\d+) (?:seconds?|minutes?|hours?|days?|weeks?|months?)\b",sentence,re.I)
                if interval and terms(sentence) & words - {"every","time","often"}:
                    return f"{interval[0].capitalize()} [{i}]"
        if re.search(r"alert|trigger|threshold|alarm", q):
            for sentence in sentences:
                condition = re.search(r"(?:when|if) (.{1,150}?(?:exceeds|above|below|greater than|less than).{1,100})",sentence,re.I)
                if condition and len(words & terms(sentence)) >= 2:
                    return f"When {condition[1]} [{i}]"
    return None


def limitations(question, hits):
    q = question.lower()
    actual = re.search(r"actual|measured|observed|in practice|really|realized|réel", q)
    maker = re.search(r"manufactur|made by|fabricant|who makes", q)
    if not actual and not maker:
        return None
    topics = terms(q) - {"actual","actually","measured","much","observed","manufacturer","manufactured","provide"}
    for i, h in hits.items():
        for sentence in re.split(r"(?<=[.!?])\s+", h["text"]):
            if not re.search(r"does not|unavailable|not (?:reported|provided|measured|specified)|no actual",sentence,re.I):
                continue
            if maker and "manufactur" in sentence.lower() and topics & terms(sentence):
                return f"The manufacturer is not specified [{i}]."
            if not actual or not re.search(r"actual|measured|observed", sentence, re.I):
                continue
            for j, other in hits.items():
                if h["document_id"] != other["document_id"]:
                    continue
                for target in re.split(r"(?<=[.!?])\s+", other["text"]):
                    if not re.search(r"target|expected|forecast|projected", target, re.I):
                        continue
                    for clause in re.split(r"\band\b", target):
                        if not topics & terms(clause):
                            continue
                        value = re.search(r"("+NUM+r")\s*(percent|%|[kMG]?Wh|minutes|hours|days|kg|km)\b", clause)
                        if value and (topics & terms(sentence) or "production" in sentence.lower()
                                      and re.search("generat|production", clause, re.I)):
                            unit = "%" if value[2] == "percent" else " "+value[2]
                            label = "Expected annual generation" if "annual" in clause and "generation" in clause else "Target"
                            return (f"Actual measured results are not provided [{i}]. "
                                    f"{label} — {value[1]}{unit} [{j}].")
    return None


def brief(question, hits):
    """Select non-overlapping facets for a short, five-part project brief."""
    count = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",question,re.I)
    if not SUMMARY.search(question) or not count or count[1].lower() not in ("5","five") or FRENCH.search(question):
        return None
    facets = [
        ("Objective", r"(?:aims? to|objective is to|purpose is to|goal is to) ([^.]{8,180})"),
        ("Equipment", r"(?:includes?|specifies|equipped with|consists of) ([^.]{8,170})"),
        ("Budget", r"(?:approved|total) budget (?:is|of|:)\s*("+NUM+r"\s+(?:"+MONEY+r"))"),
        ("Performance target", r"(?:expected|target|forecast) ((?:annual |monthly )?[^.]{3,100}?\d[\d,]*\s*(?:\w+|%))"),
        ("Risks", r"(?:risks? (?:are|include)|hazards include) ([^.]{5,155})"),
    ]
    lines = []
    for label, pattern in facets:
        for i, hit in hits.items():
            match = re.search(pattern, hit["text"], re.I)
            if match:
                lines.append(f"- {label} — {match[1]} [{i}]")
                break
        else:
            return None
    return "\n".join(lines)
