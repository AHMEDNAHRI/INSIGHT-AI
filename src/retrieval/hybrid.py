"""Fuse semantic and lexical candidates without changing cosine score semantics."""
from collections import Counter, defaultdict
import re

STOP = set("""a an and or are is how the in on at with it this that what which who when of for
to do does did from all by project projects pilot please summarize give me about its their
du de des est le la les pour quel quelle un une et en""".split())


def terms(text):
    return {w.rstrip("s") for w in re.findall(r"\w+", text.casefold())
            if w not in STOP and len(w) > 1}


def fuse(db, index, vector, query, k, columns, scope=None, expand=False):
    tokens = sorted(terms(query))[:32]
    lexical = []
    if tokens and db.execute("SELECT 1 FROM sqlite_master WHERE name='chunk_terms'").fetchone():
        match = " OR ".join(f'"{t}"' for t in tokens)
        lexical = [r[0] for r in db.execute(
            "SELECT rowid FROM chunk_terms WHERE chunk_terms MATCH ? ORDER BY rank LIMIT ?",
            (match, max(40, k * 4)))]
    depth = min(index.ntotal, max(40, k * 4))
    scoped_ids = None
    if scope:
        scoped_ids = {r[0] for doc in scope for r in db.execute(
            "SELECT id FROM chunks WHERE document_id=?", (doc,))}
        if not scoped_ids:
            return []
        depth = index.ntotal
    scores, ids = index.search(vector, depth)
    cosine = {int(i): float(v) for i, v in zip(ids[0], scores[0])}
    if scoped_ids:
        cosine = {i:v for i,v in cosine.items() if i in scoped_ids}
        lexical = [i for i in lexical if i in scoped_ids]
    ranks = Counter()
    for ranking in (cosine, lexical):
        for position, i in enumerate(ranking):
            ranks[i] += 1 / (30 + position)
    candidates = []
    for i in ranks:
        row = dict(db.execute(columns + " WHERE c.id=?", (i,)).fetchone())
        if scope and row["document_id"] not in scope:
            continue
        if i not in cosine:
            cosine[i] = float(index.reconstruct(i) @ vector[0])
        overlap = len(terms(row["text"]) & set(tokens)) / max(1, len(tokens))
        score = ranks[i] * 4 + cosine[i] + .32 * overlap
        if re.search(r"how many|number of|count of", query, re.I):
            if re.search(r"(?:cost|amount)\s*\([A-Z]+\)", row["text"],re.I):
                score -= .25
            # Preserve grammatical number here. A preceding column's value
            # followed by a singular attribute label is not a count of objects.
            nouns = re.findall(r"\b[a-z]+s\b",query.lower())
            mentions = [len(re.findall(r"\b\d+ (?:[a-z-]+ )?" + re.escape(t) + r"\b", row["text"], re.I))
                        for t in nouns if t not in STOP]
            score += .30 * min(2, max(mentions, default=0))
        if "budget" in tokens and any(
                re.search(r"(?:category: |cost \([A-Z]+\).{0,160}?)"+re.escape(t)+r"s? (?:\||\d)", row["text"],re.I)
                for t in tokens if t not in ("budget","total","approved")):
            score += .35
        candidates.append(dict(row, similarity_score=cosine[i], rank_score=score))
    candidates.sort(key=lambda r: -r["rank_score"])
    if not expand:
        return candidates[:k]
    rows = assemble(db, candidates, query, k, columns, scope)
    for row in rows:
        if row["similarity_score"] is None:
            row["similarity_score"] = float(index.reconstruct(row["chunk_id"]) @ vector[0])
    return rows


def assemble(db, candidates, query, k, columns, scope):
    if not candidates:
        return []
    groups = defaultdict(list)
    for c in candidates:
        groups[c["document_id"]].append(c)
    summary = re.search(r"summari|overview|résum|bullet", query, re.I)
    comparison = re.search(r"compar|difference|versus|\bvs\b|both", query, re.I)
    # Reward unique project terms in the title/intro over incidental body mentions.
    intro = {d: terms(db.execute("SELECT text FROM chunks WHERE document_id=? ORDER BY id LIMIT 1",
                                 (d,)).fetchone()[0][:240]) for d in groups}
    counts = Counter(t for words in intro.values() for t in words)
    # Generic request terms such as "total" can occur in just one intro.
    # Restrict scope overrides to explicit proper nouns inside the query.
    names = terms(" ".join(re.findall(r"\b[A-Z][a-zA-Z-]+",query[1:])))
    named = {d for d in intro if any(counts[t] == 1 for t in intro[d] & names)}
    order = sorted(groups, key=lambda d: (d not in named, -groups[d][0]["rank_score"]))
    if comparison:
        selected = order[:max(2, len(named))]
    elif summary or len(named) == 1 or scope:
        selected = order[:1]
    else:
        selected = order[:3]
    result = []
    seen = set()
    for d in selected:
        chosen = groups[d][:max(k, 5)]
        if summary:
            rows = db.execute(columns + " WHERE c.document_id=? ORDER BY c.id", (d,)).fetchall()
            sample = sorted({round(i * (len(rows)-1) / 17) for i in range(18)})
            chosen = [dict(r, similarity_score=None,
                           rank_score=groups[d][0]["rank_score"]) for r in (rows[i] for i in sample)]
        else:
            neighbors = db.execute(columns + " WHERE c.document_id=? AND c.id BETWEEN ? AND ?",
                                   (d, chosen[0]["chunk_id"]-1, chosen[0]["chunk_id"]+1))
            ids = {r["chunk_id"] for r in chosen}
            chosen += [dict(r, similarity_score=None, rank_score=chosen[0]["rank_score"]*.65) for r in neighbors if r["chunk_id"] not in ids]
        for row in chosen:
            key = (d, row["text"])
            if key not in seen:
                seen.add(key)
                result.append(row)
    return result
