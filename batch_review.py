"""CSV review with row numbers so the export need not repeat submitted text."""
import csv
import io

from inference import matrix, read
from lexical import predict, vectorize
from outreach import outreach_check


def screen(data, tree, outreach, cutoff):
    if len(data) > 2_000_000:
        raise ValueError("Choose a CSV smaller than 2 MB.")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    if reader.fieldnames != ["text"]:
        raise ValueError("Supply a single column named text.")
    texts = []
    for row in reader:
        t = (row["text"] or "").strip()
        if None in row or not any(c.isascii() and c.isalpha() for c in t) or len(t) > 20000:
            raise ValueError(f"Check data row {len(texts)+1}. Quote commas and include English text up to 20,000 characters.")
        texts.append(t)
        if len(texts) > 250:
            raise ValueError("Use up to 250 records per file.")
    if not texts:
        raise ValueError("Include at least one message.")
    raw = .6*tree.inplace_predict(matrix(texts)) + .4*predict(vectorize(texts), read("lexical.json"))
    results = []
    for i,(t,v) in enumerate(zip(texts,raw),1):
        score, cues = outreach_check(float(v), t) if outreach else (float(v), [])
        results.append(dict(row=i, review=bool(score >= cutoff), score=round(score,6),
                            cutoff=cutoff, method="Outreach check" if outreach else "Tree + full text",
                            cues=" | ".join(cues)))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
    return results, output.getvalue()
