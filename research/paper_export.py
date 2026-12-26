"""Turn found papers into files you can save."""

import csv
import io
import re


def paper_link(paper: dict) -> str:
    """Best link to open or cite a paper."""

    doi = (paper.get("doi") or "").strip()

    if doi:
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
        return f"https://doi.org/{doi}"

    return paper.get("pdf_url") or str(paper.get("id") or "")


def to_csv(papers: list) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["Title", "Authors", "Year", "Journal", "DOI",
                     "Citations", "Link", "PDF"])

    for p in papers:
        row = [
            p.get("title"), "; ".join(p.get("authors") or []), p.get("year"),
            p.get("journal"), p.get("doi"), p.get("citations"),
            paper_link(p), p.get("pdf_url")
        ]
        # Stop spreadsheet programs from running a value as a formula.
        writer.writerow([
            "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
            else v for v in row
        ])

    return out.getvalue()


def to_bibtex(papers: list) -> str:
    entries = []

    for number, p in enumerate(papers, start=1):
        authors = p.get("authors") or []
        surname = authors[0].split()[-1] if authors else "paper"
        key = re.sub(r"\W", "", surname) + str(p.get("year") or "") + f"_{number}"

        fields = {
            "title": p.get("title"),
            "author": " and ".join(authors),
            "year": p.get("year"),
            "journal": p.get("journal"),
            "doi": p.get("doi"),
            "url": paper_link(p)
        }
        body = ",\n".join(
            f"  {name} = {{{re.sub(r'[{}]', '', str(value))}}}"
            for name, value in fields.items() if value
        )
        kind = "article" if p.get("journal") else "misc"
        entries.append(f"@{kind}{{{key},\n{body}\n}}")

    return "\n\n".join(entries) + "\n"
