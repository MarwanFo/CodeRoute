"""Download Marwan's 10 official French NARSA documents and write inventory_marwan.csv (C6).

Owner: Marwan (Semaine 4)
Source: Agence Nationale de la Sécurité Routière (NARSA) — https://www.narsa-securiteroutiere.ma
"""

from __future__ import annotations

import csv
import html
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR

API_BASE = "https://www.narsa-securiteroutiere.ma/fr/wp-json/wp/v2/posts"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CodeRouteAcademic/1.0"}

# 10 verified official French NARSA articles covering CodeRoute core themes
MARWAN_POST_IDS = [
    ("DOC_01", 7456, "narsa_01_carrefours_rond_points.md"),
    ("DOC_02", 2551, "narsa_02_sens_giratoire_difference.md"),
    ("DOC_03", 7493, "narsa_03_exces_de_vitesse.md"),
    ("DOC_04", 6460, "narsa_04_vitesse_excessive.md"),
    ("DOC_05", 7663, "narsa_05_depassements_dangereux.md"),
    ("DOC_06", 2222, "narsa_06_depasser_en_securite.md"),
    ("DOC_07", 7325, "narsa_07_securite_pietons_signaux.md"),
    ("DOC_08", 8651, "narsa_08_vitesse_pietons_urbain.md"),
    ("DOC_09", 2259, "narsa_09_telephone_au_volant.md"),
    ("DOC_10", 3327, "narsa_10_legislation_ceinture.md"),
]


def html_to_markdown(title: str, pub_date: str, url: str, content_html: str) -> str:
    """Convert WordPress HTML body into clean section-structured Markdown."""
    soup = BeautifulSoup(content_html, "html.parser")
    for tag in soup(["script", "style", "iframe", "figure"]):
        tag.decompose()

    lines = [
        f"# {title}",
        "",
        f"Source officielle : Agence Nationale de la Sécurité Routière (NARSA) · Date : {pub_date} · Lien : {url}",
        "",
    ]

    for elem in soup.find_all(["h2", "h3", "h4", "p", "li"]):
        txt = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
        if not txt:
            continue
        if elem.name in ("h2", "h3", "h4"):
            lines.append(f"\n## {txt}\n")
        elif elem.name == "li":
            lines.append(f"- {txt}")
        else:
            lines.append(f"{txt}\n")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    corpus_dir = DATA_DIR / "rag_corpus"
    out_dir = corpus_dir / "marwan"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for doc_id, post_id, fname in MARWAN_POST_IDS:
        time.sleep(0.25)
        resp = requests.get(f"{API_BASE}/{post_id}", headers=HEADERS, timeout=25)
        resp.raise_for_status()
        post = resp.json()

        title = html.unescape(post["title"]["rendered"]).replace("\xa0", " ").strip()
        pub_date = post["date"][:10]
        url = post["link"]
        md = html_to_markdown(title, pub_date, url, post["content"]["rendered"])

        target = out_dir / fname
        target.write_text(md, encoding="utf-8")

        rows.append(
            {
                "doc_id": doc_id,
                "title": title,
                "organization": "NARSA (Agence Nationale de la Sécurité Routière)",
                "publication_date": pub_date,
                "url": url,
                "license_or_rights": "Publication publique officielle NARSA (usage pédagogique / citation avec source)",
                "local_file": f"marwan/{fname}",
                "owner": "Marwan",
                "status": "collected",
            }
        )
        print(f"  [{doc_id}] {pub_date} | {len(md):5d} chars | {title}")

    inv_path = corpus_dir / "inventory_marwan.csv"
    with open(inv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "doc_id",
                "title",
                "organization",
                "publication_date",
                "url",
                "license_or_rights",
                "local_file",
                "owner",
                "status",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} official NARSA documents and wrote {inv_path}")


if __name__ == "__main__":
    main()
