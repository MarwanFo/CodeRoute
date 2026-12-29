"""Download Chaymae's 10 official French NARSA documents and write inventory_chaymae.csv (C6).

Owner: Chaymae (Semaine 4)
Combined with Marwan's inventory_marwan.csv (DOC_01..DOC_10), reaches 20 official documents (C6).
"""

from __future__ import annotations

import csv
import html
import os
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

OUT_ROOT = Path(os.environ.get("CODEROUTE_OUT_ROOT", Path(__file__).resolve().parents[1]))

API_BASE = "https://www.narsa-securiteroutiere.ma/fr/wp-json/wp/v2/posts"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CodeRouteAcademic/1.0"}

CHAYMAE_POST_IDS = [
    ("DOC_11", 8666, "narsa_11_abords_ecoles_ralentir.md"),
    ("DOC_12", 7421, "narsa_12_respect_passages_pietons.md"),
    ("DOC_13", 7606, "narsa_13_conducteurs_debutants.md"),
    ("DOC_14", 7600, "narsa_14_voie_de_gauche.md"),
    ("DOC_15", 8547, "narsa_15_bande_arret_urgence.md"),
    ("DOC_16", 7570, "narsa_16_conduite_pluie.md"),
    ("DOC_17", 7245, "narsa_17_conduite_brouillard.md"),
    ("DOC_18", 3312, "narsa_18_vitesse_effets_conduite.md"),
    ("DOC_19", 2088, "narsa_19_comportements_dangereux.md"),
    ("DOC_20", 2892, "narsa_20_partager_route_poids_lourd.md"),
]


def html_to_markdown(title: str, pub_date: str, url: str, content_html: str) -> str:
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
    corpus_dir = OUT_ROOT / "data" / "rag_corpus"
    out_dir = corpus_dir / "chaymae"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for doc_id, post_id, fname in CHAYMAE_POST_IDS:
        time.sleep(0.25)
        resp = requests.get(f"{API_BASE}/{post_id}", headers=HEADERS, timeout=25)
        resp.raise_for_status()
        post = resp.json()

        title = html.unescape(post["title"]["rendered"]).replace("\xa0", " ").strip()
        pub_date = post["date"][:10]
        url = post["link"]
        md = html_to_markdown(title, pub_date, url, post["content"]["rendered"])

        (out_dir / fname).write_text(md, encoding="utf-8")
        rows.append(
            {
                "doc_id": doc_id,
                "title": title,
                "organization": "NARSA (Agence Nationale de la Sécurité Routière)",
                "publication_date": pub_date,
                "url": url,
                "license_or_rights": "Publication publique officielle NARSA (usage pédagogique / citation avec source)",
                "local_file": f"chaymae/{fname}",
                "owner": "Chaymae",
                "status": "collected",
            }
        )
        print(f"  [{doc_id}] {pub_date} | {len(md):5d} chars | {title}")

    inv_path = corpus_dir / "inventory_chaymae.csv"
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

    print(f"\nSaved {len(rows)} official NARSA documents for Chaymae to {inv_path}")


if __name__ == "__main__":
    main()
