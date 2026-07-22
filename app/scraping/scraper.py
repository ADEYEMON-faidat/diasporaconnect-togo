# ============================================================
# Scraper — collecte des sites des ambassades togolaises
# Lancer :  python -m app.scraping.scraper
# ============================================================

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import csv
import time
from datetime import date

import requests
from bs4 import BeautifulSoup

from app.utils import config
from app.utils.helpers import pays_depuis_url

URLS = [
    "https://ambatogoabudhabi.com/",
    "https://embassyoftogousa.com/",
    "https://www.visahq.com/fr/togo/embassy/congo-republic/",
    "https://ambatogoberlin.de/",
]

BALISES_A_IGNORER = ['script', 'style', 'nav', 'footer', 'header', 'aside', 'noscript', 'iframe']

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/120.0.0.0 Safari/537.36")
}


def extraire_texte_propre(soup: BeautifulSoup) -> str:
    for balise in soup(BALISES_A_IGNORER):
        balise.decompose()
    contenu = (soup.find('main') or soup.find('article') or
               soup.find(id='content') or soup.find(class_='content') or soup.find('body'))
    if contenu is None:
        return ""
    blocs = []
    for tag in contenu.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'li', 'td', 'th']):
        texte = tag.get_text(" ", strip=True)
        if len(texte) > 40:
            blocs.append(texte)
    return " | ".join(blocs)


def run():
    results = []
    for url in URLS:
        print(f"\nScraping : {url}")
        try:
            r = requests.get(url, timeout=15, headers=HEADERS)
            r.raise_for_status()
            r.encoding = r.apparent_encoding
        except requests.exceptions.RequestException as e:
            print(f"  ✗ Erreur : {e}")
            continue
        soup = BeautifulSoup(r.text, "html.parser")
        titre = soup.title.get_text(strip=True) if soup.title else "Sans titre"
        texte = extraire_texte_propre(soup)
        print(f"  ✓ Extrait : {len(texte)} caractères")
        results.append({
            "Source": url, "Pays": pays_depuis_url(url), "Procedure": titre,
            "Details": texte, "Date_collecte": str(date.today()), "Nb_chars": len(texte),
        })
        time.sleep(2)

    fieldnames = ["Source", "Pays", "Procedure", "Details", "Date_collecte", "Nb_chars"]
    with open(config.CSV_RAW, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n✓ {len(results)} ambassades scrapées → {config.CSV_RAW}")


if __name__ == "__main__":
    run()
