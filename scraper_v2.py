# ============================================================
# DiasporaConnect Togo — Scraper amélioré
# Auteur : Projet Tuteuré Master 1 IA & Big Data
# ============================================================
# pip install requests beautifulsoup4
# ============================================================

import requests
from bs4 import BeautifulSoup
import csv
import time
from datetime import date

# ── CONFIGURATION ────────────────────────────────────────────
URLS = [
    "https://ambatogoabudhabi.com/",
    "https://embassyoftogousa.com/",
    "https://www.visahq.com/fr/togo/embassy/congo-republic/",
    "https://ambatogoberlin.de/"
]

OUTPUT_CSV = "ambassades_togo.csv"

# Balises à ignorer (menus, pieds de page, scripts)
BALISES_A_IGNORER = ['script', 'style', 'nav', 'footer',
                     'header', 'aside', 'noscript', 'iframe']

# ── FONCTION DE NETTOYAGE ─────────────────────────────────────
def extraire_texte_propre(soup: BeautifulSoup) -> str:
    """
    Extrait uniquement le texte utile (corps de la page),
    en supprimant les menus, pieds de page et scripts.
    """
    # Supprime les balises inutiles
    for balise in soup(BALISES_A_IGNORER):
        balise.decompose()

    # Cible le contenu principal si disponible
    contenu = (
        soup.find('main') or
        soup.find('article') or
        soup.find(id='content') or
        soup.find(class_='content') or
        soup.find('body')
    )

    if contenu is None:
        return ""

    # Extrait le texte paragraphe par paragraphe
    blocs = []
    for tag in contenu.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'li', 'td', 'th']):
        texte = tag.get_text(" ", strip=True)
        if len(texte) > 40:  # ignore les fragments trop courts
            blocs.append(texte)

    return " | ".join(blocs)  # séparateur lisible entre blocs


def identifier_pays(url: str) -> str:
    """Identifie le pays de l'ambassade depuis l'URL."""
    url = url.lower()
    if "abudhabi"  in url: return "Émirats Arabes Unis"
    if "usa"       in url: return "États-Unis"
    if "visahq"    in url: return "Congo Brazzaville"
    if "berlin"    in url: return "Allemagne"
    return "Autre"


# ── SCRAPING ──────────────────────────────────────────────────
results = []

headers = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

for url in URLS:
    print(f"\nScraping : {url}")
    try:
        response = requests.get(url, timeout=15, headers=headers)
        response.raise_for_status()
        response.encoding = response.apparent_encoding  # détecte l'encodage
    except requests.exceptions.RequestException as e:
        print(f"  ✗ Erreur : {e}")
        continue

    soup = BeautifulSoup(response.text, "html.parser")

    titre       = soup.title.get_text(strip=True) if soup.title else "Sans titre"
    pays        = identifier_pays(url)
    texte_propre= extraire_texte_propre(soup)
    nb_chars    = len(texte_propre)

    if nb_chars < 100:
        print(f"  ⚠ Contenu trop court ({nb_chars} chars) — page peut-être protégée")
    else:
        print(f"  ✓ Extrait : {nb_chars} caractères")

    results.append({
        "Source"      : url,
        "Pays"        : pays,
        "Procedure"   : titre,
        "Details"     : texte_propre,
        "Date_collecte": str(date.today()),
        "Nb_chars"    : nb_chars
    })

    time.sleep(2)  # pause entre les requêtes

# ── EXPORT CSV ────────────────────────────────────────────────
fieldnames = ["Source", "Pays", "Procedure", "Details", "Date_collecte", "Nb_chars"]

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print(f"\n{'='*50}")
print(f"✓ Scraping terminé — {len(results)} ambassades scrapées")
print(f"✓ Fichier sauvegardé : {OUTPUT_CSV}")
print(f"{'='*50}")
for r in results:
    print(f"  • {r['Pays']:25s} → {r['Nb_chars']:6d} caractères")
