"""Tests du scraper (extraction hors-ligne, sans requête réseau)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bs4 import BeautifulSoup
from app.scraping.scraper import extraire_texte_propre
from app.utils.helpers import pays_depuis_url

def test_extraction_ignore_script():
    html = "<body><script>x=1</script><p>Ceci est un paragraphe suffisamment long pour être gardé.</p></body>"
    texte = extraire_texte_propre(BeautifulSoup(html, "html.parser"))
    assert "paragraphe" in texte and "x=1" not in texte

def test_pays_depuis_url():
    assert pays_depuis_url("https://embassyoftogousa.com/") == "États-Unis"
    assert pays_depuis_url("https://ambatogoberlin.de/") == "Allemagne"
