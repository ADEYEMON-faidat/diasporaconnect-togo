# ============================================================
# Base de données locale (SQLite) : auth + historique + stats
# ============================================================

import sqlite3
import json
import bcrypt
from datetime import datetime

from app.utils import config

DB_PATH = str(config.DB_PATH)


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            nom TEXT, pays TEXT, created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            question TEXT, reponse TEXT, categorie TEXT, sources TEXT, created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
    """)
    conn.commit()
    conn.close()


def hash_pw(pw: str) -> str:
    return bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def verify_pw(pw: str, h: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode("utf-8"), h.encode("utf-8"))
    except Exception:
        return False


def create_user(username: str, password: str, nom: str = "", pays: str = ""):
    username = username.strip()
    if not username or not password:
        return False, "Nom d'utilisateur et mot de passe obligatoires."
    if len(password) < 4:
        return False, "Mot de passe trop court (4 caractères minimum)."
    conn = get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, nom, pays, created_at) VALUES (?,?,?,?,?)",
            (username, hash_pw(password), nom.strip(), pays.strip(),
             datetime.now().isoformat(timespec="seconds")),
        )
        conn.commit()
        return True, cur.lastrowid
    except sqlite3.IntegrityError:
        return False, "Ce nom d'utilisateur existe déjà."
    finally:
        conn.close()


def authenticate(username: str, password: str):
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    conn.close()
    if row and verify_pw(password, row["password_hash"]):
        return {"id": row["id"], "username": row["username"], "nom": row["nom"], "pays": row["pays"]}
    return None


def save_message(user_id, question, reponse, categorie="", sources=None):
    conn = get_conn()
    conn.execute(
        "INSERT INTO messages (user_id, question, reponse, categorie, sources, created_at) VALUES (?,?,?,?,?,?)",
        (user_id, question, reponse, categorie,
         json.dumps(sources or [], ensure_ascii=False),
         datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()


def get_history(user_id, limit=200):
    conn = get_conn()
    rows = conn.execute(
        "SELECT question, reponse, sources FROM messages WHERE user_id = ? ORDER BY id ASC LIMIT ?",
        (user_id, limit),
    ).fetchall()
    conn.close()
    messages = []
    for r in rows:
        try:
            sources = json.loads(r["sources"]) if r["sources"] else []
        except Exception:
            sources = []
        messages.append({"role": "user", "content": r["question"]})
        messages.append({"role": "assistant", "content": r["reponse"], "sources": sources})
    return messages


def count_messages() -> int:
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    conn.close()
    return n


def stats_par_categorie():
    conn = get_conn()
    rows = conn.execute(
        "SELECT COALESCE(NULLIF(categorie,''),'Général') AS categorie, COUNT(*) AS n "
        "FROM messages GROUP BY categorie ORDER BY n DESC"
    ).fetchall()
    conn.close()
    return [(r["categorie"], r["n"]) for r in rows]


def stats_top_questions(limit=10):
    conn = get_conn()
    rows = conn.execute(
        "SELECT LOWER(TRIM(question)) AS q, COUNT(*) AS n FROM messages "
        "WHERE question IS NOT NULL AND TRIM(question) != '' "
        "GROUP BY q ORDER BY n DESC, q ASC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [(r["q"], r["n"]) for r in rows]
