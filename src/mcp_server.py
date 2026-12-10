import sqlite3
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer

from index import ref
from search import search

DB = Path("data/fde.db")

server = MCPServer("fde-rag", instructions="Search the Polish Act on Foreigners (ustawa o cudzoziemcach, Dz.U. 2025 poz. 1079).")


@server.tool()
def search_law(query: str, k: int = 8, mode: Literal["vector", "bm25", "hybrid"] = "vector") -> list[dict]:
    """Search the Polish Act on Foreigners (ustawa o cudzoziemcach) and return the top-k provisions.

    The query MUST be in Polish: the index is Polish, so translate the question first,
    using the act's terms (e.g. "residence permit" -> "zezwolenie na pobyt czasowy").
    Each result has `ref` (e.g. "art. 195 ust. 1"), `dzial`, `rozdzial` and `text`.
    Use get_article to read the whole article around a hit.
    """
    return [{"ref": ref(c), "dzial": c["dzial"], "rozdzial": c["rozdzial"], "text": c["text"]} for c in search(query, k=k, mode=mode)]


@server.tool()
def get_article(art: str) -> list[dict]:
    """Return all chunks (ustępy) of one article, in order. `art` is the article number, e.g. "195" or "114a".

    Empty list if the article does not exist or was repealed.
    """
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT * FROM chunks WHERE art = ? ORDER BY id", (art.strip(),)).fetchall()
    con.close()
    return [{"ref": ref(dict(r)), **dict(r)} for r in rows]


if __name__ == "__main__":
    server.run("stdio")
