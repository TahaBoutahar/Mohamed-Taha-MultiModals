"""Service local fictif. Contrôle des droits à chaque lecture et création."""
import sqlite3
from contextlib import closing
from uuid import uuid4

from . import security


def connect():
    db = sqlite3.connect(security.ROOT / "tickets.sqlite3", timeout=5)
    db.row_factory = sqlite3.Row
    return db


def initialize():
    security.bootstrap()
    with closing(connect()) as db, db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS interventions(
          equipment TEXT, day TEXT, note TEXT, PRIMARY KEY(equipment,day));
        CREATE TABLE IF NOT EXISTS tickets(
          id TEXT PRIMARY KEY, equipment TEXT, title TEXT, description TEXT,
          status TEXT, author TEXT, operation TEXT, digest TEXT,
          created TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(author,operation));
        INSERT OR IGNORE INTO interventions VALUES
          ('HX-100','2026-10-04','Signalement du voyant orange sur le panneau.'),
          ('HX-100','2026-08-17','Code E17 consigné dans le rapport de visite.'),
          ('PX-200','2026-09-12','Inspection périodique documentée.');
        INSERT OR IGNORE INTO tickets(id,equipment,title,description,status,author,operation,digest)
          VALUES('DEMO-001','PX-200','Relecture du rapport','Vérifier le rapport de visite.',
                 'OUVERT','demo','seed','seed');
        """)


def history(header, equipment_id):
    security.authorize(header, equipment_id)
    with closing(connect()) as db:
        return {"equipment_id": equipment_id, "history": [dict(r) for r in db.execute(
            "SELECT day,note FROM interventions WHERE equipment=? ORDER BY day DESC LIMIT 5",
            (equipment_id,))]}


def opened(header, equipment_id):
    security.authorize(header, equipment_id)
    with closing(connect()) as db:
        return {"equipment_id": equipment_id, "tickets": [dict(r) for r in db.execute(
            "SELECT id,title,status,created FROM tickets WHERE equipment=? AND status='OUVERT' "
            "ORDER BY created DESC LIMIT 30", (equipment_id,))]}


def create(header, equipment_id, title, description, approval_token):
    user, item = security.authorize(header, equipment_id, creating=True)
    content = security.draft(equipment_id, title, description)
    operation, digest = security.verify(user, item, content, approval_token)
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT id,digest FROM tickets WHERE author=? AND operation=?",
                         (user, operation)).fetchone()
        if old:
            if old["digest"] != digest:
                raise PermissionError("Cette opération a déjà été utilisée pour un autre contenu.")
            return {"id": old["id"], "reused": True}
        ticket = "MD-" + uuid4().hex
        db.execute("INSERT INTO tickets(id,equipment,title,description,status,author,operation,digest) "
                   "VALUES(?,?,?,?,'OUVERT',?,?,?)",
                   (ticket, equipment_id, title, description, user, operation, digest))
        return {"id": ticket, "reused": False}
