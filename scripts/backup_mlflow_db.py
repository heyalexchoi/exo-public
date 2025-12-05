import sqlite3, time, sys
src = "/app/data/mlflow.db"                       # <- your live DB path
dst = f"/app/data/mlflow_snapshot_{time.strftime('%Y%m%d_%H%M%S')}.db"
with sqlite3.connect(src, timeout=60) as s, sqlite3.connect(dst) as d:
    # pages=0 = whole DB; uses the same Online Backup API as `.backup`
    s.backup(d, pages=0)
with sqlite3.connect(dst) as c:
    ok = c.execute("PRAGMA integrity_check;").fetchone()[0]
print(dst, ok)
if ok != "ok":
    sys.exit(1)