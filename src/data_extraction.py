import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path(__file__).parent.parent / "data" / "raw" / "athlete_data.db"
OUT_PATH = Path(__file__).parent.parent / "data" / "processed" / "athlete_data.csv"


def main():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Sanity check 1: athletes — 1 row per athlete_id
    cursor.execute("SELECT COUNT(*), COUNT(DISTINCT athlete_id) FROM athletes;")
    total, distinct = cursor.fetchone()
    print(f"athletes: {total} rows, {distinct} distinct athlete_ids — {'OK' if total == distinct else 'MISMATCH'}")

    # Sanity check 2: sport — 1 row per athlete_id
    cursor.execute("SELECT COUNT(*), COUNT(DISTINCT athlete_id) FROM sport;")
    total, distinct = cursor.fetchone()
    print(f"sport:    {total} rows, {distinct} distinct athlete_ids — {'OK' if total == distinct else 'MISMATCH'}")

    # Sanity check 3: elite_experience — total rows == distinct (athlete_id, elite_year) combos
    cursor.execute("SELECT COUNT(*), COUNT(DISTINCT athlete_id || '|' || elite_year) FROM elite_experience;")
    total, distinct = cursor.fetchone()
    print(f"elite_experience: {total} rows, {distinct} distinct (athlete_id, elite_year) combos — {'OK' if total == distinct else 'MISMATCH'}")

    # Join elite_experience with athletes and sport
    df = pd.read_sql_query("""
        SELECT e.athlete_id, e.elite_year, e.games_played,
               a.sex, a.height_cm, a.birthdate, a.city, a.state,
               s.sport
        FROM elite_experience e
        LEFT JOIN athletes a ON e.athlete_id = a.athlete_id
        LEFT JOIN sport s ON e.athlete_id = s.athlete_id
        ORDER BY e.athlete_id, e.elite_year;
    """, conn)

    conn.close()

    df.to_csv(OUT_PATH, index=False)
    print(f"\nExported {len(df)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
