
import sqlite3
from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parent
DATABASE_DIR = ROOT / "database"
DB_PATH = DATABASE_DIR / "recordings.db"


def init_db():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(DB_PATH, timeout=10)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS recordings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id INTEGER NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                duration REAL NOT NULL,
                fps REAL NOT NULL,
                frame_count INTEGER NOT NULL,
                file_size INTEGER NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_recording_time
            ON recordings(camera_id, start_time, end_time)
        """)

        conn.commit()


def save_recording(
    camera_id,
    file_path,
    start_time,
    end_time,
    duration,
    fps,
    frame_count,
    file_size
):
    with closing(sqlite3.connect(DB_PATH, timeout=10)) as conn:
        conn.execute("""
            INSERT INTO recordings (
                camera_id,
                file_path,
                start_time,
                end_time,
                duration,
                fps,
                frame_count,
                file_size
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            camera_id,
            file_path,
            start_time,
            end_time,
            duration,
            fps,
            frame_count,
            file_size
        ))

        conn.commit()


if __name__ == "__main__":
    init_db()
    print(f"Database ready: {DB_PATH}")
