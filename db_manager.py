"""
db_manager.py
==========================================================
Handles all persistence: a simple local SQLite database that
stores every accepted plate reading along with:
    - the plate text
    - the SORT track ID (which physical vehicle it was)
    - detection confidence
    - a timestamp in Indian Standard Time (IST, UTC+5:30)

SQLite is used because it needs no server setup and ships
with Python's standard library (via the `sqlite3` module).
==========================================================
"""

import sqlite3
from datetime import datetime
import pytz

import config

IST = pytz.timezone("Asia/Kolkata")


class DatabaseManager:
    def __init__(self, db_path=config.DB_PATH, table_name=config.DB_TABLE_NAME):
        self.db_path = db_path
        self.table_name = table_name
        self._create_table()

    def _get_connection(self):
        # check_same_thread=False -> allows use from a single-threaded
        # video loop without fuss; swap for a connection pool if you
        # later parallelize frame processing.
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _create_table(self):
        with self._get_connection() as conn:
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    plate_number TEXT NOT NULL,
                    confidence REAL,
                    timestamp_ist TEXT NOT NULL
                )
            """)
            conn.commit()

    @staticmethod
    def _current_ist_timestamp():
        """Returns the current time as an IST-formatted string."""
        return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S %Z%z")

    def save_plate_record(self, track_id, plate_number, confidence):
        """Inserts one accepted plate reading into the database."""
        timestamp = self._current_ist_timestamp()
        with self._get_connection() as conn:
            conn.execute(
                f"""INSERT INTO {self.table_name}
                    (track_id, plate_number, confidence, timestamp_ist)
                    VALUES (?, ?, ?, ?)""",
                (track_id, plate_number, confidence, timestamp),
            )
            conn.commit()
        return timestamp

    def fetch_all_records(self):
        """Utility: returns every stored record (useful for debugging/CLI review)."""
        with self._get_connection() as conn:
            cursor = conn.execute(f"SELECT * FROM {self.table_name} ORDER BY id DESC")
            return cursor.fetchall()

    def plate_exists_recently(self, plate_number):
        """
        Optional helper: check if this exact plate string was already
        logged (useful if you want to dedupe across separate tracks,
        e.g. same car re-entering frame after leaving).
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                f"SELECT COUNT(*) FROM {self.table_name} WHERE plate_number = ?",
                (plate_number,),
            )
            count = cursor.fetchone()[0]
            return count > 0
