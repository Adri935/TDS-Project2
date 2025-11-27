import sqlite3
import json
import logging
from typing import List, Dict, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

class HistoryManager:
    """Manages quiz history using a SQLite database."""
    
    def __init__(self, db_path: str = "quiz_history.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initialize the database table if it doesn't exist."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS quiz_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        url TEXT,
                        question TEXT,
                        answer TEXT,
                        reasoning TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to initialize history database: {e}")

    def add_entry(self, url: str, question: str, answer: str, reasoning: str = ""):
        """Add a new entry to the history."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO quiz_history (url, question, answer, reasoning)
                    VALUES (?, ?, ?, ?)
                """, (url, question, answer, reasoning))
                conn.commit()
                logger.info(f"Added history entry for {url}")
        except Exception as e:
            logger.error(f"Failed to add history entry: {e}")

    def get_recent_history(self, limit: int = 5) -> List[Dict]:
        """Retrieve the most recent history entries."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT * FROM quiz_history 
                    ORDER BY timestamp DESC 
                    LIMIT ?
                """, (limit,))
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Failed to retrieve recent history: {e}")
            return []

    def search_history(self, query: str, limit: int = 5) -> List[Dict]:
        """
        Search history for relevant entries.
        For now, this uses a simple LIKE search. 
        In a real production system, this would use vector search or FTS.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                # Simple keyword search
                search_term = f"%{query}%"
                cursor.execute("""
                    SELECT * FROM quiz_history 
                    WHERE question LIKE ? OR answer LIKE ? OR reasoning LIKE ?
                    ORDER BY timestamp DESC 
                    LIMIT ?
                """, (search_term, search_term, search_term, limit))
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Failed to search history: {e}")
            return []
